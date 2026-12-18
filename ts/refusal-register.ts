/**
 * ★ **W10-5 — the THREE-DISPOSITION REFUSAL REGISTER: every refusal the native binary can emit, with a
 * disposition.**
 *
 * This is the **D11** artifact, and D11 is owner decision **D-C** (2026-11-22): *"Again, same answer. Yes
 * it's a big task but we need to do it. **No capability losses.**"*  Under that directive the register's job
 * changed from *classify* to **enumerate the PORT work and prove nothing was missed** — so what matters is
 * not that each refusal is described, but that **no refusal is absent**.
 *
 * ## ⛔ The population is DERIVED FROM THE RUST SOURCE, and that is the whole mechanism
 * `ts/__tests__/__test_helpers__/native-refusals.ts` scans every `die()` call in `rust/src/bin/evolmoves/`
 * — the native binary's single fatal-exit function — and `refusal-register.test.ts` asserts SET EQUALITY
 * with the rows below, in both directions.  A hand-written list could not discharge D11: the failure mode
 * is a refusal added later with no disposition, which is exactly how a capability loss enters without
 * anybody deciding to accept one.
 *
 * ★ **And the derivation is UNFILTERED for a measured reason.**  A first pass filtered the messages by
 * keyword and found 72 — and **MISSED the `--sample-dynfield` refusal**, which is the single most
 * consequential one in the file (the one standing owner-approved omission, plan §0's "Stays" table).  Its
 * wording happens to contain none of the words a keyword filter reaches for.  Classifying all **246 sites /
 * 222 distinct messages** is more work than filtering to 72, and it is the only version that cannot miss
 * one.
 *
 * ## ⛔ There is no `permanent-narrowing` class, BY CONSTRUCTION
 * D-C leaves the PERMANENT NARROWING column **empty by directive**: a proposed entry there is a request for
 * an explicit owner EXCEPTION, not a disposition an agent may take.  So `RefusalClass` simply **has no such
 * member** — adding one is a visible change to a union type in a reviewed diff, not a row somebody slipped
 * into a data file.  That is the same shape as `RECORDABLE_LAYERS` in the golden tier: the allow-list is the
 * enforcement.
 *
 * ## The classes, and which ones owe prose
 * Five classes are **disposed of by their class alone** — the disposition is a property of the KIND of
 * refusal, and a per-row paraphrase of "this wraps an underlying IO error" 43 times would be exactly the
 * placeholder text that makes a register worse than absent.  Four classes owe a per-row `why` + `w6b`, and
 * the test requires it:
 *
 * | class | n | owes prose? | the disposition |
 * |---|---|---|---|
 * | `port` | 45 | **yes** (+ `size`) | the reference RUNS it and the native refuses ⇒ a capability gap D-C funds |
 * | `mirrored-refusal` | 10 | **yes** | the reference refuses too ⇒ no capability loss |
 * | `composition-guard` | 7 | **yes** | two plugins claiming one likelihood factor ⇒ ill-posed on both tiers |
 * | `dropped-because` | 3 | **yes** | the premise is demonstrably gone, or the one standing owner exception |
 * | `precondition` | 31 | no | a flag needs its companion data/model (`--bdmm` needs `--bdmm-deme-data`); the reference requires the same |
 * | `argument-validation` | 61 | no | a malformed or out-of-range VALUE (`--align-aux must be 'tkf92' or 'uniform'`); the reference validates the same |
 * | `error-propagation` | 43 | no | wraps an underlying IO/parse error verbatim; refuses nothing |
 * | `native-only-tooling` | 20 | no | `golden`/`build-info`/`build-manifest`/`parse-options` — subcommands the reference HAS NO COUNTERPART FOR, so they cannot narrow a capability |
 * | `internal-invariant` | 2 | no | a "cannot happen" guard on a path no user input reaches |
 *
 * ## ★ THE FINDING: 25 PORT refusals are absent from W6.B's sized table
 * W6.B's table carries **16** sized PORT rows.  Its surrounding prose then names *"~28 items absent from
 * the table below with no disposition yet — the register must cover them all"*.  **These rows are that
 * coverage**, and every one of them is marked `ABSENT` in its `w6b` field so the set is greppable.
 *
 * ★ **ELEVEN refusals were MEASURED against the reference on 2026-11-26** rather than inferred from the
 * refusal's own wording (fixture `ts/__tests__/__data__/test.stk`, `-n 3`).  NINE **RUN** on the TS CLI
 * (exit 0, output written) ⇒ real gaps: `--max-seconds`, `--ledger-tier`, `--manifest`,
 * `--diagnostics-json`, `--leaf-annotations`, `--tabulate-time-grid`, `--trait-kind`,
 * `--reattach-attach nn`, and finite `--max-branch-length`.  ★ **FOUR of those nine are now CLOSED** —
 * `--max-seconds`, `--ledger-tier` and `--trait-kind` are PORTED (2026-12-07, gate
 * `native-cli-front-door-flags.test.ts`) and finite `--max-branch-length` was closed by fixing the
 * reference defect it was pinning (2026-12-07).  Their rows are GONE, which is why the PORT class count
 * below moved 41 → 38.  `--allow-ts-fallback` also runs, but names a
 * tier that will not exist after retirement ⇒ a legitimate DROPPED-BECAUSE.  And `--weight-fbd-sa`
 * **REFUSES** — the correction below.  ⚠ The other 15 absent rows are classified from the refusal's own
 * wording plus CLAUDE.md's recorded measurements, NOT re-measured today; each such `why` says which.
 *
 * ⛔ **AND THE MEASUREMENT RECLASSIFIED A ROW THE KEYWORD CUT HAD WRONG.** `--max-branch-length`'s message
 * MENTIONS the reference ("the TypeScript reference MIS-CARRIES the likelihood…"), which read as *mirrored*
 * — but the reference RUNNING it with a defect is the OPPOSITE of mirroring it.  Measured, TS runs it ⇒ a
 * PORT (lift the refusal, retire the pin).  ★ A refusal that talks ABOUT the other tier is not the same as
 * one the other tier SHARES, and only a measurement can tell them apart.
 *
 * ## ⛔ AND ONE CORRECTION TO THE PLAN'S OWN LIST
 * W6.B's prose names **`fbd-sampled-ancestor-move`** as an absent PORT item.  ✔ MEASURED: the TS CLI
 * **REFUSES** `--weight-fbd-sa 1` with the **identical message, word for word** — the native copied it
 * verbatim.  It is a MIRRORED refusal, not a capability gap, and there is nothing to port: the move is
 * unsupported on BOTH tiers, and lifting it needs a `\secref{fbdsa}` amendment, which is a SPEC item.
 * ⇒ one item comes OFF the funded list.  That is the register earning its keep in the direction
 * nobody looks — a register's job is as much to stop work that is not needed as to find work that is.
 *
 * ## ⚠ Three rows record a QUESTION rather than an answer
 * `--calibrate-correction` × a non-coalescent prior, `--sample-tkfdp × --gamma/--invariable`, and
 * `--checkpoint × --adapt-weights` all look like gaps but have a plausible MIRRORED reading, and were not
 * measured today.  Their `why` says so in those words.  ⛔ A register that guessed would be worse than
 * one that asks: a wrongly-funded PORT row costs an increment, and a wrongly-dismissed one costs a
 * capability.
 *
 * ## ⚠ This file is HAND-MAINTAINED from here
 * The rows were produced once by a throw-away script over the extractor's output, then classified and
 * dispositioned by hand.  The script is NOT in the repo and must not be resurrected: the dispositions are
 * the content, and a generator that re-derived the rows would overwrite them.  ★ That hazard is not
 * hypothetical — it bit during authoring: a regeneration silently dropped a hand-added export, and the
 * register test caught it only because the export was load-bearing for one of its own checks.
 *
 * ## How it is kept honest
 * `ts/__tests__/refusal-register.test.ts` (tier-1): set equality against the extracted population in both
 * directions; a `why`+`w6b` on every row whose class owes one, and a `size` on every `port`; the
 * DROPPED-BECAUSE set pinned to the declared two-plus-one; `STATED_COUNTS` re-derived exactly; and a
 * non-vacuity floor so a broken extractor cannot make every comparison pass with two empty lists.
 */

/**
 * The disposition classes.
 *
 * ⛔ **`permanent-narrowing` is ABSENT BY DIRECTIVE, not by oversight** (D-C). Adding a member here is a
 * visible edit to a union type — which is what a request for an owner exception should look like.
 */
export type RefusalClass =
  | 'port'
  | 'mirrored-refusal'
  | 'composition-guard'
  | 'dropped-because'
  | 'precondition'
  | 'argument-validation'
  | 'error-propagation'
  | 'native-only-tooling'
  | 'internal-invariant';

/**
 * The sentinel `w6b` value for a refusal that is NOT a capability gap, so W6.B has nothing to say about it.
 *
 * ★ Exempt from the register test's length floor, the same way `blockers: 'nothing'` is exempt in
 * `ts/stat-successor-register.ts`: it is the most informative value the field can hold, and padding it into
 * a sentence to satisfy a threshold is how a check turns prose into noise.  The test asserts the sentinel is
 * actually USED, so the exemption cannot be a silent hole — and that it never appears on a `port` row, since
 * a capability gap by definition HAS a W6.B disposition.
 */
export const W6B_NOT_APPLICABLE = 'not a W6.B item';

/**
 * ★ PORT rows deliberately left `size: 'UNSIZED'`, each with the reason and the NEXT ACTION.
 *
 * ⛔ Keep it SHORT and keep it moving.  Under D-C the port list IS the programme's remaining scope, so an
 * unsized row understates it — the escape is honest only while it is rare and every entry names the step
 * that would retire it.
 */
export const UNSIZED_PORT_ROWS: Readonly<Record<string, string>> = {
  'an EXTENDED observed residue':
    'The refusal could not be made to FIRE. MEASURED 2026-12-06: an IUPAC code with --sample-cat runs on ' +
    'both tiers (exit 0), and `*` placeholder rows with --sample-tkfdp also run on both — matching the ' +
    'source comment that tkfdp works with `*` and is refused only under --electric-monk. So the guard is ' +
    'narrower than its message, or its live trigger is an owner not probed. ' +
    'NEXT ACTION: find the owner that trips it; a size before that would be a guess.',
};

/** The four classes whose disposition is NOT determined by the class, so the row must say. */
export const CLASSES_OWING_PROSE: readonly RefusalClass[] = [
  'port',
  'mirrored-refusal',
  'composition-guard',
  'dropped-because',
];

/**
 * What each class means as a DISPOSITION — written once, here, rather than paraphrased per row.
 *
 * ★ For the five classes not in `CLASSES_OWING_PROSE` this text IS the disposition, and a reader can check
 * it against the row's own `message` field without leaving the file.
 */
export const CLASS_DISPOSITION: Record<RefusalClass, string> = {
  port:
    'The reference RUNS it and the native refuses ⇒ a capability gap. D-C funds every one of these; the ' +
    'row names the W6.B item it maps to (or records that W6.B has no row for it) and a size.',
  'mirrored-refusal':
    'The reference refuses the same thing ⇒ NO capability loss. Several of these were ported FROM the ' +
    'reference because the native was the PERMISSIVE tier, which is the more dangerous direction.',
  'composition-guard':
    'Two plugins claiming one likelihood factor. Ill-posed rather than unported, and DERIVED on both tiers ' +
    'from the same plugin declarations, so the tiers cannot drift.',
  'dropped-because':
    'The premise is demonstrably gone, or it is the one standing owner exception (cap>2 dynfield). ⛔ Under ' +
    'D-C this column is otherwise EMPTY: a new entry needs an owner exception, not a row edit.',
  precondition:
    'A flag needs its companion data or model to mean anything (`--bdmm` without `--bdmm-deme-data` has no ' +
    'deme assignment to read). The reference requires the same, so refusing narrows nothing.',
  'argument-validation':
    'A malformed or out-of-range VALUE. The reference validates the same argument; the message text in the ' +
    "row is the evidence (`must be 'tkf92' or 'uniform', got …`).",
  'error-propagation':
    'Wraps an underlying IO/parse error verbatim and refuses nothing. ⚠ Counted here anyway, because the ' +
    'population is derived from the source and silently dropping a bucket is how an enumeration stops ' +
    'being one.',
  'native-only-tooling':
    'A `golden` / `build-info` / `build-manifest` / `parse-options` diagnostic. The reference has NO ' +
    'counterpart subcommand, so these cannot narrow a capability it offers — they are the test-tier ' +
    'machinery that exists so the port can be verified without TypeScript.',
  'internal-invariant':
    'A "cannot happen" guard on a path no user input reaches. Not a narrowing; it is the alternative to a ' +
    'silent wrong answer.',
};

/** One `die()` site (or a group of sites sharing a file and a message), with its disposition. */
export interface RefusalRow {
  /** Path relative to `rust/src/bin/evolmoves/`. */
  readonly file: string;
  /** ⚠ Reported for navigation only — the KEY is `file + message`, because line numbers shift. */
  readonly lines: readonly number[];
  /** The concatenated string literals of the `die(...)` argument, whitespace-normalised. */
  readonly message: string;
  readonly cls: RefusalClass;
  /** Which W6.B item this maps to, or that W6.B's table has no row for it. Required where the class owes prose. */
  readonly w6b?: string;
  /** PORT rows only: the port's size, on W6.B's scale. */
  /**
   * PORT rows only: the port's size, on W6.B's scale.
   *
   * ⛔ `'UNSIZED'` is a DECLARED escape, not an omission, and it costs a line: the row must also appear in
   * {@link UNSIZED_PORT_ROWS} with the reason a number cannot be given.  It exists because the 2026-12-06
   * measurement pass found two rows where estimating would have been INVENTING — one blocked on an owner
   * decision, one whose refusal could not be made to fire at all.  Writing a plausible size for either
   * would have been exactly the defect that pass was cleaning up.
   */
  readonly size?: 'XS' | 'S' | 'M' | 'L' | 'XL' | 'UNSIZED';
  /** Required where the class does not determine the disposition. */
  readonly why?: string;
}

/**
 * The DROPPED-BECAUSE rows, declared separately so a new one is a visible edit to this list and not a
 * quietly-changed `cls` field (the same mechanism as `D13_DROPS` in `ts/unit-census.ts`).
 *
 * ⛔ Two of the three are real drops; `--trace-dashboard` is here because §0 records it as a deliberate
 * post-run-tooling omission rather than a loss. Under D-C a FOURTH needs an owner exception.
 */
export const DECLARED_DROPS: readonly string[] = [
  'commands/mcmc.rs --trace-dashboard (write the standalone HTML trace dashboard) is not ported — deferred-by-name. Use --trace and render the dashboard with the TypeScript CLI.',
  'commands/mcmc.rs --allow-ts-fallback permits the TypeScript kernel fallback when the WASM kernel fails to load; the native binary HAS no TypeScript tier, so the flag has no meaning here — refused rather than silently ignored. Drop it.',
  'commands/mcmc.rs the cap>2 TKF-DP dynamic latent field (--sample-dynfield and its --dynfield-* / --weight-dynfield-* companions) is deliberately NOT part of the native port — it is an intentional omission, not a missing feature. Use the TypeScript CLI for dynfield; --sample-tkfdp (the cap-2 Potts column clustering) IS ported.',
];

/**
 * The register's headline counts, as CHECKED LITERALS.
 *
 * ⛔ Hand-written so a change is visible in the diff, and re-derived from the rows by the test — the same
 * discipline (and the same measured reason) as `STATED_COUNTS` in `ts/unit-census.ts`, where prose counts
 * written into three documents went stale within the hour.
 */
export const STATED_COUNTS = {
  /**
   * `die()` call sites in the native binary.
   *
   * ⚠ **253 sites but still 227 rows, and the +1 is instructive rather than routine.** The site
   * added 2026-12-18 is the Newick-unsafe-taxon-name refusal in `commands/mcmc.rs` — a BY-NAME
   * refusal, but one whose message is COMPUTED (it names the offending character), so it is
   * `die(reason)` rather than `die("…")`. The extractor keys on the message LITERAL, so a computed
   * message extracts as the empty string and collapses into the file's existing bare-`die(e)` key.
   * ⇒ the register cannot distinguish a named refusal with a computed message from an error
   * propagation, and files it under the latter. Not fixed here: widening the extractor is a
   * behaviour change for every existing row (T-15) and needs its own re-measurement. Recorded so
   * the next reader does not conclude from the row count that no refusal was added.
   */
  sites: 253,
  /** Distinct `file + message` keys — the register's row count. */
  rows: 227,
  byClass: {
    'argument-validation': 58,
    'composition-guard': 7,
    'dropped-because': 3,
    'error-propagation': 45,
    'internal-invariant': 2,
    'mirrored-refusal': 23,
    'native-only-tooling': 20,
    port: 39,
    precondition: 30,
  },
  /** PORT rows whose `w6b` records that W6.B's sized table has no row for them. */
  portAbsentFromW6B: 1,
} as const;

/**
 * Every refusal the native binary can emit.
 *
 * ★ Ordered by file then by first line, which is the order the extractor produces — so the diff of a
 * future edit is local to the refusal that changed.
 */
export const REFUSAL_REGISTER: readonly RefusalRow[] = [
  {
    file: 'commands/mcmc.rs',
    lines: [1722, 2131],
    message: '{term}: {param} must be {}, got {v} (set via {flag})',
    cls: 'mirrored-refusal',
    w6b: W6B_NOT_APPLICABLE,
    why:
      'W6.B, 2026-12-03 — the POSITIVE-FINITE RATE guard over 25 tree-prior rate flags, mirrored ' +
      'from the reference. ⛔ MEASURED: the reference carries 46 named `must be positive finite` ' +
      'refusals and the native carried THREE. A zero or negative Exponential rate is not "off" but ' +
      'DEGENERATE — the log-density is −∞ at every state, so the chain FREEZES while exiting 0 and ' +
      'writing a plausible file. Four confirmed CLI-reachable on a 40-iteration chain before the ' +
      'guard: --bd-root-prior 0 (7 → 2 distinct logL), --bd-diversification-prior 0 (→ 2), ' +
      '--yule-lambda-prior 0 (11 → 3), --yule-root-prior 0 (→ 3), all exit 0 with EMPTY stderr. ' +
      '⚠ SEVEN rows are a DECLARED native-only widening: the reference names a root-age prior only ' +
      'for yuleTerm, so for crBD/FBD/BDSKY/BDSIR/EpiInf/BDMM/MASCO it still fails (exit 1) but with ' +
      '"produced NaN logAccept" — no run that works there is refused here; the native is simply the ' +
      'tier that says WHICH flag is wrong. ⛔ NOT a blanket rule: --bl-prior-rate 0 is the ' +
      'documented OFF sentinel and is MEASURED unchanged from the no-flag chain, which is why the ' +
      'guard is a table with a drift census (commands::mcmc::rate_guard_census) rather than a loop. ' +
      '★ REWORDED + WIDENED 2026-12-15/16: the message is now DERIVED from the row\'s DOMAIN '+
      '(`dom.wording()` — positive finite / positive / in [0,1] / in [0,1)), and the table grew from 6 '+
      'to 12 rows each carrying an `owner_on` predicate, because moving a row out of its owner\'s `if` '+
      'made the native refuse `--cat-alpha 0` where the reference exits 0 — a NARROWING introduced by '+
      'the guard itself. Six MORE degenerate-parameter gaps were measured live, two of them FROZEN '+
      'CHAINS at exit 0. A second site (the Mode-2 wire) shares the wording.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1766],
    message: '{term}: logSd must be positive finite, got {sd}',
    cls: 'mirrored-refusal',
    w6b: W6B_NOT_APPLICABLE,
    why:
      'ADDED 2026-12-02 because the native was the PERMISSIVE tier — the more dangerous direction. ' +
      '✔ MEASURED: `--time-tree --clock-sd 0` exited 0 natively and ran a COMPLETELY FROZEN chain ' +
      '(20 iterations, ONE distinct logL) writing a plausible output file, while the reference throws ' +
      '`uclnClockTerm: logSd must be positive finite, got 0` at term construction. MECHANISM: ' +
      '`lognormal_log_density` returns −∞ for sigma ≤ 0, so the clock prior is −∞ at every state and ' +
      'every proposal rejects. The refusal MIRRORS ts/timetree/clocks.ts:118 word for word, so no ' +
      'capability is narrowed; it replaces a silent frozen chain with the reference\'s own message.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1771],
    message: '{term}: logMean must be finite, got {m}',
    cls: 'mirrored-refusal',
    w6b: W6B_NOT_APPLICABLE,
    why:
      'The sibling of the logSd guard above, mirroring ts/timetree/clocks.ts:121. ⚠ Both messages ' +
      'carry the REFERENCE term name (strictClockTerm under --strict-clock, uclnClockTerm otherwise) ' +
      'because that is the string a user grepping for the TS error will have, and because an exit code ' +
      'cannot say which guard fired.',
  },
  {
    file: 'util.rs',
    lines: [],
    message: '{ctx}: taxon {name:?} is not in the input tree',
    cls: 'argument-validation',
  },
  {
    file: 'util.rs',
    lines: [],
    message: '{ctx}: taxon {name:?} is an INTERNAL node of the input tree (degree {degree}), not a leaf. Per-leaf sidecars may only name leaves; the reference refuses this too. \u26a0 Supplying a different starting tree cannot help \u2014 rename the row to a leaf, or remove it.',
    cls: 'mirrored-refusal',
    why: 'A per-leaf sidecar (--dates / --masco-deme-data / --bdmm-deme-data / --seir-phydyn-deme-data / --trait-data / --date-uncertainty / --constraint) naming an INTERNAL node. \u2714 MEASURED 2026-11-29: the reference REFUSES this (validateLeafAnnotations: "references x which is not a leaf in the tree"), while the native ACCEPTED it and silently dropped the row \u2014 --dates naming an internal node exited 0 with output byte-identical to the run without it, so a mistyped tip name colliding with an internal label silently lost that tip\u0027s date. MIRRORED, not a narrowing: the reference enforces the same leaf-only rule (degree === 1). \u26a0 If FBD sampled ancestors are ever un-refused (an SA is a legitimately DATED degree-2 observed-internal node) BOTH tiers need revisiting together.',
    w6b: 'No W6.B row \u2014 this is not a capability gap but a faithfulness repair in the OTHER direction: the native was PERMISSIVE where the reference refuses, so porting the refusal removes nothing. It replaces SEVEN hand-written copies whose message claimed leaf-ness while the predicate tested node-existence (Pattern 8).',
  },
  {
    file: 'commands/build_info.rs',
    lines: [26],
    message: 'build-info: serialize: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/build_manifest.rs',
    lines: [14],
    message: 'read {config}: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/build_manifest.rs',
    lines: [16],
    message: 'parse {config}: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/build_manifest.rs',
    lines: [20],
    message: '',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [105],
    message: 'golden: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [111],
    message: 'golden: current_exe: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [120],
    message: 'golden: mkdir {}: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [188],
    message: 'golden: no cell {id:?} in the index. Declared: {} ,',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [212, 260],
    message: '',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [216, 245],
    message: 'golden mint: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [220],
    message: 'golden mint: --ts-layer expects <layer>=<file>, got {s:?}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [223],
    message: 'golden mint: read --ts-layer {layer} from {path}: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [225],
    message: 'golden mint: reference bytes for layer {layer:?} were supplied twice',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [263],
    message: 'golden regen: {v}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [265, 273],
    message: 'golden regen: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [322],
    message: 'golden mint-kernel: read --oracle {oracle}: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [324],
    message: 'golden mint-kernel: parse {oracle}: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/golden.rs',
    lines: [334],
    message: 'golden mint-kernel: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/import.rs',
    lines: [23],
    message: 'BEAST XML not found: {xml}',
    cls: 'precondition',
  },
  {
    file: 'commands/import.rs',
    lines: [25],
    message: 'read {xml}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/import.rs',
    lines: [28],
    message: 'failed to parse the BEAST XML: no root element',
    cls: 'precondition',
  },
  {
    file: 'commands/import.rs',
    lines: [35],
    message: '',
    cls: 'error-propagation',
  },
  {
    file: 'commands/import.rs',
    lines: [54],
    message: 'cwd: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/import.rs',
    lines: [56],
    message: 'mkdir {}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/import.rs',
    lines: [65],
    message: 'write input.sto: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/import.rs',
    lines: [75],
    message: 'write dates.tsv: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/import.rs',
    lines: [83],
    message: 'write trait.tsv: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/import.rs',
    lines: [114],
    message: 'failed to build the run manifest: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/import.rs',
    lines: [117],
    message: 'write manifest.json: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/launch.rs',
    lines: [27],
    message: '',
    cls: 'error-propagation',
  },
  {
    file: 'commands/marginal_likelihood.rs',
    lines: [21],
    message: 'marginal-likelihood: --bl-prior-rate must be > 0 (a proper β=0 chain)',
    cls: 'argument-validation',
  },
  {
    file: 'commands/marginal_likelihood.rs',
    lines: [22],
    message: 'marginal-likelihood: --mcmc-k must be >= 1',
    cls: 'argument-validation',
  },
  {
    file: 'commands/marginal_likelihood.rs',
    lines: [26],
    message: 'marginal-likelihood: --iters-per-rung must be > 0',
    cls: 'argument-validation',
  },
  {
    file: 'commands/marginal_likelihood.rs',
    lines: [27],
    message: 'read {input}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/marginal_likelihood.rs',
    lines: [28, 35, 39, 47],
    message: '',
    cls: 'error-propagation',
  },
  {
    file: 'commands/marginal_likelihood.rs',
    lines: [64],
    message: 'gammaIidRateMixture: K must be an integer ≥ 1, got {gamma}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [98],
    message: '--indel-model \'{indel_model}\' is not a known indel model. Choices: tkf92, mixfrag, sample-mixfrag, off, electric-monk.',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [111],
    message: '--families (multi-family mode: a collection of alignments sharing substitution/indel parameters) is not ported — the native binary is single-family — deferred-by-name. Run each family as its own `evolmoves mcmc` invocation, or use the TypeScript CLI.',
    cls: 'port',
    w6b: 'W6.B table row — `--families`/`--family-workers`/`--shared-tree`/`--shared-topology-*` (F2.8)',
    size: 'XL',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered. \u2605 XL RE-CONFIRMED 2026-12-16 FROM THE REFERENCE\'S PRODUCER, not from this label: the `--families` arm pulls in `prepareOverrideSharing` (splits a mixed-scope plugin term into a global-param term + a per-family-latent term), `buildSharedTreeCollection` + `SharedTreeOptions`, `buildMultiFamilyDefault` (param-sharing linkage) and `splitTermsByLinkage` \u2014 1678 lines across three modules, two run MODES (shared params / separate trees vs one shared tree) and two composition refusals of its own. \u26a0 Four sizings re-measured the same day named a native component the reference does not use; this one does not, so the XL stands.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [114],
    message: '--family-workers only applies to --families (multi-family mode), which the native binary does not support — deferred-by-name.',
    cls: 'port',
    w6b: 'W6.B table row — `--families`/`--family-workers`/`--shared-tree`/`--shared-topology-*` (F2.8)',
    size: 'XL',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [117],
    message: '--shared-tree only applies to --families (multi-family mode), which the native binary does not support — deferred-by-name.',
    cls: 'port',
    w6b: 'W6.B table row — `--families`/`--family-workers`/`--shared-tree`/`--shared-topology-*` (F2.8)',
    size: 'XL',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [120],
    message: '--auto (hands-free mode; its DEFAULT stop is the MULTI-CHAIN ASDSF topology criterion) is not ported — the native binary is single-chain — deferred-by-name. The ported single-chain pieces are --auto-burn-in (post-run burn-in cut) and --target-ess (single-chain ESS auto-stop).',
    cls: 'port',
    w6b: 'W6.B table row — `--auto`/`--chains`/`--asdsf` (multi-chain ASDSF)',
    size: 'L',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [123],
    message: '--chains sets the number of independent chains for the --auto ASDSF stop, which the native binary does not support — deferred-by-name. Use --target-ess for the single-chain ESS stop.',
    cls: 'port',
    w6b: 'W6.B table row — `--auto`/`--chains`/`--asdsf` (multi-chain ASDSF)',
    size: 'L',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [126],
    message: '--asdsf sets the threshold for the --auto multi-chain ASDSF stop, which the native binary does not support — deferred-by-name. Use --target-ess for the single-chain ESS stop.',
    cls: 'port',
    w6b: 'W6.B table row — `--auto`/`--chains`/`--asdsf` (multi-chain ASDSF)',
    size: 'L',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [0],
    message: "--subst-model '{}' names a FIXED built-in matrix, which is not ported yet \u2014 deferred-by-name: the reference builds it through the MODELLESS path (alphabet + named matrix, modelless indel defaults), and the native `build_modelless_params` auto-picks the generator by alphabet kind with no by-name selector — routing it through `-m` instead is MEASURED to give a different chain. Use `-m <model.json|lg|wag|jtt|dayhoff|jc69>` to choose a fixed model. The STRUCTURE families are ported and available: gtr, cat, cat-gtr, cmixture, mutsel, m0 (gy-omega, kaks), raser (covarion), fubar (site-omega).",
    cls: 'port',
    w6b:
      "W6.B RE-SIZED S \u2192 S+M (2026-12-07): --subst-model has TWO branches and only one was S. Branch (a), the STRUCTURE FAMILIES, is PORTED and byte-identical cross-tier (gate native-cli-front-door-flags). Branch (b), a FIXED matrix name, is this refusal: the reference routes it through buildModellessParams(alphabetSpec, substModel), NOT through -m, and \u2714 MEASURED, shadowing -m gives native \u2260 TS on wag, jc69 AND jtt. The remaining work is a by-name selector in model.rs build_modelless_params (plus empirical-pi for k80/hky85/f81) \u2014 i.e. in the MODEL BUILDER, not in this resolver.",
    size: 'M',
    why: '\u2714 MEASURED 2026-12-07 (fixture: 4-taxon protein, -m lg.json, -n 20, -s 42): `--subst-model {wag,jc69,jtt}` runs on the reference and the obvious native implementation (shadow `-m` with the name) produces a DIFFERENT chain on all three. Refused rather than routed through a path measured to disagree. The eight structure families are ported and are byte-identical to their explicit flags.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [0],
    message: "--ledger-tier '{tier}' is not a known tier (expected wasm-f64 or gpu-f32).",
    cls: 'argument-validation',
    why: 'a value outside the option\'s own two-member vocabulary, refused with the vocabulary listed. The class disposes of it.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [0],
    message: "--subst-model '{}' is not a known model. Structure families: cat, cat-gtr, cmixture, fubar, gtr, kaks, m0, mutsel, raser (+ aliases catgtr, c-mixture, covarion, fmutsel, gy-omega, site-omega). Fixed built-in matrices: jc69, k80, hky85, f81, lg, wag, jtt, dayhoff, mtrev, hivb, gy94 (+ aliases jc, k2p, hky, lg08, gy) \u2014 those are refused for now; see the next message.",
    cls: 'argument-validation',
    why: 'an unknown selector name. The class disposes of it: a value outside the option\'s own vocabulary, refused with the vocabulary listed.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [132],
    message: '--nn-log-trajectories (the per-move attachment-selection JSONL sink) is not ported — deferred-by-name. It is a pure sink in TS, so a native run without it samples the identical chain; use the TypeScript CLI to collect the trajectories.',
    cls: 'port',
    w6b:
      "W6.B RE-SIZED S \u2192 M, engine-touching (2026-12-07). \u26d4 The S sizing read it as 'a pure sink'. It is a sink for data the native engine DOES NOT PRODUCE: each JSONL row is one regraft move's forward attachment-selection trajectory (candidate edges, selection logits, chosen index) \u2014 ts/nn-trajectory-logger.ts's TrajectoryRow, fed by MoveOutcome.reattachTrace from INSIDE the reattach kernels. Porting it needs a new per-move observability channel out of engine/topology/, not a writer.",
    size: 'M',
    why: '\u2714 MEASURED 2026-12-07. \u26a0 Still true that it cannot move a trajectory (a native run without it samples the identical chain), so it stays unschedulable-urgent \u2014 but it is not an S writer.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [145],
    message: '--manifest (write the run manifest JSON) is not ported for `mcmc` — deferred-by-name (the TS-exact manifestDigest is a named deferral). Use the TypeScript CLI, or `evolmoves import` for a manifest you can `launch`.',
    cls: 'port',
    w6b:
      "W6.B RE-SIZED S \u2192 M (2026-12-07). \u26d4 The S sizing said cli/manifest_builder.rs 'already emits a 310-key manifest \u2026 this wires the SAME builder to the mcmc path'. \u2714 MEASURED: `mcmc --manifest` does NOT call buildRunManifest at all \u2014 it is `writeManifest` (ts/cli/evolmoves.ts:356) over the RAW coerced opts bag, emitting {manifestVersion, evolmovesVersion, gitSha, timestamp, command, options, inputs, outputs}. `Cmd` is already Serialize (the resume fingerprint uses it) but its keys are clap field names where the reference's are the camelCase option-spec keys, so the port needs the options_spec_table.rs mapping; timestamp/gitSha additionally need the W1-5 --no-provenance discipline or the file is non-deterministic.",
    size: 'M',
    why: '✔ MEASURED against the reference 2026-11-26 (fixture ts/__tests__/__data__/test.stk, -n 3): the TS CLI RUNS `--manifest <file>` ⇒ a real gap. ⚠ DISTINCT from the table\'s "TS-exact manifestDigest" row: that is about the digest VALUE matching cross-tier, this is about `mcmc` being able to WRITE a manifest at all. Porting the flag without the digest gives a manifest `launch` can replay natively but whose digest a TS reader would reject.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [0],
    message: '--diagnostics-json is not ported yet \u2014 deferred-by-name: its `moves[]` profile carries per-move WALL-CLOCK (totalMs, acceptsPerSec) and per-move TOPOLOGY-JUMP (topoChanges, sumRfJump, rfJumpPerSec) fields that the native engine does not record, and the thinned-history trace cannot reconstruct them after the run. Emitting only the fields that are available would write a file with the same name and a different schema. The acceptance half is available now via --move-stats.',
    cls: 'port',
    w6b:
      "W6.B RE-SIZED S \u2192 M, engine-touching (2026-12-07). \u26d4 The S sizing rested on a FALSE premise \u2014 it said trace_diag.rs already carries every estimator the reference reports. \u2714 MEASURED (ts/cli/evolmoves.ts:2030): the JSON contains NONE of them. It is {samples, iterations, finalLogLikelihood, stopReason, moves[]}, and moves[] is a per-move PROFILE of eleven fields. Four of five top-level fields and four of eleven per-move fields are available today; the rest need TWO new MoveChainOut channels \u2014 (a) a per-move-type wall-clock accumulator \u2014 and the engine measures NO wall clock at all today, MoveChainOut.wall_clock_ms being a vector of ZEROS reproducing the reference's own .map(()=>0), so there is nothing to subdivide (NOT firewall-barred either: the firewall bans a clock that INFLUENCES the chain, and a readout accumulator influences nothing), and (b) the Robinson-Foulds jump per ACCEPTED topology move, which cannot be recovered post hoc because only THINNED histories are kept. sumEsjd IS derivable from log_likelihoods + log_priors + per_iter_move_type, except at iteration 0.",
    size: 'M',
    why: '\u2714 MEASURED 2026-12-07: the reference JSON is a per-move PROFILE, not a convergence-diagnostics block, so emitting the deterministic subset would put a different schema behind the same flag name \u2014 a consumer reading `esjdPerSec` would get `undefined` with no error anywhere. \u26a0 Also measured, and load-bearing for whoever ports it: the write sits INSIDE the acceptance-report block, so `--diagnostics-json -q` writes NO FILE AT ALL on the reference.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [151],
    message: '--trace-dashboard (write the standalone HTML trace dashboard) is not ported — deferred-by-name. Use --trace and render the dashboard with the TypeScript CLI.',
    cls: 'dropped-because',
    w6b: 'W6.B table row — `--trace-dashboard`, marked "NOT a loss"',
    why: 'the standalone HTML trace dashboard. §0\'s "Stays/omitted" table records it as a deliberate post-run-tooling omission. ⚠ It IS a refused flag, so it must appear in a register of refusals — but its disposition is "deliberately omitted", not PORT. Listing it as a port item would overstate the programme by one XL-adjacent readout.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [161],
    message: '--shared-topology-moves / --shared-topology-beta / --shared-topology-mtm configure the MULTI-FAMILY shared-tree topology sampler, which the native binary does not support (it is single-family, like --families) — deferred-by-name.',
    cls: 'port',
    w6b: 'W6.B table row — `--families`/`--family-workers`/`--shared-tree`/`--shared-topology-*` (F2.8)',
    size: 'XL',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [164],
    message: '--allow-ts-fallback permits the TypeScript kernel fallback when the WASM kernel fails to load; the native binary HAS no TypeScript tier, so the flag has no meaning here — refused rather than silently ignored. Drop it.',
    cls: 'dropped-because',
    w6b: '⛔ DROPPED-BECAUSE — the premise is demonstrably gone',
    why: '`--allow-ts-fallback` permits the TypeScript kernel fallback when the WASM kernel fails to load. ✔ MEASURED: the TS CLI RUNS it. But the native binary HAS no TypeScript tier, and after retirement NEITHER TIER DOES — so the flag names a tier that will not exist. ★ This is the exact shape §3 W6.B permits ("a premise the retirement itself removes"): the capability is not lost, it is dissolved. ⇒ accept the refusal permanently, and delete the flag from the reference\'s own surface when TS goes.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [167],
    message: '--rung-concurrency runs replica rungs in PARALLEL worker threads; the native --replica driver is the SERIAL rung path (--rung-concurrency 1) only — deferred-by-name.',
    cls: 'port',
    w6b: 'W6.B table row — `--rung-concurrency > 1` (the PARALLEL replica rung path)',
    size: 'L',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [170],
    message: '--adapt-ladder (adapt the replica temperature ladder during the run) is not ported — deferred-by-name. Pass an explicit ladder via --hot-temp / --rungs.',
    cls: 'port',
    w6b: 'W6.B table row — `--adapt-ladder`',
    size: 'M',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [173],
    message: '--s-coup / --ladder-coup configure the replica COUPLING tempering axis (T_coup), which the native --replica driver does not temper — deferred-by-name.',
    cls: 'port',
    w6b: 'W6.B table row — `--s-coup`/`--ladder-coup` (the T_coup replica axis, DP-7)',
    size: 'M',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [176],
    message: '--leaf-annotations (per-leaf annotation sidecars, `feature=file`) is not ported — deferred-by-name. The native structured tree priors + trait CTMC take their own sidecars (--masco-deme-data / --bdmm-deme-data / --seir-phydyn-deme-data / --trait-data / --dates).',
    cls: 'port',
    w6b:
      "W6.B SIZED M (2026-12-06 measurement pass) \u2014 a feature=file sidecar reader plus the routing that hands a parsed annotation to its consuming term; the native already reads --dates and --masco-deme-data, so the parse is shared and the work is the generic FEATURE dispatch. MEASURED gap.",
    size: 'M',
    why: '✔ MEASURED against the reference 2026-11-26 (fixture ts/__tests__/__data__/test.stk, -n 3): the TS CLI RUNS `--leaf-annotations phylogeography.deme=<tsv>` ⇒ a real gap. ⚠ It is the GENERIC sidecar channel; the native has only the per-prior ones (`--masco-deme-data`, `--bdmm-deme-data`, `--trait-data`), so the port is one channel that subsumes three — and F1.6 declares the feature registry it keys on, which Rust does not have.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [179],
    message: '--tabulate-time-grid (the tabulated-transition time grid) is not ported — deferred-by-name.',
    cls: 'port',
    w6b:
      "W6.B SIZED M (2026-12-06 measurement pass) \u2014 the cMin:ratio:K tabulated-transition grid \u2014 a distinct interpolated RateMatrix variant with its own log-expm path. MEASURED gap (with the correct 1e-4:1.414:30 syntax; a malformed value is refused by BOTH tiers).",
    size: 'M',
    why: '✔ MEASURED against the reference 2026-11-26 (fixture ts/__tests__/__data__/test.stk, -n 3): the TS CLI RUNS `--tabulate-time-grid 1e-4:1.414:30` ⇒ a real gap. (⚠ the first measurement passed `8` and got a FORMAT refusal from TS — the flag takes `cMin:ratio:K`; a value-shaped refusal is not evidence of a missing capability, and reading it as one would have mis-classified this row.)',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [210],
    message: 'the cap>2 TKF-DP dynamic latent field (--sample-dynfield and its --dynfield-* / --weight-dynfield-* companions) is deliberately NOT part of the native port — it is an intentional omission, not a missing feature. Use the TypeScript CLI for dynfield; --sample-tkfdp (the cap-2 Potts column clustering) IS ported.',
    cls: 'dropped-because',
    w6b: '⛔ the ONE standing owner exception',
    why: 'the cap>2 TKF-DP dynamic latent field (`--sample-dynfield` + its 26-flag `--dynfield-*`/`--weight-dynfield-*` family). ★ A PRE-EXISTING owner directive (§0 "Stays"), not a loss incurred by this programme — which is why D-C\'s otherwise-empty DROPPED-BECAUSE column admits exactly this one family. It is also the drop a keyword filter MISSED, which is why this register\'s population is derived from the source rather than filtered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [223],
    message: 'cannot read --weights file {wpath}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [225],
    message: '--weights file {wpath} is not valid JSON: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [257],
    message: '--summed-out-msa OWNS the indel likelihood factor, so it is mutually exclusive with --mixfrag / --sample-mixfrag / --mixdom / --sample-mixdom / --electric-monk (and the --indel-model selectors that set them)',
    cls: 'composition-guard',
    w6b: 'not a W6.B item',
    why: '`--summed-out-msa` owns the indel factor ⇒ exclusive with the other indel owners. A FACTOR-OWNERSHIP exclusion: two plugins claiming one likelihood factor is ill-posed, not unported. ★ DERIVED on both tiers from the same declarations — `checkFactorExclusivity` in TS, `OWNER_CAPS`/the census in Rust, cross-checked by `owner_caps_match_plugin_registry` — so neither tier can drift from the other.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [261],
    message: '--summed-out-msa --align-aux uniform is not ported to the native engine (deferred-by-name); use the default --align-aux tkf92',
    cls: 'port',
    w6b:
      "W6.B SIZED M (2026-12-06 measurement pass) \u2014 the uniform auxiliary alignment proposal for the summed-out target \u2014 a second align_aux policy alongside the current one. MEASURED gap.",
    size: 'M',
    why: '`--summed-out-msa --align-aux uniform`: the native engine implements only the `tkf92` auxiliary. One of the five `summed-out ×` narrowings the prose list names as a family.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [262],
    message: '--align-aux must be \'tkf92\' or \'uniform\', got \'{other}\'',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [267],
    message: '--summed-out-model must be \'fixed-pairhmm\' or \'tkf92-identity\', got \'{other}\'',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [277],
    message: '--beta-power must be in [0, 1], got {beta_power}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [284],
    message: 'Error: --weight-fbd-sa (the add/remove-sampled-ancestor move) is not yet supported from the CLI: in a dated time-tree run the move does not yet handle the clock rates or the alignment of the node it removes/reinserts exactly, so it cannot sample the posterior correctly. Leave --weight-fbd-sa at 0 (--fbd-removal-prob below 1 is still accepted; sampled ancestors are then not proposed).',
    cls: 'mirrored-refusal',
    w6b: '⛔ NOT a W6.B item — and this CORRECTS the plan\'s list',
    why: '✔ MEASURED against the reference 2026-11-26 (fixture ts/__tests__/__data__/test.stk, -n 3): the TS CLI REFUSES `--weight-fbd-sa 1` with the IDENTICAL message, word for word (the native copied it verbatim). ⇒ MIRRORED, not a capability gap. ⛔ W6.B\'s prose list names `fbd-sampled-ancestor-move` as an absent PORT item; that is WRONG and this row is the correction. The underlying move is unsupported on BOTH tiers (issue #54: no clock-rate RJ proposal density, and its alignment carry is not an involution), so there is nothing to port — lifting it needs a `\\secref{fbdsa}` amendment, which is a SPEC item, not a port.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [294],
    message: '--reattach-attach nn is not ported (use likelihood or uniform)',
    cls: 'port',
    w6b:
      "W6.B SIZED M (2026-12-06 measurement pass) \u2014 the symmetric nearest-neighbour attachment policy. The KERNEL EXISTS natively \u2014 propose_nni_point / enumerate_nni_moves implement exactly this for the NNI movers \u2014 so the work is exposing it as a reattach_attach policy, not writing a new proposal. MEASURED gap.",
    size: 'M',
    why: '✔ MEASURED against the reference 2026-11-26 (fixture ts/__tests__/__data__/test.stk, -n 3): the TS CLI RUNS `--reattach-attach nn` (exit 0, output written) ⇒ a real capability gap. ⚠ The ENGINE has the nn policy (it is what `nni`/`nniAlign` use internally, `propose_nni_point`); what is missing is the WIRE from this flag to a reattachMtm whose attachment policy is nn. Sized M not S because the nn attach has a count-invariant `logAttach = 0` the MTM weight path must honour.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [295],
    message: '--reattach-attach must be likelihood|uniform, got {other}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [300],
    message: '--ess-metric must be alignment|topology|mixed|logL, got {ess_metric}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [333],
    message: 'read {input}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [336, 380, 383, 386, 398, 400, 429, 673, 847, 912, 1097, 1129, 1148, 1775, 2023, 2550, 2555, 2654],
    message: '',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [405],
    message: 'tree-less --electric-monk input is DEFERRED-BY-NAME in the native port (supply a `#=GF NH` tree)',
    cls: 'port',
    w6b:
      "W6.B SIZED M (2026-12-06 measurement pass) \u2014 MEASURED gap: a tree-less protein FASTA under --electric-monk exits 0 on the reference and 1 natively. The native already has a tree-less warm start (init / BioNJ), so the work is running it under the gaps-as-missing ingest, whose column connectivity differs.",
    size: 'M',
    why: '`treeless-electric-monk`: the native requires a `#=GF NH` tree for the gaps-as-missing ingest, where TS builds one. ⚠ Related to W6.A-20 (native `mcmc` cannot read an aligned FASTA at all) — the same tree-less ingest path — so sequence them together or the port is done twice.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [408],
    message: 'tree-less input requires a `#=GF NH` tree for a dated (--time-tree) analysis',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [470],
    message: '--indel-kappa-max must be in (0, 1], got {indel_kappa_max}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [703],
    message: 'gammaIidRateMixture: K must be an integer ≥ 1, got {gamma}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [740],
    message: '--sample-mutsel-sites requires a positive integer number of profiles K, got \'0\'.',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [761],
    message: '--sample-gy-omega requires a codon model (-m <codon.json> with 61 sense codons)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [777],
    message: '--sample-mutsel requires a codon model (-m <codon.json> with 61 sense codons)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [782],
    message: '--mutsel-fitness must be \'aa\' or \'codon\', got \'{other}\'',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [789],
    message: '--mutsel-nuc-freqs must be 4 non-negative comma-separated values (A,C,G,T), got \'{s}\'',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [814],
    message: '--final-target is not supported with --summed-out-msa (TS refuses this combo).',
    cls: 'mirrored-refusal',
    w6b: 'not a W6.B item',
    why: '`--final-target × --summed-out-msa`: the message itself records that TS refuses the same combination. MIRRORED ⇒ no capability loss. ⚠ Its sibling at :831 is NOT mirrored for every operand — see that row.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [831],
    message: '--final-target is not supported with a substitution-owner/sampler plugin (both would claim the substitution factor{}). Drop the plugin. ; TS validateLikelihoodOverrideOwnership throws ; TS runs this one, but the native composition is a MEASURED native-vs-TS divergence (the profile-mixture proposal seam), so it is deferred-by-name rather than emitting an unreproducible trajectory',
    cls: 'mirrored-refusal',
    w6b:
      "not a W6.B item",
    why:
      "RECLASSIFIED 2026-12-06 (W6.B sizing pass). MEASURED with `--final-target lg.json --sample-cat`: the reference THROWS from validateLikelihoodOverrideOwnership (exit 1) where the native refuses by name. Both tiers decline the composition, so it is a MIRROR \u2014 the native is simply the tier that says which flag is wrong. The native message's own ts_throws conditional already encoded this; the row had not been updated.",
  },
  {
    file: 'commands/mcmc.rs',
    lines: [841],
    message: '--final-target with --gtr / --gamma / --invariable is deferred-by-name in the native binary (the resident substitution generator + rate mixture are shared by the proposal and target). Run --final-target against a fixed base -m model.',
    cls: 'port',
    w6b:
      "W6.B SIZED M (2026-12-06 measurement pass) \u2014 the resident substitution generator and the rate mixture are shared between the base and final targets; separating them extends the B3 SubSpace/TargetSpace seam to carry a SECOND generator. MEASURED gap.",
    size: 'M',
    why: '`--final-target × {--gtr, --gamma, --invariable}` — the `final-target × folded mixture` item. The resident generator and the rate mixture are shared by the proposal and the target, so a second target needs the proposal/target split W6 has elsewhere.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [849],
    message: '--final-target alphabet \'{}\' must match -m alphabet \'{}\'.',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [872],
    message: '--rate4site with a per-column / compound / domain mixture substitution owner (--sample-site-omega / --sample-raser[-persite] / --sample-cat / --sample-cmixture / --sample-tkfdp / --mixdom / --sample-mixdom / --partition / branch-(site)-ω) is deferred-by-name (TS reads a blocky-params representative Q + a column-keyed latent off the sampled extra, which the native trace does not record). Use --rate4site on a plain or rate-mixture model (optionally --gamma / --invariable / --gtr / --sample-gy-omega / --sample-mutsel).',
    cls: 'port',
    w6b:
      "W6.B SIZED M (2026-12-06 measurement pass) \u2014 the Rate4Site readout under a per-column/compound/domain mixture owner. The readout is chain-INERT (a trace-averaged report), so this is a reporting-path composition, not a sampler change. MEASURED gap at --rate4site --sample-cat.",
    size: 'M',
    why: '`rate4site × column owner`. ★ The refusal is STRICTLY STRONGER than necessary and the register should say so: the Rate4Site readout is chain-INERT, so refusing the whole RUN is broader than refusing the readout. The port is to compute the readout under the owner, or to narrow the refusal to the report.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [892],
    message: '--samples with sampled parameters or a dated time-tree is deferred-by-name (v2: the per-draw `#=GF param.<slot>` trace is not recorded natively); v1 supports FIXED-parameter Mode-1 runs.{} v1 supports // FIXED-parameter Mode-1 runs sampled parameters For --mixdom specifically the parameters ARE fixed; what blocks it is a CONSTANT 1.7053025658242404e-13 offset in the reported `#=GF logL` (an unmatched summation order in the MixDom ordered-forward READOUT — the chain itself is byte-identical), which would make the samples file differ from TS. Tracked as a named canary.',
    cls: 'port',
    w6b:
      "W6.B SIZED M (2026-12-06 measurement pass) \u2014 the per-draw #=GF param.* records. The native already emits the unsimulable marker and the scalar-param trace channels exist, so this is a WRITER over values already traced. MEASURED gap at --samples --sample-indel.",
    size: 'M',
    why: '`samples-v2-per-draw-params`: `--samples` with sampled parameters or a dated tree needs the per-draw `#=GF param.<slot>` trace. ⚠ Load-bearing beyond the sink: `posterior-predictive` REFUSES a trace carrying `#=GF param.unsimulable`, so a natively-produced samples file that omits the per-draw block loses a guard rather than just a column.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [914],
    message: '--bmtr-defer-pendant: the deferred-pendant Rao-Blackwellised BMTR variant is not yet ported to the native engine (deferred-by-name; doc/plans/rust-port-bmtr-port-spec.md Part 4). Drop the flag for the standard sampled-pendant BMTR (--weight-batch-reattach).',
    cls: 'port',
    w6b: 'W6.B table row — `--bmtr-defer-pendant`',
    size: 'M',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [917],
    message: '--weight-cat-topology: CAT topology co-sampling (the tkfdpTopology move — symmetric NNI + decoupled realign through the born-only column-changing repair) is not yet ported to the native engine (deferred-by-name). CAT moving-ALIGNMENT co-sampling (the default alignBranch/alignNode/alignSubtree) is supported.',
    cls: 'port',
    w6b: 'W6.B table row — `--weight-cat-topology` + TKF-DP co-sampling',
    size: 'M',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [928],
    message: 'a codon model (-m <codon.json>) requires a codon substitution factor (--sample-gy-omega, --sample-mutsel, --sample-site-omega, --sample-mutsel-sites, --branch-omega, --branch-site-omega, --partition, --sample-cat or --sample-cmixture); the standalone fixed-codon-Q native path is not yet ported',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [972],
    message: '--raser-persite-nu-grid must be comma-separated finite ν ≥ 0, got \'{s}\'',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1016],
    message: '--sample-site-omega requires a codon model (-m <codon.json> with 61 sense codons)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1022],
    message: '--site-omega-grid must be comma-separated finite ω ≥ 0, got \'{s}\'',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1046],
    message: '--sample-mutsel-sites requires a codon model (-m <codon.json> with 61 sense codons)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1053],
    message: '--mutsel-sites-nuc-freqs must be 4 non-negative comma-separated values (A,C,G,T), got \'{s}\'',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1078],
    message: '--branch-omega requires a codon model (-m <codon.json> with 61 sense codons)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1082],
    message: '--branch-omega needs at least one foreground taxon name',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1087],
    message: '--branch-omega-mode must be \'stem\' or \'clade\', got \'{other}\'',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1093],
    message: '--branch-omega: foreground taxon \'{t}\' not found in the tree',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1111],
    message: '--branch-site-omega requires a codon model (-m <codon.json> with 61 sense codons)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1115],
    message: '--branch-site-omega needs at least one foreground taxon name',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1120],
    message: '--branch-site-omega-mode must be \'stem\' or \'clade\', got \'{other}\'',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1125],
    message: '--branch-site-omega: foreground taxon \'{t}\' not found in the tree',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1156],
    message: '--partition-model must be \'linked-rate\' or \'unlinked-gtr\', got \'{other}\'',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1177],
    message: '--partition-model unlinked-gtr needs a base model whose exchangeabilities are all POSITIVE: the -m model\'s derived exchangeability {i} of {} is {} (a SPARSE rate matrix — e.g. a codon ECM, which connects only single-nucleotide-change codon pairs). Every category\'s ρ_k would be seeded at the boundary of its Dirichlet prior, so the chain rejects every proposal and samples nothing while still writing a plausible-looking output (TS dies with "BranchSliding returned NaN logAccept" instead). Use --partition-model linked-rate, or a dense base model.',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1228],
    message: '--sample-cmixture requires a profile-mixture model (-m lg-c10.json etc.): {e}',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1252],
    message: '--tkfdp-realign (S-1 pinned-pair realign co-sampling) is not ported to the native binary (deferred-by-name); --sample-tkfdp is cap-2 FIXED-alignment',
    cls: 'port',
    w6b:
      "W6.B SIZED L (2026-12-06 measurement pass) \u2014 the S-1 pinned-pair realign co-sampling kernel \u2014 a distinct realign path, not a flag. MEASURED gap (needs a profile-mixture model to reach).",
    size: 'L',
    why: '`--tkfdp-realign` (S-1 pinned-pair realign co-sampling) — the TKF-DP co-sampling family. ⚠ The table\'s `--weight-cat-topology` row says "+ TKF-DP co-sampling", so :1255 is ARGUABLY covered there; :1252 and :1258 are not, and the three are one engine capability, so they should be sized as one item rather than three.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1255],
    message: '--weight-tkfdp-topology (TKF-DP topology co-sampling) is not ported to the native binary (deferred-by-name); --sample-tkfdp is FIXED-topology',
    cls: 'port',
    w6b:
      "W6.B SIZED L (2026-12-06 measurement pass) \u2014 the tkfdpTopology move (symmetric NNI over the cap-2 partition). SHARED with --weight-cat-topology, already a sized W6.B row \u2014 porting one supplies the other. MEASURED gap.",
    size: 'L',
    why: '`--weight-tkfdp-topology` (TKF-DP topology co-sampling) — the TKF-DP co-sampling family. ⚠ The table\'s `--weight-cat-topology` row says "+ TKF-DP co-sampling", so :1255 is ARGUABLY covered there; :1252 and :1258 are not, and the three are one engine capability, so they should be sized as one item rather than three.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1258],
    message: '--tkfdp-anneal-rungs (DP-6b annealed column-changing repair) is not ported to the native binary (deferred-by-name)',
    cls: 'port',
    w6b:
      "W6.B SIZED L (2026-12-06 measurement pass) \u2014 an annealing schedule over the existing column-changing repair kernel. MEASURED gap.",
    size: 'L',
    why: '`--tkfdp-anneal-rungs` (DP-6b annealed column-changing repair) — the TKF-DP co-sampling family. ⚠ The table\'s `--weight-cat-topology` row says "+ TKF-DP co-sampling", so :1255 is ARGUABLY covered there; :1252 and :1258 are not, and the three are one engine capability, so they should be sized as one item rather than three.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1261],
    message: '--sample-tkfdp requires a profile-mixture model (-m lg-c10.json etc.): {e}',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1270],
    message: 'read -m {model}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1271],
    message: 'parse -m {model}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1274],
    message: '-m {model}: --sample-tkfdp needs a profile-mixture model with a \'mixture\' array',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1278],
    message: '-m {model} per-class dense: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1330],
    message: 'use either --mixfrag (fixed mixture) or --sample-mixfrag (resampled), not both',
    cls: 'composition-guard',
    w6b: 'not a W6.B item',
    why: '`--mixfrag` vs `--sample-mixfrag` — fixed vs resampled, one mixture. A FACTOR-OWNERSHIP exclusion: two plugins claiming one likelihood factor is ill-posed, not unported. ★ DERIVED on both tiers from the same declarations — `checkFactorExclusivity` in TS, `OWNER_CAPS`/the census in Rust, cross-checked by `owner_caps_match_plugin_registry` — so neither tier can drift from the other.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1333],
    message: '--electric-monk and --mixfrag/--sample-mixfrag both own the indel factor — set at most one',
    cls: 'composition-guard',
    w6b: 'not a W6.B item',
    why: '`--electric-monk` vs `--mixfrag`/`--sample-mixfrag` — both own the indel factor. A FACTOR-OWNERSHIP exclusion: two plugins claiming one likelihood factor is ill-posed, not unported. ★ DERIVED on both tiers from the same declarations — `checkFactorExclusivity` in TS, `OWNER_CAPS`/the census in Rust, cross-checked by `owner_caps_match_plugin_registry` — so neither tier can drift from the other.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1340],
    message: 'read --mixfrag file {spec}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1341],
    message: 'parse --mixfrag file {spec}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1344],
    message: '--mixfrag file {spec} must contain a numeric "exts" array',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1347],
    message: '--mixfrag file {spec} must contain a numeric "weights" array',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1357],
    message: 'invalid MixFrag mixture: {e}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1374],
    message: 'use either --mixdom (fixed params) or --sample-mixdom (resampled), not both',
    cls: 'composition-guard',
    w6b: 'not a W6.B item',
    why: '`--mixdom` vs `--sample-mixdom` — fixed vs resampled params. A FACTOR-OWNERSHIP exclusion: two plugins claiming one likelihood factor is ill-posed, not unported. ★ DERIVED on both tiers from the same declarations — `checkFactorExclusivity` in TS, `OWNER_CAPS`/the census in Rust, cross-checked by `owner_caps_match_plugin_registry` — so neither tier can drift from the other.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1377],
    message: '--mixdom/--sample-mixdom own BOTH likelihood factors — incompatible with the indel owners (--electric-monk / --mixfrag / --sample-mixfrag)',
    cls: 'composition-guard',
    w6b: 'not a W6.B item',
    why: '`--mixdom` owns BOTH factors ⇒ exclusive with the indel owners. A FACTOR-OWNERSHIP exclusion: two plugins claiming one likelihood factor is ill-posed, not unported. ★ DERIVED on both tiers from the same declarations — `checkFactorExclusivity` in TS, `OWNER_CAPS`/the census in Rust, cross-checked by `owner_caps_match_plugin_registry` — so neither tier can drift from the other.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1382],
    message: '--mixdom requires the 20-amino-acid PAML residue order \'{MIXDOM_D3F1_ALPHABET}\' (the bundled d3f1 model\'s index order); the -m model alphabet is \'{alph}\' (use -m lg/wag/jtt/dayhoff)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1392],
    message: '--class-weight-param with --mixdom/--sample-mixdom: the MixDom term-operator weights are fixed inside the bundled d3f1 wire (no CLI flag), so the reference\'s C_param scaling of its \'param\'-class operators cannot be applied at the CLI boundary. Drop --class-weight-param (or use 1); deferred-by-name.',
    cls: 'mirrored-refusal',
    w6b: 'not a W6.B item',
    why: '`--class-weight-param × --mixdom`: the MixDom term-operator weights are hardcoded inside the bundled d3f1 wire with no CLI flag, so the lever has nothing to scale on EITHER tier. ⚠ W6.B\'s prose list names `class-weight-param × mixdom` as an absent item; it is really a shared limitation, so the honest disposition is "expose the MixDom weights first, then the lever follows" — a MODEL change, not a port.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1411],
    message: '--trait-ctmc requires at least 2 comma-separated trait states (e.g. "us,uk,china")',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1413],
    message: '--trait-ctmc requires --trait-data <tsv> (a leaf-name<TAB>state map)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1414],
    message: 'read --trait-data {tsv_path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1421],
    message: '--trait-data {tsv_path} line {}: expected exactly 2 tab-separated columns (name<TAB>state)',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1427],
    message: '--trait-data {tsv_path}: state {label:?} (taxon {name:?}) is not in --trait-ctmc {states_arg:?}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1441],
    message: '--trait-data requires --trait-ctmc <states>',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1451],
    message: '--weight-timevalid-slide/--weight-timevalid-slide-mtm require --time-tree (a dated Mode-2 chain)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1454],
    message: '--weight-timevalid-slide/--weight-timevalid-slide-mtm require a UCLN clock (they resample per-branch rates) — incompatible with --strict-clock',
    cls: 'composition-guard',
    w6b: 'not a W6.B item',
    why: '`--weight-timevalid-slide[-mtm]` require a UCLN clock because they RESAMPLE per-branch rates, which a strict clock does not have. A model precondition, refused identically by the reference. ⚠ CLAUDE.md records the native upfront refusal being ADDED so the user gets a clear message instead of a missing-term failure deeper in the runner.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1471],
    message: '--bdsky-change-times: bad number {x:?}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1487],
    message: '--bdmm requires --bdmm-deme-data <tsv> (a leaf-name<TAB>type map)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1488],
    message: 'read --bdmm-deme-data {path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1495],
    message: '--bdmm-deme-data {path} line {}: expected exactly 2 tab-separated columns (name<TAB>type)',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1508],
    message: '--bdmm-deme-data {path}: type {label:?} is not in the type set {types:?}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1520],
    message: '--masco-ne-change-times: bad number {x:?}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1523],
    message: '--masco requires --masco-deme-data <tsv> (a leaf-name<TAB>deme map)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1524],
    message: 'read --masco-deme-data {path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1531],
    message: '--masco-deme-data {path} line {}: expected exactly 2 tab-separated columns (name<TAB>deme)',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1545],
    message: '--masco-deme-data {path}: deme {label:?} is not in the deme set {demes:?}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1553],
    message: '--masco-ne: bad number {x:?}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1556],
    message: '--masco-ne needs {k} (per-deme) or {} (per-interval-per-deme) values, got {}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1562],
    message: '--masco-migration: bad number {x:?}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1563],
    message: '--masco-migration needs {n_off} values (K(K-1) off-diagonal), got {}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1574],
    message: '--seir-phydyn requires --seir-phydyn-deme-data <tsv> (a leaf-name<TAB>deme map)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1575],
    message: 'read --seir-phydyn-deme-data {path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1582],
    message: '--seir-phydyn-deme-data {path} line {}: expected exactly 2 tab-separated columns (name<TAB>deme)',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1596],
    message: '--seir-phydyn-deme-data {path}: deme {label:?} is not in the deme set {demes:?}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1601],
    message: '--seir-phydyn-population: bad number {x:?}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1602],
    message: '--seir-phydyn-population needs exactly K={k} values, got {}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1682],
    message: '--bdmm-change-times: bad number {x:?}',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1722],
    message: 'read --dates {path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1729],
    message: '--dates {path} line {}: expected exactly 2 tab-separated columns (name<TAB>date)',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1735],
    message: '--dates {path} line {}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1742],
    message: '--time-tree: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1806],
    message: '--calibrate-correction currently supports only the default constant-size coalescent tree prior; drop the tree-prior flag or --calibrate-correction.',
    cls: 'mirrored-refusal',
    w6b:
      "not a W6.B item",
    why:
      "RECLASSIFIED 2026-12-06 (W6.B sizing pass). MEASURED with `--time-tree --yule --calibrate ... --calibrate-correction`: the reference refuses with the IDENTICAL sentence. A MIRROR, not a gap. The underlying limitation is real on BOTH tiers (the Heled-Drummond marginal is derived only for the constant-size coalescent), so lifting it is a SPEC item, not a port item.",
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1824],
    message: '--calibrate \'{one}\': family \'{fam}\' needs {needed} finite parameter(s) (and a finite offset)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1833],
    message: '--calibrate \'{one}\': unknown family \'{fam}\' (lognormal|exponential|gamma|uniform|normal)',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1847],
    message: '--date-uncertainty requires --dates (the point date each prior is centred on)',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1856],
    message: '--date-uncertainty \'{raw}\': leaf {name:?} has no --dates entry',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1868],
    message: '--date-uncertainty \'{raw}\': uniform needs a positive half-width, or two increasing date bounds lo,hi',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1873],
    message: '--date-uncertainty \'{raw}\': normal needs a positive sd',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1877],
    message: '--date-uncertainty \'{raw}\': unknown family {fam:?} (uniform|normal)',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1937],
    message: 'the initial tree does not make constrained/calibrated clade \'{name}\' monophyletic; supply a conforming starting tree.',
    cls: 'mirrored-refusal',
    w6b: 'not a W6.B item',
    why: 'the start-of-run monophyly conformity check. PORTED FROM TS (`firstNonConformingClade`) in Tranche 0, where its absence let an unsatisfiable `--constraint` produce a plausible-looking output file from a run that sampled NOTHING. MIRRORED.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1963],
    message: '--time-tree × --mixdom/--sample-mixdom: the TypeScript reference currently throws here ("withIndelOrdering(mixdom): the \'indel.ordering\' slot is unset" — the Mode-2 partial-resumeExtra pre-seed does not re-seed the wrapper-owned slot), so a native run could not be reproduced. Refused by name until that is fixed; the engine itself supports the composition.',
    cls: 'mirrored-refusal',
    w6b: 'W6.A-1 (the TS Mode-2 wrapper-slot crash), not W6.B',
    why: '`--time-tree × --mixdom/--sample-mixdom` (TS throws: the `indel.ordering` slot is unset). The native refuses rather than emit a trajectory the reference cannot produce. ⇒ NOT a capability loss: the capability does not exist on either tier. ★ Each is pinned by a gate that FAILS when TS is fixed, so the refusal cannot outlive its reason.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1966],
    message: '--time-tree × --summed-out-msa: the TypeScript reference currently throws here ("withAncestralSeqs(...): the \'ancestral.sequences\' slot is unset" — the Mode-2 partial-resumeExtra pre-seed does not re-seed the wrapper-owned slot), so a native run could not be reproduced. Refused by name until that is fixed; the engine itself supports the composition.',
    cls: 'mirrored-refusal',
    w6b: 'W6.A-1 (the TS Mode-2 wrapper-slot crash), not W6.B',
    why: '`--time-tree × --summed-out-msa` (TS throws: the `ancestral.sequences` slot is unset). The native refuses rather than emit a trajectory the reference cannot produce. ⇒ NOT a capability loss: the capability does not exist on either tier. ★ Each is pinned by a gate that FAILS when TS is fixed, so the refusal cannot outlive its reason.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1983],
    message: '--masco and --trait-ctmc both default to the \'phylogeography.deme\' leaf annotation. MASCO owns that (the deme structuring the genealogy); give the trait CTMC a DISTINCT annotation with --trait-kind <key> (e.g. --trait-kind trait.host) so the two read separate per-leaf data.',
    cls: 'mirrored-refusal',
    w6b: 'not a W6.B item',
    why: '`--masco × --trait-ctmc` both default to the `phylogeography.deme` annotation. Ported FROM TS in its own guard order (Tranche 0) — it closed an INVERSION where the native refused the branch TS runs and ran the branch TS refuses. MIRRORED.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2007],
    message: '--time-tree × --trait-ctmc: the TypeScript reference currently CRASHES here (an uncaught "TypeError: Cannot read properties of undefined (reading \'value\')" in ts/phylogeo/trait-ctmc.ts readRate — the Mode-2 partial-resumeExtra pre-seed leaves the trait term\'s \'trait.rate\' slot unset), so a native run could not be reproduced. Refused by name, like --time-tree × --mixdom and × --summed-out-msa. Lifting it needs BOTH the TS seed fix AND moving the engine\'s trait term-op push ahead of the Mode-2 block (TS registers traitCTMC before the tree prior).',
    cls: 'mirrored-refusal',
    w6b: 'W6.A-1 (the TS Mode-2 wrapper-slot crash), not W6.B',
    why: '`--time-tree × --trait-ctmc` (TS crashes with an uncaught TypeError in `readRate`). The native refuses rather than emit a trajectory the reference cannot produce. ⇒ NOT a capability loss: the capability does not exist on either tier. ★ Each is pinned by a gate that FAILS when TS is fixed, so the refusal cannot outlive its reason.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2176],
    message: '--summed-out-msa × {flag} is refused by name: {why}. Deferred-by-name. {SUB_CLAIMANT_FIX}',
    cls: 'port',
    w6b:
      "W6.B SIZED L (2026-12-06 measurement pass) \u2014 the summed-out ancestral overlay composed with a rate mixture / indel sampler / per-column owner. W6.A-2 fixed the --gtr case and BOTH defects it found were in the SCORING, so each remaining composition is a scoring question rather than plumbing. MEASURED gap at --summed-out-msa --gamma 4.",
    size: 'L',
    why: '`--summed-out-msa × <flag>`, the generic claimant refusal — part of the `owner-fixed-alignment-narrowings` XL family. ⛔ The XL bucket NAMES that family but the sized table has NO ROW for it, which is why this register exists.  ★ **W6.A-2 (shipped 2026-11-27) removed `--gtr` from this list and is the TEMPLATE for the rest**: the two defects it fixed were the §A7 term-op POOL POSITION and `summed_out_ell` evaluating the P_seq half at the LIVE rather than the BASE equilibrium, plus the GTR arms differencing `engine_likelihood` against a `summed_out_ell` `cur_ll`. ⚠ The `--weight-slice-branch` sibling (`move_classes.rs:160-175`) is the SAME wrong-factor shape — `slice_branch_move` scores the folded peel while the target is `summed_out_ell` — so it is a scoring fix of the same kind, not a new investigation.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2189],
    message: '--sample-tkfdp × --gamma/--invariable: TKF-DP owns the substitution factor and its cap-2 site classes ARE the mixture, so a folded +Γ/+I rate mixture would double-count (and does not terminate). Deferred-by-name. Drop --gamma/--invariable, or use a rate mixture without --sample-tkfdp.',
    cls: 'composition-guard',
    w6b: 'not a W6.B item',
    why: '`--sample-tkfdp × --gamma/--invariable`: TKF-DP owns the substitution factor and its cap-2 site classes ARE the mixture, so a folded +Γ/+I rate mixture is ill-posed rather than unported — hence composition-guard, not port. ⚠ CLAUDE.md records `--sample-tkfdp --gamma 4` as a "clean TS-identical refusal", which would make it MIRRORED as well; NOT re-measured today, and the register records the question rather than guessing. ⛔ It is deliberately NOT sized: sizing it would assert it is a funded port, which is the thing in doubt.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2200],
    message: '--electric-monk turns the indel model OFF — there are no indel rates to sample (drop --sample-indel)',
    cls: 'mirrored-refusal',
    w6b: 'not a W6.B item',
    why: '`--electric-monk × --sample-indel`: the indel model is OFF, so there are no rates to sample. The reference refuses the same composition. MIRRORED.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2222],
    message: '--forward-memory-budget <finite>: the native engine\'s realign path is full-matrix only (the linear-strip traceback\'s RNG order is not reproduced) — deferred-by-name. Omit the flag (Infinity) for byte-identical behavior.',
    cls: 'port',
    w6b: 'W6.B table row — finite `--forward-memory-budget`',
    size: 'M',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2324],
    message: '{flag} is NaN: total move weight must be a positive finite number and no move weight may be NaN (a NaN weight poisons the move-selection normalizer, so no move can be drawn). Pass a finite value.',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2350],
    message: '--adapt-objective \'{o}\' is not recognized (expected \'esjd\' or \'mixed\')',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2397],
    message: '--adapt-weights does not yet cover {} — the native adapt table tracks only {{treeScale, branchSlide, alignBranch, alignNode, alignSubtree, pruneGraft, reattachMtm, nni, nniAlign}}, while the reference renormalises within each move class over its FULL nineteen-move membership, so an untracked move with a nonzero weight makes the per-class denominators diverge from the reference at the first adapt interval. Drop --adapt-weights or zero that move\'s weight; deferred-by-name. ,',
    cls: 'port',
    w6b:
      "W6.B SIZED M (2026-12-06 measurement pass) \u2014 extend engine/adapt.rs adapt_move_class + parse_adapt's selection order to carry the 9 untracked codes (spra, sliceBranch, slideNode, slideNodeAlign, batchReattach, timeValidSlide, timeValidSlideMtm, tkfdpTopology x2). MEASURED gaps at --adapt-weights --weight-slide-node 1 and --weight-spra 1; at DEFAULT weights both tiers agree, which is why no gate saw it.",
    size: 'M',
    why: '`adapt-weights with an untracked move`: TS renormalises within each class over NINETEEN moves, the native adapt table tracks NINE, so the per-class denominators diverge at the first adapt interval (measured first differing row 101-127 across four moves). A DECLARED NARROWING today; under D-C it is a PORT.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2428],
    message: '--indel-kappa-max {indel_kappa_max}: the model\'s initial indel ratio κ=λ/μ={kappa_init:.6} is already ≥ the U(0,{indel_kappa_max}) prior bound, so the initial state is out of support. Raise --indel-kappa-max above {kappa_init:.6}, or lower λ relative to μ.',
    cls: 'precondition',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2577],
    message: '--electric-monk gaps-as-missing wildcards composed with {flag} is deferred-by-name: that owner\'s substitution peel runs over an m·A compound / profile-mixture alphabet, and the extended observation table is built over the BASE alphabet (it is widened only for a FOLDED rate mixture), so the Felsenstein leaf fill would index outside it. --electric-monk composes with a single-class model, --gtr, the folded rate mixture (--gamma / --invariable), --sample-cat and --partition.',
    cls: 'port',
    w6b:
      "W6.B SIZED L (2026-12-06 measurement pass) \u2014 MEASURED gap at --electric-monk --sample-tkfdp. \u26a0 The guard is DECLARED over-broad at the site: --sample-raser / --sample-raser-persite are byte-identical native == TS on GAPLESS input and fail only when the fixed alignment really contains a gap, so part of this row is a NARROWING of the guard rather than a port.",
    size: 'L',
    why: '`gaps-as-missing × m·A`: `--electric-monk` wildcards composed with an owner whose peel runs over a compound alphabet. Part of `owner-fixed-alignment-narrowings`.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2584],
    message: 'an EXTENDED observed residue in the input (an IUPAC degenerate code, or a `*` placeholder) composed with {flag} is deferred-by-name: that owner\'s substitution peel runs over the m·A COMPOUND alphabet while the observation table is built over the BASE alphabet, so the Felsenstein leaf fill would index outside it (it previously PANICKED). Use canonical residues with this owner, or drop the owner.',
    cls: 'port',
    w6b:
      "W6.B UNSIZED (2026-12-06) \u2014 the refusal could not be made to FIRE; see UNSIZED_PORT_ROWS. An IUPAC code with --sample-cat runs on BOTH tiers, and `*` placeholder rows with --sample-tkfdp also run on both. The NEXT ACTION is to find the owner that trips it, not to estimate a size.",
    size: 'UNSIZED',
    why: '`extended-obs × m·A`: an IUPAC degenerate code or `*` placeholder composed with a compound-alphabet owner. ⚠ Entangled with W6.A-19 (`uses_extended` read by one of five consumers) — that is the FAITHFULNESS half, this is the CAPABILITY half; fixing one does not close the other.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2595],
    message: '--trait-ctmc composed with {flag} is deferred-by-name: that owner\'s likelihood target is not the additive logSub+logIndel+logTrait sum, so the trait factor cannot be folded into it (it would be silently dropped from the carried likelihood and then overwritten by the trait parameter moves). Run --trait-ctmc without a both-factor owner.',
    cls: 'port',
    w6b:
      "W6.B SIZED L (2026-12-06 measurement pass) \u2014 MEASURED: --trait-ctmc composes fine with --sample-cat on both tiers, so the guard is narrower than its message. Its live trigger is the {mixdom, mixdom-sampled, summed-out} set, whose carried targets have NO additive trait term \u2014 a measured CONSTANT offset of 14.9491 nat (mixdom) and ~100 nat (summed-out). The reference RUNS these, so it is funded work: folding trait_log_likelihood into both owner targets at the reference's exact float sites.",
    size: 'L',
    why: '`owner × trait-ctmc`: the owner\'s carried target is not the additive logSub+logIndel+logTrait sum, so the trait factor cannot be folded in. ★ Measured as a CONSTANT offset (14.9491 nat for mixdom, ~100 nat for summed-out) with exit 0 — i.e. the refusal replaced a SILENT WRONG ANSWER, which is why it must not simply be lifted.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2617],
    message: '--checkpoint / --resume is not compatible with --adapt-weights (move-weight adaptation is iteration-index-dependent, so a resumed run would not be bit-identical). This is a named deferred extension.',
    cls: 'mirrored-refusal',
    w6b:
      "not a W6.B item",
    why:
      "RECLASSIFIED 2026-12-06 (W6.B sizing pass). MEASURED: the reference refuses with the IDENTICAL message (exit 1, 'move-weight adaptation is iteration-index-dependent, so a resumed run would not be bit-identical'). A MIRROR, not a capability the native lacks, so it is not funded work under D-C. It had sat in the PORT class with no size since the register was built.",
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2627],
    message: '--checkpoint / --resume is not compatible with --auto / --target-ess (their early-stop makes the run length non-deterministic).',
    cls: 'mirrored-refusal',
    w6b: 'not a W6.B item',
    why: '`--checkpoint/--resume × --auto/--target-ess`: an early stop makes the run length non-deterministic, so a resume cannot be bit-identical. TS deferred this by name in F4.6. MIRRORED — and added natively BECAUSE TS had it (Tranche 0 found the sibling missing).',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2634],
    message: '--checkpoint/--resume: supports base TKF92 + --sample-indel + --gamma/--invariable + --gtr + --sample-gy-omega + --sample-cat + --sample-raser + --sample-mutsel + the per-column mixtures (--sample-site-omega / --branch-omega / --branch-site-omega / --sample-mutsel-sites) + --mixdom/--sample-mixdom + --time-tree (dated, SIMPLE tree priors) only (no --partition / C-mixture / MixFrag / trait / electric-monk / --bdmm / --masco / --seir-phydyn); those resumes are I3b, deferred-by-name{} (refused here: {f} — its latent state is not captured in the checkpoint snapshot, so a resume would silently restart it from the initial value)',
    cls: 'port',
    w6b: 'W6.B table row — native resume model coverage (the 9 missing models)',
    size: 'L',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2642],
    message: '--resume read {resume_path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2643],
    message: '--resume {resume_path}: corrupt snapshot ({e})',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2657],
    message: '--resume {resume_path}: run-identity fingerprint mismatch (the checkpoint was written for a different model/seed/weights; refusing to resume)',
    cls: 'internal-invariant',
    w6b: 'not a W6.B item',
    why: '`--resume` run-identity fingerprint mismatch — a SAFETY INTERLOCK, not a narrowing: it refuses to continue a chain the checkpoint was not written for. ★ Now DERIVED from the clap field set minus a 19-key deny list, so a new chain-defining flag is covered by default (it used to be a 121-of-382-field `format!` string that silently let a resume continue a DIFFERENT chain).',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2660],
    message: '--resume {resume_path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2726],
    message: '--rungs must be ≥ 1',
    cls: 'argument-validation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2728],
    message: '--replica does not support --checkpoint/--resume (C2b v1; deferred-by-name)',
    cls: 'port',
    w6b: 'W6.B table row — `--replica` × `--checkpoint`/`--resume`',
    size: 'M',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2731],
    message: '--replica does not support --trace/--target-ess (C2b v1 outputs the cold-rung final history; deferred-by-name)',
    cls: 'port',
    w6b: 'W6.B table row — `--replica` × readouts',
    size: 'M',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2750],
    message: '--replica does not support {} (C2b v1 outputs the cold-rung FINAL HISTORY only — run_replica_native does not surface a per-rung thinned trace, so these readouts have no data to render; deferred-by-name). They were previously accepted and silently produced no output. /',
    cls: 'port',
    w6b: 'W6.B table row — `--replica` × readouts',
    size: 'M',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2781],
    message: '--replica (C2b) supports base TKF92 + the FOLDED sampled-param rungs (--sample-indel / --gtr / --sample-gy-omega / --sample-raser / --sample-mutsel) + the folded rate mixture (--gamma / --invariable) only; --time-tree (Mode-2), the per-column owner models (--sample-cat / --sample-cmixture / --sample-site-omega / --branch-omega / --branch-site-omega / --sample-mutsel-sites / --mixdom / --sample-mixdom / --partition), electric-monk, MixFrag and trait-ctmc replica rungs are deferred-by-name{} (refused here: {f} — its latent state is not carried across an inter-swap block boundary, so it would silently reset at every swap interval)',
    cls: 'port',
    w6b: 'W6.B table row — native `--replica` model coverage (the 6 missing models)',
    size: 'L',
    why: 'COVERED: the refusal is one of the sites W6.B\'s sized table already names, so its disposition is that row. Listed here so the register is COMPLETE over the binary rather than over the subset someone remembered.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2806, 2832],
    message: 'write {output}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2816],
    message: 'write {th_path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2817],
    message: '--dump-engine-config serialize: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2819],
    message: '--dump-engine-config write {dump_path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2828],
    message: 'write {ms_path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2843],
    message: 'write {sh_path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2889],
    message: 'write {s_path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2915],
    message: 'write {p}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2980],
    message: '--checkpoint serialize: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [2981],
    message: '--checkpoint write {cp_path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [3002],
    message: 'write {trace_path}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [3050],
    message: 'internal: run-identity fingerprint serialize: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [3052],
    message: 'internal: run-identity fingerprint expects the Mcmc variant',
    cls: 'internal-invariant',
    w6b: 'not a W6.B item',
    why: '"run-identity fingerprint expects the Mcmc variant" — an internal invariant on a code path only `mcmc` reaches. Not user-reachable, so it cannot narrow a capability.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [3057],
    message: 'internal: run-identity fingerprint render: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'commands/parse_options.rs',
    lines: [13],
    message: 'read {raw}: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/parse_options.rs',
    lines: [15],
    message: 'parse {raw}: {e}',
    cls: 'native-only-tooling',
  },
  {
    file: 'commands/score_msa.rs',
    lines: [12],
    message: '',
    cls: 'error-propagation',
  },
  {
    file: 'model.rs',
    lines: [295],
    message: 'tree-less input: no sequence rows found',
    cls: 'precondition',
  },
  {
    file: 'model.rs',
    lines: [302],
    message: 'tree-less input is NOT aligned (rows differ in length); run `evolmoves init` first to build an initial alignment + tree, then pass the result (with its `#=GF NH` tree) to `mcmc`',
    cls: 'precondition',
  },
  {
    file: 'model.rs',
    lines: [312],
    message: 'tree-less input: encode row {name}: {e}',
    cls: 'error-propagation',
  },
  {
    file: 'model.rs',
    lines: [480],
    message: '{what} \'{model}\' is a C-mixture profile-mixture model (a \'mixture\' array), which requires a profile-mixture substitution factor (--sample-cmixture or --sample-tkfdp); the plain fixed-profile-mixture native path is not ported — the align/topology proposal emission needs per-class (Q_c, pi_c), which MixtureCfg cannot carry (see the --sample-cmixture known divergence). Deferred-by-name.',
    cls: 'precondition',
  },
  {
    file: 'model.rs',
    lines: [507],
    message: '{what} \'{model}\' is a C-mixture profile-mixture model (a \'mixture\' array), which requires a profile-mixture substitution factor; `{subcommand}` consumes a SINGLE dense (Q, pi, lambda, mu, r) and the native port has no block-diagonal path there — the per-class (Q_c, pi_c) generator seam is not ported (the same gap as the --sample-cmixture known divergence). Pass a dense single-class model .json instead. Deferred-by-name.',
    cls: 'precondition',
  },
  // ── 2026-12-16: the five refusals the degenerate-parameter / panic-repair batch added. ──
  {
    file: 'commands/mcmc.rs',
    lines: [1139],
    message: '--iterations must be a positive finite integer.',
    cls: 'mirrored-refusal',
    w6b: W6B_NOT_APPLICABLE,
    why:
      '2026-12-16 — ✔ MEASURED: `-n 0` ran natively at exit 0 and WROTE AN OUTPUT FILE from a chain ' +
      'that never executed; the reference refuses with this exact sentence. ⚠ It was first probed as ' +
      'already-refused: the probe argv ALREADY carried `-n`, and clap\'s duplicate-argument error is ' +
      'exit 2, which reads like a refusal until you read the message.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1142],
    message: '--thinning must be positive',
    cls: 'mirrored-refusal',
    w6b: W6B_NOT_APPLICABLE,
    why:
      '2026-12-16 — ✔ MEASURED: `--thinning 0` ran natively at exit 0 where the reference refuses by ' +
      'name. Same duplicate-argument probe artifact as `--iterations` above, found the same way.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1175],
    message: '{term}: {param} must be >= 1, got {v} (set via {flag})',
    cls: 'mirrored-refusal',
    w6b: W6B_NOT_APPLICABLE,
    why:
      '2026-12-16 — the owner-gated COUNT guard, six rows, each mirroring its reference term\'s own ' +
      'wording. ⛔ TWO of them started as a PANIC: `--sample-raser --raser-classes 0` and ' +
      '`--sample-raser-persite --raser-classes 0` exited 101 on an ordinary command line. The other ' +
      'FOUR were silent: ✔ MEASURED, `--bdsky-intervals 0` / `--bdsir-intervals 0` / ' +
      '`--bdmm-intervals 0` / `--masco-ne-intervals 0` each ran natively at exit 0 (3-4 distinct logL ' +
      'over 20 iterations, empty stderr) where the reference refuses by name — zero intervals is not ' +
      'a coarse skyline, it is NO skyline, and the per-interval rate vectors are empty. ⛔ NOT a ' +
      'blanket "every count must be >= 1" rule: ✔ `--site-omega-classes 0`, `--raser-persite-grid 0`, ' +
      '`--cat-aux-classes 0`, `--slice-steps 0`, `--pendant-tries 0`, `--bmtr-candidates 0` and ' +
      '`--gtr-block-size 0` ALL run at exit 0 on BOTH tiers, which is why this is a table with an ' +
      'owner predicate per row and an anti-over-refusal control in the gate. ⚠ The two raser rows ' +
      'were standalone `if`s with the same wording and are folded in byte-neutrally, because the ' +
      'census reads the TABLE and a guard beside it is invisible to the check that found the gap.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [1185],
    message:
      'moveWeightAdaptInterval must be >= 1; got {adapt_weights_interval} ' +
      '(set via --adapt-weights-interval)',
    cls: 'mirrored-refusal',
    w6b: W6B_NOT_APPLICABLE,
    why:
      '2026-12-16 — ✔ MEASURED: `--adapt-weights --adapt-weights-interval 0` exited **101** (a PANIC ' +
      'on an ordinary command line — the engine divides by the interval) where the reference refuses ' +
      'by name. The reference\'s wording is kept VERBATIM, including its semicolon and its lack of a ' +
      '`term:` prefix, which is why it has its own `if` rather than a row in the count table whose ' +
      'format string would have to lie about it.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [475],
    message: 'validateTreePriorOwnership failed: multiple terms own the tree prior (exponentialBranchLengthPrior, <genealogy prior>) — at most one term may supply the prior over trees and branch lengths: either ONE genealogy prior (coalescent / Yule / birth-death / FBD / MASCO / ...), or the iid-exponential branch-length prior (--bl-prior-rate), never both. In a dated (Mode 2) run branch lengths are DERIVED from node times x clock rates, so --bl-prior-rate would double-count them.',
    cls: 'mirrored-refusal',
    w6b: W6B_NOT_APPLICABLE,
    why:
      '2026-12-17 — the NATIVE half of `7f8e2397`\'s tree-prior ownership fix, which was TS-ONLY. ' +
      '✔ MEASURED before this guard: `--time-tree --bl-prior-rate 10` exited 0 natively and WROTE a ' +
      'plausible output file, scoring an iid exponential prior on branch lengths that a dated run ' +
      'DERIVES (`B = ρ·duration`) — a triple-count against the genealogy prior (over durations) and ' +
      'the clock prior (over rates) — where the reference exits 1 naming both owners. ' +
      '⚠ Only a POSITIVE rate conflicts: `bl_prior_rate <= 0` is the documented OFF sentinel, and ' +
      '✔ both controls still run (`--time-tree` alone, and Mode-1 `--bl-prior-rate` alone). ' +
      '★ Found by the backstop: seven §29 cells had been RED since 2026-12-15 because they composed ' +
      'exactly this, and their green had come from the behaviour the ownership fix removed.',
  },
  {
    file: 'commands/mcmc.rs',
    lines: [3363],
    message: 'buildRate4SiteConfig: gammaK must be an integer ≥ 1, got {rate4site_classes} (set via --rate4site-classes)',
    cls: 'mirrored-refusal',
    w6b: W6B_NOT_APPLICABLE,
    why:
      '2026-12-16 — `--rate4site --rate4site-classes 0` PANICKED the release binary (exit 101). The ' +
      'reference\'s guard EXISTS (`ts/substmodels/rate4site.ts`) and carries this wording, but is ' +
      'UNREACHABLE from its own CLI, so the native is the tier that can actually emit it. The wording ' +
      'is reused verbatim so both tiers name the same cause if the reference\'s path is ever opened.',
  },
  {
    file: 'commands/marginal_likelihood.rs',
    lines: [17],
    message:
      'marginal-likelihood: {flag} is not wired on the native tier ({why}). The reference accepts it; ' +
      'this is a PORT GAP, not a refusal on the merits.',
    cls: 'port',
    w6b:
      'ABSENT from W6.B\'s sized table — it is the TAIL of the `marginal-likelihood` plumbing row: ' +
      '30 of the subcommand\'s 41 spec flags were wired 2026-12-16, and these FOUR have no ' +
      '`NativeRunConfig` field at all (`--weight-timevalid-slide[-mtm]` have no dated-mover weights, ' +
      '`--bmtr-defer-pendant` has no field, `--reattach-attach uniform` has only a β and the engine ' +
      'coerces β=0 to 1.0 at use, so no value here MEANS uniform).',
    size: 'S',
    why:
      '2026-12-16 — ⛔ their spec DEFAULTS are all 0/false, so ACCEPTING the default is faithful and ' +
      'only a NON-default value refuses. That distinction is the point: a flag quietly ignored looks ' +
      'exactly like a flag honoured, and the same subcommand has already produced that failure twice ' +
      '(four move weights falling through to zero, and `--json` parsed-and-ignored). Sized S: three ' +
      'are new `NativeRunConfig` fields, and `--reattach-attach uniform` needs a value that means ' +
      '"uniform" rather than a β.',
  },
];
