/**
 * ★ **W5-6 — the per-suite SUCCESSOR REGISTER for the 114 `_stat_`/`_ultrastat_` suites.**
 *
 * The owner's decision **D-A** is that ALL of them are ported — there is no "drop it" option by
 * directive — so this file is a **BURN-DOWN, not a triage**.  Its job is to turn *"all of them"* from a
 * sentence into something a reader can check and work through, which is what `doc/plans/rust-endgame.md`
 * row W5-6 asks for and what **D12 is checked against**.
 *
 * ## ⛔ The field that does the work is `referenceTier`, not `size`
 * A statistical suite is portable only if its REFERENCE is portable, and that is what differs between
 * suites that otherwise look like siblings:
 *
 *   * `mathematics` — the reference is a closed form, an exact enumeration, or a quadrature.  Rust can
 *     compute it; the port is mechanical.
 *   * `rust-already` — the reference is a quantity the Rust engine already produces (a density, a
 *     target, a companion `log…Prob`).  Cheapest tier.
 *   * `ts-only` — ⛔ **the reference ITSELF is TypeScript that must be ported first.**  An independent
 *     importance sampler, a TS-side grid, a state LUMPING, a forward simulator.  This is the real work,
 *     and it is where "port the stat suites" stops being a translation exercise.
 *   * `both` — dual-implemented, so a Rust-only form exists but the cross-check is what is being retired.
 *
 * ## ★ The two headline facts, measured
 * **(1) `W5-2` (porting the flux-state LUMPING) is the single highest-leverage item in all of W5:** it
 * is named in the blockers of **45 of the 114** suites.  Nothing else comes close — `W5-1` (the forward
 * simulator, for the SBC family) unblocks 9.  **53 suites are portable TODAY** with no blocker at all,
 * which is where a burn-down should start.
 *
 * **(2) ⛔ NINE of the 114 "statistical gates" ASSERT NOTHING.**  ✔ MEASURED by counting `expect(` per
 * file: `_stat_alignnodes_unbalanced`, `_stat_alignsubtree_always_accept`,
 * `_stat_alignsubtree_bias_quick_chain`, `_stat_atomic_alignnodes_gibbs`, `_stat_kernel_q_density`,
 * `_stat_kernel_q_density_bimodal` and `_stat_makeTKFLogLikelihood_vs_boss` contain only
 * `expect(true).toBe(true)` — `_stat_alignsubtree_bias_quick_chain` has **no `expect` at all** —
 * plus `_stat_samplemidpoint_unbalanced` and `_ultrastat_db_3leaf_Kinf`.  They compute a real statistic
 * and `console.log` it.  ⇒ **They cannot fail, so porting them faithfully would port a NO-OP.**
 *
 * ⚠ **The count was SEVEN until the census test ran.**  The ten survey agents that produced this file
 * flagged seven; `stat-successor-register.test.ts` found two more on its first execution, by COUNTING
 * `expect(` per file rather than reading for the pattern.  That is the T-6 discipline paying for itself
 * immediately, and it is the reason the list is mechanically checked instead of trusted — including
 * when the thing being trusted is this file's own provenance.  For those seven, "port" is not a translation: it requires DECIDING the
 * threshold the TypeScript never committed to, which is new work and is flagged in each `successor`.
 * This is the strongest argument in the register for reading it rather than counting it.
 *
 * ## How it is kept honest
 * `ts/__tests__/stat-successor-register.test.ts` is a TIER-1 census that fails on BOTH a MISSING row (a
 * `_stat_` file with no entry) and a STALE one (an entry naming a file that no longer exists) — T-6
 * applied to this register exactly as `W2-6b` applies it to the 14-row wasm table.  ⚠ A register nobody
 * can detect as stale is worse than none: it reads as coverage.
 *
 * ⚠ **Rows are a MEASUREMENT, not a commitment.**  Each was produced by reading the suite; `size` is the
 * PORT effort, not the runtime.  Correct a row when the port disagrees with it — a stale row here is the
 * same defect class the census test exists to catch.
 */

/** One suite's row.  All fields required: an absent field is how a register goes quietly vague. */
export interface StatSuccessorRow {
  /** The `_stat_`/`_ultrastat_` filename, relative to `ts/__tests__/`. */
  suite: string;
  /** The module / function / move under test, with a `file:line` into `ts/` or `rust/src/`. */
  subject: string;
  /** The DOMINANT assertion kind. */
  asserts: StatAssertKind;
  /** Whether the thing it compares AGAINST survives TypeScript's retirement. */
  referenceTier: StatReferenceTier;
  /** What it compares against, concretely — the function or construction, never "the truth". */
  reference: string;
  /** The concrete Rust home, or `needs <X> first`. */
  successor: string;
  /** PORT effort, not runtime. */
  size: 'XS' | 'S' | 'M' | 'L' | 'XL';
  /** What must land first, or `nothing`. */
  blockers: string;
  /**
   * ★★ **The W5 BURN-DOWN field** — `'no'`, or `'<rust path>::<fn>[,<fn>][; <path>::<fn>…]'` naming
   * the cargo tests that carry this suite's assertion.
   *
   * ⛔ Added 2026-12-02, and it was MISSING, which is a hole in the register's own stated purpose:
   * owner decision **D-A** is that ALL 114 of these suites are ported (no "drop it" option), and
   * **D12 is CHECKED AGAINST THIS FILE** — but with no `ported` field there was nothing to check
   * progress against, so the register could only ever describe the work, never track it.  Its
   * sibling `ts/unit-census.ts` has carried the field since W12 began; this closes the asymmetry.
   *
   * ⚠ Resolved against the Rust source by `stat-successor-register.test.ts`, which requires each
   * named fn to be a DEFINITION (`fn <name>(`) and not a mention in a comment — so a row cannot
   * claim a port that does not exist, and a renamed or deleted port turns the register red rather
   * than silently overstating progress.
   */
  ported: string;
  /**
   * ★★ **PROVENANCE — what the port did with the reference's FIXTURE.  Required once `ported`.**
   *
   * ⛔⛔ **Added 2026-12-06 after an audit of all 58 ported cells, and the audit is the reason it
   * exists.**  MEASURED across the estate: **4 fixtures transcribed, 26 adapted, 26 authored** — and
   * **57 of 58 rows recorded nothing about which**.  So a reader could not tell a faithful port from
   * an invented one without opening both files, and `W5-39` shipped an INHERITED threshold on an
   * AUTHORED fixture with that fact visible nowhere.  An inherited bound is only an inherited bound
   * if the fixture is the reference's; otherwise it is a new number wearing borrowed authority.
   *
   * - `transcribed` — the reference's tree, data and model parameters, as written.
   * - `adapted` — some kept, some changed.  The reason MUST name what changed and why.
   * - `authored` — built independently.  The reason MUST say why the reference's was not usable.
   *
   * ⚠ `authored` is NOT forbidden and is often right (the reference's fixture may be unable to
   * exercise the Rust path at all, or its oracle may be the TypeScript being retired).  What is
   * forbidden is doing it SILENTLY — the `WROTE_THE_MISSING_ASSERTION` discipline, applied to the
   * other half of a statistical cell.
   */
  fixture?: StatFixtureProvenance;
  /**
   * ★★ **PROVENANCE — where the port's numeric BOUND came from.  Required once `ported`.**
   *
   * - `inherited` — the reference's own number, on the reference's own fixture and statistic.
   * - `derived` — computed from the sample size, or set between a MEASURED clean baseline and a
   *   MEASURED perturbation.  The reason MUST carry both numbers.
   * - `chosen` — a number with no derivation.  The reason MUST say so plainly, and say whether it
   *   is TIGHTER or LOOSER than the reference's.
   * - `n/a` — the port asserts an exact identity (bitwise, or a structural zero), so there is no
   *   tolerance to account for.  This is the strongest outcome, not an exemption.
   *
   * ⛔ `inherited` is REFUSED when `fixture` is `authored`: that combination is exactly the W5-39
   * defect, and the guard in `stat-successor-register.test.ts` names it.
   */
  threshold?: StatThresholdProvenance;
  /** Why — mandatory for `adapted`/`authored` fixtures and for `derived`/`chosen` thresholds. */
  provenanceWhy?: string;
}

export type StatFixtureProvenance = 'transcribed' | 'adapted' | 'authored';
export type StatThresholdProvenance = 'inherited' | 'derived' | 'chosen' | 'n/a';

export type StatAssertKind =
  | 'closed-form'
  | 'exact-enumeration'
  | 'grid-or-quadrature'
  | 'importance-sampling'
  | 'flux-balance'
  | 'sbc'
  | 'vs-ts-kernel'
  | 'recovery'
  | 'invariance'
  | 'other';

export type StatReferenceTier = 'mathematics' | 'rust-already' | 'ts-only' | 'both';

/** ★ The FOURTEEN suites that assert NOTHING about their statistic today — see the module docs. Porting them requires DECIDING
 *  a threshold, so they are named here rather than left to be discovered one at a time. */
export const ASSERT_NOTHING_TODAY: readonly string[] = [
  '_stat_alignnodes_unbalanced.test.ts',
  '_stat_alignsubtree_always_accept.test.ts',
  '_stat_alignsubtree_bias_quick_chain.test.ts',
  '_stat_atomic_alignnodes_gibbs.test.ts',
  '_stat_kernel_q_density.test.ts',
  '_stat_kernel_q_density_bimodal.test.ts',
  '_stat_makeTKFLogLikelihood_vs_boss.test.ts',
  // ★ These two were MISSED by the census that produced this file, and the census TEST caught them on
  //   its very first run — which is the cheapest possible demonstration of why the list is checked
  //   mechanically rather than trusted.  Verified by hand: one `expect(true).toBe(true)` each, at
  //   `_stat_samplemidpoint_unbalanced.test.ts:143` and `_ultrastat_db_3leaf_Kinf.test.ts:262`.
  '_stat_samplemidpoint_unbalanced.test.ts',
  '_ultrastat_db_3leaf_Kinf.test.ts',
  // ⛔⛔ **FIVE MORE, added 2026-12-06, and their absence was a DETECTOR defect, not an oversight.**
  //   The census test matched only `expect(true).toBe(true)` / no-`expect`, so it was blind to the
  //   commoner shape: a suite whose ONLY `expect` is a NON-VACUITY FLOOR on a collection size
  //   (`expect(samples.length).toBeGreaterThan(100)`, `expect(chains.length).toBe(seeds.length)`)
  //   while the statistic it exists to check is `console.log`ged and never bounded.
  //   ⇒ the list read 9 when the true population was 14 — it UNDERSTATED by more than a third.
  //   ⚠ THREE of the five had already been PORTED, and because the guard below never fired, two of
  //   them supplied a numeric bound with no declaration anywhere.  Those declarations are now in
  //   `WROTE_THE_MISSING_ASSERTION`, written after the fact, which is the honest record of it.
  '_stat_db_isolation_no_brlen.test.ts',
  '_stat_db_mixed_labeled_brlen.test.ts',
  '_stat_db_mixed_labeled_long.test.ts',
  '_ultrastat_db_mixed_labeled.test.ts',
  '_ultrastat_db_multichain.test.ts',
];

/**
 * ★★ **HAND-WRITTEN counts, re-derived EXACTLY by `stat-successor-register.test.ts`.**
 *
 * ⛔ Deliberately NOT computed from the rows at load: a derived constant always agrees with itself,
 * so a suite reclassified out of the portable set would move the number with no diff and no failure.
 * These are literals a reviewer reads in the diff — the `ts/unit-census.ts STATED_COUNTS` precedent,
 * which caught a double-bump on the very day it was written.
 */
/**
 * ★★ **Suites from {@link ASSERT_NOTHING_TODAY} whose port SUPPLIED the assertion the TypeScript
 * never made — a DECLARATION, not an exemption.**
 *
 * ⛔ The guard in `stat-successor-register.test.ts` refuses a `ported` claim on a suite that asserts
 * nothing, because porting a no-op faithfully ports NOTHING and "porting" one really means DECIDING
 * a threshold the reference never committed to.  ⚠ But that decision is legitimate work — it is the
 * ONLY way those suites ever get a Rust home under D-A — so the guard does not forbid it, it forbids
 * doing it SILENTLY.  Naming the suite here is a visible edit in a reviewed diff, and the entry must
 * say WHAT was decided.
 *
 * ★ The precedent is the golden tier's `declared_narrowing`: the escape exists, it is countable, and
 * it costs a line someone has to write.
 */
export const WROTE_THE_MISSING_ASSERTION: Readonly<Record<string, string>> = {
  '_stat_db_mixed_labeled_long.test.ts':
    'The reference snapshots maxDev at four checkpoints to answer its own stated question — does the ' +
    'ratio TIGHTEN with iterations (slow mixing) or stay stuck (a real bug) — and asserts NEITHER ' +
    'reading: every number is console.logged and its only expect is `samples.length > 100`, behind a ' +
    '10-hour timeout that guards a test which cannot fail.  The port supplies FOUR assertions: ' +
    '(a) the CONFOUND GUARD — every snapshot assesses exactly the same 16 pairs, because a snapshot ' +
    'assessing fewer reports a smaller max for a reason unrelated to convergence (MEASURED on the ' +
    'same chain and prefix, floor 30 -> 60: it assesses 14 of 14 rather than 16 of 21 and reads ' +
    '0.1993 against 0.2921, while the three later snapshots are unmoved); ' +
    '(b) NON-VACUITY — the qualifying pool must grow more than threefold (21 → 174 measured), so ' +
    '"more data" is genuinely more exploration and not more visits to a frozen support; ' +
    '(c) the DB claim at full length, |ln(a/b)| < 0.5 over the 16 densest pairs; and ' +
    '(d) THE TIGHTENING ITSELF — maxDev at 100 % strictly below maxDev at 3 %.  ' +
    '\u26a0\u26a0 (d) is asserted on the ENDPOINTS and NOT as a monotone decline, deliberately: both seeds ' +
    'RISE at the 30 % prefix (0.1700 → 0.2062 and 0.1493 → 0.1897), so the obvious assertion would ' +
    'have been flaky on the very data that motivates the cell.  ' +
    '\u2b1c AND ONE QUESTION IS LEFT OPEN RATHER THAN ASSERTED EITHER WAY: the decline is ~2x across a ' +
    '33x increase in data where pure sampling noise on the assessed pairs would give ~sqrt(33) ~ 5.7x. ' +
    'Two readings fit — the qualifying pool grows as the chain reaches new states, so the top-16 ' +
    'pairs\u2019 counts do NOT scale with the chain; or a small residual does not shrink.  Settling it ' +
    'needs an occupancy-vs-density instrument (the W5-33 shape), which measures the stationary law ' +
    'rather than the reversibility of the kernel, and this cell does not claim to.',
  '_stat_db_mixed_labeled_brlen.test.ts':
    'The reference computes TWO projections of the same chain and asserts NEITHER -- both are ' +
    'console.logged and its only expect is `samples.length > 100`.  The port supplies: per-move ' +
    'flux balance on the (topology, alignment, branch-length-bin) key, |ln(a/b)| < 0.5 over the 16 ' +
    'densest pairs clearing a 100-count floor, with min_movers = 5 so ALL FIVE movers must be ' +
    'assessable -- including the two the COARSE key cannot see at all.  ' +
    'That last clause is the cell existence: in the (topology, alignment) lumping treeScale and ' +
    'branchSlide produce ZERO non-self transitions (every accept is a self-loop, since neither ' +
    'changes topology or alignment), so the sibling cell SKIPS them; with the bins appended they ' +
    'produce 15416 and 40613.  A non-vacuity leg requires each to exceed 5000, so if the bins ever ' +
    'stop resolving the branch-length moves the cell fails rather than degrading into its sibling.  ' +
    '\u26a0\u26a0 THE POWER IS NARROWER THAN THAT HEADLINE AND IS DECLARED AT THE CELL.  Proven to bite ' +
    'on an asymmetric proposal (a genuine reversibility break) -- but at the NON-VACUITY floor, not ' +
    'at the flux statistic, because an asymmetry strong enough to show starves the bin-crossing ' +
    'transitions (15416 -> 3660) before it skews their balance.  MEASURED NOT to bite: a wrong ' +
    'treeScale Jacobian (CORRECT -- that re-targets, and the chain stays detailed-balanced w.r.t. ' +
    'the new law; W5-54 lesson), a mild proposal asymmetry, and a direction-dependent Hastings ' +
    'bonus at 0.25 AND 2.0 nats.  \u21d2 read a green result as "the binned flux is symmetric", NOT ' +
    'as "the branch-length movers are verified".  What would add power is an occupancy-vs-density ' +
    'instrument (the W5-33 shape), which sees re-targeting exactly where flux cannot.',
  '_ultrastat_db_3leaf_Kinf.test.ts':
    'The reference PRINTS an occupancy table and a flux table and asserts `expect(true).toBe(true)`.  ' +
    'Its own header names the three readings those tables are for -- DB violated means a kernel bug, ' +
    'DB holds AND the ratios match means correct, DB holds and the ratios are WRONG means ' +
    '"mixing is the issue" -- and never evaluates them.  The port DECIDES the four-part decomposition ' +
    'that settles it, each part with its own warrant: (1) the ENGINE own per-cell marginal, enumerated ' +
    'over 445916 histories and sharing no code with Machine Boss, must match the committed oracle ' +
    '(|ln| < 0.01; measured 2.3e-4) -- the TARGET; (2) accepted flux symmetric on every pair clearing a ' +
    '200-transition floor (|ln(a/b)| < 0.5, the estate OWN flux bound taken with its own statistic; ' +
    'measured 0.1001) -- DB; (3) TV against the conditional of the (|P|,|R|)=(2,2) slice < 0.004, POOLED ' +
    'over three seeds (measured 0.0010) -- the chain samples what it can reach; (4) TV against the FULL ' +
    'oracle must stay more than 5x that, which pins the slice as NOT everything.  ' +
    'Assertion (4) is written to fail if the defect is FIXED: if the internal-length mode is ever ' +
    'unstuck this cell goes red and says so by name, because W5-53/-54/-55 then carry bounds calibrated ' +
    'against a bias that no longer exists.  ' +
    'Proven to bite on two DIFFERENT claims: the (deg-1)->deg root-length perturbation fails (1) at ' +
    '0.2894 naming the target; a pi^1.5 accept temper fails (3) at 0.0072 while (2) correctly stays ' +
    'green, since a tempered chain is still detailed-balanced with respect to the tempered law.  ' +
    'Resolution floor stated: pi^1.08 passes at 0.0023.',
  '_stat_atomic_alignnodes_gibbs.test.ts':
    'The reference\'s last line is `expect(true).toBe(true)` with the comment "diagnostic only"; ' +
    'everything it computes is `console.log`ged.  The port DECIDES three assertions against the ' +
    'committed Machine-Boss enumeration of the same fixture, each with a DERIVED bound: ' +
    '(1) TV(empirical, exact) < 0.07 (measured baseline 0.0536-0.0552 over four seeds, sd ~0.0007; ' +
    'perturbed 0.0939 and 0.1361); (2) the chain must reach >= 22 of the 24 cells (a wrong ' +
    'conditional COLLAPSES the support to 8); (3) the top-cell ratio relative error < 0.02 ' +
    '(measured baseline 0.0016-0.0070).  Proven to bite twice by scaling the branch length inside ' +
    '`align_nodes`\' own transition matrix (x3 and x0.2) - TV fires first in both cases, with the ' +
    'cells floor as the second line of defence on the collapsing one.  ' +
    '⛔ AND IT CORRECTS THE REFERENCE\'S PREMISE: its header proposes a three-way reading against a ' +
    'TARGET and a PROPOSAL oracle, but the two committed fixtures hold the SAME law (bit-identical ' +
    'log_p, TV 1.8e-15), so that discrimination is unavailable from the corpus.  The coincidence is ' +
    'PINNED, so a re-bake that genuinely separates them fails the cell and re-opens the reading.  ' +
    '⚠ Declared non-assertion: the top-cell RATIO is inert to this defect class (0.0002 under a 5x ' +
    'wrong branch length) - it moves the top two cells together, where W5-54\'s tempering re-weights ' +
    'them against each other.  Which statistic has power depends on the DEFECT\'s shape.',
  '_stat_makeTKFLogLikelihood_vs_boss.test.ts':
    'The reference hardcodes BOTH oracle values and asserts neither — its only `expect` is ' +
    '`expect(true).toBe(true)` (line 235) and the deltas are printed.  The port DECIDES: the engine\'s ' +
    'own enumerated log-partition function must reproduce the committed Machine-Boss exact value ' +
    '-9.619516084976244 (`log_z_exact_oracle: "boss-codegen-rust"`).  ' +
    'THREE assertions, and the first two carry NO tolerance at all because a truncated sum of ' +
    'positive terms is a strict lower bound on Z: (1) no partial sum may EXCEED the oracle; (2) each ' +
    'larger column budget must yield strictly more unique histories AND strictly more mass; (3) the ' +
    'truncation gap must decay GEOMETRICALLY (measured 9.74x / 5.54x / 5.36x; floor 3x).  The headline ' +
    'is Aitken delta-squared on the last three partial sums, which recovers the LIMIT of a ' +
    'geometrically-convergent sequence and so carries no truncation error: measured residual 7.055e-7 ' +
    'against a raw un-extrapolated gap of 1.497e-5.  ' +
    'Proven to bite TWICE, on two different assertions: writing `deg` for `(deg - 1)` in the per-node ' +
    'root-length correction puts the partial sum 4.50 nats ABOVE the exact value (the no-tolerance ' +
    'upper bound fires); scaling that same correction by 0.999 — a 0.1 % model perturbation the upper ' +
    'bound does NOT catch — makes the sequence converge to a different limit, so the gap stops ' +
    'shrinking (1.54x) and the geometric-decay assertion fires.  ' +
    'NOT carried: the nu-singlet variant (`tkf92RegularizedSingletLogProb`) and its ' +
    '`log_z_proposal_oracle = -10.006333`.  That root-length law is the PROPOSAL preset, not the ' +
    'target; the engine assembles the target, and asserting the proposal variant here would pin a ' +
    'quantity no production path computes.',
  '_stat_kernel_q_density.test.ts':
    'All five `expect`s are `expect(true).toBe(true)` and the header says so: "this is a diagnostic. ' +
    'It prints stats and never fails."  The port DECIDES, for M2a: the empirical frequencies of ' +
    '`sample_paths` draws must match `exp(log_sampled_paths_prob)` by a chi-squared at p = 0.001 ' +
    '(not 0.05 — this runs on every `cargo test`, and the first response to a flaky gate is to weaken ' +
    'it; a wrong sampler overshoots by orders of magnitude, so the power that matters is untouched).  ' +
    'MEASURED clean: chi2 91.47 on 87 dof against a critical value of 133.57, 137 distinct paths, ' +
    'visited mass 0.9998 over 60 000 draws.  Proven to bite by skewing `gap_traceback`\'s categorical ' +
    'to p^k while leaving the independently-computed density true: k = 2.0 gives chi2 26799 (346x), ' +
    'k = 1.3 gives 6359 (48x), k = 1.05 gives 311.86 (2.3x).  ' +
    'A SECOND assertion pins the fixture\'s discriminating property — the (r,a) branch must be RICH ' +
    '(>= 8 paths) and the one-sided (r,b) branch must be FORCED (exactly 1 path, mass 1) — because ' +
    'ordering freedom needs unmatched residues on BOTH sides of a gap region, and without that the ' +
    'chi-squared would be green and vacuous.  ' +
    'NOT carried, each measured and named: M2b is ALREADY DISCHARGED by W5-1 ' +
    '(`triad.rs::sampler_distribution_tests`), so duplicating it would add a second copy of a shipped ' +
    'assertion rather than coverage; M1 is OWED (debt row H-9) because the empirical forward/reverse ' +
    'Q-ratio needs a PROPOSAL-level readout the engine does not have — `state_key_trace` records only ' +
    'the ACCEPTED trajectory and `EngineState::step` returns no proposed history.',
  '_stat_kernel_q_density_bimodal.test.ts':
    'PLAN CORRECTION, measured: this file and its twin differ by exactly ONE line (147, the oracle ' +
    'fixture name) and that line feeds M1 ONLY.  M2a builds its own SYNTHETIC two-leaf history inline, ' +
    'identically in both files, because the oracle cases cannot exercise it at all — their starting ' +
    'alignment is the padded MSA, every branch of which is fully matched or gapped on ONE side only, ' +
    'so every path draw is forced (measured: `sample_paths` over the whole 01v10v1 tree yields 1 ' +
    'distinct tuple in 60 000 draws).  So the "27x larger case" distinction belongs entirely to M1, ' +
    'which is OWED (debt row H-9), and with M1 owed the two rows collapse to the single M2a cell the ' +
    'twin\'s entry describes.  The threshold DECIDED is the same one, stated there.',
  '_stat_alignsubtree_bias_quick_chain.test.ts':
    'The reference prints a target ratio, an empirical ratio and a "bias" to stderr and ends with NO ' +
    '`expect` at all.  The port DECIDES: the pooled log visit-ratio of the two NAMED states must lie ' +
    'inside its own MEASURED 3-sigma interval — the lugsail batch-means SE of the statistic\'s ' +
    'delta-method influence function, estimated from the chains, so no number is chosen.  ' +
    'Why pooled over three seeds: MEASURED, a single chain cannot do it.  Baseline err over five ' +
    'seeds is -0.0145 / 0.2998 / 0.1826 / -0.1947 / 0.0356 (sd 0.196) while the accept tempered at ' +
    'the SOURCE (`accept_draw < log_hr * 1.08`) gives 0.2607 / 0.7391 / 0.7873 — the two sets OVERLAP, ' +
    'so no single-seed threshold separates them (the W5-27 condition).  Pooling divides the spread by ' +
    'sqrt(3); the estimator is calibrated (se = 0.1152 against the 0.196/sqrt(3) = 0.113 implied by ' +
    'the independent five-seed spread).  A SECOND assertion fixes the power from the DEFECT rather ' +
    'than from taste: `z*se` must sit below half of ln(5), the 5x over-visit the reference suite ' +
    'exists for, so a run too short to resolve it FAILS instead of passing for an unrelated reason.  ' +
    'Declared limit: a tempering gentler than ~1.08 is below this fixture\'s noise floor (the target ' +
    'ratio is 1569, so n1 stays ~150 however long the run) and this cell will not see it.',
  '_stat_alignnodes_unbalanced.test.ts':
    'The reference buckets 30 000 draws, computes a chi-squared and a max |returned - recomputed|, ' +
    'console.logs both, and ends on `expect(true).toBe(true)`.  The port DECIDES the same bar as its ' +
    'midpoint sibling: chi-squared below the p=0.001 Wilson-Hilferty critical value over cells with ' +
    'expected >= 5, plus a visited-mass floor of 0.95 so a sampler reaching only part of its own ' +
    'support cannot look like a good fit on the part it reaches.  MEASURED calibration: across four ' +
    'seeds chi-squared is 121.4 / 99.9 / 83.3 / 86.0 on 93-94 dof (mean ~ dof, a correct fit), while ' +
    'a sampler drawing from squared step probabilities gives 13 804 against a critical value of 64.',
  '_stat_samplemidpoint_unbalanced.test.ts':
    'The reference computes chi2, dof and maxRealDiff and then asserts `expect(true).toBe(true)`.  ' +
    'The port DECIDES: chi-squared below the p=0.001 Wilson-Hilferty critical value over cells with ' +
    'expected >= 5, and the pointwise sampler-vs-scorer difference below 1e-9.  p=0.001 rather than ' +
    'the conventional 0.05 because this cell runs on every `cargo test`, so a 5% false-alarm rate ' +
    'would make it flaky and the first response to a flaky gate is to weaken it; a sampler whose ' +
    'probabilities are WRONG exceeds the bound by orders of magnitude (MEASURED: chi2 = 2355 against ' +
    'a critical value of 75), so the power that matters is untouched.',

  // ── The three ported members of the five added 2026-12-06. ───────────────────────────────────
  // ⚠ These declarations are written AFTER the ports shipped, because the detector that should
  //   have demanded them was blind to this shape.  Said plainly rather than back-dated.
  '_stat_db_isolation_no_brlen.test.ts':
    'The reference runs a discrete-only chain (continuous movers zeroed), computes a flux-balance ' +
    'deviation over the lumped states and its closing comment says "report only"; its ONLY expect ' +
    'is `samples.length > 100`.  The port DECIDES the estate-standard flux bound `maxDev < 0.5` on ' +
    'the statistic `|ln(a/b)|`, together with the harness`s 30-count-per-state floor and a minimum ' +
    'qualifying-pair count.  The bound is only meaningful WITH that floor: `|ln(a/b)|` has sampling ' +
    'sd about 2/sqrt(a+b), so a correct chain assessed on thin pairs breaches 0.5 from the pair ' +
    'COUNT alone (MEASURED: 0.566 at 231 pairs).  This cell`s own doc states the decision too.',

  '_ultrastat_db_mixed_labeled.test.ts':
    'The reference runs the mixed move set and prints a PER-MOVE-TYPE flux breakdown; its only ' +
    'expect is `samples.length > 100`, and the breakdown is console.log only.  The port DECIDES ' +
    '`maxDev < 0.5` per move type plus a floor of at least two movers contributing, so a chain in ' +
    'which one mover never fires cannot pass by averaging.  ⚠ The per-move split is the point: the ' +
    'pooled figure flattens a MEASURED 150x spread (treeScale 0.0016 to pruneGraft 0.2534) into one ' +
    'number.  ⛔ Until 2026-12-06 this bound shipped with NO declaration anywhere.',

  '_ultrastat_db_multichain.test.ts':
    'The reference runs four independent seeds and prints a coefficient of variation across chains ' +
    'for each shared state; its only expect is `chains.length === seeds.length`, so the CV is never ' +
    'bounded.  The port DECIDES `CV < 0.25` over states common to all four chains, with a floor of ' +
    'at least five such states.  This is the one gate in the family that can catch a chain which is ' +
    'detailed-balanced but NOT MIXING — flux balance is a pairwise property and is satisfied by a ' +
    'chain that never leaves a basin.  MEASURED worst CV 0.1312 over 57 common states.  ' +
    '⛔ Until 2026-12-06 this bound shipped with NO declaration anywhere.',
};

/**
 * ★★ **The sentinel `ported` value for a suite that will NEVER be ported, because its SUBJECT is
 * omitted from the port by owner directive.**
 *
 * ⛔ D-A says there is no "drop it" option, and that stands: this is NOT a judgement made here.  It
 * records the ONE standing pre-existing exception — cap>2 dynfield — which `rust-endgame.md` §0
 * lists in its "Stays" table and reaffirms as the single exception to D-C.  A suite whose subject
 * does not exist in the port cannot be ported, and pretending otherwise would leave seven rows
 * permanently indistinguishable from owed work.
 */
export const DROPPED_BY_DIRECTIVE = 'DROPPED-BY-DIRECTIVE' as const;

/**
 * The suites carrying `ported: DROPPED_BY_DIRECTIVE`, each with the reason spelled out.
 *
 * ⛔ Guarded in BOTH directions by `stat-successor-register.test.ts`: an undeclared drop fails, and
 * a declared drop that someone later ports fails as STALE — so the excuse list cannot outlive its
 * reason, and a new drop is a visible edit to a reviewed file rather than a row slipped into the
 * data.  This mirrors `ts/unit-census.ts`'s `D13_DROPS`, which has carried the same shape since W12
 * began; the asymmetry between the two registers is what this closes.
 */
export const STAT_DROPS: Readonly<Record<string, string>> = {
  '_stat_db_dynfield_column_changing.test.ts':
    'cap>2 dynfield: the column-changing repair hook has NO Rust subject — only the MM kernel is ported (rust/src/models/dynfield.rs dynfield_mm_kernel); the term, its moves and the repair are absent and `--sample-dynfield` dies by name at bin/evolmoves/commands/mcmc.rs:210.',
  '_stat_dynfield_arch_split_merge_db.test.ts':
    'cap>2 dynfield: the Jain-Neal archetype split-merge operator has no Rust counterpart; the whole `--dynfield-*` family is omitted by directive.',
  '_stat_dynfield_field_rate_db.test.ts':
    'cap>2 dynfield: the per-cluster field-flip-rate Γ+I axis has no Rust counterpart; the whole `--dynfield-*` family is omitted by directive.',
  '_stat_dynfield_piarch_db.test.ts':
    'cap>2 dynfield: the tempered augmented-Dirichlet archetype-stationary block Gibbs has no Rust counterpart; the whole `--dynfield-*` family is omitted by directive.',
  '_stat_dynfield_rhochain_db.test.ts':
    'cap>2 dynfield: the per-archetype chain-rate Gibbs has no Rust counterpart; the whole `--dynfield-*` family is omitted by directive.',
  '_stat_dynfield_sbc.test.ts':
    'cap>2 dynfield: a generative SBC over dynfield parameters that do not exist in the port; the whole `--dynfield-*` family is omitted by directive.',
  '_stat_dynfield_site_rate_db.test.ts':
    'cap>2 dynfield: the per-site substitution-rate Γ+I axis has no Rust counterpart; the whole `--dynfield-*` family is omitted by directive.',
};

export const STAT_STATED_COUNTS = {
  /** Every `_stat_`/`_ultrastat_` suite. */
  suites: 114,
  /** …of those, the ones with a Rust home already built. */
  ported: 80,
  /**
   * ★★ **THE PROVENANCE SPLIT of the ported rows — what the port did with the reference's fixture
   * and where its bound came from.**
   *
   * ⛔ These are the numbers an audit (2026-12-06) produced after Ian asked whether fixtures and
   * thresholds had been invented throughout.  They are stated as CHECKED LITERALS, re-derived
   * exactly by the census, precisely because the answer is uncomfortable and a derived constant
   * would always agree with itself:
   *
   *   fixture   transcribed 17 · adapted 27 · authored 26
   *   threshold inherited   11 · derived 37 · chosen   21 · n/a 1
   *
   * ⚠ Read these as a BURN-DOWN, not a scoreboard.  `authored` is legitimate where the reference's
   * fixture cannot exercise the Rust path (several are, and say so); `chosen` is legitimate where
   * the reference asserts nothing.  What the audit found, and what these numbers now make visible,
   * is that the estate had been doing both by DEFAULT and recording neither.  The target is to move
   * `chosen` toward `derived` by measuring a baseline and a perturbation for each.
   */
  fixtureTranscribed: 27,
  fixtureAdapted: 27,
  fixtureAuthored: 26,
  thresholdInherited: 14,
  thresholdDerived: 44,
  thresholdChosen: 21,
  thresholdNotApplicable: 1,
  /**
   * …the ones that will never have one, by the standing dynfield directive.
   *
   * ⛔ Read `suites − ported − droppedByDirective` as the OWED figure (114 − 70 − 7 = **37**).
   * Before this field existed the seven sat as `ported: 'no'` and inflated the owed count by 11 %.
   */
  droppedByDirective: 7,
  /** …and the ones whose `blockers` field says `nothing`. */
  /// ⚠ 53 → 77 on 2026-12-03 — +26, and NOT because any work was done here.
  /// W5-2 (the flux-state LUMPING) SHIPPED in Phase B increment 10, and 26 rows still named it as
  /// their only blocker.  A blocker nobody re-measures is how available work stays invisible: the
  /// "portable today" figure had been understating the ready queue by a third since that increment
  /// landed.  ⇒ re-derive this from the rows after ANY workstream completes, never inherit it.
  portableToday: 80,
  /**
   * …and the figure that actually describes the QUEUE: rows that are portable today AND still
   * owed (not ported, not dropped).
   *
   * ⛔ `portableToday` counts every row whose `blockers` says `nothing`, INCLUDING ones already
   * ported and the seven permanent drops — so it answers "is this row blocked?", never "what is
   * there to pick up?".  Reading it as a work queue overstates the queue by both populations at
   * once, which is how a register starts lying without any row being wrong.
   */
  portableAndOwed: 0,
} as const;

export const STAT_SUCCESSOR_REGISTER: readonly StatSuccessorRow[] = [
  {
    suite: '_stat_alignnodes_unbalanced.test.ts',
    subject: '`AlignNodes` Q-density self-consistency on a BALANCED (m=AC, x=AC) vs an UNBALANCED (m=ACGT, x=AC) 2-node fixture — sampler `ts/mcmc.ts:631`, companion density `ts/mcmc.ts:674` (`logAlignNodesProb`). Rust twins already exist: `align_nodes` `rust/src/engine/align/kernels.rs:654`, `log_align_nodes_prob` `rust/src/engine/align/kernels.rs:733`.',
    asserts: 'other',
    referenceTier: 'rust-already',
    reference: 'The sampler\'s OWN companion density function. 30 000 `AlignNodes` draws are bucketed by state path; `count/N` is compared to `exp(logAlignNodesProb(M, X, h, phi_mx, guidepair, Infinity, null, params))` for the same path, giving a chi-2 over cells with expected >= 5 plus `max |per-draw returned logProb - recomputed logProb|`. The sub-histories are produced by `DeleteBranch(M, X, h)` so both calls build matching PSWMs. NOTE: both figures are only `console.log`ged — the sole assertion is `expect(true).toBe(true)` (line 128).',
    successor: 'An `#[ignore]`d heavy lane beside the existing `align_nodes` cases — `rust/src/engine/align/kernels.rs` tests, or a new `rust/tests/stat_align_q_density.rs`. Drives `align_nodes` + `log_align_nodes_prob` over a `delete_branch` (`rust/src/engine/surgery.rs:32`) split of a `parse_tree_and_msa` history. The port must WRITE the chi-2 assertion the TS version never made; `engine-logsub-parity`\'s AlignNodes fwd/rev gates already pin both legs bit-identical, so the only new power here is the distributional one.',
    size: 'XS',
    blockers: 'nothing',
    ported: 'rust/src/engine/tests.rs::align_nodes_draws_from_the_density_it_reports,align_nodes_returns_the_density_that_scores_its_own_path',
    fixture: 'authored',
    threshold: 'chosen',
    provenanceWhy:
      "The REFERENCE ASSERTS NOTHING; the bound is decided here and recorded in WROTE_THE_MISSING_ASSERTION. Fixture authored. \u26a0 The port covers only the unbalanced case, not the reference's balanced/unbalanced contrast.",
  },
  {
    suite: '_stat_alignsubtree_always_accept.test.ts',
    subject: '`AlignSubtree`\'s stochastic proposal kernel in ISOLATION — `ts/mcmc.ts:2292` — with M-H disabled (`h = proposed` unconditionally, line 152, logHR forced to 0), driven by `SampleSubtree` `ts/mcmc.ts:41` at expansionProb 0.6, 100k iterations. Rust twin `align_subtree_move` `rust/src/engine/align/moves.rs:1227`.',
    asserts: 'other',
    referenceTier: 'ts-only',
    reference: 'TWO frozen Machine-Boss enumeration fixtures read off disk: `experiments/oracle/fixtures/cases/marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json` (`per_alignment[].log_p` normalised by its baked `log_z_exact` = the nu-singlet PROPOSAL law) and its `..._target.json` sibling (`log_z` = standard TKF92). Each is bucketed into lumped cells by `tokensToMultiLeafPartialOrder` + `multiLeafMatchKey` (`experiments/oracle/boss-dp.ts:374,395`) and compared to the chain\'s empirical distribution as two TVs, plus a top-2-cell ratio table. NOTE: only `console.log`ged — the sole assertion is `expect(true).toBe(true)` (line 220). ⛔⛔ MEASURED CORRECTION, 2026-12-09 (W5-55): the two files are ONE ORACLE. They hold the same 101 alignments with bit-identical log_p, the same log_z and the same log_z_exact, differing only in `name` and `oracle_version` (\'(tkf92-target-rebake)\'); TV(target, proposal) = 1.8e-15. ⇒ the \'nu-singlet PROPOSAL vs standard-TKF92 TARGET\' description in this field is WRONG, and the three-way interpretation it supports is unavailable from the committed corpus. ⚠ NARROWED 2026-12-09 by further measurement — the two presets do NOT coincide; the base file was simply never a nu-singlet enumeration. (a) W5-45 established that the base file\'s log_z_exact -9.619516084976244 IS the STANDARD-TKF92 partition function: the engine, which computes standard TKF92, enumerates to it (Aitken residual 7.055e-7). (b) The nu-singlet value is -10.006333, a DIFFERENT number, and it exists ONLY as a hardcoded constant at _stat_makeTKFLogLikelihood_vs_boss.test.ts:137 — grep finds no log_z_proposal field in any committed fixture. ⇒ the base file holds standard TKF92, the _target re-bake reproduced it because it was already the target, and the mislabel is in the SUITE HEADERS and this register\'s prose, not in the data. Four suites were written around a discrimination the corpus has never supported. The coincidence is pinned by `state_lumping.rs::the_single_branch_gibbs_chain_matches_the_exactly_enumerated_posterior`, so a re-bake that separates them fails that cell and re-opens the reading.',
    successor: 'Needs W5-2 AND a proposal/accept SPLIT in Rust. `align_subtree_move` performs the accept internally (`accepted = accept_draw < log_hr && respects_length_cap(...)`, ~`rust/src/engine/align/moves.rs:1400`) and applies it to `&mut History`, so "force logHR = 0" is not expressible against the shipped move — it needs an `always_accept` escape or a separated propose step. (The TS kernel/runner split is what makes this cheap in TS: `AlignSubtree` RETURNS `[proposed, logHR]` and the runner accepts.) Then an `#[ignore]`d `rust/tests/stat_alignsubtree.rs`.',
    size: 'L',
    blockers: 'a Rust proposal/accept split in `align_subtree_move` (the suite scores the PROPOSAL without its accept). ✔ 2026-12-09 the token half is CLOSED: W5-52 ported `parse_column_token` / `tokens_to_multi_leaf_partial_order` / `multi_leaf_match_key` into `rust/src/analysis/state_lumping.rs`, so only the propose seam remains — and that seam is SHARED with four other rows, so it is one design, not five.',
    ported: 'no',
  },
  {
    suite: '_stat_alignsubtree_bias_quick_chain.test.ts',
    subject: '`AlignSubtree` (`ts/mcmc.ts:2292`) under the NORMAL M-H accept on a hand-written BIMODAL 3-leaf direct-repeat pair of states S1/S3, 20 000 iterations, expansionProb 0.5. Rust twin `align_subtree_move` `rust/src/engine/align/moves.rs:1227`.',
    asserts: 'other',
    referenceTier: 'rust-already',
    reference: 'The TARGET itself, not a fixture: `makeTKFLogLikelihood` (`ts/mcmc.ts:1224` -> `makeTargetLogLikelihood`) evaluated at the two hand-built histories gives `target_ratio = exp(logpi(S3) - logpi(S1))`, and the chain\'s `visitsS3/visitsS1` is divided by it to report `bias` (1.0 = converged). The fixture JSON is read ONLY for (insRate, delRate, r) and the four branch lengths — no oracle value is taken from it. NOTE: this suite has NO `expect` AT ALL; everything goes to `process.stderr`.',
    successor: 'An `#[ignore]`d `rust/tests/stat_alignsubtree.rs`. `align_subtree_move` already does its own accept, which is what this suite wants; the two states come from `parse_tree_and_msa` (`rust/src/io/mod.rs:283`) and the ratio from `engine_likelihood` (`rust/src/engine/target.rs:349`) + `engine_log_indel` (`rust/src/engine/indel.rs:117`). Its per-state key is the FINE local `historyKey` (per-branch pairwise pair list + per-node seqLen), NOT the boss lumping, so it is independent of W5-2. Port must add the bias assertion.',
    size: 'S',
    blockers: 'nothing',
    ported: 'rust/src/analysis/trace_diag.rs::align_subtree_apportions_mass_between_a_named_bimodal_pair',
    fixture: 'transcribed',
    threshold: 'derived',
    provenanceWhy:
      "The reference's OWN fixture, parameters, seed and two hand-written MSAs, transcribed verbatim " +
      "and PROVEN so: the hand-built S1/S3 HistoryData reproduce makeTKFLogLikelihood's " +
      "log pi(S3) - log pi(S1) = 7.358498686918754 exactly, and that difference is frozen in the cell as " +
      "the transcription pin.  The THRESHOLD is derived rather than chosen or inherited (there was " +
      "nothing to inherit — see WROTE_THE_MISSING_ASSERTION): the interval is the lugsail batch-means SE " +
      "measured from the chains themselves, and the power requirement is ln(5), the defect the reference " +
      "suite names.  Two deviations from the reference, each deliberate and stated in the cell: a 50 000 " +
      "burn-in (the run STARTS at S1, so without one the opening visits bias n1 in the direction of the " +
      "defect under test) and three pooled seeds instead of one (MEASURED necessary — the baseline and " +
      "perturbed single-seed distributions overlap).",  },
  {
    suite: '_stat_alignsubtree_db_visit_ratio.test.ts',
    subject: '`AlignSubtree` DB-correctness at `bandWidth = 50` on the bimodal `marginal_3leaf_..._0101v01v01` fixture, 200 000 iterations after 2000 burn-in (`ts/mcmc.ts:2292`); the suite header names it as the guard for commit 7a6db4d (AS split-align passing peel-time phi_ln). Rust twin `align_subtree_move` `rust/src/engine/align/moves.rs:1227`.',
    asserts: 'flux-balance',
    referenceTier: 'rust-already',
    reference: 'The target density, used as a per-state logpi cache: `makeTKFLogLikelihood` (`ts/mcmc.ts:1224`). `visitRatioIntervals` (`ts/__tests__/__test_helpers__/visit-ratio.ts:15`) then checks `log(n_s/n_ref) - (logpi_s - logpi_ref)` for the top-20 pilot-selected states against SIMULTANEOUS Bonferroni intervals (z = 3.023341439739154) whose SE is each ratio\'s OWN lugsail batch-means variance (`lugsailBatchMeansVariance`, `ts/diagnostics.ts:563`). Assertions: `rows.length === 19` and `violations.length === 0` (no CI excludes 0). This is a stationary-RATIO check, not pairwise `N(i->j) ~ N(j->i)` flux, although the repo files it in the DB tier.',
    successor: 'An `#[ignore]`d `rust/tests/stat_alignsubtree.rs` plus a `visit_ratio_intervals` helper in `rust/src/analysis/trace_diag.rs` — the heavy statistic is ALREADY there: `lugsail_batch_means_variance` at `rust/src/analysis/trace_diag.rs:155`, currently a private `fn` that needs `pub(crate)`. Uses the FINE local `historyKey` lumping, so NOT W5-2.',
    size: 'M',
    blockers: 'nothing (one visibility widening: `lugsail_batch_means_variance` -> `pub(crate)`)',
    ported: 'rust/src/analysis/trace_diag.rs::align_subtree_occupancy_matches_the_target_ratios,visit_ratio_intervals',
    fixture: 'transcribed',
    threshold: 'inherited',
    provenanceWhy:
      "The reference's OWN parameters, read off the committed oracle JSON, with its iteration count, burn-in, thinning, envelope and its simultaneous Z = 3.023341. The cell records that an invented fixture made the chain too dispersed to pilot (318 distinct states against 172, only 13 of the required 20 clearing the threshold).",
  },
  {
    suite: '_stat_alignsubtree_envelope_consistency.test.ts',
    subject: 'The envelope code path `runMCMC -> tryAlignSubtree -> AlignNodes -> MakeEnvelope -> AlignmentBandedEnvelope` at `bandWidth: 4` vs `bandWidth: Infinity` on a length-8 3-leaf binary fixture. The jest file is a SHELL-OUT wrapper (`execFileSync(\'npx\', [\'tsx\', ...])`); the computation is `ts/experiments/stat-alignsubtree-envelope-consistency.ts`, over `runMCMC` `ts/mcmc-runner.ts:3846`. Rust: `run_mcmc_native` + `rust/src/kernels/envelope.rs`.',
    asserts: 'invariance',
    referenceTier: 'ts-only',
    reference: 'NO external oracle — the K=Infinity chain IS the reference. Two AlignSubtree-only `runMCMC` chains (seeds 20260524 and 20260525) are lumped by `multiLeafMatchKey` over `BuildMSA` and compared as `tvConditional = TV(pi_4, pi_inf | reachable_{K=4})`, with `tvFull` and the truncation mass reported alongside. Assertion: `result.tvConditional < 0.15` (jest wrapper line 79).',
    successor: 'Needs W5-2\'s `multiLeafMatchKey` plus `build_msa` (`rust/src/engine/history.rs:328`); then an `#[ignore]`d `rust/tests/stat_envelope_consistency.rs` driving `run_mcmc_native` twice with `band_width` 4 and Infinity and only `w_align_subtree` nonzero. NOTE the port TARGET is the EXPERIMENT SCRIPT, not the jest file — the jest file contains no chain code at all. Only the lumping is TS-side; the comparison is engine-vs-engine, so this is the cheapest of the four boss-lumped suites.',
    size: 'M',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/analysis/state_lumping.rs::a_binding_band_truncates_the_support_without_distorting_it',
    fixture: 'transcribed',
    threshold: 'derived',
    provenanceWhy:
      'Fixture TRANSCRIBED from the EXPERIMENT SCRIPT (ts/experiments/stat-alignsubtree-envelope-consistency.ts) — the jest file is an execFileSync wrapper with no chain code: the length-8 3-leaf binary fixture ((A:0.25,B:0.55)P:0.12,C:0.80)R; with A=01101001 B=01100110 C=10010011, lambda .08 / mu .11 / r .37, off-diagonal rate 1/k, 100 000 iterations, burn 5000, thin 10, seeds 20260524/20260525, subtreeExpansionProb 0.6, alignSubtree only, and the reference\'s own lumping (alignment_key IS the port of historyToKey o multiLeafMatchKey). ★ THE REFERENCE WAS RUN FIRST and PASSES (760 s), and the port reproduces all three of its statistics: tvConditional 0.0876 vs 0.08827, tvFull 0.1013 vs 0.10284, truncation 0.0634 vs 0.06263, cellsInf 786 vs 789, cellsK 730 vs 738 — and the top-cell probabilities and their rank order match (pi_inf 0.6715 vs 0.6711).  ⚠ NOT bit-identical: same law, different realisation. ⛔⛔ THRESHOLD **NOT** INHERITED, and the reason is measured: the reference\'s 0.15 is a bound on NOISE, not on distortion.  With 9500 samples over ~730 lumped cells the expected TV from pure sampling error is ~0.09 and the clean value is 0.0876 — the statistic IS its own noise floor, which is why the reference names its assertion \'tvConditional is within MC noise after MH\'.  ⇒ this cell MEASURES the floor (a third chain at the same band, different seed: 0.0551) and asserts the RATIO (the W5-38 construction), plus a DENSE-support variant restricted to cells with >= 30 counts in both chains (the flux family\'s min_pairs discipline). ⚠⚠ FOUR PERTURBATIONS MEASURED NOT TO BITE, declared in the module with the mechanism for each: the reverse density at band inf (1.577 vs a clean 1.591 — the reverse path was just sampled INSIDE the band so the guard never fires); the reverse scored against the forward\'s guide (dense 1.071); the forward band 2x the reverse (1.622 — a proposal the reverse cannot score is REJECTED, and rejection preserves detailed balance); and the rewind Hastings biased 5 % (1.846 — it applies to BOTH chains so it cancels in a band-vs-full comparison).  ⇒ the ratio statistics are STABILITY checks, not power, and the module says so; do NOT tighten them, the bound is not what is blind. ★★ WHAT DOES HAVE POWER is the CROSS-TIER pin on the reference\'s own numbers, and the CELL COUNT is the member that sees a wrong band: widening 4 -> 6 moves tvConditional only 0.0876 -> 0.0907 (inside tolerance) but moves cellsK 730 -> 769.  ✔ PROVEN TO BITE: at band 6 the cell fails with \'cellsK = 769 but the TypeScript reference measured 738 (4.2 % off)\'. ✔ NON-VACUITY: the band must BIND (truncation 0.0634, asserted > 0.01 — otherwise the cell compares two unrestricted chains), both chains must accept, and both must reach > 20 lumped states. ⚠ Runs in 20 s against the reference\'s 760 s.',
  },
  {
    suite: '_stat_alignsubtree_hr_consistency.test.ts',
    subject: 'The logHR ASSEMBLY of `AlignSubtree` (`ts/mcmc.ts:2292`) against the `\\alignsubtree` spec, read through the exposed `AlignSubtreeBreakdown` (`ts/mcmc.ts:1657`). Start-histories come from `SimulateHistory` (`ts/simulator.ts:356`) over seeds 1..2000, filtered to non-empty internal sequences; >= 100 trials at `bandWidth: 12` on a 4-leaf DNA tree with large indel rates (0.5/0.7/0.5).',
    asserts: 'closed-form',
    referenceTier: 'mathematics',
    reference: 'An ALGEBRAIC re-assembly of the kernel\'s own breakdown fields (lines 41-53): `rewindLogHR + logSampledPathsProbRev_usingPostRebuild - logProbSampledPathsFwd + logTargetHistoryPrime - logTargetHistory`. Assertion: `|kernelLogHR - latexLogHR| < 1e-9` per trial (line 137), plus `trials.length > 5`. `deriveOldBuggyTSLogHR` (lines 55-63) only QUANTIFIES the historical pre-fix bug and gates nothing. Secondary printed diagnostics: how often `logP(psi|h\') > 0.1` (impossible for a conditional) vs `logP(post|h\') > 1e-6` (should be 0).',
    successor: 'BLOCKED on an engine surface. `align_subtree_move` (`rust/src/engine/align/moves.rs:1227`) returns only `(u8, f64, bool)` and computes then DISCARDS the five components internally; there is no Rust `AlignSubtreeBreakdown` anywhere (grepped). Needs that struct exposed, then an `#[ignore]`d `rust/tests/stat_alignsubtree.rs` driving `simulate_history` (`rust/src/analysis/simulator.rs:294`) for the start states. NOT W5-1: `simulate_history` is already in-crate and callable in-process, so no `evolmoves simulate` subcommand is required.',
    size: 'L',
    blockers: 'needs a Rust `AlignSubtreeBreakdown` exposed from `align_subtree_move` (the five logHR components)',
    ported: 'no',
  },
  {
    suite: '_stat_alignsubtree_mh_vs_exact.test.ts',
    subject: 'AlignSubtree-only `runMCMC` (`ts/mcmc-runner.ts:3846`) with the REAL M-H accept on the 3-leaf `01v10v1` fixture — 100k iterations, burn-in 5000, thinning 10, MT seed 20260524. The jest file is a SHELL-OUT wrapper; the chain lives in `ts/experiments/stat-alignsubtree-mh-vs-exact.ts`. STAT_TESTS.md calls it "the strongest single-fixture correctness check we have".',
    asserts: 'exact-enumeration',
    referenceTier: 'ts-only',
    reference: 'The FROZEN Machine-Boss EXACT alignment posterior `experiments/oracle/fixtures/cases/marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json`: `per_alignment[].log_p` logSumExp-summed per lumped cell and normalised by the file\'s baked `log_z`. The file is generated OFFLINE by `experiments/oracle/_emit_marginal_3leaf.py` + Machine Boss (`experiments/oracle/regenerate.sh`), so the NUMBERS are neither TS nor Rust. Assertions: `tv < 0.10` and `maxDevOnReliable < 0.045`.',
    successor: '✔ SHIPPED 2026-12-09 as `rust/src/analysis/state_lumping.rs::mh_vs_exact_tests`, driving `run_mcmc_native` with only `w_align_subtree` nonzero and reading the committed fixture JSON via serde_json. ⛔ PLAN CORRECTION: it CANNOT live in `rust/tests/stat_mh_vs_exact.rs` as this row said — the lumping takes a `&History` and `History` is `pub(crate)`, so an integration test cannot build one. The reference VALUES needed no port (frozen, in-repo); the TS-only part was W5-52. Runs in 4.0 s against the reference\'s 396 s.',
    size: 'M',
    blockers: 'nothing — PORTED. ✔ 2026-12-09: W5-52 ported the TOKEN -> key direction into `rust/src/analysis/state_lumping.rs` (`TreeShape` / `count_leaves` / `find_top_colon` / `parse_child` / `parse_top_pair` / `parse_column_token` / `tokens_to_multi_leaf_partial_order` / `multi_leaf_match_key`), with the reference suite\'s 7-shape parser table and this fixture\'s 24 cells frozen cross-tier. ⚠ ONE porting hazard, not a blocker: the reference\'s `tv < 0.10` / `maxDevOnReliable < 0.045` were measured on a chain driven through `runMCMC`, whose per-iteration selectMove draw shifts the rng trajectory. A port that drives `run_mcmc_native` inherits that draw and so reproduces the reference\'s construction; a port that calls `align_subtree_move` directly does NOT, and must re-derive both bounds rather than inherit them. ✔ The shipped cell drives `run_mcmc_native`, so the bounds ARE inherited on their own ground.',
    fixture: 'transcribed',
    threshold: 'inherited',
    provenanceWhy: 'The FIXTURE is transcribed whole: the committed oracle JSON supplies the sequences, params and tree; the start history was DUMPED FROM THE LIVE TypeScript `parseTreeAndMSA` (padded A=01 / B=10 / C=1-, `*` internal rows) rather than derived by hand; and the seed, chain length, burn-in, thinning, expansion probability and move set are the reference\'s. ⇒ the ground the reference measured `tv < 0.10` and `maxDevOnReliable < 0.045` on travels with them, which is the one condition under which `inherited` is legitimate. ⛔⛔ BUT MEASURED AND DECLARED IN THE CELL: the aggregate TV bound CANNOT FAIL on this fixture — tempering the accept to pi^1.5 and pi^3.0 leaves tv at 0.0575 / 0.0561 against a clean 0.0570 and a bound of 0.10, while the per-cell maxDev (0.0373 -> 0.0463 -> 0.0510) and the cell count (21 -> 22 -> 23) both bite. The reference\'s own per-cell gate is therefore the one with power, and the exact cross-tier cell-count pin is what this port ADDS.',
    ported: 'rust/src/analysis/state_lumping.rs::the_chain_matches_the_exactly_enumerated_alignment_posterior',
  },
  {
    suite: '_stat_atomic_alignnodes_gibbs.test.ts',
    subject: '`AlignNodes` as a single-branch GIBBS kernel (`ts/mcmc.ts:631`), composed BY HAND — `DeleteBranch` -> `AlignNodes` -> `StatePathToPairAlign` -> `AddBranch`, no M-H, 200 000 iterations over a uniformly picked branch of the 4-branch tree, never touching `AlignSubtree`. Rust twins all exist: `align_nodes` `rust/src/engine/align/kernels.rs:654`; `delete_branch` / `add_branch` / `state_path_to_pair_align` at `rust/src/engine/surgery.rs:32,108,11`.',
    asserts: 'other',
    referenceTier: 'ts-only',
    reference: 'The frozen nu-singlet PROPOSAL oracle `marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json` (`per_alignment[].log_p`, `log_z_exact`), bucketed by `tokensToMultiLeafPartialOrder` + `multiLeafMatchKey`; reports TV, the top-5 deviations and the top-2 cell ratio. NOTE: only `console.log`ged — the sole assertion is `expect(true).toBe(true)` (line 250, commented "diagnostic only"). ALSO: the header\'s second oracle, the TARGET distribution "computed in `_oracle_target_distribution.test.ts`", is never loaded by this file at all, so the header\'s three-way interpretation (chain ~ TARGET vs ~ PROPOSAL vs neither) cannot actually be read off a run. ⛔⛔ MEASURED CORRECTION, 2026-12-09 (W5-55): the two files are ONE ORACLE. They hold the same 101 alignments with bit-identical log_p, the same log_z and the same log_z_exact, differing only in `name` and `oracle_version` (\'(tkf92-target-rebake)\'); TV(target, proposal) = 1.8e-15. ⇒ the \'nu-singlet PROPOSAL vs standard-TKF92 TARGET\' description in this field is WRONG, and the three-way interpretation it supports is unavailable from the committed corpus. ⚠ NARROWED 2026-12-09 by further measurement — the two presets do NOT coincide; the base file was simply never a nu-singlet enumeration. (a) W5-45 established that the base file\'s log_z_exact -9.619516084976244 IS the STANDARD-TKF92 partition function: the engine, which computes standard TKF92, enumerates to it (Aitken residual 7.055e-7). (b) The nu-singlet value is -10.006333, a DIFFERENT number, and it exists ONLY as a hardcoded constant at _stat_makeTKFLogLikelihood_vs_boss.test.ts:137 — grep finds no log_z_proposal field in any committed fixture. ⇒ the base file holds standard TKF92, the _target re-bake reproduced it because it was already the target, and the mislabel is in the SUITE HEADERS and this register\'s prose, not in the data. Four suites were written around a discrimination the corpus has never supported. The coincidence is pinned by `state_lumping.rs::the_single_branch_gibbs_chain_matches_the_exactly_enumerated_posterior`, so a re-bake that separates them fails that cell and re-opens the reading. ⇒ loading it would not have helped either.',
    successor: '✔ SHIPPED 2026-12-09 as `rust/src/analysis/state_lumping.rs::atomic_alignnodes_gibbs_tests`, sharing `oracle_fixture_support` with W5-53/W5-54. Every engine piece was already Rust-side and `state_path_to_pair_align` takes just `&[u8]` (no pair-HMM object, unlike TS which constructs a `TKF92JointPairHMM`), so this was a harness port plus WRITING the assertion. ⛔ TWO PLAN CORRECTIONS: (a) it cannot live in `rust/tests/` — `delete_branch` / `add_branch` / `align_nodes` / `History` are all `pub(crate)`; (b) it is NOT `#[ignore]`d — at 2.4 s the tier census REFUSED a stat-tier declaration (below the 3 s fast-lane budget), so it runs per-PR.',
    size: 'M',
    blockers: 'nothing — PORTED. ✔ 2026-12-09: W5-52 ported the TOKEN -> key direction into `rust/src/analysis/state_lumping.rs` (`TreeShape` / `count_leaves` / `find_top_colon` / `parse_child` / `parse_top_pair` / `parse_column_token` / `tokens_to_multi_leaf_partial_order` / `multi_leaf_match_key`), with the reference suite\'s 7-shape parser table and this fixture\'s 24 cells frozen cross-tier.',
    fixture: 'transcribed',
    threshold: 'derived',
    provenanceWhy: 'FIXTURE transcribed whole (the committed oracle JSON + a start history dumped from the live TypeScript parseTreeAndMSA, shared with W5-53/W5-54); the chain settings (200k / burn 5000 / thin 10 / seed 20260522 / uniform branch pick / always accept) are the reference\'s. THRESHOLDS derived, because the reference asserts NOTHING (see WROTE_THE_MISSING_ASSERTION). Measured baseline over four seeds: tv 0.0536-0.0552 (sd ~0.0007), top-cell ratio relErr 0.0016-0.0070, cells 23-24 of 24. Perturbing the branch length inside align_nodes own transition matrix gives tv 0.1361 (ell x3) and 0.0939 with the support COLLAPSED to 8 cells (ell x0.2). ⇒ TV bound 0.07, cells floor 22, ratio bound 0.02. ⛔⛔ TWO MEASURED FINDINGS IN THE CELL: (1) the two committed oracles are ONE LAW - ..._01v10v1.json and ..._01v10v1_target.json hold the same 101 alignments with bit-identical log_p, same log_z and log_z_exact, differing only in name and oracle_version, TV 1.8e-15 - so the suite header\'s TARGET-vs-PROPOSAL three-way interpretation is EMPTY and the register\'s own prose describing them as different presets is wrong; it is PINNED so a genuine re-bake re-opens it. (2) The TOP-CELL RATIO, the only statistic with power in W5-54, is INERT here (0.0002 under a 5x wrong branch length) because this defect moves the top two cells TOGETHER where a tempering re-weights them against each other - TV and the SUPPORT SIZE are what bite. ⇒ the three oracle cells are complementary, not three spellings of one check.',
    ported: 'rust/src/analysis/state_lumping.rs::the_single_branch_gibbs_chain_matches_the_exactly_enumerated_posterior',
  },
  {
    suite: '_stat_bd_db.test.ts',
    subject: 'The crBD `(d, eps)` Metropolis slides — `DiversificationSlideOperator` (multiplicative on net diversification) and `TurnoverSlideOperator` (logit on turnover), from `birthDeathTerm` `ts/timetree/birth-death.ts:333` — on a FIXED 6-leaf timed tree, PRIOR-ONLY (empty history, no sequences, no likelihood). 200k iterations, burn 20k, thin 5. Rust: the `run_move` arms behind `w_bd_diversification_slide` / `w_bd_turnover_slide` (`rust/src/engine/timetree/state.rs:703,705`).',
    asserts: 'importance-sampling',
    referenceTier: 'rust-already',
    reference: 'Self-normalised importance sampling over the SAME density function the term uses: 400 000 draws of `d ~ Exp(1)` and `eps ~ Uniform(0,1)` from the priors, weighted by `exp(birthDeathLogDensity(internalAgesAsc, N, lambda, mu, 1, survival))` (`ts/timetree/birth-death.ts:101`) via `lambdaMuFromDiversificationTurnover`. The d-prior cancels against the proposal and the root-age prior is a tree-fixed constant, so the weight is the tree density alone. Assertions: `smMean(smD)`/`smMean(smE)` `toBeCloseTo(dmean/emean, 1)` and binned marginal TV `< 0.04` on d (24 bins over [0,4]) and eps (20 bins over [0,1]).',
    successor: 'An `#[ignore]`d `rust/tests/stat_treeprior_db.rs`. Reference already Rust-side: `birth_death_log_density` `rust/src/engine/timetree/densities.rs:362` + `lambda_mu_from_diversification_turnover` `:403`. NOTE the drive shape differs: TS cycles `ops[it % ops.length]` (systematic scan) calling `op.propose` directly, whereas the Rust arms live inside the `run_move` match, so the port drives `EngineState::step` with ONLY the two slide weights nonzero (random scan — same stationary law, DB holds for a random mixture of DB kernels) and reads `EngineState::log_prior_full` (`rust/src/engine/state.rs:1482`). New harness code: Exp/Uniform prior draws off `MersenneTwister` (`rust/src/numerics/rng.rs:29`), weighted mean, binned TV.',
    size: 'S',
    blockers: 'nothing',
    ported: 'rust/src/engine/timetree/densities.rs::the_crbd_slides_sample_their_own_posterior',
    fixture: 'adapted',
    threshold: 'chosen',
    provenanceWhy:
      "The reference bounds a BINNED TOTAL VARIATION; the port bounds fractions of the reference sd via `assert_recovers`, so no number was copied and none could be \u2014 the two statistics are not comparable. The house constants are CHOSEN, not derived, and that is stated here rather than implied by the shared helper. Fixture adapted: topology and prior hyperparameters largely kept, node ages and some rates re-picked for the Rust fixture. KNOWN DEBT: these bounds should be re-derived against a measured perturbation, as the two Holmes-Rubin cells were.",
  },
  {
    suite: '_stat_bd_sbc.test.ts',
    subject: 'The EQUILIBRATION of the crBD `(d, eps)` Metropolis slides (no closed-form conjugate, unlike the Yule\'s lambda-Gibbs — the header calls this the more discriminating of the two SBCs): 300 replicates, each a 9000-iteration chain (burn 3000, thin 6) against a fixed drawn tree, N = 5 tips; `birthDeathTerm` `ts/timetree/birth-death.ts:333`. Rust: the same two `run_move` slide arms.',
    asserts: 'sbc',
    referenceTier: 'ts-only',
    reference: 'The term\'s OWN exact joint `T ∝ exp(birthDeathTerm.logProb)`, from which the truth `(d0, eps0, tree0)` is drawn by self-normalised importance RESAMPLING — `drawTreePriorTruthSNIS` (`ts/__tests__/__test_helpers__/tree-prior-sbc.ts:98`), K = 50 000 proposals, a 2-component `{d, d/(1-eps)}` interval-width envelope, `caterpillarTree` (`:42`) materialising a History only for the resampled winner, and `logTimesDensity` = `birthDeathLogDensity(intervalAgesAsc(w,n), ...) + rootAgeLogPrior(rootAge, 1)`. Normalised ranks of d0/eps0 among each posterior chain are pooled into 4 bins and gated by `chiSquaredUniformity(histogramRanks(...))` (`ts/experiments/sbc.ts:813,797`) `< 16.27`; plus IS-health gates `essMed > 2000` and `essP05 > 400` (the header records that a single-rate envelope regression collapses these to 1074/53 and 311/18).',
    successor: 'Port the SNIS truth-draw harness (`drawTreePriorTruthSNIS`, `caterpillarTree`, `intervalAgesAsc`, `intervalTreeLen`, `snisResample` — ~150 lines of `tree-prior-sbc.ts`) plus `histogramRanks`/`chiSquaredUniformity` into Rust (a shared `rust/tests/common/` module, or `rust/src/analysis/sbc.rs` alongside `trace_diag.rs`), then an `#[ignore]`d `rust/tests/stat_treeprior_sbc.rs`. The density half is already Rust-side (`birth_death_log_density` `:362`, `root_age_log_prior` `rust/src/engine/timetree/densities.rs:211`). ★ It does NOT need W5-1 — see blockers.',
    size: 'M',
    blockers: 'nothing. ★ Explicitly NOT W5-1, despite being an SBC: both the suite header and `tree-prior-sbc.ts`\'s module header REFUTE a forward-simulator SBC for this family — the crown-conditioned density\'s times-normaliser `Z_times(theta)` is (d,eps)-dependent ("verified numerically"), so a naive `theta0 ~ hyperprior, tree0 ~ forward process` recipe would target the WRONG joint. The port is of the SNIS harness, not of a simulator.',
    ported:
      'rust/src/engine/timetree/densities.rs::the_crbd_slides_equilibrate_to_the_tree_prior_posterior',
    fixture: 'transcribed',
    threshold: 'inherited',
    provenanceWhy:
      'Fixture TRANSCRIBED: the reference\'s own constants (N=5 tips, d~Exp(1), eps~Uniform(0,1), rho=1, conditionOnSurvival, rootAgePriorRate=1, K=50 000 importance proposals, R=300 replicates, 4 bins, the 2-component {d, d/(1-eps)} envelope) and its own SNIS truth-draw, ported as stat_harness::draw_tree_prior_truth_snis. Threshold INHERITED for the headline (its chi2_{3,0.999} = 16.27 and its IS-health gates essMed>2000 / essP05>400, on its own fixture and statistic) and DERIVED for the one gate the reference does not have. ⚠⚠ THE CHAIN LENGTH AND THINNING ARE RAISED, and the raise is MEASURED: at the reference\'s ITERS=9000 / BURN=3000 / THIN=6 the thinned d series has a median ESS of 91 of 1000 draws — an integrated autocorrelation time of ~11 thinned steps — so its draws are nowhere near independent and the rank null does not hold.  ⛔ Thinning alone cannot fix it (ESS is a property of the CHAIN; thinning only shrinks n), so the chain is LENGTHENED to 60 000 / 10 000 / 50, which measures p05=492 median=679 of 1000.  That gate is NEW — the reference inherits THIN=6 with no such check — and it is the obligation carried over from doc/findings/sbc-alignsubtree-rank-zero-spike-2026-12-08.md. ★ A CONSTRUCTION DIFFERENCE that is an IMPROVEMENT: the reference starts its chain AT the truth; measured, run_mcmc_native RE-SEEDS (d,eps) from the hyperprior and the wire values do not survive.  For SBC that is better — a chain started at the truth makes (theta0, theta_1..theta_S) a stationary MARKOV sequence, reversible but NOT exchangeable, which is exactly the coupling behind the alignSubtree rank-0 spike. ✔ CLEAN: chi2(d)=1.12, chi2(eps)=4.19 against 16.27; bins d=[68,78,74,80] eps=[76,89,69,66] against an expected 75; IS ess median 4202 / p05 928.  ✔ PROVEN TO BITE: deleting the diversification slide\'s Jacobian ln(d\')-ln(d) gives chi2(d)=214.32 and chi2(eps)=147.17 with a monotone SLOPE d=[14,36,71,179]. ★ AND A NON-VACUITY ASSERTION THE BUILD ITSELF FORCED: with bd_slide_sigma left at serde\'s 0.0 both slides are exact NO-OPS that report 9000 proposed / 9000 ACCEPTED and exit 0 while the chain never leaves its seed — so the acceptance rate is bounded ABOVE as well as below (100 % is the tell), and a per-chain distinct-value floor is asserted.',
  },
  {
    suite: '_stat_bdmm_db.test.ts',
    subject: 'TWO describes. (1) BDMM\'s four slides — per-type multiplicative R_e, multiplicative shared delta, logit shared s, per-entry multiplicative migration — from `bdmmTerm` `ts/timetree/bdmm.ts:1223`, on a fixed dated 2-type 6-leaf tree with ASYMMETRIC migration (a symmetric fixture cannot catch a transpose error), 320k iterations. (2) the sampled origin-frequency pi Dirichlet slide on a leaf-type-asymmetric fixture (5x t0, 1x t1) with a small migration prior, 360k iterations. Rust: `w_bdmm_re_slide` / `w_bdmm_mig_slide` (`rust/src/engine/timetree/state.rs:949,955`) and `w_bdmm_origin_freq_slide` (`:2119`).',
    asserts: 'importance-sampling',
    referenceTier: 'rust-already',
    reference: 'Self-normalised IS over the SAME density: 300 000 prior draws (R_e LogNormal via Box-Muller, delta ~ Exp, s ~ Uniform, m_ij ~ Exp, pi ~ Dir(1,1)) weighted by `exp(bdmmLogDensity(tree, nodeTimes, typeOf, K, lambda, mu, psi, mig, rho, cond, pi, subSteps))` (`ts/timetree/bdmm.ts:368`), with a COARSE RK4 grid (subSteps 200 / 80) deliberately shared by sampler and reference. The header states the dependency plainly: "DB-exact since they share the density code". Assertions: IS `ess > 0.05*N` (describe 1) and `> 0.03*N` (describe 2); 6 posterior means `toBeCloseTo`; 6 binned marginal TVs `< 0.05`; plus `|refPi0 - 0.5| > 0.02` (the pi posterior must be genuinely NON-uniform, else the slide gate would be vacuous) and the pi_0 marginal TV `< 0.05`.',
    successor: 'An `#[ignore]`d `rust/tests/stat_treeprior_db.rs`, same `EngineState::step`-with-selected-weights shape as `_stat_bd_db`. Reference already Rust-side: `bdmm_log_density_skyline` `rust/src/engine/timetree/densities.rs:1664` + `bdmm_esystem_skyline` `:1390` + `bdmm_flow_branch` `:1486`. CAVEAT: Rust carries ONLY the skyline form (`grep` finds no `bdmm_log_density`), so the port calls it with single-interval vectors — CLAUDE.md records TS L=1 as Object.is-identical to the constant `bdmmLogDensity`, so that is a reduction, not a re-baseline. Also needs the leaf type map, which TS supplies through `history.leafAnnotations[\'phylogeography.deme\']`. Two describes ⇒ two cases.',
    size: 'M',
    blockers: 'nothing',
    ported:
      'rust/src/engine/timetree/densities.rs::the_bdmm_slides_sample_their_own_posterior',
    fixture: 'adapted',
    threshold: 'chosen',
    provenanceWhy:
      "The reference bounds a BINNED TOTAL VARIATION; the port bounds fractions of the reference sd via `assert_recovers`, so no number was copied and none could be \u2014 the two statistics are not comparable. The house constants are CHOSEN, not derived, and that is stated here rather than implied by the shared helper. Fixture adapted: topology and prior hyperparameters largely kept, node ages and some rates re-picked for the Rust fixture. KNOWN DEBT: these bounds should be re-derived against a measured perturbation, as the two Holmes-Rubin cells were.",
  },
  {
    suite: '_stat_bdsir_db.test.ts',
    subject: 'The BDSIR `(R_0, delta, s)` slides with N FIXED (the weakly identified parameter, sampled only opt-in), from `bdsirTerm` `ts/timetree/bdsir.ts:302`, on a fixed dated 6-leaf tree (rootAge 1.2, all tips serial under rho = 0), L = 3 equidistant intervals, subSteps 200, 240k iterations. The header scopes the new DB surface precisely: "only the deterministic (R_0,delta,s,N)->lambda SIR map; the density itself is the validated BDSKY one". Rust: `w_bdsir_r0_slide` / `w_bdsir_delta_slide` / `w_bdsir_s_slide` (`rust/src/engine/timetree/state.rs:822`, `:2063`).',
    asserts: 'importance-sampling',
    referenceTier: 'rust-already',
    reference: 'Self-normalised IS over the SAME density: 300 000 prior draws (`R_0 = exp(log2 + 0.5*N(0,1))` via a local Box-Muller `gauss`, `delta ~ Exp(1)`, `s ~ Uniform(0,1)`) weighted by `exp(bdsirLogDensity(R0, delta, s, N, 1, ct, internalAgesAsc, serialTipAges, nExtant, rho, cond, subSteps))` (`ts/timetree/bdsir.ts:125`), with `bdskyTreeStats` + `equidistantChangeTimes` supplying the tree statistics. Assertions: 3 posterior means `toBeCloseTo(wmean, 1)` and 3 binned marginal TVs `< 0.05` (R_0 over [0,6]/24 bins, delta [0,5]/25, s [0,1]/20). NOTE: no IS-`ess` health gate here, unlike its `_stat_bdmm_db` sibling.',
    successor: 'An `#[ignore]`d `rust/tests/stat_treeprior_db.rs`, same shape as `_stat_bd_db`. The ENTIRE reference is already Rust-side: `bdsir_log_density` `rust/src/engine/timetree/densities.rs:1171`, `bdsir_rates` `:1152`, `sir_susceptible_vector` `:1094`, `bdsky_tree_stats` `:1062`, `equidistant_change_times` `:845`. Only the harness is new (Box-Muller, weighted mean, binned TV) and it is shared with the other three tree-prior rows.',
    size: 'S',
    blockers: 'nothing',
    ported: 'rust/src/engine/timetree/densities.rs::the_bdsir_slides_sample_their_own_posterior',
    fixture: 'adapted',
    threshold: 'chosen',
    provenanceWhy:
      "The reference bounds a BINNED TOTAL VARIATION; the port bounds fractions of the reference sd via `assert_recovers`, so no number was copied and none could be \u2014 the two statistics are not comparable. The house constants are CHOSEN, not derived, and that is stated here rather than implied by the shared helper. Fixture adapted: topology and prior hyperparameters largely kept, node ages and some rates re-picked for the Rust fixture. KNOWN DEBT: these bounds should be re-derived against a measured perturbation, as the two Holmes-Rubin cells were.",
  },
  {
    suite: '_stat_bdsky_db.test.ts',
    subject: 'the three BDSKY Metropolis slides (per-interval multiplicative R_e, multiplicative δ, logit s) of `bdskyTerm` — ts/timetree/bdsky.ts:469, density `bdskyLogDensity` ts/timetree/bdsky.ts:165',
    asserts: 'importance-sampling',
    referenceTier: 'rust-already',
    reference: 'self-normalised importance sampling: draw (R_e[2], δ, s) from the PRIORS (LogNormal / Exp / Uniform) and weight by `exp(bdskyLogDensity(...))` on the FIXED 6-leaf dated tree; compare 4 weighted means + 4 binned marginal TVs (<0.05). The reference calls the SAME density the chain scores — it is not an independent implementation, only an independent SAMPLING mechanism.',
    successor: 'an #[ignore]d heavy lane in-crate (rust/src/engine/tests.rs style): `bdsky_log_density` is rust/src/engine/timetree/densities.rs:955, `bdsky_tree_stats` :1062, `equidistant_change_times` :845, `lambda_mu_psi_from_re_delta_s` :826; the Bdsky prior assembly (density + rePrior + Exp(δ) + rootAgePrior) is rust/src/engine/timetree/dispatch.rs:160-172; the three slides are term-op codes 35/36/37 (rust/src/engine/state.rs:4439, all in GUARDED_SLIDE_CODES).',
    size: 'S',
    blockers: 'nothing — but it is the FIRST of its kind, so it must create the shared stat harness (prior-draw helpers: Box-Muller gauss, Exp inverse-CDF; a weighted-marginal-TV helper). Two adaptations: (a) the TS suite scores an EMPTY history (`emptyHistory()`, no seqs, no branchLength) which `EngineState` cannot hold ⇒ use a 1-column fixture with `beta_power = 0` (`temper(0, ll) == 0.0` exactly, rust/src/engine/adapt.rs:300) and every node-time/clock move weight 0 so the tree stays fixed and the constant indel/bl prior terms cancel in the accept ratio; (b) the root-age prior that the Rust arm adds and the TS IS reference omits is a CONSTANT under a fixed tree, so it cancels on both legs.',
    ported: 'rust/src/engine/timetree/densities.rs::the_bdsky_slides_sample_their_own_posterior',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "Re-done 2026-12-06. The first port ran L = 1 where the reference runs L = 2 \u2014 a COVERAGE LOSS, not a simplification: at L = 1 the piecewise-constant R_e vector collapses to a scalar, so the one thing BDSKY adds over FBD went untested while the cell read as a BDSKY gate. Now L = 2 with the reference's prior hyperparameters (RE_LM 0, RE_LS 1, DELTA_RATE 1, conditioned), equidistant change times re-derived from the root age on both arms, and an assertion that BOTH intervals carry tree events so neither R_e is unidentified. Fixture still adapted (the node ages are the Rust fixture's). Threshold now DERIVED, not chosen: baseline 0.033*sd against a measured chain-only perturbation (the R_e slide's multiplicative Jacobian dropped) at 0.559*sd, so the 0.15 bound sits between them.",
  },
  {
    suite: '_stat_branch_site_omega_db.test.ts',
    subject: '`branchSiteOmegaPrior` — ts/substmodels/branch-site-omega.ts:484. Gate A: the (z, p) augmented Gibbs pair (`branchSite.reassignGibbs` + `branchSite.weightGibbs`). Gate B: the two ω slides (`omega0Slide`/`omega2Slide`).',
    asserts: 'closed-form',
    referenceTier: 'mathematics',
    reference: 'Gate A: the CLOSED-FORM 4×4 class-pair posterior `P(z0=a,z1=b) ∝ E_p[p_a p_b]·f_0(a)·f_1(b)` with `E_p[p_a p_b] = (δ+1[a=b])δ/(Gδ(Gδ+1))` under p~Dir(δ·1_4) and `f_h(k) = exp(ColumnLogProb(col_h | branchMaskedPrefels(gridQ, SITE_CLASS_OF[k](fg))))`; TV<0.02 over all 16 cells. Gate B: a 21×21 grid of `logLik(i,j) + logGammaDensity(ω0)+logGammaDensity(ω2)` over (ω0∈[0.02,4], ω2∈[1,4]), its normalised mean/sd/correlation as the reference, and a BILINEAR INTERPOLANT of that grid as the SUBSTITUTE TARGET the two slides are driven against.',
    successor: 'in-crate #[ignore]d lane. Per-class per-column f_h = `branch_site_build_class_params` (rust/src/engine/submodels/site_classes.rs:176, the Route-A branch-masked merge, incl. the error-prone class-2b-background cell pinned at config.rs:1028 `site_class_gridq`) + `column_log_prob_probspace`; the sweep is `branch_site_reassign_sweep` (site_classes.rs:316), the weight Gibbs + ω slides are term-op codes 71/72/73/74 (rust/src/engine/state.rs:3454 and :3474); `build_gy94_rate_matrix` is rust/src/models/codon.rs:170; the whole-history value gate `branch_site_omega_logsub_from_data` (site_classes.rs:263) is `pub` but gives only the SUM, not per-column per-class values.',
    size: 'M',
    blockers: 'Gate A: nothing. Gate B is blocked on the TARGET-INJECTION decision (see notes): it drives the production ω slides against a bilinear INTERPOLANT, and Rust\'s slides are arms of `run_move` that accept against the engine\'s own `cur_ll`/`log_prior_full` with no injection point. Either expose a test-only target seam, or re-point Gate B at the engine\'s real target (which changes the gate\'s question from \'matches the grid\' to \'matches an on-the-fly grid\'), or re-implement the 2-line multiplicative log-slide in the test (vacuity hazard: it then exercises no production code).',
    ported: 'no',
  },
  {
    suite: '_stat_branch_site_omega_sbc.test.ts',
    subject: 'the full branch-site param-resampling move set (reassign Gibbs + conjugate weight Gibbs + ω0/ω2 RW slides) of `branchSiteOmegaPrior` (ts/substmodels/branch-site-omega.ts:484) driven through `runMCMC` (ts/mcmc-runner.ts) with every core move weight 0',
    asserts: 'sbc',
    referenceTier: 'mathematics',
    reference: 'rank uniformity: 30 replicates × 6 params (ω0, ω2, w0..w3); the normalised rank of each drawn TRUTH among its posterior draws must pool to Uniform[0,1], asserted as χ² over K=4 bins < χ²_{3,0.999} = 16.3. The truth is drawn from the prior (ω0~Gamma(2,2), ω2~Gamma(2,2) truncated to [1,∞), w~Dir(1·1_4)) and the DATA is made by a forward simulator written INLINE in the suite (lines 94-127): per column draw z_c~Cat(w*), then propagate a root codon through `preorder` with `gridQ[SITE_CLASS_OF[z](fg)(bk)].exp(bl)` row-sampling.',
    successor: 'in-crate #[ignore]d heavy lane; the chain side is already expressible (branch-site resident + term-op codes 71-74 at nonzero weight, every core move weight 0 — the `native-cli-zero-move-weight` precedent), `sample_dirichlet` is rust/src/kernels/block_gibbs.rs:85.',
    size: 'L',
    blockers:
      'ONE piece, NARROWED 2026-12-09 from two.  ⚠ A STALE-BLOCKER CORRECTION, 2026-12-09: this row previously named W5-2 (and in some cases asserted that a grep for the lumping returns NOTHING).  ✔ MEASURED: topology_key / alignment_key / state_key are at rust/src/analysis/state_lumping.rs:55/118/151 and were USED by W5-50; the SBC harness (draw_tree_prior_truth_snis, snis_resample, normalised_rank, histogram_ranks, chi_squared_uniformity, caterpillar_tree) is in rust/src/stat_harness.rs; simulate_history is at analysis/simulator.rs:294.  ⇒ that clause is dead.  ⇒ the SBC RANK HARNESS half of this blocker is DEAD (histogram_ranks / chi_squared_uniformity exist at stat_harness.rs:1095/1105).  WHAT REMAINS IS REAL: a FIXED-ALIGNMENT SUBSTITUTION-ONLY forward column simulator with per-site class dispatch over branch-masked generators.  ⛔ W5-1 does NOT supply it: simulate_history is the TKF92 JOINT simulator (root length from the equilibrium length law, then indel paths per branch), so it cannot produce the gapless L=24-column per-class codon fixture this SBC needs.',
    ported: 'no',
  },
  {
    suite: '_stat_calibration_recovery.test.ts',
    subject: '`nodeAgeCalibrationTerm` (ts/timetree/calibration.ts:117) + the Mode-2 node-time moves of `timeTreeMovesTerm` (ts/timetree/moves.ts), under `constantCoalescentTermFixedNe` with betaPower=0',
    asserts: 'recovery',
    referenceTier: 'mathematics',
    reference: 'TWO references in one test. (1) CORRECTED (Heled-Drummond on): the closed-form lognormal(0,0.5) mean `e^{σ²/2}`=1.1331, variance `(e^{σ²}−1)e^{σ²}`, and the three quartiles `exp(σ z_p)` — pure mathematics. (2) NAIVE (correction off): a 1-D Riemann quadrature (dt=0.002, tMax=40) of the PRODUCT density `exp(calibrationLogDensity(t) + coalescentRootAgeMarginalLogDensity(3, Ne, t))`, plus a non-vacuity assertion that the product mean differs from the lognormal mean by >0.1 (so the correction is doing real work).',
    successor: 'in-crate #[ignore]d lane driving `EngineState::step()` with `beta_power = 0` and only the dated node-time move weights nonzero, reading the root age off `mode2.node_times` each iteration. Both reference densities are ALREADY Rust: `calibration_log_density` rust/src/engine/timetree/state.rs:279, `coalescent_root_age_marginal_log_density` :356 (and the non-root `coalescent_monophyletic_clade_age_marginal_log_density` :411); the correction toggle is the per-spec `hd_correction` flag consumed at rust/src/engine/timetree/dispatch.rs:942-971, so BOTH arms of the test are expressible today.',
    size: 'S',
    blockers: 'nothing. One adaptation: the TS suite reads `current.branchLength.get(bkCR)` through an `onIterStart` callback; the Rust lane reads `self.mode2.node_times` directly between `step()` calls (no hook needed).',
    ported:
      'rust/src/engine/timetree/state.rs::the_corrected_calibration_recovers_its_own_lognormal,the_naive_calibration_recovers_the_double_counted_product',
    fixture: 'adapted',
    threshold: 'chosen',
    provenanceWhy:
      "The reference bounds a BINNED TOTAL VARIATION; the port bounds fractions of the reference sd via `assert_recovers`, so no number was copied and none could be \u2014 the two statistics are not comparable. The house constants are CHOSEN, not derived, and that is stated here rather than implied by the shared helper. Fixture adapted: topology and prior hyperparameters largely kept, node ages and some rates re-picked for the Rust fixture. KNOWN DEBT: these bounds should be re-derived against a measured perturbation, as the two Holmes-Rubin cells were.",
  },
  {
    suite: '_stat_cat_db.test.ts',
    subject: 'the CAT DP-mixture sampler — `catPoissonPrior` ts/cluster/cat.ts:210, i.e. `cat.reassignGibbs` (Neal Algorithm-8, singleton-reuse) + `cat.profileSlide` (per-class Dirichlet-RW MH), with α held fixed',
    asserts: 'importance-sampling',
    referenceTier: 'mathematics',
    reference: 'the EXACT 2-outcome DP partition posterior `P(same) = E[f0·f1] / (E[f0·f1] + α·E[f0]·E[f1])` — closed form in the CRP factor (for two items P(same):P(diff) = 1:α, the Ewens factor cancels), with the three G_0 base-measure integrals estimated by a 120k-draw Monte-Carlo average over π ~ Dir(1,1,1,1) of `exp(ColumnLogProb(col | buildF81PoissonQ(π)))`. Assertions: the reference is interior (0.05 < P(same) < 0.95) and |sampler − reference| < 0.035.',
    successor: 'in-crate #[ignore]d lane: `cat_reassign_sweep` rust/src/engine/submodels/cat.rs:506, `cat_log_sub_h` :54, `cat_log_prior` :305, `crp_log_density` :39, the F81/Poisson generator `build_cat_class_q(pi, None, normalize)` :19 (`rho: None ⇒ F81/Poisson`, config.rs:1189), `CatResident` carries `aux_classes`/`profile_kappa`/`a_pi` (config.rs:1197-1199), profileSlide is term-op code 80; `sample_dirichlet` for the G_0 draws is block_gibbs.rs:85.',
    size: 'M',
    blockers: 'nothing. One semantic note: the TS suite hand-rolls the accept with the substitution OVERRIDE only (`override(history, {}, extra)` + `term.logProb`), whereas the Rust arms accept against the engine\'s full `cur_ll`; on this FIXED-alignment FIXED-tree fixture the extra `log_indel` term is constant and cancels, so the Rust chain targets the same conditional. The deterministic reassign→profile CYCLE is not expressible (see notes). ★ PORTED with a STRONGER reference: the three G_0 integrals are taken by a converged midpoint-cell simplex quadrature rather than the TS suite\'s 120k-draw Monte-Carlo average, so the reference carries NO sampling error of its own and the port keeps the reference\'s 0.035 tolerance rather than loosening it. The cell asserts its own quadrature convergence (a coarser mesh must agree to 0.005) and pools THREE chains, because one chain\'s P(same) carries error of the same order as the tolerance.',
    ported: 'rust/src/engine/submodels/cat.rs::the_dp_sampler_reproduces_the_closed_form_partition_posterior',
    fixture: 'authored',
    threshold: 'chosen',
    provenanceWhy:
      "The fixture is the port's (3-taxon star, uniform equilibrium) where the reference uses a 3-leaf cherry with a skewed equilibrium. The 0.035 tolerance is the reference's and is kept DELIBERATELY: the port's reference is a deterministic simplex lattice rather than the reference's Monte-Carlo average, so it carries no sampling error and has no business being the looser cell. \u26d4 RECLASSIFIED 2026-12-06 from 'inherited' to 'chosen', because the register's own guard refused the combination and was RIGHT to: the number equals the reference's, but a total variation is NOT fixture-independent \u2014 how large a TV a correct sampler shows depends on how peaked the posterior is, which is a property of the fixture. On a fixture of my own it is therefore a NEW bound, and calling it inherited borrowed an authority it does not have. KNOWN DEBT: re-derive against a measured perturbation, or transcribe the reference's fixture.",
  },
  {
    suite: '_stat_cluster_moves.test.ts',
    subject: 'TKF-DP\'s two auxiliary moves — `cluster.pottsSlide` (ts/cluster/cluster-moves.ts:129) and `cluster.alphaZSlice` (:131) of `columnCRPCap2Prior` (ts/cluster/column-crp.ts:128). ⚠ the .test.ts is a 57-line `execFileSync(\'npx tsx …\')` wrapper; the real suite is ts/experiments/stat-cluster-moves.ts',
    asserts: 'invariance',
    referenceTier: 'mathematics',
    reference: 'TWO different references, deliberately. (a) α_z slice: an EXACT 1-D log-α grid (G=70 over ln α ∈ [−5,4]) of `crpCap2LogDensity(summary, α) + logGammaPdf(α,1,1) + ln α` on a FIXED 1-pair partition; maxDev < 0.02. (b) Potts slide: INDEPENDENT-SAMPLER AGREEMENT — the production component-wise `pottsSlide` chain and a hand-written all-3-entry Gaussian RW are two MH samplers of the SAME target `π(H) ∝ exp(clusterAwareSubstitutionLogL + Σ N(0,σ_H²))`, so their binned marginals + means + sds must agree (0.025/0.03/0.03) iff the move is unbiased.',
    successor: 'in-crate #[ignore]d lane; the shell-out disappears entirely (no `npx tsx` child, which is a net simplification). `crp_log_density` rust/src/engine/submodels/cat.rs:39, `log_gamma_pdf` in rust/src/kernels/block_gibbs.rs, `tkfdp_block_sizes` tkfdp.rs:741, the cluster-aware substitution LL is `tkfdp_sub_logl` tkfdp.rs:364 (plus the `pub` whole-value entry `tkfdp_sub_logl_from_data` :626), `tkfdp_log_prior` :440 carries the Potts N(0,σ) prior, `potts_to_slot`/`tkfdp_slot_to_potts` :332/:342, `tkfdp_potts_sigma` :714; the two moves are term-op codes 110 (pottsSlide) / 111 (alphaZSlice, slice sampler at rust/src/engine/state.rs:5314 using `slice_sample` cat.rs:289).',
    size: 'M',
    blockers: 'nothing blocking, but the Potts gate\'s REFERENCE chain (the 3-entry Gaussian RW) must be hand-written over `tkfdp_sub_logl` + the Potts prior — trivial arithmetic, no TS port. ★ QUOTE ITS HEADER, it saves a wrong decision: a brute-force grid is the UNRELIABLE reference here — "the cap-2 likelihood depends on H only through DIFFERENCES of entries … the per-entry posterior has a flat, prior-controlled ridge along (1,1,1). A uniform 3-D Riemann grid mis-integrates that ridge: its per-entry mean is resolution-unstable (−0.33 at G=31 vs ~0 at G=41) while two independent MCMC samplers agree to ~0.01." Do not \'improve\' this gate into a grid.',
    ported: 'rust/src/engine/submodels/tkfdp.rs::the_alpha_z_slice_samples_its_exact_conditional,the_potts_slide_agrees_with_an_independent_joint_sampler',
    fixture: 'transcribed',
    threshold: 'inherited',
    provenanceWhy:
      "Both of the reference's fixtures, transcribed: the DNA 4-leaf 5-column history on " +
      "((A,B)X,(C,D)Y)Z for the alpha_z arm and the binary 4-column one for the Potts arm, with its " +
      "generators, its pair (columns 0,2 and 0,1), its seeds, its chain lengths (120k / 300k), its " +
      "bin grid and BOTH proposals.  The thresholds are INHERITED and that is legitimate here " +
      "because the ground they were measured on is transcribed with them: alpha_z's 0.02 bounds a " +
      "chain against a DETERMINISTIC quadrature of an exact conditional (no reference sampling error " +
      "at all), and the Potts 0.025/0.03/0.03 bound two samplers whose fixtures, lengths and " +
      "proposals are the reference's.  Both are PROVEN to bite rather than assumed: dropping the " +
      "log-alpha Jacobian from op 111 gives maxDev 0.0351 against 0.02 (clean 0.0012), and dropping " +
      "the prior delta from op 110's accept gives binDev 0.1347 against 0.025 (clean 0.0048) with " +
      "the entries random-walking to mean 659 / sd 309.  One DEVIATION from the reference, and it is " +
      "a strengthening: both arms drive the PRODUCTION chain through run_mcmc_native and read the " +
      "sampled-scalar channel, where the reference calls operator.propose directly — which needed " +
      "tkfdp.alphaZ / tkfdp.potts{i} added to that channel (additive, rng-free), the alternative " +
      "being to hand-copy op 111's slice density into the test.",  },
  {
    suite: '_stat_cmixture_db.test.ts',
    subject: 'the three C-mixture block-Gibbs moves of `cMixtureBlockGibbsPrior` (ts/substmodels/cmixture.ts:298): `mixWeightGibbs`, `mixProfileGibbs`, `mixExchGibbs`',
    asserts: 'invariance',
    referenceTier: 'rust-already',
    reference: 'three INDEPENDENT reference random walks on the SAME target, one per gate: a Dirichlet-RW (conc 120) on the weight simplex; a per-class logit-RW on one π component (with the explicit `s + (A−2)(ln(1−x\') − ln(1−x))` Jacobian); a log-RW on one shared exchangeability. The shared target is `holmesRubinMixtureEStep(history, blocky).logL + term.logProb`. Match ⇒ detailed-balance-exact: maxDev < 0.02 (weights) / 0.025 (profiles, LABEL-INVARIANT) / relDev < 0.08 (exch).',
    successor: 'in-crate #[ignore]d lane: the target\'s substitution LL is `holmes_rubin_mixture_estep` rust/src/kernels/holmes_rubin.rs:651 (the production mixture LL `cmixture_log_sub_h` is rust/src/engine/submodels/cmixture.rs:45, prior `cmixture_log_prior` :64, and `cmixture_logsub_from_data` :79 is `pub`); `class_weight` :34; the three moves are term-op codes 85/86/87 (rust/src/engine/state.rs:3836 onward); `sample_dirichlet`/`log_dirichlet_density` block_gibbs.rs:85/:93 give the reference proposals\' densities.',
    size: 'M',
    blockers: 'the three REFERENCE chains need a substitute-target drive, which is fine in-crate (they are hand-written proposals over `cmixture_logsub_from_data`/`cmixture_log_prior` and touch no production move); the PRODUCTION side is unblocked. ★ TWO load-bearing details that must port or the gate silently changes meaning: (1) the mixProfile statistic is canonicalised by LABEL (the class with larger π[0] first) because the two label-permuted modes are near-degenerate at w=[0.45,0.55] — a raw per-class mean is NOT a DB statistic; (2) `normalize:false` is required so each class Q_c = ρ·π_c reproduces the fixture\'s generating matrices exactly.',
    ported: 'no',
  },
  {
    suite: '_stat_codon_site_omega_db.test.ts',
    subject: 'the (z, w) augmented Gibbs pair of `codonSiteOmegaPrior` — ts/substmodels/codon-site-omega.ts:147: `siteOmega.reassignGibbs` + `siteOmega.weightGibbs`',
    asserts: 'closed-form',
    referenceTier: 'mathematics',
    reference: 'the fully CLOSED-FORM 9-cell class-pair posterior on a 3-taxon 2-codon fixture: `P(z0=a,z1=b) ∝ E_w[w_a w_b]·f_0(ω_a)·f_1(ω_b)` with `E_w[w_a w_b] = (δ+1[a=b])δ/(Gδ(Gδ+1))` under w~Dir(δ·1_3) and `f_h(ω_g) = exp(ColumnLogProb(col_h | Q_GY94(ω_g, κ=2)))` over the FIXED grid [0.2, 1.0, 3.0]. Asserted as TV<0.02 over the 9 cells plus |P̂(z0=z1) − P(z0=z1)| < 0.02.',
    successor: 'in-crate #[ignore]d lane: `site_omega_reassign_sweep` rust/src/engine/submodels/site_classes.rs:411 (two-phase rng order), `SiteOmegaResident::log_sub` site_classes.rs:659 with its `grid_omegas`/`weights`/`delta` fields (config.rs:644-656), weight Gibbs = term-op code 66 and reassign = 65 (rust/src/engine/state.rs:3287), `build_gy94_rate_matrix` rust/src/models/codon.rs:170, `column_log_prob_probspace` for the per-cell f_h.',
    size: 'S',
    blockers: 'nothing — this is the cheapest row in the batch and the right first W5-5 increment for the per-column-mixture family. ★ Its header\'s claim is TRUE and worth quoting: "Because the ω-grid is FIXED and finite, the exact 2-column posterior over the class pair (z_0,z_1) is CLOSED FORM (no Monte-Carlo reference, stronger than CAT\'s)" — i.e. unlike its sibling `_stat_cat_db` it needs no base-measure MC integral at all.',
    ported:
      'rust/src/engine/submodels/site_classes.rs::the_codon_site_omega_gibbs_kernels_sample_the_class_pair_posterior',
    fixture: 'adapted',
    threshold: 'inherited',
    provenanceWhy:
      "Model parameters transcribed (grid [0.2,1.0,3.0], kappa=2, delta=1, uniform codon pi); tree and sequence data are the port's. The TV bound 0.02 is the reference's, on the reference's own closed-form class-pair statistic, which is fixture-independent (it compares two probability vectors). The added spread floors are DERIVED from measured values 1.86/2.58.",
  },
  {
    suite: '_stat_column_crp_gibbs_invariance.test.ts',
    subject: 'the TKF-DP `cluster.reassignColumns` cap-2 Gibbs sweep (`reassignColumnsOperator`, wired at ts/cluster/column-crp.ts:291, impl ts/cluster/reassign.ts). ⚠ the .test.ts is a 51-line `execFileSync(\'npx tsx …\')` wrapper; the real suite is ts/experiments/stat-column-crp-gibbs-invariance.ts',
    asserts: 'exact-enumeration',
    referenceTier: 'ts-only',
    reference: 'EXACT ENUMERATION of all 26 cap-2 partitions of the fixed gap-free 5-column MSA: `π(B) ∝ exp(crpCap2LogDensity(partitionSummary(B), α_z) + clusterAwareSubstitutionLogL(history, B, pottsModel, blocky, H))`, renormalised over the enumerated set; empirical sweep frequencies must match cell-by-cell (goldMaxDev < 0.015), with `goldInvalidKeys == 0` (no sweep ever produced a non-cap-2 partition). SECOND gate: at H≡0 the likelihood is exactly partition-invariant, so the sweep must sample the bare renormalised CRP-cap2 prior (couplingOffMaxDev < 0.015) and `couplingInvariantDev < 1e-9` pins the invariance itself.',
    successor: 'in-crate #[ignore]d lane driving `tkfdp_reassign_sweep` (rust/src/engine/submodels/tkfdp.rs:513, term-op code 109 at rust/src/engine/state.rs:5277) against the enumerated posterior, scored with `tkfdp_sub_logl` (tkfdp.rs:364) + `crp_log_density` (cat.rs:39) + `tkfdp_block_sizes` (:741) + `tkfdp_block_cluster_id` (:498).',
    size: 'M',
    blockers: "nothing. ⛔ CORRECTED 2026-12-15 — this row claimed \"✔ MEASURED: grep for `enumerate_cap2_partitions`/`partition_summary`/`cap2_key` across rust/src returns NOTHING, so this is the one row in my batch whose REFERENCE is genuinely TS-only code\". ✔ ALL FOUR named items exist in `rust/src/engine/submodels/cap2_crp.rs`: `partition_summary:46`, `crp_cap2_log_density:58`, `enumerate_cap2_partitions:218`, `cap2_key:252`. ⇒ the reference is NOT TS-only and this row is PORTABLE TODAY. The enumerator is small (26 partitions at M=5) and is the reference's whole backbone.",
    ported: 'rust/src/engine/submodels/tkfdp.rs::the_reassign_sweep_reproduces_the_exact_cap2_posterior,the_cluster_likelihood_is_partition_invariant_at_zero_coupling,the_reassign_sweep_reproduces_the_crp_prior_at_zero_coupling',
    fixture: 'transcribed',
    threshold: 'inherited',
    provenanceWhy:
      "The reference's OWN fixture (the 5-column gapless DNA MSA, the two-class blocky base, H_GOLD, " +
      "alphaZ=1.4), seeds, sweep counts and BOUNDS -- 0.015 on both sweep arms and 1e-9 on the " +
      "invariance arm, transcribed verbatim. ⚠ The subject is NOT the 51-line jest file, which is a " +
      "wrapper that shells out; it is ts/experiments/stat-column-crp-gibbs-invariance.ts. ★ PROVEN TO " +
      "BITE: zeroing the Potts coupling INSIDE the production `tkfdp_reassign_sweep` fails EXACTLY the " +
      "gold arm (maxDev 0.2199 vs 0.015, ~15x) while the two H=0 arms correctly stay green -- they " +
      "cannot see a change to something already zero. So the three arms are COMPLEMENTARY, not three " +
      "spellings of one check. ★ THREE non-vacuity floors added over the reference: each sweep arm " +
      "requires >=10 distinct partitions visited (a chain pinned to one partition shows small " +
      "deviations on the 25 it never visits), and the invariance arm requires H_GOLD to actually move " +
      "the likelihood, else proving invariance at H=0 proves nothing. ⚠ I first wrote 0.01, TIGHTER " +
      "than the reference, with no measured margin -- corrected to the reference's 0.015. " +
      "★ The normalisation trap resolves BY CONSTRUCTION: TS's `reversibleDNA` does not unit-rate " +
      "normalise, and `class_qs()` returns `class_q_raw` verbatim, so `normalize` is never consulted " +
      "and the two tiers' generators agree. STAT-TIER: 72.91 s for the module (measured).",
  },
  {
    suite: '_stat_db_batch_reattach.test.ts',
    subject: '`batchReattachMTM` (BMTR) Mode-1 — ts/mcmc-runner.ts:3834 (the `if (opts.batch)` product-space block at ~:3287-3482); four gates over {exhaustive uniform, subsampled carried β=0.1, subsampled carried + resampled pendant + Exp prior, subsampled uniform}',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'NO external reference — the reversibility identity itself: lump states into (topologyKey, alignmentKey) cells, run 80k iterations, and require `|ln(N(i→j)/N(j→i))| < 0.5` over every top-12-cell pair with ≥30 accepted transitions in BOTH directions, plus non-vacuity `acceptedTotal > 100`. The lumping is TS code: an inline bipartition `topologyKey` (DFS leaf sets) + an `alignmentKey` built from `BuildMSA` and `multiLeafMatchKey` (experiments/oracle/boss-dp.ts:395).',
    successor: 'in-crate #[ignore]d lane (`batch_reattach_move` is `pub(crate)`, rust/src/engine/topology/moves.rs:415, MT=116); `external_carried`/`n_candidates`/`reach`/`realign`/`beta` and the Exp bl prior (`bl_prior_rate` in `MoveCtx`) all map 1:1; `build_msa` + `parse_branch` exist for the lumping.',
    size: 'L',
    blockers: "ONE (was TWO). ⛔ BLOCKER (1) IS STALE, CORRECTED 2026-12-15: it said the W5-2 state lumping (`multiLeafMatchKey` + the `BuildMSA`/`parseBranch` key assembly) \"has no Rust twin (grep for `multi_leaf_match_key`/`topology_key`/`alignment_key` in rust/src returns nothing)\". ✔ W5-2 SHIPPED — `rust/src/analysis/state_lumping.rs` carries `topology_key:55`, `alignment_key:118`, `multi_leaf_match_key:340`. (2) ⛔ RE-VERIFIED 2026-12-15 AND IT HOLDS — an INHERITED-PENDANT arm for the Rust BMTR does not exist. Gates 1, 2 and 4 pass `pendant:'inherited'`, which in TS means no draw and q=0 (ts/mcmc-runner.ts:2903-2905); Rust's `batch_reattach_move` takes only `pendant_sigma: f64` (moves.rs:463-466) and ALWAYS draws `log_normal_multiplier_sample` + scores `log_normal_multiplier_log_density`, so sigma=0 would give `ln 0`. Only Gate 3 (`pendant:{sigma:1.0}`) is expressible today. (`prune_graft_move`/NNI/SPRA/slideNode DO have the inherited arm — moves.rs:50-59, :1041 — so the pattern to copy exists.) ⚠ This row is NOT free: do not rewrite it from blocker (1) alone.",
    ported: 'no',
  },
  {
    suite: '_stat_db_batch_reattach_dated.test.ts',
    subject: '`batchReattachMTM` Mode-2 DATED (the batched product-space generalisation of `timeValidSlide`) — ts/mcmc-runner.ts:3834 with `opts.dated = {ucln, reach}`; two gates {exhaustive uniform, subsampled carried β=0.1}',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'the same reversibility identity under the genuine Mode-2 target (`constantCoalescentTermFixedNe(0.8)` × `uclnClockTerm{logMean 0, logSd 0.4}`): lump into (topologyKey, alignmentKey) cells over 120k iterations, require `|ln(N(i→j)/N(j→i))| < 0.5` on every top-14 pair with ≥25 accepts each way, with `dbPairs > 0` and `acceptedTotal > 100` as non-vacuity. ⚠ its lumping is NOT its sibling\'s: `alignmentKey` here is a 6-line column-presence join written inline, with NO `multiLeafMatchKey` import.',
    successor: 'needs DATED BMTR first — there is no Rust subject to test. The nearest existing Rust pieces are `batch_reattach_move` (Mode-1 only, rust/src/engine/topology/moves.rs:415) and the dated single-target movers `dated_wrapper` (:622) + timeValidSlide/-Mtm (MT 55/54, :661), which is exactly the material a dated BMTR would compose.',
    size: 'XL',
    blockers: '⛔ **THE SUBJECT IS AN OPEN, NAMED DEFERRAL — this is the one row in my batch with NO Rust subject at all.** rust/src/engine/topology/moves.rs:410 states it in the source: "Phase-1: Mode-1 sampled-pendant only (dated BMTR + deferred-pendant RB + usePeelBatch forEdge sweep are DEFERRED-BY-NAME; doc/plans/rust-port-bmtr-port-spec.md Part 4)". So this suite blocks on (a) porting dated BMTR (that spec\'s Part 4), (b) the inherited-pendant arm (both gates use `pendant:\'inherited\'` — see the sibling row), and (c) a Rust flux lumping, though NOT W5-2\'s `multiLeafMatchKey` specifically, since this suite\'s lumping is self-contained inline code.',
    ported: 'no',
  },
  {
    suite: '_stat_db_bdmm_skyline.test.ts',
    subject: 'the BDMM skyline slides of `bdmmTerm` (ts/timetree/bdmm.ts:1223): per-(interval,type) multiplicative R_e, multiplicative δ, logit s, per-entry multiplicative migration — gate 1 with shared δ/s/mig, gate 2 with `skylineDelta/skylineS/skylineMig` all on (12 sampled params)',
    asserts: 'importance-sampling',
    referenceTier: 'rust-already',
    reference: 'self-normalised importance sampling from the priors weighted by `exp(bdmmLogDensitySkyline(...))` (ts/timetree/bdmm.ts:390) on a FIXED 6-leaf dated 2-TYPE tree with ASYMMETRIC migration: gate 1 draws (R_e[4], δ, s, mig[2]) and gate 2 draws (R_e[4], δ[2], s[2], mig[4]); asserts an IS non-degeneracy floor (ESS > 2% / 1% of N), weighted means to 0-1 decimal places, and binned marginal TVs < 0.05 for every component. A COARSE shared RK4 grid (SUBSTEPS=80) is used by BOTH legs on purpose — DB is exact at any resolution because sampler and reference share the same density code.',
    successor: 'in-crate #[ignore]d heavy lane: `bdmm_log_density_skyline` is rust/src/engine/timetree/densities.rs:1664 and ALREADY takes the per-interval `mig_offdiag_sky: Option<&[Vec<f64>]>` argument gate 2 needs; the Bdmm prior assembly is rust/src/engine/timetree/dispatch.rs:343-374; `Mode2State` carries `bdmm_skyline_delta`/`_s`/`_mig` + `bdmm_change_times` + `bdmm_leaf_types` (read at rust/src/engine/state.rs:1198-1199, 372); the four slides are term-op codes 49/50/51/52 (52 = the unguarded `PositiveVectorSlide` for migration, which adapts ALWAYS unlike 49-51).',
    size: 'M',
    blockers: 'nothing — same shape and same two adaptations as `_stat_bdsky_db` (β=0 1-column fixture because the TS suite scores an EMPTY history; a shared prior-draw + weighted-TV harness). The cost here is RUNTIME, not port effort: gate 2 is 1.6M iterations × an RK4 ODE solve, and it is already env-tunable (`BDMM_SKYLINE_DB_ITERS`/`BDMM_SKYD_DB_ITERS`/`..._IS_N`), so the Rust lane should keep an equivalent knob rather than hardcode the full budget.',
    ported:
      'rust/src/engine/timetree/densities.rs::the_bdmm_skyline_slides_sample_their_own_posterior',
    fixture: 'adapted',
    threshold: 'chosen',
    provenanceWhy:
      "The reference bounds a BINNED TOTAL VARIATION; the port bounds fractions of the reference sd via `assert_recovers`, so no number was copied and none could be \u2014 the two statistics are not comparable. The house constants are CHOSEN, not derived, and that is stated here rather than implied by the shared helper. Fixture adapted: topology and prior hyperparameters largely kept, node ages and some rates re-picked for the Rust fixture. KNOWN DEBT: these bounds should be re-derived against a measured perturbation, as the two Holmes-Rubin cells were.",
  },
  {
    suite: '_stat_db_branch_site_omega_moving.test.ts',
    subject: 'branchSiteColumnChangingRepair — the born-only column re-seat for the branch-site ω finite mixture (ts/substmodels/branch-site-omega-repair.ts:102), composed with branchSite.weightGibbs + branchSite.reassignGibbs; Rust peer branch_site_column_changing_repair (rust/src/engine/align/moves.rs:746), called from engine/target.rs:329, with branch_site_omega_log_sub_h (engine/submodels/site_classes.rs:211) and branch_site_block_sizes (:270)',
    asserts: 'exact-enumeration',
    referenceTier: 'mathematics',
    reference: 'CLOSED FORM, written inline in the suite: logπ(H,z) = logIndel(H) + logDirichletMultinomial(n(z); δ·1_4) + Σ_col table_H[col][z_col], normalised by logSumExp over the VISITED support; the Dirichlet-multinomial uses a 6-coefficient Lanczos lgamma defined in the test file (lines ~133-148). w is marginalised analytically because the mixture is FINITE with 4 fixed generators — the header states this explicitly as the contrast with CAT ("no importance sampling, unlike CAT"). TV < 0.05 plus a non-vacuity check that BOTH the 2-column and 3-column histories are visited.',
    successor: 'cargo heavy lane (#[ignore]d, 200k iters) in rust/src/engine/align/moves.rs tests or a new rust/tests/stat_branch_site.rs: the engine already has every piece — branch_site_column_changing_repair, branch_site_omega_log_sub_h, engine_log_indel, numerics::gamma::log_gamma (rust/src/numerics/gamma.rs:11) for the Dirichlet-multinomial. The synthetic H2<->H3 column toggle + the DirMult reference are the new code.',
    size: 'M',
    blockers: 'nothing — portable today. ⚠ Candidate UPGRADE (unmeasured): the TS suite uses a SYNTHETIC toggle only because of a TS-side codon realign crash ([[codon-alignment-rewind-bug]], AlignSubtreeRewindSplits/rewindIterDeg); the native `--branch-site-omega-moving` IS wired with the REAL alignBranch+alignNode (bin/evolmoves/commands/mcmc.rs:2243-2247), so the Rust successor may be able to drive the real kernel and be strictly stronger. Verify before relying on it.',
    ported: 'rust/src/engine/align/moves.rs::the_branch_site_repair_samples_the_w_marginalised_joint',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "Fixture authored, and the port is STRICTLY STRONGER than its reference: the reference uses a synthetic column toggle because of a TypeScript codon-realign crash, where the port drives the real alignBranch kernel. Bound DERIVED from the binomial sampling-noise floor rather than chosen: assert TV/TV_noise < 2, measured 0.0382 against a floor of 0.0349 (ratio 1.09), and a flat class prior gives ratio 4.89.",
  },
  {
    suite: '_stat_db_cat_informed_profile.test.ts',
    subject: 'catProfileInformedOperator / the `cat.profileInformed` move — the data-informed CAT class-equilibrium proposal with the reverse-E-step firewall (ts/cluster/cat-moves.ts:433; op name at :346); Rust peer is term-op code 117, dispatch arm rust/src/engine/state.rs:3642, pooled at :2516, occupancy via cat_profile_informed_occupancy (rust/src/engine/submodels/cat.rs:106)',
    asserts: 'grid-or-quadrature',
    referenceTier: 'both',
    reference: 'DETERMINISTIC, NOISE-FREE quadrature over a uniform simplex lattice of resolution G=64 (`exactPosterior`, lines ~69-90): every interior lattice point π=(i,j,k,l)/G is weighted by Dir(π;a_π)·Π_c ColumnLogProb(col | buildF81PoissonQ(π)) using precomputeFelsensteinParams + ColumnLogProb; yields the per-component posterior mean (|Δ|<0.02 per component) and a 10-bin π[0] marginal (TV<0.05). The header records that an EARLIER importance-sampling reference had too low an ESS on this peaked 4-column target and was replaced by the grid — so the port must keep the grid, not revert to IS.',
    successor: 'cargo test (likely #[ignore]d; 150k iters) next to the arm in rust/src/engine/state.rs or in engine/submodels/cat.rs tests. Both reference primitives are already Rust: the CAT-Poisson F81 class generator (submodels/cat.rs:15, documented bit-identical to TS buildF81PoissonQ) and the column peel (build_felsenstein_params_spec / peel_columns_sum). The lattice loop is ~30 lines.',
    size: 'S',
    blockers: 'nothing — the move AND its reference are both already Rust-side.',
    ported:
      'rust/src/engine/submodels/cat.rs::the_informed_profile_move_samples_its_own_posterior',
    fixture: 'authored',
    threshold: 'chosen',
    provenanceWhy:
      "Fixture authored (10 A/G-skewed columns against the reference's 4), and the profile is seeded near the posterior because the move is MEASURED unable to find the mode from a cold start (debt row E-7). Tolerances 0.02 mean and 0.05 binned TV are the reference's, on a lattice quadrature of the same posterior. \u26d4 RECLASSIFIED 2026-12-06 from 'inherited' to 'chosen', because the register's own guard refused the combination and was RIGHT to: the number equals the reference's, but a total variation is NOT fixture-independent \u2014 how large a TV a correct sampler shows depends on how peaked the posterior is, which is a property of the fixture. On a fixture of my own it is therefore a NEW bound, and calling it inherited borrowed an authority it does not have. KNOWN DEBT: re-derive against a measured perturbation, or transcribe the reference's fixture.",
  },
  {
    suite: '_stat_db_cat_moving_align.test.ts',
    subject: 'catColumnChangingRepair (ts/cluster/cat-repair.ts:110) driving alignSubtree/alignBranch/alignNode through runMCMC with CAT resident; Rust peers cat_column_changing_repair (rust/src/engine/submodels/cat.rs:376), cat_realign_fold, and the diverting arm align_branch_move_cat (rust/src/engine/align/moves.rs:700)',
    asserts: 'importance-sampling',
    referenceTier: 'ts-only',
    reference: 'The profile-MARGINALISED joint target logπ(H,partition) = logIndel(H) + crpLogDensity(blockSizes, α) + Σ_block log M_block, where the per-block G₀ integral M_block = ∫Dir(π|a_π)·Π_{col∈block} ColumnProb(col|Q_F81(π))dπ is estimated by DEFENSIVE-MIXTURE self-normalised importance sampling with proposal q = ½·Dir(a_π) + ½·Dir(a_π+κ·n_block), cached by the block\'s residue signature (`logBlockMarginalIS`, lines ~140-175). α is held FIXED (alphaWeight 0) so the Ewens factor is exact. 4 independent chains, pooled TV<0.05 plus a per-chain TV spread.',
    successor: 'cargo #[ignore]d heavy lane; the IS ESTIMATOR itself must be ported (it is the only TS-only construction here). Its primitives already exist in Rust: sample_dirichlet / log_dirichlet_density (rust/src/kernels/block_gibbs.rs:85/:93), crp_log_density (rust/src/engine/submodels/cat.rs:39), log_sum_exp, and the F81 peel. ⛔ The port must reproduce the DEFENSIVE MIXTURE, not a plain π~Dir(a_π) average — doc/findings/cat-moving-align-oracle-blocksum-is-2026-07-10.md records that the plain form is severely downward-biased in log-space for peaked blocks and inflated TV to ≈0.63 against a chain that was in fact DB-correct.',
    size: 'M',
    blockers: 'nothing — the engine side and every IS primitive are already Rust; the work is the ~40-line estimator plus the state key (buildClusterContext colHash ⊕ class partition, whose core column_coords_key is already Rust at engine/coord_keys.rs:70).',
    ported: 'rust/src/engine/submodels/cat.rs::the_cat_repair_samples_the_profile_marginalised_joint,the_cat_realign_fold_consumes_both_repair_hastings_terms',
    fixture: 'authored',
    threshold: 'chosen',
    provenanceWhy:
      "Fixture authored (ragged leaves where the reference is rectangular). TV bound 0.05 is the reference's. \u26a0 The cell DECLARES four perturbations MEASURED not to separate at that bound (0.0185/0.0285/0.0241/0.0267 against a 0.0224 baseline), and closes the one that could be closed with a source guard instead of tightening the number. \u26d4 RECLASSIFIED 2026-12-06 from 'inherited' to 'chosen', because the register's own guard refused the combination and was RIGHT to: the number equals the reference's, but a total variation is NOT fixture-independent \u2014 how large a TV a correct sampler shows depends on how peaked the posterior is, which is a property of the fixture. On a fixture of my own it is therefore a NEW bound, and calling it inherited borrowed an authority it does not have. KNOWN DEBT: re-derive against a measured perturbation, or transcribe the reference's fixture.",
  },
  {
    suite: '_stat_db_cat_topology.test.ts',
    subject: 'the `tkfdpTopology` move under CAT (symmetric NNI + decoupled realign routed through catColumnChangingRepair), i.e. `--weight-cat-topology`; a thin jest wrapper that execFileSync\'s `npx tsx ts/experiments/stat-cat-topology-flux-db.ts`. ⛔ There is NO Rust subject: the native CLI REFUSES the flag by name at bin/evolmoves/commands/mcmc.rs:916 (and its tkfdp twin at :1254)',
    asserts: 'flux-balance',
    referenceTier: 'ts-only',
    reference: 'NO external reference by design — the header states why: the move routes through PruneGraftAlign and resamples branch lengths continuously, so every accepted state has fresh lengths and is never revisited ⇒ "no exact-oracle power". The instrument is pure reversibility: bin the trajectory by a deterministic CANONICAL joint key (topology bipartitions ⊕ canonical column set ⊕ CAT class partition, branch lengths EXCLUDED as a lumping) and assert adjacent-topology-move flux N(i→j)≈N(j→i); gate is a Bonferroni-corrected maxZ < 3.0233 over ≤20 pilot-selected pairs, with ordered Gibbs-sweep transitions EXCLUDED (stationary but not reversible).',
    successor: 'needs the tkfdpTopology MOVE ported to the Rust engine first (a W6.B PORT row under D-C: it is a by-name refusal today, not a capability the native has) AND the joint-key lumping ported. Once both land: a cargo #[ignore]d heavy lane driving run_mcmc_native in-process. The lumping\'s column half is cheap (engine/coord_keys.rs:70 column_coords_key already exists); the bipartition half needs canonicalize_tree/directed_topology, also present.',
    size: 'L',
    blockers:
      "\u2605\u2605 THE MOVE IS PORTED (2026-12-20) \u2014 `engine/topology/moves.rs::tkfdp_topology_move_cat` " +
      "(MT = 118), byte-identical to the reference on 6 configurations with the move highly " +
      "non-vacuous (accepted/proposed \u2014 DNA-5: 27/47, 29/89, 14/26; protein-6: 30/45, 45/92, " +
      "16/30), gated by `native-cli-cat-topology.test.ts`. " +
      "\u2714 AND THE OPEN QUESTION THIS ROW CARRIED IS SETTLED: it said the move could not be shown to " +
      "ACCEPT PRODUCTIVELY on a 4-taxon fixture.  The cause was the FIXTURE, not the move \u2014 " +
      "`enumerate_nni_moves` keeps only interchanges whose edge has BOTH endpoints of degree >= 3, so " +
      "the usual DEGREE-2-rooted shape yields ZERO and every proposal self-rejects.  On a " +
      "TRIFURCATING-root fixture it accepts 27 of 47 at weight 4. " +
      "\u26d4 WHAT REMAINS IS THE JOINT-KEY LUMPING, which is this row's own work: topology bipartitions " +
      "(+) canonical column set (+) CAT class partition, branch lengths EXCLUDED.  The column half is " +
      "`engine/coord_keys.rs::column_coords_key` and the bipartition half is " +
      "`canonicalize_tree`/`directed_topology`, both present; the CAT-partition half and the composite " +
      "are not.  \u26a0 W5-2's `state_key` is NOT it \u2014 that lumping is (topology, alignment) and carries no " +
      "class partition, so a CAT chain's class moves would be invisible to it.",
    ported: 'no',
  },
  {
    suite: '_stat_db_deferred_reattach.test.ts',
    subject: 'batchReattachMTM with `deferPendant: true` — the M3b Rao-Blackwellised deferred-pendant BMTR variant (ts/mcmc-runner.ts:3834; the deferred weight at :3313 deferredReattachWeightFromSplit and :3484 batchedDeferredWeights). Rust has the SAMPLED-pendant batch_reattach_move (rust/src/engine/topology/moves.rs:415) but NOT the deferred variant: refused by name at bin/evolmoves/commands/mcmc.rs:913',
    asserts: 'flux-balance',
    referenceTier: 'ts-only',
    reference: 'NO external reference — accepted-flux reversibility on the lumped (topology ⊕ alignment) state. topologyKey = sorted leaf bipartitions via a DFS over parseBranch; alignmentKey = BuildMSA + a per-leaf cursor fed into multiLeafMatchKey (experiments/oracle/boss-dp.ts:395). Two cells: exhaustive-uniform (N=1000, inherited pendant, flat prior) and subsampled-carried (N=2, β=0.1, σ=1.0 resampled pendant, Exp prior); gate maxDev = max|log(N_ij/N_ji)| < 0.5 over pairs with ≥30 transitions each way. Header notes the fixture is deliberately chosen so deferredWeight ≠ logLHPrime − logProbAlignFwd (multi-state-path pendants), i.e. non-trivial.',
    successor: 'needs the deferred-pendant weight ported (doc/plans/rust-port-bmtr-port-spec.md Part 4, the refusal message\'s own pointer) + W5-2 for the lumping; then a cargo #[ignore]d heavy lane. Rust already has the BMTR scaffolding (batch_reattach_move) and the pendant-marginal Forward (align/kernels.rs), so the port is the Rao-Blackwellised weight + winner-pendant Gibbs, not the whole move.',
    size: 'L',
    blockers: 'nothing — PORTED 2026-12-21 (the SAMPLED-pendant cell). ⛔ The reference\'s OTHER cell runs `pendant: \'inherited\'` and is a MEASURED NON-PORT, not a shortcut: ✔ that policy is LIBRARY-ONLY on BOTH tiers — the production BMTR dispatch hardcodes `{ sigma }` (`ts/moves/core-moves.ts`) — and nothing in the crate can reach a `MoveCtx` to pass it, so expressing it needs either a `NativeRunConfig` knob no CLI can set or a hand-built `MoveCtx` (a second copy of a 60-line assembly). An arm added for a test nothing else can reach is the declaration-nothing-reads shape; it was written, measured unreachable, and reverted. ★ What the ported cell gains in exchange: it drives the PRODUCTION path, which the reference\'s hand-rolled chain does not.',
    ported: 'rust/src/engine/topology/moves.rs::the_deferred_pendant_bmtr_is_flux_balanced',

    fixture: 'transcribed',

    threshold: 'derived',

    provenanceWhy:
      "FIXTURE transcribed: the reference's own 4-leaf binary tree ((A,B)P,(C,D)Q)R with the divergent "
      + 'length-5 leaves 01010/10101/00110/11001 at lambda 0.25 / mu 0.30 / r 0.5. \u26a0 The fixture IS the '
      + 'condition: the deferred weight is the pendant MARGINAL, so on a fully-matched pendant the sum has '
      + 'ONE term and the deferred path is the trivial reduction of the sampled one. THRESHOLD derived, not '
      + "inherited: maxDev is the estate's standardised |ln(n_ij/n_ji)| whose sampling sd is 2/sqrt(n_ij+n_ji), "
      + 'with an enforced 30-count floor, so 0.5 is a statement about the chain rather than the pair count '
      + '(the 2026-12-06 audit classifies this family derived for exactly that reason). \u2714 MEASURED 0.145 over '
      + '12 pairs / 9016 states against the reference 0.268 / 16 / 14653. \u2605 PROVEN TO BITE via the NON-VACUITY '
      + 'FLOOR, not maxDev: swapping tgt_fwd/tgt_home collapses the chain 9016 -> 542 states so no pair '
      + 'reaches the floor.',
  },
  {
    suite: '_stat_db_dynfield_column_changing.test.ts',
    subject: 'the cap>2 dynamic-latent-field column-changing repair — columnDynfieldPrior\'s onHistoryProposed hook (ts/cluster/column-dynfield.ts:272); a thin jest wrapper over `npx tsx ts/experiments/stat-dynfield-column-changing-exact.ts`. ⛔ NO Rust subject: only the MM KERNEL is ported (rust/src/models/dynfield.rs:243 dynfield_mm_kernel); the term, its moves and the repair are absent, and `--sample-dynfield` dies by name at bin/evolmoves/commands/mcmc.rs:210',
    asserts: 'exact-enumeration',
    referenceTier: 'ts-only',
    reference: 'A SELF-ORACLE: with the field parameters frozen the joint (alignment ⊕ n-ary partition ⊕ per-column site-class) state is discrete and revisitable, so the driver records each visited state\'s exact unnormalised log-target from the runner\'s OWN composition (makeTargetLogLikelihood bound to that state\'s extra + sumTermLogProbs) and compares the empirical frequency to softmax(logπ) over well-visited states. Gate tv < 0.085 (correct ≈0.061 @60k, the broken agent-form ≈0.096) + reliable ≥50 + acceptAlignPct > 1. Legitimate for DB — DB asks only that the sampler match its OWN target — but it is NOT an independent oracle.',
    successor: 'DROPPED-BECAUSE: cap>2 dynfield (`--sample-dynfield` and its 26-flag `--dynfield-*` / `--weight-dynfield-*` family) is OMITTED FROM THE PORT BY PRE-EXISTING OWNER DIRECTIVE — rust-endgame.md §0 "Stays" table (line 104), reaffirmed as the ONE standing exception to D-C at line 42 and to W5-5\'s no-write-off rule at line 780, and recorded as the DEFAULT disposition for this population at W12-5 (line 1519: "record it once, not per suite"). This is the only admissible empty cell in the batch.',
    size: 'XS',
    blockers: 'nothing — the row is the deliverable, not a port.',
    ported: DROPPED_BY_DIRECTIVE,
  },
  {
    suite: '_stat_db_electric_monk_topology.test.ts',
    subject: 'the Electric Monk tree sampler — electricMonkIndelTarget (ts/substmodels/electric-monk.ts:43, an \'indel-pairhmm\' override returning constant logIndel=0) + nni over a FIXED gaps-as-missing alignment via runMCMC. Rust peers: IndelFactor::ConstantZero (rust/src/engine/state.rs:725, selected for --electric-monk) + nni_move_impl (rust/src/engine/topology/moves.rs:1004) + ObsTable::iupac under cfg.gaps_as_missing (rust/src/engine/run.rs:610)',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'NO external reference for the assertion. The header is explicit that correctness is proven in TWO halves and this suite owns only the second: electric-monk-felsenstein.test.ts proves BIT-EXACTLY that the target equals an independent pure-Felsenstein computation; THIS suite proves the chain is detailed-balanced w.r.t. that target by per-topology-pair accepted flux N(i→j)≈N(j→i) on a TREE-ONLY bipartition lumping (4 taxa, 3 unrooted topologies, L=0.9 near-saturating so the posterior is spread ~0.60/0.28/0.13). A fixed-BL computeLogSub marginal is printed "for orientation only" and is deliberately NOT asserted. Gates: occupancy.size === 3, ≥2 reliable pairs (≥40 each way), maxDev < 0.5.',
    successor: 'cargo #[ignore]d heavy lane driving run_mcmc_native in-process with gaps_as_missing + IndelFactor::ConstantZero + w_nni only; the bipartition lumping is pure tree code and Rust already has canonical_root / directed_topology / canonicalize_tree (engine/coord_keys.rs:20).',
    size: 'S',
    blockers: 'nothing — ★ this is the ONE suite in the batch portable TODAY with no prerequisite at all: no multiLeafMatchKey, no unported move, no TS-side reference computation. A good first cell for W5-5\'s flux family.',
    ported:
      'rust/src/engine/topology/moves.rs::the_electric_monk_topology_sampler_is_detailed_balanced',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_engine_reattach.test.ts',
    subject: 'the Rust engine\'s OWN move loop — run_mcmc_native → engine_move_chain_inner driving reattachMtm (rust/src/engine/topology/moves.rs:159) + alignBranch (rust/src/engine/align/moves.rs:372) + branchSlide, spawned as the native binary and dumping the thinned sampled-History stream via `--sample-histories` (bin/evolmoves/args.rs:133). Two cells: AUDIT (--reproducible) and THROUGHPUT (default)',
    asserts: 'flux-balance',
    referenceTier: 'ts-only',
    reference: 'NO external reference — flux reversibility on the (topology ⊕ alignment) lumping of the engine\'s own trajectory. ⛔ The LUMPING is the TypeScript leg, and it is the whole TS dependency: imports at lines 31-38 are `../sequence` (Alphabet), `../history` (History, BuildMSA, parseStockholm), `../tree` (parseBranch) and `../../experiments/oracle/boss-dp` (multiLeafMatchKey). The plan\'s citation of ":31-38" is EXACT — verified. Gate: distinctStates>1, dbPairs>0, maxDev<0.5. Header records a 2026-10-23 finding that at every runnable fixture scale the throughput trajectory is currently bit-identical to audit, so the second cell is a consistency re-check today and becomes the genuine divergence re-proof when a larger numerics change flips an accept.',
    successor: 'needs W5-2 — this is the plan\'s own named instrument (rust-endgame.md:765-771, "T4.1\'s one \'already shipped\' instrument is TS-kernel-hosted"). The engine side is already Rust for BOTH lanes; once the lumping is Rust-side the spawn+parse+Stockholm round-trip collapses into an in-process cargo test (and W5-4b\'s throughput re-proof reuses the identical harness).',
    size: 'S',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_engines_own_move_loop_is_detailed_balanced',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_epiinf.test.ts',
    subject: 'the EpiInf (R_e, δ, s) multiplicative-log / logit-space RW-MH slides + epiinfLogDensity (ts/timetree/epiinf.ts:342 epiinfTerm, :137 epiinfLogDensity); Rust peers epiinf_log_density (rust/src/engine/timetree/densities.rs:1916), term-op codes 46/47/48 (enumerated at rust/src/engine/state.rs:440) and sample_initial_epiinf (rust/src/engine/state.rs:1163)',
    asserts: 'importance-sampling',
    referenceTier: 'both',
    reference: 'INDEPENDENT self-normalised importance sampling (the _stat_bdsir_db methodology, named in the header): K=300k draws taken from the PRIORS themselves — R_e ~ LogNormal(log 2, 0.5) via Box-Muller, δ ~ Exp(1), s ~ Uniform(0,1) — each weighted by exp(epiinfLogDensity(...)) on a FIXED 11-node dated tree, with non-finite draws discarded. Compared by three marginal TVs (<0.05 each on R_e/δ/s) plus weighted-vs-sample means. ⚠ subSteps (the RK4 accuracy knob) is applied IDENTICALLY to the reference density and the MCMC term so it cancels — a port must preserve that. The header names the real proof as the bit-exact reduction of the EpiInf density to the DB-proven bdsky/fbd densities in epiinf.test.ts; this is the statistical backstop.',
    successor: 'cargo test (likely #[ignore]d; 240k MCMC iters + 300k IS draws) beside epiinf_log_density in rust/src/engine/timetree/densities.rs. The density is dual-implemented already; the IS harness is ~25 lines of prior draws + weights and Rust has MersenneTwister plus the same Box-Muller used by the engine\'s slides.',
    size: 'S',
    blockers: 'nothing — portable today; the reference\'s only non-trivial component is already Rust.',
    ported:
      'rust/src/engine/timetree/densities.rs::the_epiinf_slides_sample_their_own_posterior',
    fixture: 'adapted',
    threshold: 'chosen',
    provenanceWhy:
      "The reference bounds a BINNED TOTAL VARIATION; the port bounds fractions of the reference sd via `assert_recovers`, so no number was copied and none could be \u2014 the two statistics are not comparable. The house constants are CHOSEN, not derived, and that is stated here rather than implied by the shared helper. Fixture adapted: topology and prior hyperparameters largely kept, node ages and some rates re-picked for the Rust fixture. KNOWN DEBT: these bounds should be re-derived against a measured perturbation, as the two Holmes-Rubin cells were.",
  },
  {
    suite: '_stat_db_fbd_sa.test.ts',
    subject: 'the FBD sampled-ancestor reversible-jump toggle — makeSampledAncestorToggle (ts/timetree/fbd.ts:753) + fbdLogDensitySA (:182), in TWO describes: (1) tree-prior density only, (2) END-TO-END with the real substitution + indel on the degree-2 observed-internal node. Rust peers fbd_sa_toggle_move (rust/src/engine/timetree/densities.rs:670, dispatched at engine/state.rs:5019) + fbd_log_density_sa (densities.rs:544)',
    asserts: 'grid-or-quadrature',
    referenceTier: 'both',
    reference: 'CLOSED-FORM two-mode integration, computed independently in-suite: the SA mode is a single point (no free continuous coordinate) and the leaf mode is a 1-D continuum in t_p ∈ (t_f, t_g), so a Riemann quadrature (GRID=200000 for cell 1, GRID=4000 for cell 2) gives exact P(SA) = z_SA/(z_SA+z_leaf) and E[t_p]; the sampler must reproduce both to ~0.05 (toBeCloseTo(_,1)). Cell 2\'s integrand is term.logProb + computeLogSub + computeLogIndel with branch lengths re-derived from the live ages, so it genuinely exercises the degree-2 observed-internal peel. ⚠ Cell 2 pins setBackend(\'ts\') so BOTH modes share one ColumnLogProb and the comparison is not a WASM-vs-TS f64 artefact.',
    successor: 'cargo #[ignore]d heavy lane in rust/src/engine/timetree/densities.rs tests. ⛔ MUST be driven IN-PROCESS: the native CLI REFUSES `--weight-fbd-sa > 0` under `--fbd` (bin/evolmoves/commands/mcmc.rs:283, mirroring TS fbdSampledAncestorUnsupportedReason), so no CLI-spawn successor exists. The backend pin translates to pinning ExecMode::Audit via ExecModeGuard so both modes share one peel.',
    size: 'M',
    blockers: 'nothing — both the toggle and the SA density are already Rust. Two cells plus a quadrature; cell 2 additionally needs the degree-2 observed-internal likelihood path exercised, which the engine supports.',
    ported:
      'rust/src/engine/timetree/densities.rs::the_prior_only_two_mode_quadrature_reproduces_the_reference_values,the_fbd_sa_toggle_reproduces_the_closed_form_two_mode_posterior',
    fixture: 'transcribed',
    threshold: 'inherited',
    provenanceWhy:
      '⛔⛔ PLAN CORRECTION — cell 1 CANNOT be driven by the production chain, and that is MEASURED not argued: every run_mcmc_native chain scores engine_likelihood, and with the reference\'s EMPTY-sequence cell-1 fixture the substitution half is 0 but the INDEL half is NOT constant (TKF92 still scores the empty→empty alignment per branch, which depends on the branch length ⇒ on t_p and on the mode).  A chain run against cell 1\'s tree-prior-only reference reports P(SA) = 0.7043 against the density\'s own 0.6431 — a 0.061 gap that IS the omitted indel factor.  ⇒ cell 1 is split: its DENSITY half is transcribed and pinned exactly (a 0.07 s FAST-lane cell asserting the quadrature reproduces the reference\'s recorded 0.6431 / 0.5586 to 5e-4), and its SAMPLER half is discharged by cell 2, which drives the same op 56 against a target that includes the tree prior AND exercises the degree-2 observed-internal peel.  ★ The cell-2 reference reproduces the reference suite\'s own recorded numbers DIGIT FOR DIGIT — P(SA) 0.4338, E[t_p] 0.6258 — from an independent Rust quadrature over the Rust engine\'s own likelihood, which is the transcription proof; chain emp 0.4298 / 0.6248.  THRESHOLD inherited (the reference\'s 0.05, on its own fixture, parameters, chain length and thinning) and MEASURED to bite, twice, in two DIFFERENT places: dropping the RJ proposal factor ∓ln(t_g−t_f) gives P(SA) 0.3460 (1.8× the bound) with t_p UNMOVED at 0.6264, while truncating the sa→leaf draw to U(t_f, t_f+0.8w) gives t_p 0.5722 with P(SA) at 0.4182 — INSIDE the bound.  Neither assertion subsumes the other.  ⚠ The reference\'s setBackend(\'ts\') pin has no Rust analogue (one ColumnLogProb implementation, no TS-vs-WASM split).  ⚠ A SHARED reference property recorded rather than fixed: non_root_internal_nodes / nonRootInternalNodes filter on degree>1 and do NOT exclude sampled ancestors, so nodeHeightSlide would slide an SA\'s fixed sampling age on BOTH tiers — unreachable from either CLI, and the cell therefore runs w_node_height 0 and lets the toggle\'s own sa→leaf U(t_f,t_g) draw mix t_p, which is the reference\'s resample.',
  },
  {
    suite: '_stat_db_finiteK_permove.test.ts',
    subject: 'the four production realign moves at a BINDING finite band width — alignBranch + alignNode driven through runMCMC (so the production dispatch threads config.bandWidth), and pruneGraftAlign (attach \'uniform\') + nniAlign (attach \'nn\') driven through the exported reattachMTM (ts/mcmc-runner.ts:3718). 8 cells = 4 moves × K ∈ {2,4}. Rust peers align_branch_move (rust/src/engine/align/moves.rs:372), align_node_move (:888), reattach_mtm_move (rust/src/engine/topology/moves.rs:159) — all already take band_width (MoveCtx field at align/moves.rs:265; native --band-width at bin/evolmoves/args.rs:441)',
    asserts: 'flux-balance',
    referenceTier: 'ts-only',
    reference: 'NO external reference and the header says so deliberately: "METHOD (model-independent reversibility, no oracle)" — at DB the ACCEPTED flux balances in each direction regardless of which π the chain converges to, which is exactly what makes it the right instrument for a direction-dependent banded envelope (the local-envelope-alignsubtree-db-broken ~30× footgun class, transposed from the local box to the BAND). The lumping is topologyKey ⊕ alignmentKey, the latter BuildMSA + multiLeafMatchKey (experiments/oracle/boss-dp.ts:395). Shared assertFluxDB gate: acceptedTotal>100, ≥1 reliable pair (≥25 each way), maxDev<0.5. Two fixtures: 3-leaf length-6 (alignment flux) and a SUPPRESSED trifurcating 4-leaf length-6 (topology+alignment flux, 2(n−3)=2 interchanges).',
    successor: 'needs W5-2; then a cargo #[ignore]d heavy lane with the same 8 cells. The engine side is complete — every one of the four moves already honours band_width and the native binary already exposes --band-width, so no engine work at all.',
    size: 'M',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_realigning_moves_are_detailed_balanced_under_a_finite_envelope',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_isolation_no_brlen.test.ts',
    subject: 'a mixed DISCRETE-state-move chain with treeScale and branchSlide zeroed — alignSubtree (1.0) + pruneGraftAlign (0.5) + pruneGraft (0.5) through runMCMC on the 3-leaf 01v10v1 fixture. Rust peers align_subtree_move (rust/src/engine/align/moves.rs:1227), prune_graft_move (rust/src/engine/topology/moves.rs:17), reattach_mtm_move-uniform (topology/moves.rs:159)',
    asserts: 'other',
    referenceTier: 'ts-only',
    reference: 'NONE, and that is the finding: maxDev over the (topology ⊕ alignment) lumping is computed and CONSOLE-LOGGED but never asserted. The file\'s own closing comment states it: "Soft assertion: report only. This is a diagnostic test." The ONLY expect() in the suite is `expect(samples.length).toBeGreaterThan(100)`. It also reads experiments/oracle/fixtures/cases/marginal_3leaf_…_01v10v1_target.json but consumes ONLY c.params and c.seq_A/B/C — the fixture\'s exact marginal is never touched, so despite the filename there is no oracle comparison. The lumping is multiLeafMatchKey-based like its siblings.',
    successor: 'needs W5-2; then a cargo #[ignore]d heavy lane. ⚠ The port should ADD the assertion the TS suite never had (maxDev < 0.5, the house flux threshold its siblings all use) — transcribing it faithfully yields a cargo test that cannot fail, which is the T-3 hazard reproduced inside the replacement tier.',
    size: 'S',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_discrete_only_chain_is_detailed_balanced',
    fixture: 'authored',
    threshold: 'chosen',
    provenanceWhy:
      "The REFERENCE ASSERTS NOTHING about its statistic here (its only `expect` is a non-vacuity floor on a collection size), so there was no bound to inherit and the port had to DECIDE one; the fixture is the shared Rust one. What was decided is recorded in WROTE_THE_MISSING_ASSERTION. \u26d4 Until 2026-12-06 two of these three shipped that decision with no declaration anywhere.",
  },
  {
    suite: '_stat_db_masco_skyline.test.ts',
    subject: '`mascot.NeSlide` — a `PositiveVectorSlide` (ts/phylogeo/mascot.ts:185, constructed :294) over the L·K flattened `mascot.Ne` slot (L=2 intervals × K=2 demes). Rust twin: `EngineState::run_move` arm 57 (rust/src/engine/state.rs:5022; σ = `mascot_ne_sigma`, stored DIRECTLY, not log-round-tripped).',
    asserts: 'invariance',
    referenceTier: 'mathematics',
    reference: 'An ANALYTIC product target with no code dependency at all: `Σ_k [2·ln Ne_k − 2·Ne_k]`, i.e. i.i.d. Gamma(3,2) per (interval,deme) entry. Each of the 4 marginal means must converge to E[Gamma(3,2)] = 1.5 ± 0.06. The mascot.test.ts (6)/(7) "analytic-target invariance" methodology: a correct Metropolis move leaves ANY target invariant.',
    successor: 'An ORDINARY cargo test (not a heavy lane — no likelihood is in the loop, so 60k iterations of 4-entry arithmetic is milliseconds in Rust), next to the Mode-2 code in `rust/src/engine/timetree/`. But it must drive the PRODUCTION arm 57, which is a `match` arm, not a callable fn ⇒ needs a propose-only seam factored out of state.rs:5022 (`fn mascot_positive_vector_slide(&mut Vec<f64>, sigma, rng) -> (idx, logHR)`), else the gate tests a hand-written replica. Fallback if the seam is refused: freeze the Ne marginal as a W3 golden cell.',
    size: 'S',
    blockers: 'An operator-level propose seam for arm 57. ⛔ This is the ONE suite in the batch where re-pointing the gate at the ENGINE\'s own target is NOT an escape: `mode2_log_prior`\'s Ne hyperprior is `ln(rate) − rate/Ne − 2·ln Ne` (rust/src/engine/timetree/dispatch.rs:387) = InverseGamma(1, rate), whose MEAN IS INFINITE, and the Mode-2 prior always adds `masco_log_density(tree,…)` (dispatch.rs:409) on top, so no analytic marginal survives. Seam, replica, or frozen golden — there is no fourth option.',
    ported: 'no',
  },
  {
    suite: '_stat_db_minimal_envelope.test.ts',
    subject: '`reattachMTM` under `minimalRealignEnvelope` (ts/mcmc-runner.ts:3718) + the pin set `crossTopologyPersistentPinColumns` (ts/mcmc-runner.ts:214), across PGA/NNIA/both-flags/4-taxon-PGA/reattachMtm-default/flank-erosion. Rust twins all exist: `reattach_mtm_move` (rust/src/engine/topology/moves.rs:159), `nni_move_impl` (:1004), `prune_graft_align_move` (:1095), `cross_topology_persistent_pin_columns` (rust/src/engine/topology/regraft.rs:48), `make_minimal_realign_band` (rust/src/kernels/envelope.rs:237).',
    asserts: 'flux-balance',
    referenceTier: 'ts-only',
    reference: 'The chain\'s OWN reverse-direction accepted-transition count — no external oracle. The lumping is `stateKey = topologyKey :: alignmentKey`: `topologyKey` = sorted DFS-derived leaf bipartitions (test-local, lines 41-58), `alignmentKey` = the per-BuildMSA-column multi-leaf match list rendered by `multiLeafMatchKey` (experiments/oracle/boss-dp.ts:395). Statistic: `maxZ = max|n_ij−n_ji|/sqrt(n_ij+n_ji) < 4` over pairs with ≥30 counts each way; `maxDev` (|log ratio|) < 0.5 as a backstop on 2 of 6 cells. Plus one non-vacuity `it` requiring a non-empty persistent pin set AND at least one attachment whose pruned root `x` is an INTERNAL node.',
    successor: 'An `#[ignore]`d cargo heavy lane built on W5-2\'s lumping helper. ★ The non-vacuity `it` (lines 142-163) ports TODAY as an ordinary cargo test with no blocker — `propose_attachment_point` (topology/attach.rs:135) + `cross_topology_persistent_pin_columns` are both Rust. ⛔ Deliverables 5 and 6 (lines 219-256) have NO Rust home as written — see blockers.',
    size: 'M',
    blockers: 'W5-2 (the (topology, alignment) flux lumping + the maxZ/maxDev reduction — `grep -rn \'flux|maxZ|detailed_balance\' rust/src rust/tests` returns ZERO, so no Rust flux harness exists). PLUS an attach-policy gap: Deliverables 5/6 pass `attach: {reach: Infinity, decay: 0.5}` (a `DistanceWeightConfig`) at K=4 + σ-pendant + minimal-env, and Rust\'s distance-weighted attach is wired ONLY into `slide_node_move`, which is hard-wired to K=1/inherited-pendant and threads neither minimal-env flag (moves.rs:1182-1186), while `reattach_mtm_move` supports only uniform or `attach_likelihood`. Resolve by re-pointing those two cells to `attach: \'likelihood\'` — which is what their own comments already claim they use.',
    ported: 'no',
  },
  {
    suite: '_stat_db_mixed_labeled_brlen.test.ts',
    subject: '`runMCMC` (ts/mcmc-runner.ts:3846) driving the 5-move production mix (alignSubtree 1.0 / pruneGraftAlign 0.5 / pruneGraft 0.5 / treeScale 0.5 / branchSlide 0.5) with `exponentialBranchLengthPrior(1)` + `maxBranchLength: 100` on a 3-leaf binary-alphabet fixture. Rust twin: `EngineState::step` (rust/src/engine/state.rs:1549) with w_align_subtree / w_prune_graft_align / w_prune_graft / w_tree_scale / w_branch_slide + `bl_prior_rate` + `max_branch_length`.',
    asserts: 'flux-balance',
    referenceTier: 'ts-only',
    reference: 'Its own reverse flux under TWO projections of the SAME chain output — (topology, alignment) and (topology, alignment, geometric branch-length bin; edges [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0], branches keyed by induced bipartition so the key is topology-relative) — broken out per move type. ⚠ REPORTED, NOT ASSERTED: both projections are `console.log`ged; the file\'s only `expect` is `samples.length > 100` (line 327).',
    successor: '★★ RE-SIZED IN VALUE 2026-12-20 (not in effort): the branch-length-bin projection is not a SECOND look at movers already covered — it is the ONLY flux coverage `treeScale` and `branchSlide` can ever have. ✔ MEASURED on the shipped per-move cell: in the (topology, alignment) lumping those two movers produce **ZERO** non-self transitions — 33 363 and 32 109 accepts, every one a SELF-LOOP — because neither changes topology or alignment, which is the whole of that key. No chain length fixes it; it is a property of the projection. ⚠ Until 2026-12-20 the per-move cell APPEARED to cover them, reporting maxDev 0.0016 / 0.0017 — an artifact of a separator key in `flux_report_pairs` that formed a dense reversible pair with every state at ratio ~1 by construction. With the artifact removed they correctly report "no pair dense enough to assess", and this row is where they get assessed instead. ⇒ A NEW `#[ignore]`d cargo heavy lane on W5-2\'s lumping, plus a bipartition-keyed branch-length-bin key (small: Rust already has `bipartitions_leaf_id`, state.rs:14). The port is the moment to DECIDE the threshold this file has never had — otherwise the successor is a 100k-iteration Rust test that cannot fail. ⚠ And set that threshold from the harness\'s OWN noise derivation at the configured floor (`|ln(a/b)|` sd ~ 2/sqrt(a+b), max over the assessed pairs ~ sd*z_max), NOT from the first observed value: the per-move cell\'s inherited 0.5 bound turned out to sit BELOW its own expected max at a 30-count floor, and only the artifact had been hiding it.',
    size: 'M',
    blockers:
      'nothing — PORTABLE TODAY.  ⚠ A STALE-BLOCKER CORRECTION, 2026-12-09: this row previously named W5-2 (and in some cases asserted that a grep for the lumping returns NOTHING).  ✔ MEASURED: topology_key / alignment_key / state_key are at rust/src/analysis/state_lumping.rs:55/118/151 and were USED by W5-50; the SBC harness (draw_tree_prior_truth_snis, snis_resample, normalised_rank, histogram_ranks, chi_squared_uniformity, caterpillar_tree) is in rust/src/stat_harness.rs; simulate_history is at analysis/simulator.rs:294.  ⇒ that clause is dead.  The row\'s own parenthetical already said the rest: \'the engine side needs nothing new: every move, weight, prior and cap in the config has a Rust field\', and the successor\'s one extra need (a bipartition-keyed branch-length-bin key) is satisfied by `bipartitions_leaf_id` (engine/state.rs:14). ⚠ The port must DECIDE the threshold this file has never had.',
    ported: 'rust/src/engine/topology/moves.rs::the_branch_length_movers_are_detailed_balanced_in_the_bin_projection',
    fixture: 'transcribed',
    threshold: 'derived',
    provenanceWhy:
      "FIXTURE transcribed: the reference's own 3-leaf binary fixture, the 5-move production mix at its " +
      "weights (alignSubtree 1.0 / pgAlign 0.5 / pruneGraft 0.5 / treeScale 0.5 / branchSlide 0.5), its " +
      "exponential bl prior and its maxBranchLength 100.  \u26a0 The first attempt used the local 4-taxon " +
      "flux fixture and that was a MEASURED mistake: 206640 distinct keys from 348187 accepts, about 1.7 " +
      "visits per state, so NOT ONE pair cleared the count floor in both directions and the flux report " +
      "had nothing to assess.  The reference's fixture gives 580.  " +
      "THRESHOLD derived, by the harness's own noise model and NOT inherited (the reference asserts " +
      "nothing): |ln(a/b)| has sd ~ 2/sqrt(a+b), so the max over the 16 assessed pairs is ~sd*z_max(16); " +
      "baseline over 3 seeds x 5 movers is 0.078-0.364, bound 0.5.  " +
      "\u2605 One DECISION that is the port's, not the reference's: the BIN RESOLUTION.  Swept at 700k, the " +
      "reference's own seven edges leave 0 of 5 movers assessable, 4 bins and 3 bins leave 3 of 5; ONE edge " +
      "at 0.5 leaves 5 of 5 with 18-51 pairs each.  A finer grid enlarges the state space faster than the " +
      "chain populates it, and a flux statistic over pairs nobody revisits is not a weaker measurement but " +
      "no measurement -- which is presumably why the reference only ever console.logged these numbers.",
  },
  {
    suite: '_stat_db_mixed_labeled_long.test.ts',
    subject: 'The same 5-move `runMCMC` production mix as `_stat_db_mixed_labeled_brlen` on the same 3-leaf fixture, at 1,000,000 iterations with DB snapshots at 100k/300k/500k/1M, driven through `runOrResumeMCMC` (ts/__tests__/__test_helpers__/stat-checkpoint.ts:47). Rust twin: `EngineState::step` (rust/src/engine/state.rs:1549).',
    asserts: 'flux-balance',
    referenceTier: 'ts-only',
    reference: 'Its own reverse flux on the (topology, alignment) lumping, per move type, snapshotted at 4 checkpoints so the CONVERGENCE RATE of maxDev is visible (the file\'s stated question: does the ratio tighten with iterations = slow mixing, or stay stuck = a real bug). ⚠ REPORTED, NOT ASSERTED: the only `expect` is `samples.length > 100` (line 283); the 10-hour timeout guards a test that cannot fail.',
    successor:
      "\u2605\u2605 RE-SIZED 2026-12-20, and the register's stated blocker is a PLAN CORRECTION. " +
      "This row needs NO resume-capable driver: `runOrResumeMCMC` is a COST workaround for a " +
      "10-hour TypeScript run, not part of the question. \u2714 MEASURED: the native 4 M-iteration " +
      "chain (1.9 M accepts) takes ~150 s, so nothing has to survive a kill/restart and the " +
      "snapshots are plain prefixes of one `state_key_trace`. \u21d2 an `#[ignore]`d cargo heavy " +
      "lane beside its two siblings, snapshotting `flux_report` at 3/10/30/100 % of the accepted " +
      "trace. " +
      "\u26d4\u26d4 THE ONE THING THE PORT HAD TO DECIDE, and it is not the bound: EVERY SNAPSHOT " +
      "MUST ASSESS THE SAME NUMBER OF PAIRS. \u2714 MEASURED on the SAME chain and the SAME prefix, " +
      "changing only the count floor 30 -> 60: the 3 % snapshot's qualifying pool falls 21 -> 14, it " +
      "then assesses 14 of 14 rather than 16 of 21, and the reported maxDev falls 0.2921 -> 0.1993 \u2014 " +
      "a third smaller, from two fewer draws, for a reason that has nothing to do with convergence. " +
      "The three LATER snapshots are UNMOVED either way, so the floor tilts the trend at exactly one " +
      "end, which is what makes it a confound rather than noise.",
    size: 'M',
    blockers:
      "nothing \u2014 PORTED. \u26a0 The previous entry's stated need (a cargo equivalent of " +
      "`runOrResumeMCMC`) was a MIS-SIZING, not a blocker: see the successor field. W5-2 shipped " +
      "in Phase B increment 10 and this row's earlier W5-2 clause had been dead since.",
    ported: 'rust/src/engine/topology/moves.rs::the_flux_deviation_tightens_as_the_chain_grows',
    fixture: 'transcribed',
    threshold: 'derived',
    provenanceWhy:
      "FIXTURE transcribed: the reference's own 3-leaf binary fixture and its 5-move production " +
      "mix at its weights, the same pair its two siblings use. " +
      "THRESHOLD derived, by the harness's own noise model and NOT inherited (the reference " +
      "asserts nothing): |ln(a/b)| has sd ~ 2/sqrt(a+b), so the max over the 16 assessed pairs " +
      "is ~sd*z_max(16); at full length the assessed pairs carry hundreds of counts and the " +
      "measured maxDev is 0.1565 / 0.1319 over two seeds against a 0.5 bound. " +
      "\u2605 But the bound is the LESSER of the two decisions. The cell's subject is the TREND, " +
      "and the trend's validity rests on a CONFOUND GUARD the reference never needed because it " +
      "asserted nothing: every snapshot must assess the SAME number of pairs, or a snapshot that " +
      "assessed fewer reports a smaller maximum for a reason unrelated to convergence. " +
      "\u26a0\u26a0 AND THE OBVIOUS ASSERTION WOULD HAVE BEEN FLAKY ON ITS OWN MOTIVATING DATA. " +
      "\u2714 Measured, 2 seeds x 4 prefixes: 0.2921 / 0.1700 / 0.2062 / 0.1565 and 0.2803 / " +
      "0.1493 / 0.1897 / 0.1319 \u2014 BOTH seeds RISE at 30 %, so the cell asserts the ENDPOINTS " +
      "and says so, rather than a monotone decline that happens to hold on one seed.",
  },
  {
    suite: '_stat_db_mixed_moves.test.ts',
    subject: '`runMCMC` (ts/mcmc-runner.ts:3846) on the same 5-move production mix / 3-leaf fixture as its two siblings, 100k iterations, thinning 1. Rust twin: `EngineState::step` (rust/src/engine/state.rs:1549). Its stated target is cross-move bookkeeping: bugs where each move passes DB in isolation but the MIX breaks it at the joint level.',
    asserts: 'flux-balance',
    referenceTier: 'ts-only',
    reference: 'Its own reverse flux on the (topology, alignment) lumping (`topologyKey` :: `alignmentKey` via `multiLeafMatchKey`), over the top-10 visited states with ≥30 transitions each direction. ★ Unlike its two `mixed_labeled_*` siblings this one IS a gate: `expect(maxDev).toBeLessThan(0.5)` at line 253. Header is explicit that treeScale/branchSlide are self-loops in this projection, so a Jacobian bug in them is INVISIBLE here (that is what `_stat_db_mixed_labeled_brlen`\'s bl-bin projection is for).',
    successor: 'An `#[ignore]`d cargo heavy lane on W5-2\'s lumping. This is the cheapest of the three `mixed_*` rows and should land FIRST — it is the one that carries a threshold, so it is the one that validates the shared lumping helper.',
    size: 'S',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_mixed_move_chain_is_detailed_balanced',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_monophyly_constrained.test.ts',
    subject: 'The Extension-I monophyly support restriction — `monophylyConstraintTerm` (ts/timetree/monophyly.ts:148) supplying `attachmentPolicy.candidateFilter` (:167) — applied to the Mode-2 dated `reattachMTM` (K=4, uniform attach, `dated: {ucln, reach: ∞}`) with constant-coalescent + UCLN, on a 5-leaf tree constrained to keep {A,B} a clade. Rust twins all exist: `graft_keeps_clades` (rust/src/engine/timetree/state.rs:531), `is_monophyletic_clade` (:490), the symmetric fwd+rev filter at rust/src/engine/topology/moves.rs:695-698, and the −∞ root-monophyly indicator at rust/src/engine/timetree/dispatch.rs:978.',
    asserts: 'flux-balance',
    referenceTier: 'ts-only',
    reference: 'TWO references. (1) A hard support claim with no oracle: `violations === 0` — every accepted state must keep {A,B} monophyletic, checked with `isMonophyletic` (ts/tree.ts) whose Rust twin `is_monophyletic_clade` already exists. (2) The chain\'s own reverse flux on the (topology, alignment) lumping over the top-14 cells, ≥25 counts each way, `maxDev < 0.5`. Plus a second `it` as the non-vacuity control: WITHOUT the term the same move DOES break {A,B} within 4000 iterations, so (1) is a real restriction, not a vacuous one.',
    successor: 'An `#[ignore]`d cargo heavy lane driving the Mode-2 dated topology move (MT 54 timeValidSlideMtm at K=4, reach ∞) with `Mode2State.monophyly_clades` populated and the Ne-Gibbs weight at 0 (the fixed-Ne coalescent the suite uses), on W5-2\'s lumping. The non-vacuity control is the same lane with `monophyly_clades` empty — which the Rust code already documents as the inert case (moves.rs:698).',
    size: 'M',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_monophyly_constrained_dated_move_is_detailed_balanced',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_mutsel.test.ts',
    subject: 'The AA-mode `fitnessSlide` — `MutSelFitnessSlideOperator` (ts/substmodels/mutsel.ts:335), a per-amino-acid ADDITIVE symmetric random walk so the proposal Hastings ratio is 0 — with K/N (Lys/Asn) free and A the pinned reference. Rust twin: arm 63 (rust/src/engine/state.rs:3218) with `codon_mode = false` over `build_mutsel_rate_matrix` (rust/src/models/codon.rs:391).',
    asserts: 'grid-or-quadrature',
    referenceTier: 'rust-already',
    reference: 'A 9×9 (GN=8) grid over (F_K, F_N) ∈ [−4,4]² of `computeLogSub(h, buildMutSelRateMatrix(F, κ=2, φ)) + 2·logN(·; 0, 2)` (each cell a fresh 61-codon MutSel-Q eigendecomposition), bilinearly interpolated, with reference mean/sd from 201×201 fine-mesh integration of the SAME interpolant. Explicitly NOT a likelihood check — `mutsel.test.ts` separately pins `override == computeLogSub`, reversibility and the flat-fitness reduction, so this gate isolates the MOVE.',
    successor: 'An ordinary cargo test, same (a)/(b) route choice as `_stat_db_mutsel_codon`: (a) keep the interpolant behind an arm-63 propose seam, or (b) quadrature the exact posterior and drive the production arm (sound because the indel factor is fitness-independent — the suite says so itself). Route (b) preferred.',
    size: 'M',
    blockers: 'Nothing on route (b). Route (a) needs the arm-63 propose seam. ⚠ Costing note I could not measure: under (b) each iteration rebuilds a 61×61 eigendecomposition (π depends on fitness), so 40k iterations may push this into an `#[ignore]`d lane — unverified, since I was not permitted to build.',
    ported:
      'rust/src/engine/submodels/site_classes.rs::the_mutsel_amino_acid_fitness_slide_samples_its_own_posterior',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "MEASURED LOOSER THAN THE REFERENCE, and undeclared until the 2026-12-06 audit. The reference's tolerances are tighter than the port's and the port states no derivation for its own. This row is a KNOWN DEBT: the bound must be re-derived by measuring a clean multi-seed baseline AND a perturbation that breaks the thing the cell exists to catch, and set between them. Specifically: reference mean 0.15*sd+0.05 / spread 0.2*sd+0.05 vs the port's (0.15, 0.25) \u2014 the additive slack dropped and the spread loosened; the correlation tolerance 0.12 is chosen outright. Threshold re-DERIVED 2026-12-06 (audit H-1), and the measurement CHANGED THE ANSWER rather than merely documenting it: baseline 0.0128/0.0115*sd (means) and 0.0045/0.0100*sd (spreads), but biasing the additive fitness proposal by 0.05*sigma \u2014 which breaks the symmetry that makes this slide's logHR = 0 correct \u2014 moves the means only to 0.102/0.0954*sd, BELOW the old 0.15 bound. The cell could not fail against a real defect class. Bound now (0.08, 0.12), above a measured baseline and below a measured break, and the perturbation now fails it. \u26a0 The correlation tolerance 0.12 remains CHOSEN and has no power here (baseline 0.0036, perturbed 0.0030) \u2014 declared, not relied on.",
  },
  {
    suite: '_stat_db_mutsel_codon.test.ts',
    subject: 'The CODON-mode `fitnessSlide` (`MutSelFitnessSlideOperator`, ts/substmodels/mutsel.ts:335; term built by `mutSelPrior({fitnessMode:\'codon\'})` :466) on two SYNONYMOUS Lys codons AAA/AAG — the degree of freedom the AA-level parameterisation structurally CANNOT express. Rust twin: arm 63 (rust/src/engine/state.rs:3218) with `MutSelModel.codon_mode = true` (rust/src/engine/submodels/config.rs:556) over `build_mutsel_rate_matrix_codon` (rust/src/models/codon.rs:303).',
    asserts: 'grid-or-quadrature',
    referenceTier: 'rust-already',
    reference: 'A 9×9 (GN=8) 2-D grid over (F_AAA, F_AAG) ∈ [−4,4]² of `computeLogSub(h, buildMutSelRateMatrixCodon(F, κ=2, φ)) + 2·logN(·; 0, 2)` — each cell a fresh 61-codon eigendecomposition — then a BILINEAR INTERPOLANT of that grid, with the reference marginals obtained by 201×201 fine-mesh integration of the SAME interpolant. Header\'s exactness argument (verified, and it is load-bearing): reference ≡ MCMC target, so the comparison is valid at ANY grid resolution; coarseness only affects fidelity to the true continuous posterior, which is not under test.',
    successor: 'An ordinary cargo test. ★ Two routes, and the choice is substantive. (a) Keep the interpolant ⇒ needs a propose-only seam for arm 63 (today proposal + `engine_likelihood` + accept are one block). (b) DROP the interpolant and quadrature the EXACT posterior, driving the production arm — sound precisely because of the suite\'s own header argument that the indel factor is fitness-independent and cancels from every acceptance ratio, so the engine\'s extra terms are constant in the sampled coordinate. Route (b) is strictly stronger (it tests the production target, not a 9×9 interpolant of it) and needs no engine change.',
    size: 'S',
    blockers: 'Nothing on route (b) — `build_mutsel_rate_matrix_codon` (models/codon.rs:303) and `engine_log_sub` (rust/src/engine/likelihood.rs:73) both exist, and Rust\'s `parse_tree_and_msa` tokenises fixed-width codon rows (rust/src/io/mod.rs:321). Route (a) needs the arm-63 propose seam. Either way the tolerances (`0.15·sd + 0.05` etc.) must be re-derived under (b), since "exact at any grid resolution" stops holding.',
    ported:
      'rust/src/engine/submodels/site_classes.rs::the_mutsel_codon_fitness_slide_samples_its_own_posterior',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "MEASURED LOOSER THAN THE REFERENCE, and undeclared until the 2026-12-06 audit. The reference's tolerances are tighter than the port's and the port states no derivation for its own. This row is a KNOWN DEBT: the bound must be re-derived by measuring a clean multi-seed baseline AND a perturbation that breaks the thing the cell exists to catch, and set between them. Specifically: as its amino-acid sibling: reference spread 0.2*sd+0.05 vs the port's 0.25. Threshold re-DERIVED 2026-12-06 (audit H-1), and the measurement CHANGED THE ANSWER rather than merely documenting it: baseline 0.0128/0.0115*sd (means) and 0.0045/0.0100*sd (spreads), but biasing the additive fitness proposal by 0.05*sigma \u2014 which breaks the symmetry that makes this slide's logHR = 0 correct \u2014 moves the means only to 0.102/0.0954*sd, BELOW the old 0.15 bound. The cell could not fail against a real defect class. Bound now (0.08, 0.12), above a measured baseline and below a measured break, and the perturbation now fails it. \u26a0 The correlation tolerance 0.12 remains CHOSEN and has no power here (baseline 0.0036, perturbed 0.0030) \u2014 declared, not relied on.",
  },
  {
    suite: '_stat_db_mutsel_sites.test.ts',
    subject: 'TWO kernels. Part 1: `siteMutsel.reassignGibbs` (ts/substmodels/mutsel-sites.ts:270) + `siteMutsel.weightGibbs` (:308) with the K=3 profiles held FIXED. Part 2: `siteMutsel.fitnessSlide` (:338) at K=1, where the mixture likelihood is bit-identical to global MutSel. Rust twins: `mutsel_sites_reassign_sweep` (rust/src/engine/submodels/site_classes.rs:760) + `block_gibbs::sample_dirichlet` (arms 75/76, state.rs:2499) and arm 77 (state.rs:3529).',
    asserts: 'closed-form',
    referenceTier: 'rust-already',
    reference: 'Part 1 (the header\'s "decisive gate") is a CLOSED FORM with no Monte-Carlo reference: `P(z_0=a, z_1=b) ∝ E_w[w_a w_b]·f_0(a)·f_1(b)` with `E_w[w_a w_b] = (δ + 1[a=b])·δ / (Kδ(Kδ+1))` under `w ~ Dir(δ·1_K)`, and `f_h(k) = exp(ColumnLogProb(col_h | Q(F^{(k)})))`; the augmented (z,w) Gibbs must reproduce the z-marginal to TV < 0.03, with the same-class mass matched to 0.03. Part 2 is the `_stat_db_mutsel` bilinear-interpolant grid (9×9 over (F_K, F_N), 201×201 fine-mesh marginals of the same interpolant).',
    successor: 'TWO cargo tests. ★ Part 1 ports TODAY with NO seam and no interpolant decision — it is the ONLY slide-free row in this batch: both ops are kind:\'gibbs\' (always-accept) and both already exist as standalone Rust fns (`mutsel_sites_reassign_sweep`, `sample_dirichlet`), and the per-(column, profile) `f_h(k)` comes straight from `column_log_prob_probspace` (rust/src/kernels/felsenstein_probspace.rs:252) + `build_mutsel_rate_matrix` (models/codon.rs:391). Part 2 inherits the route (a)/(b) choice from `_stat_db_mutsel`.',
    size: 'L',
    blockers: 'Nothing for Part 1. Part 2: as `_stat_db_mutsel` — route (b) needs nothing, route (a) needs the arm-77 propose seam. Sizing is L because the file is two gates with two DIFFERENT references, not one gate twice.',
    ported: 'rust/src/engine/submodels/site_classes.rs::the_class_and_weight_gibbs_reproduce_the_closed_form_class_pair_posterior,at_k_equals_one_the_sites_factor_is_bitwise_the_global_mutsel_factor',
    fixture: 'adapted',
    threshold: 'inherited',
    provenanceWhy:
      "K, delta and kappa transcribed; tree, columns and profiles are the port's. The TV bound 0.03 is the reference's own, on the closed-form class-pair statistic, which compares two probability vectors and so does not depend on the fixture.",
  },
  {
    suite: '_stat_db_nni.test.ts',
    subject: 'NNI (MT 10) and NNIA (MT 11) = `reattachMTM {K:1, pendant:\'inherited\', attach:\'nn\'}` via `nnAttachmentProposal` (ts/mcmc-runner.ts:498) over `enumerateNNIMoves` (:460), on a SUPPRESSED (trifurcating-root, all-internal-degree-3) 6-leaf fixture with within-pair-identical leaves. Rust twins: `nni_move_impl` (rust/src/engine/topology/moves.rs:1004) + `enumerate_nni_moves` (:933).',
    asserts: 'flux-balance',
    referenceTier: 'ts-only',
    reference: 'The chain\'s own reverse flux, with the key SWITCHED by cell: topology-ONLY for NNI (fixed MSA), (topology, alignment) for NNIA. Top-12 cells, ≥25 counts each way, `maxDev < 0.5`, plus `acceptedTotal > 100` and `dbPairs > 0` (so the move must actually mix topologies). ⚠ Header\'s own stated limit, which I verified is honest: a per-state flux test validates REVERSIBILITY and is BLIND to a missing selection weighting; the symmetry rests on the by-construction 2(n−3) count-invariance argument — and Rust already pins that invariance independently at moves.rs:1067.',
    successor: 'An `#[ignore]`d cargo heavy lane on W5-2\'s lumping, two cells (realign off / on) over `nni_move_impl`. The topology-only key needs no new code at all — Rust\'s `bipartitions_leaf_id` (state.rs:14) IS it; only the NNIA cell needs the multi-leaf alignment half. Rust accepts the trifurcating fixture (`reject_multifurcating`, rust/src/io/mod.rs:36, refuses only degree > 3).',
    size: 'S',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_nni_move_is_detailed_balanced',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_partition_rate.test.ts',
    subject: '`partition.rateSlide` = `partitionRateSlideOperator` (ts/substmodels/partition-rate.ts:453) — a Dirichlet random-walk (κ=300) on the K=2 rate-mass simplex `q`, whose single free coordinate q_0 makes the marginal 1-D. Rust twin: arm 82 (rust/src/engine/state.rs:3750) over `partition_log_sub_h` (rust/src/engine/submodels/partition.rs:20) + `partition_log_prior` (:63), with `PartitionResident.rate_kappa` (rust/src/engine/submodels/config.rs:1300).',
    asserts: 'grid-or-quadrature',
    referenceTier: 'rust-already',
    reference: 'A 4001-point 1-D grid over q_0 ∈ [0,1] of `partitionedLogSub(h, baseQ, labels, r_k = q_k/p_k) + logDirichletDensity(q; 1, 1)`, held as a piecewise-LINEAR DENSITY (so the same interpolant is both integrated and sampled), with exact-trapezoid mean/variance and a 45-step bisection quantile; self-validated by re-computing the summary at GRID_N/2 and requiring agreement to 1e-5. Mode sits at the simplex BOUNDARY (q25 < 0.02) and the gate deliberately keeps that mass rather than demanding an interior mode.',
    successor: 'An ordinary cargo test. Both halves of the reference are already Rust (`partition_log_sub_h`, `block_gibbs::log_dirichlet_density`); the quadrature + bisection quantile is ~60 lines of arithmetic. Route (b) is sound here too and for a non-obvious reason worth recording: `partition_log_sub_h` scales a History CLONE\'s branch lengths by r_k, so the REAL history\'s lengths never move ⇒ the indel factor and the bl prior are both q-independent and cancel, exactly as the suite\'s header asserts.',
    size: 'M',
    blockers: 'Nothing on route (b). Route (a) (keeping the piecewise-linear interpolant) needs the arm-82 propose seam.',
    ported:
      'rust/src/engine/submodels/partition.rs::the_partition_rate_slide_samples_its_own_posterior',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "MEASURED LOOSER THAN THE REFERENCE, and undeclared until the 2026-12-06 audit. The reference's tolerances are tighter than the port's and the port states no derivation for its own. This row is a KNOWN DEBT: the bound must be re-derived by measuring a clean multi-seed baseline AND a perturbation that breaks the thing the cell exists to catch, and set between them. Specifically: reference mean 0.12*sd+0.01 / q50 0.15 / q25,q75 0.18 / sd 0.18 vs the port's (0.15, 0.25). Threshold re-DERIVED 2026-12-06 (audit H-1): baseline 0.0013*sd mean / 0.0325*sd spread against a measured break (the Dirichlet-RW Hastings dropped) at 0.182*sd. \u26a0 That window is NARROW \u2014 about 6x, against the ~25x the omega/nu cells enjoy \u2014 so the bound is set INSIDE it at (0.08, 0.12) rather than restored to the reference's, whose 0.18 spread would NOT fail this perturbation.",
  },
  {
    suite: '_stat_db_partition_unlinked.test.ts',
    subject: '`partition.freqSlide` and `partition.exchSlide` — both the one `perCategorySimplexSlideOperator` (ts/substmodels/partition-rate.ts:525) — over `partitionedUnlinkedLogSub` (:234), i.e. per-category own-GTR models. Rust twins: arms 83/84 (rust/src/engine/state.rs:3787) over `partition_log_sub_h` with `unlinked = true`, carrying `freq_kappa`/`exch_kappa`/`a_freq`/`a_exch` on `PartitionResident` (rust/src/engine/submodels/config.rs:1294-1302).',
    asserts: 'grid-or-quadrature',
    referenceTier: 'rust-already',
    reference: 'Part 1 ("a true DB test, per category"): two 61-point 1-D grids of the EXACT target `partitionedUnlinkedLogSub + Σ_k logDirichletDensity(π_k; 1, 1)` over each category\'s π_0, on a BINARY alphabet where a category\'s whole GTR reduces to one free scalar (its exchangeability is the trivial 1-vector, normalised away) and the two categories are independent given the fixed alignment. Part 2: a RECOVERY ordering on DNA — the transition-biased category\'s mean transition-exchangeability fraction (ρ_AG+ρ_CT)/Σρ must exceed the transversion-biased one\'s. ★ The SIBLING DISCRIMINATOR, and the header states it plainly: this suite drives against the EXACT target recomputed every iteration, with NO interpolant — unlike `_stat_db_partition_rate`.',
    successor: 'An ordinary cargo test, and the EASIEST row in the batch: portable TODAY with no seam and no interpolant decision, because the suite already targets the exact likelihood the production arm computes. Drive arms 83/84 with `w_freq`/`w_exch` > 0 and `w_rate` = 0, read `rs.freqs`/`rs.exch` per iteration; the engine\'s extra terms (indel, bl prior, the q-Dirichlet) are all constant in the sampled coordinate, so the partition-only grid stays the right reference.',
    size: 'M',
    blockers: 'Nothing. ⚠ Unmeasured: Part 2 runs 30k iterations each recomputing `partitionedUnlinkedLogSub` over 8 columns with per-category GTR rebuilds, so it may want an `#[ignore]`d lane — I could not benchmark.',
    ported:
      'rust/src/engine/submodels/partition.rs::the_unlinked_frequency_slide_samples_each_category_posterior; rust/src/engine/submodels/partition.rs::the_transition_biased_category_recovers_more_transition_exchangeability',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "PART 1 fixture adapted (12 columns, alternating labels, where the reference uses 8 contiguous); PART 2 fixture TRANSCRIBED \u2014 the reference's own tree, its eight DNA columns and its 1-4/5-8 partition. \u26d4 Part 2 had NOT been ported, on a stated reason that is measurably wrong: it said 'on a binary alphabet exchSlide is a no-op', which describes the PORT's Part 1 fixture, while the reference's Part 2 is explicitly DNA with six exchangeabilities per category. Ported 2026-12-06 and STRONGER than the reference, which drives the two operators in a hand-written MH loop: this runs the production chain through run_mcmc_native, so a defect in the arm-83/84 dispatch is visible. MEASURED transition-fraction 0.6282 (transition data) vs 0.2664 (transversion data) against a uniform 0.3333, and the verdict INVERTS to 0.2462/0.6398 under a swapped category mapping. \u26a0 Part 1's tolerance is still the looser CHOSEN one and remains owed (debt row H-1). Part 1's threshold re-DERIVED 2026-12-06 (audit H-1): baseline 0.0294*sd mean / 0.0065*sd spread against a measured break (the per-category Dirichlet-RW Hastings dropped) at 0.308*sd; bound now (0.10, 0.12), tighter than the reference in every role.",
  },
  {
    suite: '_stat_db_pga_mtm_wz.test.ts',
    subject: 'the `w_z` augmented-target reattach weight, assembled TEST-LOCALLY by `pgaForwardInstrumented` (_stat_db_pga_mtm_wz.test.ts:130), a declared "faithful copy of pruneGraftAlignForward (ts/mcmc.ts:1909-1986)"; the control arm is the committed `PruneGraftAlign` logHR `(h2−h1)+(p1−p2)+Δtarget`. Rust twins: `prune_graft_align_forward` (rust/src/engine/topology/regraft.rs:353) + `reattach_weight` (regraft.rs:115)',
    asserts: 'flux-balance',
    referenceTier: 'both',
    reference: 'NO external oracle — the chain\'s own reverse accepted-transition count: `max|log(n_ij/n_ji)| < 0.5` over the top-12 lumped states with ≥30 accepts each way. A PGA-control arm re-runs the identical harness with the validated PGA logHR, as a fixture/state-keying validator (it must pass). Non-vacuity = `adjacentLnMoves > 400` so the path-lifts P(phi_b|a_b) < 1 often (else w_z ≡ PGA vacuously)',
    successor: '`#[ignore]`d heavy lane, IN-LIB (`rust/src/engine/topology/` `#[cfg(test)]` — the fns are `pub(crate)`), driving `prune_graft_align_forward` + `reattach_weight`. ★ Every w_z quantity the TS test hand-reconstructed is ALREADY a named field of Rust\'s `PgaBreakdown` (regraft.rs:91-109: `log_prob_align_fwd/rev`, `src_lift_sum`, `dest_lift_sum`, `log_prob_mid_fwd/rev`, `len_ln`, `len_ik`, `log_lh_prime/history`), and `pub fn engine_prune_graft_align_forward` (:711) + `pga_breakdown_json` (:619) expose them as JSON for an out-of-crate driver ⇒ no hand-copy of the forward is needed on the Rust side',
    size: 'M',
    blockers:
      "nothing — PORTED 2026-12-07.  \u26d4\u26d4 AND THIS ROW'S OWN 2026-12-05 NOTE IS CORRECTED BY " +
      "MEASUREMENT: it said the FLUX half is 'already DISCHARGED ... STRICTLY STRONGER' by the two " +
      "production flux cells.  True for BALANCE, false for the LIFT. \u2714 Dropping dest_lift_sum " +
      "entirely, and separately SWAPPING dest/src, leaves BOTH flux cells green on BOTH fixtures " +
      "(maxDev 0.0870 / 0.1212 and 0.0910 / 0.1119 against a 0.5 bound).  \u2605 That is CORRECT rather " +
      "than a gap, and it re-derives the suite's own thesis operationally: Sum_phi P(phi|a) = 1 per " +
      "branch, so pi_aug = pi * prod_b P(phi_b|a_b) has the SAME H-marginal as pi and the lumped-H flux " +
      "is invariant to the lift terms BY CONSTRUCTION.  \u21d2 the instrument that would see a " +
      "mis-specified augmentation is the OCCUPANCY kind (visit_ratio_tests), not a flux cell — the " +
      "W5-33 lemma in a new place.  What the ported cells supply is the reference's NON-DEGENERACY " +
      "condition (the term is exercised) plus the proof that its adjacency counter means what its " +
      "comment says.",
    ported: 'rust/src/engine/topology/moves.rs::the_pga_path_lifts_are_non_trivial_on_the_adjacent_insdel_fixture,the_prune_graft_align_move_is_detailed_balanced_with_adjacent_insdel',
    fixture: 'transcribed',
    threshold: 'derived',
    provenanceWhy:
      "The reference's OWN adjacent-ins/del fixture, transcribed: ((A:0.4,B:0.4)P:0.3,C:0.6)R on the " +
      "binary alphabet with 01010/10101/00110 at lambda 0.25 / mu 0.30 / r 0.5.  Porting the FIXTURE was " +
      "the point: MEASURED, the Rust flux fixture data() at lambda 0.05 / mu 0.06 has only 0.638 % of " +
      "(state,branch) pairs carrying an ambiguous gap region against this one's 7.112 %, an 11x gap, so " +
      "the path-lift terms are ~1 almost everywhere there and the reference's non-degeneracy condition " +
      "could not be met on it.  Thresholds derived: the equivalence is EXACT (0 disagreements over " +
      "400 000 pairs, no tolerance at all) and the ambiguity rate is expressed as a RATE (> 2 %) rather " +
      "than the reference's bare count, which depends on its own iteration count.",  },
  {
    suite: '_stat_db_prunegraft.test.ts',
    subject: '`PruneGraft` (alignment-free SPR) — imported from ts/mcmc.ts at :27 — under the same hand-replicated geometry pick + manual length correction, with the LaTeX `\\prunegraft` i/l conventions its header documents. Rust: `prune_graft_forward` (regraft.rs:139) / `prune_graft_move` (engine/topology/moves.rs:17), CLI `--weight-spr`',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'reverse accepted-transition counts of the same chain (top-10 states, ≥30 each way, `maxDev < 0.5`, plus `acceptedTotal > 100`) on the 3-leaf `01v10v1` oracle-fixture parameters, 100k iters',
    successor: '`#[ignore]`d heavy lane over `prune_graft_forward` in-lib, or CLI `mcmc --weight-spr <w>` (all other weights 0) + `--sample-histories`. The `pub fn engine_prune_graft_forward` (regraft.rs:696) export is an alternative out-of-crate driver',
    size: 'S',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_prune_graft_move_is_detailed_balanced',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_prunegraftalign.test.ts',
    subject: '`PruneGraftAlign` (SPRA) — imported from ts/mcmc.ts at :29 — driven by a hand-replicated `tryPruneGraftMove` geometry pick (internal node, i-on-root-path, x, target branch) plus a manual `logLengthCorrection = log ℓ_ln − log(ℓ_ij+ℓ_jk)`. Rust: `prune_graft_align_forward` (regraft.rs:353) / `prune_graft_align_move` (engine/topology/moves.rs:1095), CLI `--weight-spra`',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'reverse accepted-transition counts of the same chain (top-10 states, ≥30 each way, `maxDev < 0.5`), over TWO fixtures: the 3-leaf `01v10v1` oracle-fixture parameters (100k iters) and a high-indel adjacent-ins/del 3-leaf fixture (50k) whose non-vacuity pin is `adjacentLnMoves > 800` — the regime where the two restored path-lift terms are < 1',
    successor: '`#[ignore]`d heavy lane: either in-lib over `prune_graft_align_forward`, or CLI-level `mcmc --weight-spra <w>` with every other weight 0 + `--sample-histories`, i.e. the shape `_stat_db_engine_reattach.test.ts:31-38` already proves. Driving the production `prune_graft_align_move` (uniform attach, Jacobian inside `reattach_weight`) rather than the bespoke picker is acceptable and stronger — W5-5\'s acceptance is the VERDICT, not the bytes',
    size: 'M',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_prune_graft_align_move_is_detailed_balanced',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_realign_only_when_necessary.test.ts',
    subject: 'the `realignOnlyWhenNecessary` downgrade (F2.10 Part 1) inside `reattachMTM(..., {realign:true, K:1, pendant:\'inherited\', attach:\'nn\', realignOnlyWhenNecessary:true})` = nniAlign, plus `allMatchesPersistent`/`neighboursOf`/`enumerateAttachmentCandidates` (ts/mcmc-runner.ts:32-33). Rust: `nni_move_impl` (engine/topology/moves.rs:1004) + `all_matches_persistent` (:983), CLI `--weight-nnia` + `--no-realign-only-when-necessary` (args.rs:449-450, default ON)',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'test 2 (the gate): reverse accepted counts of the same chain — top-16 states, ≥20 each way, `maxDev < 0.5`, with `devs.length > 0` forcing real topology mixing on a mixed-gap 6-leaf trifurcating fixture. Test 1 (cheap, non-statistical): a pure structural enumeration over the START fixture asserting `0 < persistent < total` so the flag genuinely mixes PG (downgrade) and PGA (realign)',
    successor: 'SPLIT. Test 1 is a PLAIN cargo test today — all three fns are Rust-side (`neighbours_of` attach.rs:35, `enumerate_attachment_candidates` attach.rs:111, `all_matches_persistent` moves.rs:983); ⚠ Rust\'s `enumerate_attachment_candidates` takes 4 args with no `nniOnly` flag (NNI lives in `enumerate_nni_moves`), so the TS `false` arm maps directly. Test 2 is an `#[ignore]`d heavy lane over `nni_move_impl` with `realign_only_when_necessary = true`',
    size: 'S',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_realign_only_when_necessary_downgrade_is_detailed_balanced',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_reattach_mtm.test.ts',
    subject: '`reattachMTM` (ts/mcmc-runner.ts:19) in FOUR live configs that map onto THREE different Rust fns: Gate 1 K=1 inherited/uniform + Gate 2 K=4 σ=1 resampled pendant under Exp(2) bl prior → `reattach_mtm_move` (engine/topology/moves.rs:159, realign=true only); Gate 3 `realign:false` K=1 (PGMTM) → `prune_graft_move` (:17); Gate 4 `attach:{reach:∞, decay:0.5}` K=1 → `slide_node_move` (:1189, realign=true) + `distance_attach_log_hr` (attach.rs:409)',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'reverse accepted counts of the same chain (top-12, ≥30 each way, `maxDev < 0.5`) on a divergent-length-5 4-leaf fixture at λ=0.25/μ=0.30/r=0.5 — chosen non-degenerate so the path-lifts are frequently < 1 (a trivial-lift fixture would pass vacuously). Gate 2 uses a proper Exp(2) per-branch prior; Gate 4\'s `decay=0.5` makes `log Z_fwd − log Z_rev` genuinely non-zero',
    successor: '`#[ignore]`d heavy lane, in-lib, but as THREE cargo cases not one (reattach / prune-graft / slide-node), or CLI-level `--weight-spra-pendant-mtm` / `--weight-spr` / `--weight-slide-node-align` each in isolation + `--sample-histories`. ⛔ Gate 5 must NOT be ported in its flux form — it is permanently `it.skip`\'d with a MEASURED vacuity reason and its successor is named in prose: marginal recovery of the pendant-length distribution vs an independent grid/IS reference',
    size: 'M',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_reattach_mtm_move_is_detailed_balanced',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_report.test.ts',
    subject: 'NOT a kernel gate — a 34-line wrapper that SPAWNS `npx tsx ts/experiments/diag-db-report.ts` (356 lines) and asserts only `fs.existsSync(db-report.md)` + three heading regexes. The report itself runs an alignSubtree-only `runMCMC` (moveWeights alignSubtree:1, everything else 0) with an `onProposal` hook reading `breakdown.logTargetHistory` / `.logTargetHistoryPrime`',
    asserts: 'other',
    referenceTier: 'ts-only',
    reference: 'NONE external. It computes a per-state bias `visits/exp(logπ)` normalised by the MEDIAN ratio over the top-10 most-visited states, plus a Poisson-σ z-score, and tabulates per-pair `nProp/nAcc` in both directions — a self-consistency DIAGNOSTIC, never asserted numerically. The three regex assertions are structural',
    successor: '✔ SHIPPED 2026-12-10 as `rust/src/analysis/trace_diag.rs::the_report_reproduces_the_reference_and_its_z_score_is_the_wrong_statistic`, beside W5-33\'s occupancy cell (same fixture, same alignSubtree-only chain). ★ It rests on a NEW engine channel — the PROPOSAL-level recorder (port-debt H-9): a thread-local written at `align_subtree_move`\'s accept test, where BOTH endpoints and both their log-targets still exist, which is exactly the reference `onProposal(h_pre, h_proposed, …, breakdown)` payload. ⚠ The row correctly predicted Rust has no `onProposal` hook; its suggested workaround (rebuild from the sampled-history stream) is NOT what shipped and could not have worked — that stream is accepted-only, so a REJECTED proposal has no target and no density there, and the per-pair nProp table is exactly the part that needs them.',
    size: 'S',
    blockers:
      'nothing — PORTED. W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    fixture: 'transcribed',
    threshold: 'derived',
    provenanceWhy: 'FIXTURE transcribed whole — the reference\'s own oracle case (lam .08 mu .11 r .37, ((A:0.25,B:0.55)P:0.12,C:0.8)R, A=0101 B=01 C=01 binary), its own chain (alignSubtree ONLY, expansion 0.6, FULL envelope, seed 20260524, 200k iters, burn 0), and its own published 17-row catalog. ★★ THE CHAIN IS REPRODUCED EXACTLY: distinct states 355, ref ratio 8.874e10 and ALL 17 flagged rows (visits, logpi to 3dp, z to 2dp) match the live reference ROW FOR ROW, in its own order — in 10.2 s against the reference\'s 800 s (79x). THRESHOLDS derived from measurement. ⛔⛔ AND THE PORT MEASURED THAT THE REPORT\'S OWN z-SCORE IS THE WRONG STATISTIC. The generator\'s comment blames "naive Poisson sigma which ignores MCMC autocorrelation" — that names only the SMALLER half. Measured: 15 of the 17 flagged states have an EXPECTED COUNT BELOW ONE, where a z-score (a normal approximation to a Poisson) is simply invalid; only 2 lie in the regime where it holds (expected>=10), and those two are exactly the autocorrelation inflation (median tau 1.98 => sigma 1.41x; z 3.15/3.08 -> 1.70/1.78). Of the 75 states with expected>=10, only 2 are flagged. A batch-means sigma estimated FROM THE DATA leaves 1. ★ W5-33\'s occupancy cell avoids this exact trap by PILOT-SELECTING states with >=30 visits, so the two cells are the same question asked with and without the guard. Proven to bite: a pi^1.08 accept temper — the defect W5-53/W5-54 measured TV to be BLIND to — fails the FIRST assertion (distinct states 355); a recorder that skipped REJECTED proposals (the defect the channel exists to fix) fails too. ⚠ A DECLARED NON-BITE, measured: sorting the key\'s branches NUMERICALLY instead of the reference\'s lexicographic `[...h.tree].sort()` changes EVERY key string and NOT ONE number (355/4578/17/15/1/75/2/1.98 identical) — the order is identity-only, so it is pinned rather than trusted.',
    ported: 'rust/src/analysis/trace_diag.rs::the_report_reproduces_the_reference_and_its_z_score_is_the_wrong_statistic;rust/src/analysis/trace_diag.rs::the_proposal_recorder_census_is_declared',
  },
  {
    suite: '_stat_db_serial_coalescent.test.ts',
    subject: 'the Mode-2 node-time term-ops from `timeTreeMovesTerm({logScaleBound:0.6}).operators` (ts/timetree/moves.ts — nodeHeightSlide / timesScaling / rootHeightSlide, incl. the tip-date out-of-support guard) scored against `constantCoalescentTermFixedNe(1.3)` (ts/timetree/coalescent.ts). Rust: `run_move` axes 19/20/21 (engine/state.rs:4833-4939) + `coalescent_interval_list`/`coalescent_intervals` (engine/timetree/densities.rs:101/140) + `coalescent_log_density` (:151)',
    asserts: 'grid-or-quadrature',
    referenceTier: 'both',
    reference: 'a 400×400 (TMAX=12) grid integration of the serial-coalescent density `coalescentLogDensityFromS(coalescentIntervals(tree, {A:0,B:0,C:0.5,P:tP,R:tR}), N, Ne)` over the valid region; asserts both marginal means to 1 dp and 24-bin TV < 0.05 on t_P and t_R. PRIOR-ONLY: the History carries empty `pairwise`/`seqs`, so the target is the tree prior alone',
    successor: 'a PLAIN in-lib `#[cfg(test)]` cargo test (sub-second in Rust) once the dated proposals are callable. ⚠ The real cost: axes 19-24 are ONE inline `match` arm inside `EngineState::run_move` that ALWAYS computes `newLL` via `engine_likelihood`, which a prior-only gate cannot supply ⇒ needs the proposal half (`m2_new` + `op_log_hr`) extracted as a pure fn, with a byte-neutrality proof because the extraction sits on the hot path\'s rng order',
    size: 'M',
    blockers:
      'the dated PROPOSAL half of axes 19-24 extracted as a pure fn: they are one inline `match` arm in `EngineState::run_move` that ALWAYS computes `newLL` via `engine_likelihood`, which a prior-only gate cannot supply.  ⚠ The extraction sits on the hot path\'s rng order, so it owes a byte-neutrality proof.  W5-2 is SHIPPED and is NOT the blocker.',
    ported: 'no',
  },
  {
    suite: '_stat_db_sharedtree_topology.test.ts',
    subject: '`proposeSharedTopologyStep` / `proposeSharedTopologyMTM` / `makeSharedTreeGlobalTarget` / `scaleBranchLengths` / `RATE_MULTIPLIER_SLOT` (ts/multifamily-sharedtree.ts) + `globalMetropolisStep` (ts/multifamily-mcmc.ts) + `buildTargetConfig` (ts/mcmc-runner.ts) — the F2.8 shared genuine-NNI topology move over 2 families, in 4 arms (uniform NNI; data-guided β=0.3; MTM K=4 uniform; MTM K=4 data-guided)',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'per-quartet reverse flux of the same chain, with a DIFFERENT statistic from its siblings: a z-score `|c_AB − c_BA|/√(c_AB+c_BA) < 4.0` (not `|log ratio| < 0.5`), over pairs with ≥30 total, interleaved with a shared-b_e scaling move so b_e stays stationary. Its header states the blindness explicitly: flux is blind to a WRONG-but-consistent stationary, which is covered elsewhere (the `multifamily-sharedtree.test.ts` once-counting gate + the N=1 exact reduction to `tryTkfdpTopology`)',
    successor: 'needs the MULTI-FAMILY SUBSYSTEM first — nothing of it exists in Rust. `grep -rl "shared_tree|sharedtree|multifamily|SharedTopology" rust/src` hits only `bin/evolmoves/args.rs` and `bin/evolmoves/commands/mcmc.rs`, and those are the DIE sites: mcmc.rs:111/114/117 refuse `--families`/`--family-workers`/`--shared-tree` and :161 refuses `--shared-topology-moves/-beta/-mtm`, all "deferred-by-name". So: port `ts/multifamily-sharedtree.ts` + `ts/multifamily-mcmc.ts` (the W6.B `--families` row), then an `#[ignore]`d heavy lane',
    size: 'XL',
        blockers: '⛔ STALE-BLOCKER CORRECTION 2026-12-21: BOTH halves this row used to name are now PORTED — `--families` (uncoupled + shared-indel + shared-GTR) and `--shared-tree` itself (mode B; `materialize_effective_lengths` / `scale_branch_lengths` / `RATE_MULTIPLIER_SLOT` all exist in `bin/evolmoves/sharedtree.rs`, byte-identical to the reference on 6 configurations). ⬜ What is left is exactly this row\'s own SUBJECT and nothing else: the shared-TOPOLOGY half, reference increment 6c — `proposeSharedTopologyStep` / `proposeSharedTopologyMTM` / `drawSharedAttachment` / `pooledCarriedEdgeScores`, ✔ all measured ABSENT, and natively refused by name via `--shared-topology-moves`; plus the `quartetKey` lumping, which W5-2\'s multi-leaf key does not cover. ⚠ The reference DEFAULTS `--shared-topology-moves` to 0, so the shipped sampler is what a plain `--shared-tree` run does — this row tests an OPT-IN extension, not the feature.',
    ported: 'no',
  },
  {
    suite: '_stat_db_slidenode.test.ts',
    subject: 'SlideNode (fixed-MSA) and SlideNodeAlign (realign) via `reattachMTM(..., {realign, K:1, pendant:\'inherited\', attach:{reach, decay}})` (ts/mcmc-runner.ts:30) — i.e. PG/PGA under `distanceWeightedAttachmentProposal`, whose `log q(rev) − log q(fwd)` term PG/PGA omit. Rust: `slide_node_move` (engine/topology/moves.rs:1189, MT 96/97) + `propose_attachment_point_distance` (attach.rs:369) / `distance_attach_log_hr` (:409) / `slide_weight` (:349); CLI `--weight-slide-node` / `--weight-slide-node-align` with `slide_reach`/`slide_decay`',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'reverse accepted counts of the same chain (top-12, ≥25 each way, `maxDev < 0.5`, `acceptedTotal > 100`) on a 4-leaf fixture at decay=0.5 — the value its header says makes the restored reverse-density term materially non-zero (cross-referenced to `slidenode-attachment.test.ts`, which EXISTS). Two cases: realign off (topology-only key) and realign on',
    successor: '`#[ignore]`d heavy lane over `slide_node_move` in-lib (realign=false and true), or CLI `mcmc --weight-slide-node[-align] <w>` with all other weights 0 + `--sample-histories`. Rust\'s own doc at moves.rs:1182 already states the TS identity this suite rests on, so the mapping needs no re-derivation',
    size: 'S',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_slide_node_moves_are_detailed_balanced',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_timevalid_slide.test.ts',
    subject: 'the single-try time-valid subtree-slide (`tryTimeValidSlideMove`) via `reattachMTM(..., {realign:true, K:1, pendant:\'inherited\', attach:\'uniform\', dated:{ucln:{logMean:0,logSd:0.4}, reach:∞}}, extra, terms)` under the genuine Mode-2 target (fixed-Ne coalescent × UCLN). Rust: `time_valid_slide_move` (engine/topology/moves.rs:668) at MT 55 (K=1, reach=∞) + `dated_wrapper` (:622); CLI `--time-tree --weight-timevalid-slide`',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'reverse accepted counts of the same chain (top-14 (topology ⊕ alignment) cells, ≥25 each way, `maxDev < 0.5`, with `dbRatios.length > 0` asserted so it cannot go vacuous), 120k iters. Its header names what a failure would localise: a wrong attachment / height-density / valid-edge-count term, a wrong merged-edge length, or a missing rate-draw cancellation',
    successor:
      '`#[ignore]`d heavy lane over `time_valid_slide_move` (mt 55) in-lib, or CLI `mcmc --time-tree --weight-timevalid-slide <w>` with all other weights 0 + `--sample-histories`. ⚠ needs a SECOND lumping variant: this suite\'s `alignmentKey` is a COLUMN-PRESENCE set (`[...col].filter(leafSet).map(node).sort().join(\',\')`), NOT `multiLeafMatchKey` — outside W5-2\'s stated scope  ★ PORTED with a DECLARED DEVIATION: the Rust cell lumps with `state_key` (multiLeafMatch), where this suite uses a COLUMN-PRESENCE alignment key.  Flux balance holds under ANY lumping of a reversible chain — summing the detailed-balance equations over the pairs in two lumps gives it — so the cell is VALID; the lumping changes POWER, not validity.  Not a literal transcription, and said so here rather than left for a reader to notice.',
    size: 'S',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_dated_topology_moves_are_detailed_balanced',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "The reference's tree SHAPE is kept; its binary sequences, model and node times are replaced by the shared Rust DNA dated fixture, so the data half is authored while the topology half is transcribed. The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_timevalid_slide_mtm.test.ts',
    subject: 'the MULTIPLE-TRY time-valid subtree-slide (`tryTimeValidSlideMTM`, #111) via `reattachMTM(..., {realign:true, K=4, attach:\'uniform\', dated:{ucln, reach, attachLikelihood}}, extra, terms)` — the K-try forward + (K−1) reverse reference set with the reach-d |fwdSet|/|revSet| count. Rust: `time_valid_slide_move` (engine/topology/moves.rs:668) at MT 54 (K=pendantTries, reach=slideReach) + `dated_wrapper` (:622) + `score_dated_edge_exact` (:869) for the β arm; CLI `--time-tree --weight-timevalid-slide-mtm`',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'reverse accepted counts of the same chain (top-14 cells, ≥25 each way, `maxDev < 0.5`, `dbRatios.length > 0`), 60k iters, under the same coalescent × UCLN Mode-2 target. Its header names the error-prone spots it guards: the home-stratum rate bookkeeping, the reverse present-state rate-draw refinement, and a misbalanced ΣW/ΣW̃ over differently-sized forward/reverse valid-edge sets',
    successor: '`#[ignore]`d heavy lane over `time_valid_slide_move` (mt 54, K=4) in-lib, or CLI `mcmc --time-tree --weight-timevalid-slide-mtm <w>` + `--sample-histories`. ⚠ Same column-presence lumping variant as its single-try sibling. ⚠ The #126 likelihood-guided dated-attach arm is ENV-GATED (`REATTACH_DATED_MTM_BETA` unset by default) ⇒ the committed gate covers ONLY the uniform count-ratio path, so Rust\'s `score_dated_edge_exact` arm inherits no statistical cover from this port',
    size: 'S',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_dated_topology_moves_are_detailed_balanced',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "The reference's tree SHAPE is kept; its binary sequences, model and node times are replaced by the shared Rust DNA dated fixture, so the data half is authored while the topology half is transcribed. The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_stat_db_tip_date.test.ts',
    subject: '`tipDateSlideOp(specs, {windowScale:0.8})` + `tipDatePriorTerm` (ts/timetree/tip-dates.ts:23) interleaved with `rootHeightSlideOp` / `timesScalingOp` (ts/timetree/moves.ts), on a 2-leaf tree with B\'s age uniform on [0.2, 1.0]. Rust: `run_move` axis 34 (engine/state.rs:4397-4420) + `leaf_age_log_density` (engine/timetree/state.rs:161) + `leaf_age_family_scale` (:187) + `TipDateSpec` (:138); CLI `--date-uncertainty` / `--tip-date-window` / `--weight-tip-date`',
    asserts: 'grid-or-quadrature',
    referenceTier: 'both',
    reference: 'a 240×400 (TMAX=12) grid integration of `coalescentLogDensityFromS(coalescentIntervals(...), N, Ne) − log(HI−LO)` over the valid region `LO ≤ t_B ≤ HI, t_R > t_B`; asserts both marginal means to 1 dp and 20-/24-bin TV < 0.05. PRIOR-ONLY, like its serial-coalescent sibling: empty `pairwise`/`seqs`',
    successor: 'a PLAIN in-lib `#[cfg(test)]` cargo test — every reference piece is already Rust (`coalescent_intervals`/`coalescent_log_density` + `leaf_age_log_density`\'s uniform family). ⚠ Blocked by the SAME refactor as `_stat_db_serial_coalescent`: the tipDateSlide arm (state.rs:4397) and arms 20/21 are inline in `run_move` and always score `newLL`, which a prior-only gate cannot supply',
    size: 'M',
    blockers:
      'the SAME refactor as `_stat_db_serial_coalescent` — the tipDateSlide arm and arms 20/21 are inline in `run_move` and always score `newLL`, which a prior-only gate cannot supply.  ⚠ W5-2 is SHIPPED and is NOT the blocker.',
    ported: 'no',
  },
  {
    suite: '_stat_db_tkfdp_column_changing.test.ts',
    subject: 'The TKF-DP cap-2 BORN-ONLY column-changing repair hook fired by the ordinary realign moves — `columnCRPCap2Prior`\'s `onHistoryProposed` (ts/cluster/column-crp.ts:303) → `repairBookkeeping` (ts/cluster/reassign.ts:565) / `annealedRepairBookkeeping` (:681), with `realignDecoupledFactors: [\'substitution-felsenstein\',\'coupling-excess\']` (column-crp.ts:317). The driver runs `moveWeights {alignSubtree:1, alignBranch:1, alignNode:1}` (ts/experiments/stat-tkfdp-column-changing-exact.ts:122) — NOT tkfdpTopology.',
    asserts: 'closed-form',
    referenceTier: 'rust-already',
    reference: 'The runner\'s OWN exactly-evaluated target, normalised over the visited support: per visited joint state (per-branch pairwise pairs ⊕ seqLen ⊕ partition pair set, `stateKey` at stat-tkfdp-column-changing-exact.ts:63), the driver emits `logπ = makeTargetLogLikelihood(params bound to C)(h) + sumTermLogProbs([columnCRPCap2Prior], {h,C})`; `analyze-tkfdp-exact.ts` takes π̂ = softmax(logπ) over the union of 8 independent chains\' visited keys and sizes MC error from the across-chain spread (tau-free). Asserts maxLogPiDisagree<1e-9, TV<0.025, maxAbsZReliable<5, support>200, reliable>=8, maxPerChainMissed<0.02.',
    successor: 'needs the TKF-DP realign path FIRST — the Rust engine REFUSES it by name (`rust/src/engine/move_classes.rs:733`: "TKF-DP is FIXED-alignment / FIXED-topology in the engine — align/topology moves are not wired, and the base align arm would score the FOLDED substitution factor while the carried target is the TkfDp factor"). So: (1) port `repairBookkeeping` + the coupling-excess decoupling as a 5th §A2 `onHistoryProposed` consumer next to `cat_column_changing_repair` (rust/src/engine/submodels/cat.rs:376) and `branch_site_column_changing_repair` (rust/src/engine/align/moves.rs:746); (2) add a per-iteration `(state-key, logπ)` emission surface to `MoveChainOut`; (3) port the state lumping (W5-2 class, but a DIFFERENT key from `multiLeafMatchKey` — per-branch pairwise ⊕ seqLen ⊕ partition); (4) port `analyze-tkfdp-exact.ts` (~150 lines, pure stats, move-agnostic). Home: an `#[ignore]`d heavy lane, e.g. `rust/tests/stat_tkfdp.rs`.',
    size: 'L',
    blockers: '(a) the TKF-DP born-only repair + align-arm wiring (a W6.B-class engine port, currently a by-name engine refusal); (b) a per-iteration logπ+state-key emission surface; (c) the state lumping (W5-2 class). NOT blocked on an independent oracle — the oracle is the engine\'s own target, which Rust already computes (`tkfdp_sub_logl` rust/src/engine/submodels/tkfdp.rs:364 + `tkfdp_log_prior` :440).',
    ported: 'no',
  },
  {
    suite: '_stat_db_tkfdp_topology.test.ts',
    subject: '`tryTkfdpTopologyProposal` (ts/mcmc-runner.ts:2335; MoveType `\'tkfdpTopology\'`, ts/mcmc-runner.ts:1088) — a symmetric NNI + decoupled realign routed through the born-only column-changing repair, co-sampling tree ⊕ alignment ⊕ cap-2 coevolution partition. Driver `ts/experiments/stat-tkfdp-topology-flux-db.ts` (Potts-ON, + a reassign sweep + alignBranch).',
    asserts: 'flux-balance',
    referenceTier: 'rust-already',
    reference: 'NO external oracle — per-pair REVERSIBILITY of the chain\'s own trajectory. The driver bins the trajectory by a deterministic CANONICAL joint state key (leaf-NAME bipartitions ⊕ the canonical column set via `columnCoordsKey` ⊕ the coevolution partition; branch lengths EXCLUDED as a deterministic lumping) and checks `N(i→j) ≈ N(j→i)` on well-visited ordered pairs. Asserts maxZ<4, maxDev<0.25, topoAcceptPct>1, reliablePairs>=4, statesVisited>20. The header states why no exact oracle exists here: the move routes through PruneGraftAlign so branch lengths are resampled continuously and no state is ever revisited.',
    successor: 'needs the tkfdpTopology move FIRST — refused by name at both native CLI sites — `--weight-tkfdp-topology` and `--weight-cat-topology` (the same move) in `commands/mcmc.rs` — plus the engine-level refusal in `engine/move_classes.rs`. ⚠ LINE NUMBERS REMOVED 2026-12-20: the three cited (`:1254`, `:917`, `:733`) were all stale; cite the refusal by its MESSAGE, which is what the register keys on anyway. So: (1) port `tryTkfdpTopologyProposal` (depends on the same repair hook as the sibling row); (2) port THIS driver\'s lumping — leaf-id bipartitions are already Rust (`bipartitions_leaf_id` rust/src/engine/state.rs:14, pub wrapper `calib_topo_bipartitions` rust/src/engine/readouts.rs:336) but the canonical-column-set and partition components are not; (3) the flux-pair counter + z/dev statistics (~80 lines). Home: the same `#[ignore]`d `rust/tests/stat_tkfdp.rs` lane.',
    size: 'L',
    blockers:
      'the `tkfdpTopology` MOVE itself (the same move as the cat-topology sibling), refused by name at `commands/mcmc.rs` and at `engine/move_classes.rs`.  ⚠ W5-2 is SHIPPED and is NOT the blocker.',
    ported: 'no',
  },
  {
    suite: '_stat_dynfield_arch_split_merge_db.test.ts',
    subject: '`ArchSplitMergeOperator` (ts/cluster/dynfield-split-merge.ts:486) — the reversible Jain-Neal archetype split↔merge — alternated with `PiArchBlockGibbsOperator` (ts/cluster/dynfield-field-moves.ts:227); target = `dynfieldHistoryBlockLogLikMM` (ts/cluster/dynfield-emission.ts:654) + `dynfieldFieldParamLogPrior` (ts/cluster/dynfield-field-moves.ts:94).',
    asserts: 'flux-balance',
    referenceTier: 'ts-only',
    reference: 'TWO references, and the suite\'s own comments designate which is decisive. DECISIVE: flux balance of the move\'s two directions — `|splitAccepts − mergeAccepts|/(splitAccepts+mergeAccepts) < 0.02` ("CORRECTNESS is carried by the machine-precision bit-check (fast test) + the FLUX-BALANCE below; the config-marginal TV is a MIXING readout"). REPORTED/bounded-generously: an in-test IS reference over all K_a^M = 27 `archAssign` configs (per config draw piArch[k]~Dir(α), weight exp(ℓ_block)) giving TV(n_occ)<0.10, TV(concrete-config)<0.10, TV(piArch[0][0])<0.12. Plus a PROXY-LEAK discriminator asserting the true-Felsenstein IS and a Σ N·log π multinomial-proxy IS are distinguishable (tvIsProxy>0.01), a violations==0 range check, a split/merge vacuity guard, and a dead-row-invariance check.',
    successor: 'DROPPED-BECAUSE: cap>2 dynfield (`--sample-dynfield` + its 26-flag family) is OMITTED BY DIRECTIVE — doc/plans/rust-endgame.md:104 (§0 "Stays"), refused as one named refusal at rust/src/bin/evolmoves/commands/mcmc.rs:181-183, and W5-5 names exactly this shape as the one admissible empty cell. If the directive were ever lifted the port is: the archetype-DP state (`piArch`/`archAssign`/`rhoArch`/`alphaArch`), the split/merge operator with its restricted-Gibbs scan + randomised-k_dead bijection, `PiArchBlockGibbsOperator`, the field-param prior, AND the host half of `dynfieldHistoryBlockLogLikMM` (see notes — only the inner recursion is Rust).',
    size: 'XL',
    blockers: 'none to drop. To port: the cap>2 dynfield directive would have to be reversed, and then the host half of the MM scorer (per-(c,θ) generator construction + expm + β/P_F tables + `buildClusterContext`) must be ported — only `dynfield_mm_kernel` (rust/src/models/dynfield.rs:243) exists Rust-side.',
    ported: DROPPED_BY_DIRECTIVE,
  },
  {
    suite: '_stat_dynfield_field_rate_db.test.ts',
    subject: 'Dynfield Increment B per-cluster field-flip-rate Γ+I hyperparameter slides `dynfield.fieldRateAlphaSlide` (multiplicative log-RW) and `dynfield.fieldRatePinvSlide` (logit-RW), registered by `columnDynfieldPrior` (ts/cluster/column-dynfield.ts:139); rate bins from `fieldRateBins` (ts/cluster/dynfield-field-rate.ts:67).',
    asserts: 'grid-or-quadrature',
    referenceTier: 'ts-only',
    reference: 'A fine 1-D grid of the EXACT marginal target, precomputed once and then read through a linear interpolant (the RASER-ν trick): `logp[i] = dynfieldBlockLogLikMarginalised(history, root, cols, classes, RHO, PIFIELD, S, ETA, RHO_CHAIN, fieldRateBins(K,α,p), SINGLE)` + `logGammaPdf(α; 2,1)` on a 401-point α grid in [0.02, 8]; the sibling test uses `logBetaPdf(p; 2,2)` on a 501-point p_inv grid in [0.001, 0.999]. Grid mean + median vs chain mean + median, 5-6% relative. Exactness premise: the MM scorer is EXACT on the depth-1 cherry fixture `(X:0.35,Y:0.45)R`, so the grid target is the true 1-D posterior.',
    successor: 'DROPPED-BECAUSE: cap>2 dynfield omitted by directive (doc/plans/rust-endgame.md:104; refusal at rust/src/bin/evolmoves/commands/mcmc.rs:181-183). The generic stat primitives it needs DO exist Rust-side (`log_gamma_pdf` rust/src/kernels/block_gibbs.rs:112); what does not is `dynfieldBlockLogLikMarginalised` (ts/cluster/dynfield-moves.ts:223) + `fieldRateBins` + the two slide operators.',
    size: 'L',
    blockers: 'none to drop. To port: the directive, then `dynfieldBlockLogLikMarginalised` and the MM scorer\'s TS-side host half (the Rust kernel takes `branch_p`/`beta`/`pf_row` as precomputed inputs).',
    ported: DROPPED_BY_DIRECTIVE,
  },
  {
    suite: '_stat_dynfield_piarch_db.test.ts',
    subject: '`PiArchBlockGibbsOperator` / op `dynfield.piArchBlockGibbs` (ts/cluster/dynfield-field-moves.ts:227) — the DB-exact TEMPERED augmented-Dirichlet block HR-Gibbs on an archetype simplex (kind:\'mh\', so the reverse-E-step firewall corrects the tempering exactly), registered via `columnDynfieldPrior` (ts/cluster/column-dynfield.ts:139).',
    asserts: 'importance-sampling',
    referenceTier: 'ts-only',
    reference: 'An INDEPENDENT importance sampler written inline: proposal `piArch ~ Dir(α_prior)` (`sampleDirichlet`, ts/substmodels/gtr.ts), weight `exp(dynfieldHistoryBlockLogLikMM(...))`, accumulated into the SAME 20-bin weighted histogram of `piArch[0][0]` as the chain; TV < 0.035 (observed 0.003-0.008, IS-vs-IS noise floor ~0.0025). The header states the portability-relevant reason for IS over a grid: "`π^(k)` is a CONTINUOUS 2-simplex parameter. A grid marginal ... does not match a Monte-Carlo histogram\'s uniform measure — the two estimators disagree by a fixed discretisation floor (~0.07 TV) even when the posterior MEANS agree to 3 dp. An IS reference is the SAME estimator type." OFF-F81 exchangeabilities are required so the augmented draw genuinely differs from the naive F81/MAP form.',
    successor: 'DROPPED-BECAUSE: cap>2 dynfield omitted by directive (doc/plans/rust-endgame.md:104). `sample_dirichlet` (rust/src/kernels/block_gibbs.rs:85) and `log_dirichlet_density` (:93) already exist Rust-side, so the IS wrapper is trivial; the missing pieces are the operator itself and `dynfieldHistoryBlockLogLikMM`\'s host half.',
    size: 'L',
    blockers: 'none to drop. To port: the directive, then the MM scorer host half + the tempered augmented block-Gibbs operator (incl. `subSimplexBlockAlpha`\'s 1e-300 concentration floor and the α<1 density floor).',
    ported: DROPPED_BY_DIRECTIVE,
  },
  {
    suite: '_stat_dynfield_rhochain_db.test.ts',
    subject: '`dynfield.rhoChainGibbs` — the metropolized conjugate Gamma draw for the field-jump rate ρ_chain from the closed-form HR field-side statistics (registered by `columnDynfieldPrior`, ts/cluster/column-dynfield.ts:139; the operator is in ts/cluster/dynfield-field-moves.ts). Called the `_stat_raser_nu_db` analog in its own header.',
    asserts: 'grid-or-quadrature',
    referenceTier: 'ts-only',
    reference: 'A fine 1-D grid: 1600 points of ρ_chain on (0, 8], `logw[i] = dynfieldHistoryBlockLogLikMM(..., rc) + logGammaPdf(rc; 2, 1)`, softmax-normalised to give a grid mean and median; compared against the chain\'s mean (4% relative) and median (5% relative). Exact because the MM scorer is exact on the depth-1 cherry `(X:0.35,Y:0.45)R` with a field-varying π so ρ_chain is genuinely data-informed.',
    successor: 'DROPPED-BECAUSE: cap>2 dynfield omitted by directive (doc/plans/rust-endgame.md:104). `log_gamma_pdf` + `sample_gamma_block` already exist (rust/src/kernels/block_gibbs.rs:112/:54); the missing pieces are the ρ_chain operator and `dynfieldHistoryBlockLogLikMM`\'s host half.',
    size: 'M',
    blockers: 'none to drop. To port: the directive, then the MM scorer host half. The smallest of the six dynfield rows — one scalar, one grid, generic Gamma primitives already Rust-side.',
    ported: DROPPED_BY_DIRECTIVE,
  },
  {
    suite: '_stat_dynfield_sbc.test.ts',
    subject: 'The dynfield FIELD-parameter moves as one integrated sampler — `piClassGibbs`, `piFieldSlide`, `rhoBetaSlide`, `rhoChainSlide` (ts/cluster/dynfield-field-moves.ts) + the site-class Gibbs sweep + their priors + the moment-matching ELBO scorer. Thin wrapper around `ts/experiments/stat-dynfield-sbc.ts`.',
    asserts: 'sbc',
    referenceTier: 'ts-only',
    reference: 'Uniformity of the rank of the true θ (Talts et al. 2018), eight bins, χ²(7) < 24.32 — plus TWO apparatus references the SBC rests on: (1) the GENERATIVE forward process `simulateDynfieldBlock` (ts/cluster/dynfield-simulator.ts:92), the exact augmented (θ, residue) F81-on-DP simulator, drawing data~dynfield(θ) per replicate; (2) a DEPTH-1 EXACTNESS premise asserted per replicate — `dynfieldHistoryBlockLogLikMM` must equal the exact A^m oracle `dynfieldHistoryBlockLogLik` to <1e-9 (`maxDepth1Dev`), else the SBC would validate a mismatched approximate model. Also asserts used>54 replicates.',
    successor: 'DROPPED-BECAUSE: cap>2 dynfield omitted by directive (doc/plans/rust-endgame.md:104). ⚠ W5-1 (`evolmoves simulate`) does NOT unblock this one — that subcommand wraps `simulate_history_capped` (a forward TKF92 history simulator), whereas this SBC needs `simulateDynfieldBlock`, a dynfield-specific augmented (field, residue) forward process on a FIXED gapless cherry with no indel simulation. Generic SBC helpers `histogramRanks`/`chiSquaredUniformity` (ts/experiments/sbc.ts) are also TS-only but small.',
    size: 'XL',
    blockers: 'none to drop. To port: the directive, then `simulateDynfieldBlock`, the exact A^m oracle `dynfieldHistoryBlockLogLik` (for the depth-1 premise), the MM scorer host half, the four field moves + site-class Gibbs, and the SBC rank/χ² helpers.',
    ported: DROPPED_BY_DIRECTIVE,
  },
  {
    suite: '_stat_dynfield_site_rate_db.test.ts',
    subject: 'Dynfield Increment C per-site substitution-rate Γ+I hyperparameter slides `dynfield.siteRateAlphaSlide` (multiplicative log-RW) and `dynfield.siteRatePinvSlide` (logit-RW, the witness-site atom mass), registered by `columnDynfieldPrior` (ts/cluster/column-dynfield.ts:139); rate bins from `siteRateBins` (ts/cluster/dynfield-site-rate.ts:83).',
    asserts: 'grid-or-quadrature',
    referenceTier: 'ts-only',
    reference: 'The same fine-grid-plus-linear-interpolant construction as its Increment-B sibling, but with the site-rate axis live and the field-rate axis off: `logp[i] = dynfieldBlockLogLikMarginalised(..., SINGLE, siteRateBins(K,α,p))` + `logGammaPdf` / `logBetaPdf`; 401-point α grid in [0.02,8] and 501-point p_inv grid in [0.001,0.999]; grid mean + median vs chain mean + median at 6-7% relative. Exact because the scorer is exact on the depth-1 cherry (here a longer-diameter `(X:0.6,Y:0.8)R` so the substitution rate is informed). The header notes the witness-site m=0 HAND VALUE is pinned elsewhere (the fast `dynfield-rate-axes` test); this gate isolates the MOVES.',
    successor: 'DROPPED-BECAUSE: cap>2 dynfield omitted by directive (doc/plans/rust-endgame.md:104). Same missing pieces as the field-rate sibling, with `siteRateBins` in place of `fieldRateBins` — ⚠ and the two are NOT the same axis (C folds the mixture INSIDE the per-column `branchP` as a linear matrix mixture; B is an OUTER logSumExp over bins), so one port does not give the other.',
    size: 'L',
    blockers: 'none to drop. To port: the directive, then `dynfieldBlockLogLikMarginalised` + the MM scorer host half + the two slides.',
    ported: DROPPED_BY_DIRECTIVE,
  },
  {
    suite: '_stat_empirical_hr.test.ts',
    subject: '`AlignNodes` (ts/mcmc.ts:631) — its SAMPLING distribution and its reported `logProb`, on a 2-leaf joint TKF92 SMIDE pair HMM after `DeleteBranch` of both pendant edges. Rust counterpart: `align_nodes` (rust/src/engine/align/kernels.rs:654) / `log_align_nodes_prob` (:733).',
    asserts: 'exact-enumeration',
    referenceTier: 'mathematics',
    reference: 'An EXHAUSTIVE per-alignment analytical proposal density built from two TS code paths INDEPENDENT of AlignNodes\' odds-ratio formulation: `Q(φ) = exp(logPathProb(jointHMM, φ, pswmA, pswmB) − SmideForwardMatrix.getLogForward())`, i.e. absolute-form transition×emission weight (ts/hmm.ts:510) over the Forward normaliser (ts/smide.ts:566). The alignment ENUMERATION is read from the committed `experiments/oracle/fixtures/cases/*.json` `per_alignment` lists (13 alignments for two length-2 sequences, 321 for length-4 — ✔ exactly the Delannoy numbers D(2,2)=13 and D(4,4)=321, so the enumeration is complete and independently re-derivable). Asserts Σ Q = 1 to 12 dp; per-path `AlignNodes`-reported logProb == log Q to 10 dp; per-cell Bonferroni Z-test over cells with E[count]>=5; TV < 3×(expected iid TV).',
    successor: 'A cargo test — home `rust/tests/stat_align_nodes.rs`, `#[ignore]`d (6 fixtures × 20 000 `align_nodes` calls). Needs ONE new Rust function: an ABSOLUTE-form `log_path_prob` (transition × PSWM emission), which does NOT exist — `rust/src/kernels/hmm.rs` is type aliases only, and `log_path_trans_prob` (rust/src/engine/align/kernels.rs:703) covers transitions alone while the engine\'s align path uses the ODDS tables (`build_smide_emission_tables`). ⛔ It must be written in absolute form rather than routed through the odds tables, or the suite\'s whole point ("a code path completely independent of AlignNodes") evaporates. Everything else is already Rust: `SmideForwardMatrix::new`/`get_log_forward` (rust/src/kernels/smide.rs:55/:241), `log_history_root_pswm` (engine/align/kernels.rs:22), `tkf92` joint transitions, `FullEnvelope`. The enumeration can either be re-derived in Rust or the JSON content-addressed in — and note the fixtures live at repo-root `experiments/oracle/`, NOT under `ts/__tests__/__data__/`, so they survive the attic move.',
    size: 'M',
    blockers: 'nothing — portable today. The only new code is the absolute-form `log_path_prob`; the engine side, the Forward, and the enumeration are all available.',
    ported: 'rust/src/engine/align/kernels.rs::align_nodes_samples_its_own_analytically_enumerated_density',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference reads six committed JSON oracle fixtures; the port enumerates three in-code pairs and CHECKS THE ENUMERATION COMPLETE against the Delannoy numbers, which the reference does not. Bound is a chi-squared at p=0.001 rather than the reference's per-cell Bonferroni Z \u2014 p=0.001 because this runs on every cargo test and a 5% false-alarm rate makes a gate flaky; a wrong sampler reads 114.5 against a critical 24.5.",
  },
  {
    suite: '_stat_ergodicity.test.ts',
    subject: '`runMCMC` (ts/mcmc-runner.ts:3846) driving `PruneGraft` (ts/mcmc.ts:1858), `PruneGraftAlign` (:2944) and `AlignSubtree` (:2292) — three move cocktails × three pinned start topologies on a 4-leaf flat-likelihood DNA fixture.',
    asserts: 'other',
    referenceTier: 'mathematics',
    reference: 'No density oracle at all — a REACHABILITY/COVERAGE assertion against an exactly enumerated state space: for 4 leaves there are exactly 3 unrooted topologies ({AB|CD},{AC|BD},{AD|BC}), identified by the unique non-trivial bipartition via `bipartitions` (ts/diagnostics.ts:32), and each of the 9 chains must have `visited.size >= 3` within 300 iterations. Its own header is explicit about the limit: "This is a coarse mixing check (\'topology is reachable\'), not a stationarity check."',
    successor: 'A cargo test — home `rust/tests/stat_ergodicity.rs` (or a plain `#[test]`; 9 × 300 iterations is cheap enough not to need an `#[ignore]`d lane). All three moves exist: `prune_graft_move` (rust/src/engine/topology/moves.rs:17), `prune_graft_align_move` (:1095), `align_subtree_move` (rust/src/engine/align/moves.rs:1227); drive them via `engine_move_chain` / `run_mcmc_native` move weights and bin each sampled history with `calib_topo_bipartitions` (rust/src/engine/readouts.rs:336, the pub wrapper over `bipartitions_leaf_id` at engine/state.rs:14). ⚠ the Rust key is leaf-ID-based where TS is leaf-NAME-based — equally discriminating on a 4-leaf fixture, but state it in the test.',
    size: 'S',
    blockers: 'nothing — the cheapest row in this batch, portable today with zero new reference code.',
    ported: 'rust/tests/stat_ergodicity.rs::every_move_cocktail_reaches_all_three_topologies_from_every_start,the_three_pinned_starts_have_three_distinct_topology_keys',
    fixture: 'transcribed',
    threshold: 'inherited',
    provenanceWhy:
      "The reference's three unrooted topologies, its flat all-leaves-AC fixture, its branch lengths and its un-normalised generator, with its own 'reached all three' bound. The port declares the leaf-id vs leaf-name keying difference and proves the key discriminates.",
  },
  {
    suite: '_stat_fbd_db.test.ts',
    subject: 'The three FBD Metropolis slides — `bd.diversificationSlide` (multiplicative on d=λ−μ), `bd.turnoverSlide` (logit on ε=μ/λ), `fbd.serialRateSlide` (multiplicative on ψ) — registered by `fbdTerm` (ts/timetree/fbd.ts:801), on a FIXED 6-leaf dated tree with no likelihood and no data (a prior-only target).',
    asserts: 'importance-sampling',
    referenceTier: 'both',
    reference: 'Self-normalised importance sampling written inline: K=600 000 draws of (d~Exp(1), ε~Uniform(0,1), ψ~Exp(1)) from the priors, weighted by `exp(fbdLogDensity(internalAgesAsc, serialTipAges, nExtant, λ, μ, ψ, ρ, cond))` (ts/timetree/fbd.ts:119) via `lambdaMuFromDiversificationTurnover` (ts/timetree/birth-death.ts). Asserts all three posterior means to 1 dp and all three 20-25-bin marginal TVs < 0.05. The header gives the reason IS was chosen over a grid: "no grid-resolution fragility on the ridge-shaped surface, cf. the exact-grid-unreliable-for-ridge-posteriors note."',
    successor: 'A cargo test — home `rust/tests/stat_fbd.rs`, `#[ignore]`d (600k IS draws + 300k chain iterations). Everything needed is already Rust-side and §29-validated bit-identical: `fbd_log_density` (rust/src/engine/timetree/densities.rs:442), `fbd_tree_stats` (:510), `lambda_mu_from_diversification_turnover` (:403), and the three slides as `run_move` arms 31/32/33 (dispatched at rust/src/engine/timetree/dispatch.rs:680-693). The only harness work: build the 6-leaf dated fixture as a `Mode2State` + a trivial `History`, zero every other weight, and note that `engine_likelihood` is CONSTANT across these three slides (they touch only `bd.*`/`fbd.*`, not node ages or clock rates) so it cancels in every accept ratio and the chain samples the prior-only target exactly — that equivalence should be asserted, not assumed.',
    size: 'M',
    blockers: 'nothing — portable today. Not blocked on W5-1 or W5-2: no simulator, no state lumping.',
    ported: 'rust/src/engine/timetree/densities.rs::the_fbd_slides_sample_their_own_posterior',
    fixture: 'adapted',
    threshold: 'chosen',
    provenanceWhy:
      "The reference bounds a BINNED TOTAL VARIATION; the port bounds fractions of the reference sd via `assert_recovers`, so no number was copied and none could be \u2014 the two statistics are not comparable. The house constants are CHOSEN, not derived, and that is stated here rather than implied by the shared helper. Fixture adapted: topology and prior hyperparameters largely kept, node ages and some rates re-picked for the Rust fixture. KNOWN DEBT: these bounds should be re-derived against a measured perturbation, as the two Holmes-Rubin cells were.",
  },
  {
    suite: '_stat_fbd_sa_sbc.test.ts',
    subject: 'The FBD sampled-ancestor sampler as ONE integrated kernel — the three (d,ε,ψ) slides RUNNING ALONGSIDE `makeSampledAncestorToggle` (ts/timetree/fbd.ts:753, the reversible-jump leaf↔sampled-ancestor flip) plus a bespoke harness-side uniform t_p resample; target `fbdTerm({removalProb: 0.5, sampledAncestorWeight: 1})` whose density is `fbdLogDensitySA` (ts/timetree/fbd.ts:182).',
    asserts: 'sbc',
    referenceTier: 'both',
    reference: 'Uniformity of the rank of the true (d,ε,ψ) over 300 replicates, 4 bins, χ²(3) < 16.27 — ⚠ the truth is NOT drawn from a forward simulator. Because the sampling times (t_f, t_g) are DATA in FBD, the truth (θ⁰, SA-status⁰, t_p⁰) is drawn from the clean CONDITIONAL posterior `p(θ, structure | t_f, t_g) ∝ prior(θ)·q(structure)·exp(fbdLogDensitySA)` by self-normalised importance resampling (`snisResample`/`normalisedRank`, ts/__tests__/__test_helpers__/tree-prior-sbc.ts), with K=20 000 proposals per replicate — the header explains this avoids the θ-dependent times-normaliser that forced the Yule/crBD truth to be drawn from the full joint. Also asserts IS health (median ESS > 0.1K, p05 ESS > 0.02K) as a truth-draw regression guard, and pins `fbdTerm`\'s operator set to exactly the 3 slides + the toggle.',
    successor: 'A cargo test — home `rust/tests/stat_fbd.rs` alongside the sibling row, `#[ignore]`d (300 × (20k IS + 8k chain) is the heaviest cell in this batch). Rust already has every density and move: `fbd_log_density_sa` (rust/src/engine/timetree/densities.rs:544), `fbd_tree_stats_sa` (:637), `fbd_sa_toggle_move` (:670, `run_move` arm 56, dispatched at dispatch.rs:696) and the three slides (arms 31/32/33). ⛔ It MUST be in-process, not CLI-driven: the native binary REFUSES `--weight-fbd-sa > 0` by name (the CO-10 `fbdSampledAncestorUnsupportedReason` mirror), so a `run_mcmc_native` route is unavailable. TS-only pieces to port, all generic and small: `snisResample` + `normalisedRank` (~40 lines) and `histogramRanks` + `chiSquaredUniformity` (ts/experiments/sbc.ts) — these are SHARED by many SBC suites, so port them once as a Rust test-support module.',
    size: 'L',
    blockers: 'nothing hard — portable today. ⚠ NOT blocked on W5-1: this SBC\'s truth-draw is SNIS over the term\'s own density, not a forward simulator. Soft dependency: a shared Rust SBC helper module (rank/χ²/SNIS) that the whole `_stat_*_sbc` population will want — worth landing before this row rather than inlining it.',
    ported:
      'rust/src/engine/timetree/densities.rs::the_fbd_sa_kernel_is_calibrated_against_its_own_conditional_posterior',
    fixture: 'transcribed',
    threshold: 'inherited',
    provenanceWhy:
      'Fixture TRANSCRIBED: the reference\'s own two-mode fixture and constants (RATE_D=RATE_PSI=RATE_ROOT=1, rho=1, r=0.5, conditionOnSampling=false, K=20 000 importance proposals, R=300 replicates, 4 bins, the per-replicate sampling times t_g in (0.7,1.7) and t_f below it), its SNIS truth draw over the CLEAN conditional posterior p(theta, structure | t_f, t_g), and its IS-health gates (median ESS > 0.1K, p05 > 0.02K).  Threshold INHERITED (chi2_{3,0.999} = 16.27, on the reference\'s own statistic and fixture). ★ Reuses the SBC harness W5-46 extracted — snis_resample / normalised_rank / histogram_ranks / chi_squared_uniformity — which this row\'s blockers named as its soft dependency. ⛔⛔ A MEASURED CORRECTION TO THE TRUTH DRAW, and it is the increment\'s main content: the two modes have DIFFERENT NODE SETS, so the engine\'s per-node root-length constant -(deg-1)*tkf92_root_length_log_prob(0,..) sums to 2 in SA mode against 3 in leaf mode.  It is constant in (d,eps,psi) and in the node times, so it cancels in every slide\'s accept ratio, but NOT between the MODES — so a truth drawn from fbd_log_density_sa ALONE is scoring a different mode balance than the chain.  ✔ MEASURED: rank bin 0 read 92 of 300 against an expected 75 for d across TWO seed bases, pooling to chi2(d)=15.68 over 600 replicates (p~0.001), and it was UNMOVED by 6x the burn-in and UNMOVED by decoupling the chain\'s structure start.  ⇒ neither of the two obvious remedies could have found it: a mis-specified reference and a slow chain produce the same histogram.  With the constant added the signature is GONE — d=[66,85,82,67] chi2 3.92, eps 6.53, psi 3.07. ⚠ TWO CONSTRUCTION DIFFERENCES, both declared and both in the safe direction.  (1) No separate t_p resample: the toggle\'s own sa->leaf arm draws exactly t_p ~ U(t_f,t_g), so t_p refreshes on a flip rather than every fourth iteration; the obvious alternative is WRONG, since w_node_height would slide the sampled ancestor\'s own sampling-date age in SA mode (debt row H-8).  (2) The chain\'s structure start is drawn FRESH rather than taken from the truth, and run_mcmc_native already re-seeds (d,eps,psi) from their hyperpriors — so the chain is independent of theta0, removing the exchangeability coupling behind the alignSubtree rank-0 spike. ITERS/BURN are 120 000/60 000 against the reference\'s 8000/2000: NOT needed for correctness (the tilt is unmoved by burn-in) but kept from the diagnosis because it buys a chain ESS of 982 of 1200 draws against 583 of 1000.  The per-chain ESS is GATED, as in W5-46 — a check the reference does not have. ✔ NON-VACUITY FOR THE RJ HALF, which is what separates this from a crBD cell: pooled P(SA)=0.3394 and 300/300 replicates VISIT BOTH MODES, both asserted — the three slides would rank perfectly uniformly on a chain whose toggle never fired.  Plus the W5-46 zero-sigma guard: acceptance bounded ABOVE as well as below (100 % is the tell for a zero slide width), and a per-chain distinct-value floor. ✔ PROVEN TO BITE, and LOCALISED: deleting the serial-rate slide\'s Jacobian ln(psi\')-ln(psi) (arm 33) gives chi2(psi)=193.55 with a steep monotone slope [6,48,76,170] while d (3.49) and eps (3.60) stay clean — the per-parameter rank histogram names WHICH move broke, which a pooled scalar cannot.',
  },
  {
    suite: '_stat_goldman_yang_branch_omega_db.test.ts',
    subject: 'The two per-class ω multiplicative log-slides of the branch-ω (PAML two-ratio) term — `ClassOmegaSlideOperator` ts/substmodels/branch-omega.ts:139, term `branchOmegaPrior` :177. Rust twin: `EngineState::run_move` axis `67 + c` (rust/src/engine/state.rs:3414) over `BranchOmegaResident` (rust/src/engine/submodels/config.rs:854, `log_sub` → `branch_omega_log_sub_h`). Header is explicit that the LIKELIHOOD is gated elsewhere (branch-omega.test.ts) and only the MOVE is at risk here.',
    asserts: 'grid-or-quadrature',
    referenceTier: 'mathematics',
    reference: 'A 23×23 (GN=22) grid of the branch-MASKED codon log-likelihood + two Gamma(2,2) priors, normalised, then BILINEARLY interpolated and used as the MCMC target. The grid is built by a splice trick, not by calling `computeLogSubBranchwise`: ONE `precomputeFelsensteinParams` per grid ω value (~22 eigendecompositions), then per cell the background branch matrices come from `prefelsAt[i]` and the foreground ones from `prefelsAt[j]` (test lines 60-70). Reference marginals mBg/mFg, sdBg/sdFg and the correlation sign are read off the normalised grid; 4 sanity gates assert the fixture is non-degenerate and NOT a ±1 ridge.',
    successor: 'An in-lib `#[cfg(test)]` cargo module (NOT rust/tests/ — see blockers) driving axes 67/68 through `run_move` against a Rust-built grid+bilinear interpolant, ingredients already Rust-side: `branch_omega_log_sub_h` (or `build_gy94_rate_matrix` + the per-class masked peel) and `kernels::block_gibbs::log_gamma_pdf:112`. `#[ignore]`d heavy lane (40k iters, ~22 A=61 eigendecompositions).',
    size: 'M',
    blockers: 'nothing — but a MECHANICAL constraint: `run_move`, `branch_omega_log_sub_h` and `BranchOmegaResident::log_sub` are all `pub(crate)`, so the successor must be an in-lib `#[cfg(test)]` module; a `rust/tests/*.rs` integration test cannot reach them. The splice trick must also be re-expressed against `PeelSpec`/`build_felsenstein_params_spec` rather than a mutable `branchMatrixLogExponentials` map.',
    ported:
      'rust/src/engine/submodels/site_classes.rs::the_branch_omega_slides_sample_their_own_posterior',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "MEASURED LOOSER THAN THE REFERENCE, and undeclared until the 2026-12-06 audit. The reference's tolerances are tighter than the port's and the port states no derivation for its own. This row is a KNOWN DEBT: the bound must be re-derived by measuring a clean multi-seed baseline AND a perturbation that breaks the thing the cell exists to catch, and set between them. Specifically: reference mean 0.12*sd+0.02 / spread 0.2*sd+0.02 vs the port's (0.18, 0.30), plus a chosen |dcorr| < 0.15. Threshold re-DERIVED 2026-12-06 (audit H-1) and KEPT at (0.18, 0.30) \u2014 the one loosened bound the measurement VINDICATED. Baseline over two seeds: background 0.103/0.111*sd mean, 0.120/0.139*sd spread (the omega and nu cells sit at 0.02 and 0.0009); break 1.511*sd with the slide's Jacobian dropped. Tightening to the reference's 0.12 would put the bound BELOW a measured clean baseline and make the cell flaky. \u26a0 The ~1.7x mean margin is a fixture/chain-length property \u2014 the background omega is weakly identified at 40k iterations \u2014 so closing it needs a longer chain, not a smaller number. The |dcorr| < 0.15 guard remains CHOSEN and is declared a non-assertion at the site (reference 0.0037 vs chain -0.0063: the two classes' evidence is disjoint by construction).",
  },
  {
    suite: '_stat_goldman_yang_omega_db.test.ts',
    subject: 'The `omegaSlide` operator of the Goldman-Yang M0 term — `ScalarLogSlideOperator` ts/substmodels/goldman-yang.ts:258, term `goldmanYangKaKsPrior` :346 (`term.operators[0]`). Rust twin: `run_move` axis 16 (rust/src/engine/state.rs:3092, `omegaSlide` BEFORE `kappaSlide`(17), matching the TS operator[0]/[1] order) over `Gy94Model`. Header: the DB risk is the multiplicative Jacobian `log(ω\'/ω)` + the M-H accounting; the likelihood is pinned separately by goldman-yang.test.ts.',
    asserts: 'grid-or-quadrature',
    referenceTier: 'mathematics',
    reference: 'A 50-point (GRID_N=49) Riemann grid of `computeLogSub(h, buildGY94RateMatrix(ω, κ=2, uniform π, normalize=true)) + logGammaDensity(ω, Gamma(2,2))` over ω ∈ [0.01, 2.0] (ts/mcmc.ts:1312 + ts/substmodels/goldman-yang.ts:152), normalised as a Riemann integral and summarised to mean/std/q25/q50/q75 by `gridSummary`. The chain is driven against a LINEAR interpolant of the SAME grid, so the >2.0 tail cancels exactly and the comparison is exact for the truncated posterior. 5 tolerance gates, each a fraction of ref.std.',
    successor: 'An in-lib `#[cfg(test)]` cargo module driving axis 16 against a Rust grid+linear interpolant; ingredients all Rust-side (`models/codon.rs build_gy94_rate_matrix`, the single-class `log_sub` peel, `kernels::block_gibbs::log_gamma_pdf:112`). Probably does NOT need `#[ignore]`: ~50 exact A=61 evals + 20k interpolant steps was ~3 min under jest and should be far cheaper in Rust (a D-A performance datum worth recording).',
    size: 'S',
    blockers: 'nothing (same `pub(crate)` placement constraint as its branch-ω sibling).',
    ported: 'rust/src/models/codon.rs::the_omega_slide_samples_its_own_posterior',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "MEASURED LOOSER THAN THE REFERENCE, and undeclared until the 2026-12-06 audit. The reference's tolerances are tighter than the port's and the port states no derivation for its own. This row is a KNOWN DEBT: the bound must be re-derived by measuring a clean multi-seed baseline AND a perturbation that breaks the thing the cell exists to catch, and set between them. Specifically: reference mean 0.10*sd+0.01 / q 0.12 / 0.15 / sd 0.15 vs the port's (0.15, 0.20). Threshold re-DERIVED 2026-12-06 (audit H-1): baseline 0.0225*sd mean / 0.0485*sd spread against a measured chain-only break (the omega slide's multiplicative Jacobian dropped) at 0.562*sd. The bound is now (0.10, 0.12) \u2014 at least as tight as the reference in every role, where the first port used a looser (0.15, 0.20) with no derivation.",
  },
  {
    suite: '_stat_growth_coalescent_db.test.ts',
    subject: 'The growth-coalescent PARAMETER moves. Exponential: `Ne0GibbsOperator` ts/timetree/growth-coalescent.ts:209 (exact conjugate Erlang draw, kind:\'gibbs\') + `GrowthRateSlideOperator` :262 (additive symmetric RW on the SIGNED g). Logistic: two `PositiveScalarSlideOperator` :316 (multiplicative N0/K) + the same g-slide. Rust twins: `run_move` axes 27 (Ne0Gibbs, state.rs:~4262), 28 (growthRateSlide, :4277), 29/30 (N0Slide/KSlide, :4297) — all tree-prior-only ⇒ ΔLL=0.',
    asserts: 'importance-sampling',
    referenceTier: 'rust-already',
    reference: 'A self-normalised importance sampler written inline in the test: draw the params from their priors (1/Ne0 ~ Exp(1), 1/N0 ~ Exp(1), 1/K ~ Exp(1), g ~ N(0,1) via Box-Muller) and weight each draw by `exp(growthCoalescentExpLogDensity(...))` / `exp(growthCoalescentLogisticLogDensity(...))` on a FIXED 6-leaf timed tree (contemporaneous AND dated). Primary gate = binned marginal TV < 0.05 per parameter (24 bins); backstops = weighted-median location (MEDIAN_TOL 0.12) and a Kish ESS floor (>5% exp, >2% logistic). The header states WHY it is IS and not a grid: these surfaces are ridge-shaped so a Riemann grid is resolution-fragile ([[exact-grid-unreliable-for-ridge-posteriors]]).',
    successor: 'An in-lib `#[cfg(test)]` module beside rust/src/engine/timetree/densities.rs driving axes 27-30 through `run_move`. The REFERENCE DENSITY is already Rust: `growth_coalescent_exp_log_density` densities.rs:246 and `growth_coalescent_logistic_log_density` :294, with `coalescent_interval_list` :101 for the merged-timeline interval list. Only the SNIS/binned-TV/Kish-ESS/weighted-median harness (~60 lines of pure statistics, test-local TS) must be rewritten — and that harness is shared with every other IS-referenced stat suite. `#[ignore]`d heavy lane (300k/450k chain iters × 500k/800k IS draws).',
    size: 'M',
    blockers: 'nothing. All three Rust density/interval fns are `pub(crate)` ⇒ in-lib `#[cfg(test)]` placement, not rust/tests/.',
    ported:
      'rust/src/engine/timetree/densities.rs::the_growth_exp_moves_sample_their_own_posterior,the_growth_logistic_moves_sample_their_own_posterior',
    fixture: 'adapted',
    threshold: 'chosen',
    provenanceWhy:
      "The reference bounds a BINNED TOTAL VARIATION; the port bounds fractions of the reference sd via `assert_recovers`, so no number was copied and none could be \u2014 the two statistics are not comparable. The house constants are CHOSEN, not derived, and that is stated here rather than implied by the shared helper. Fixture adapted: topology and prior hyperparameters largely kept, node ages and some rates re-picked for the Rust fixture. KNOWN DEBT: these bounds should be re-derived against a measured perturbation, as the two Holmes-Rubin cells were. \u26d4 COVERAGE RESTORED 2026-12-06: the first port ran exp on CONTEMPORANEOUS tips only and logistic on DATED only, two of the reference's four cases, under a comment claiming the pair 'covers both tip regimes, which is what the TypeScript suite does' \u2014 the reference loops BOTH models over BOTH regimes. Both cells now loop, with an assertion that the dated flag really changes the tip ages so the two iterations cannot be the same case twice. All four pass.",
  },
  {
    suite: '_stat_hr_blockgibbs_db.test.ts',
    subject: '`exchBlockGibbs` — the Holmes-Rubin uniformization block-Gibbs GTR exchangeability move, ts/substmodels/gtr-blockgibbs.ts:97 (term `gtrBlockGibbsPrior` :256), run at `blockSize: 1` so the per-component conditional + its Hastings ratio are ISOLATED. Rust twin: `run_move` axis 14 (rust/src/engine/state.rs:3012) over the `kernels/block_gibbs.rs` primitives `uniformization_alpha:191`, `pick_block:178`, `sample_gamma_block_into:152`, `gamma_block_log_q:166`.',
    asserts: 'other',
    referenceTier: 'ts-only',
    reference: 'A SECOND MCMC chain on the SAME target with an INDEPENDENT proposal, written inline in the test (line 57): a single-component multiplicative log-RW on one of the 6 exchangeabilities, `x\' = x·exp(0.4·Z)`, Hastings `ln(x\') − ln(x)`. The target both chains score is `holmesRubinEStep(history, …).logL` (the PURE-TS E-step, ts/substmodels/holmes-rubin.ts) + `term.logProb` (Gamma(1,1) on the UN-normalised exch). Compared statistic: the mean Dirichlet-normalised 6-vector, max |block − rw| < 0.02 (stated MC noise floor ~0.005). Both chains start at the truth (equilibrium regime).',
    successor: 'An in-lib `#[cfg(test)]` module driving axis 14 against a hand-written Rust log-RW reference chain. The reference\'s TARGET is already Rust (`kernels/holmes_rubin.rs:69 holmes_rubin_estep` + `block_gibbs::build_gtr_q:292` + `log_gamma_pdf:112`); only the reference PROPOSAL must be written, and it is ~5 lines. `#[ignore]`d heavy lane (18k + 30k iters, each one a full E-step).',
    size: 'S',
    blockers: 'nothing. ⚠ One porting trap in the FIXTURE, not the reference: the 4-taxon DNA data are generated inline by a 60-step forward-EULER matrix exponential (`expmRow`, line 29), not by `exp(Qt)`. Reproducing it exactly means reproducing the Euler loop; using Rust\'s exact eigensolve instead changes the DATA and hence the posterior — harmless for a two-samplers-agree verdict, but it means the committed numbers will not reproduce.',
    ported: 'rust/src/kernels/block_gibbs.rs::the_exch_block_gibbs_and_a_blind_random_walk_agree',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "The reference SIMULATES 150 columns with a 60-step forward-Euler expm, so its committed numbers are not reproducible from an exact eigensolve; the port hand-writes 4x24 columns and keeps the reference's equilibrium exactly. Bound 0.015 DERIVED: three-seed baseline 0.0099/0.0096/0.0052 against a measured Hastings-dropped break at 0.0244. The reference's 0.02 would have passed a broken move.",
  },
  {
    suite: '_stat_hr_freqblock_db.test.ts',
    subject: '`freqBlockGibbs` — the data-informed FREQUENCY block-Gibbs move, ts/substmodels/gtr-blockgibbs.ts:174 (term `gtrBlockGibbsPrior` :256, `operators[1]`), run at `freqBlockSize: 2` to exercise the SUB-SIMPLEX block path (K < A: within-block proportions resampled with the block total + complement preserved). Rust twin: `run_move` axis 15 (rust/src/engine/state.rs:3053) over `block_gibbs::sub_simplex_block_alpha:225`, `propose_freq_sub_simplex:238`, `freq_sub_simplex_log_q:257`.',
    asserts: 'other',
    referenceTier: 'ts-only',
    reference: 'A SECOND chain with an inline single-component log-normal SIMPLEX move (line 60-62): `x_i\' = x_i·exp(0.3·Z)`, every other component rescaled by `(1−x_i\')/(1−x_i)`, Hastings `s + (A−2)·(ln(1−x_i\') − ln(1−x_i))`, self-rejecting when `x_i\' ≥ 1`. Target = `holmesRubinEStepAuto(history, …).logL` + Dirichlet(1) prior, exchangeabilities held fixed. Compared statistic: mean π over the 4 components, max |block − rw| < 0.02 against truth π=[0.15,0.30,0.35,0.20].',
    successor: 'An in-lib `#[cfg(test)]` module driving axis 15 against a hand-written Rust simplex log-RW reference chain (~8 lines). ★ THE SIBLING DIFFERENCE, and it is why this row is not a copy of _stat_hr_blockgibbs_db\'s: this suite\'s target LL goes through `holmesRubinEStepAuto` (ts/wasm/holmes-rubin-wasm.ts:62), i.e. it ALREADY executes the RUST `holmes_rubin_estep` over wasm, whereas its sibling calls the pure-TS `holmesRubinEStep` directly. So the target half of this row is effectively `rust-already` today and only the reference proposal is TS. `#[ignore]`d heavy lane (18k + 30k iters).',
    size: 'S',
    blockers: 'nothing. Same inline forward-Euler fixture-generation trap as its sibling (`expmRow`, line 30).',
    ported: 'rust/src/kernels/block_gibbs.rs::the_freq_block_gibbs_and_a_blind_simplex_walk_agree',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "As its exchangeability sibling. Bound 0.006 DERIVED: baseline 0.0010/0.0035/0.0027 against a measured break at 0.0084. The reference's 0.02 would have passed a move with its Hastings deleted entirely.",
  },
  {
    suite: '_stat_indel_ordering_joint_db.test.ts',
    subject: 'The `withIndelOrdering` composition at `orderedFactorKey=\'indel-pairhmm\'` — the ownsIndel=true / ownsSub=FALSE branch of the owned-factor base subtraction, ts/indel-ordering.ts:313 (the `ownsIndel`/`ownsSub` fork is lines 332-337). Driven end-to-end through `runMCMC`: an alignment move (`alignBranch`, scored DECOUPLED + the `onHistoryProposed` correction) interleaved with the `resampleOrdering` operator. Jest file is a thin wrapper; the chain lives in ts/experiments/stat-indel-ordering-joint-db.ts (run in a tsx child).',
    asserts: 'closed-form',
    referenceTier: 'ts-only',
    reference: 'Two candidate steady states, each evaluated EXACTLY per visited (H,ψ) bin and self-normalised over the visited support: π_full ∝ exp(Felsenstein_sub(H) + base TKF92 indel(H) + θ·#D-before-I) — the INTENDED target, ℓ REPLACES the owned base indel factor — and π_buggy ∝ exp(base TKF92(H) + orderedLogLik(H,ψ)), the double-counted target the pre-fix (no-base-subtraction) correction would sample. Scored with TS `computeLogIndel` / `makeTargetLogLikelihood` (ts/mcmc.ts). Gate = tvFull < 0.12 AND tvBase > 0.15 (the second clause is what makes it non-vacuous). NOTE: this is exact-per-state scoring over the VISITED support, not an enumeration of the state space.',
    successor: '⛔ needs a Rust ORDERED-TARGET SEAM that does not exist. `grep` over rust/src/ finds no `ordered_factor_key`, no configurable `owns_sub`/`owns_indel` for an ordered ℓ, and no generic `withIndelOrdering`: the Rust engine HARDWIRES MixDom\'s BOTH-factors-owned form (`MixDomResident` rust/src/engine/mixdom.rs:43, `mixdom_forward_logz_ordered` :416, `resampleOrdering` axis 88 at state.rs:2538/3971). So the ownsIndel-ONLY branch this suite exists to gate has NO Rust representation, and the toy ℓ (`θ·#D-before-I adjacencies`) is not expressible. Successor is therefore one of: (a) add a test-only ordered-target hook to the Rust engine with a configurable owned-factor set, then an in-lib `#[cfg(test)]` module; or (b) an owner decision that `_stat_mixdom_joint_db` (which exercises the ownsSub=true branch and DOES have a Rust subject) covers the seam — ⚠ that is a coverage LOSS, since the two suites deliberately gate the two different fork arms.',
    size: 'L',
    blockers: '(1) a Rust ordered-target seam with a configurable owned-factor set — NEW ENGINE SURFACE, not a transcription; (2) W5-2 for the lumping half: the `jointKey` is `BuildMSA` column presence + serialized per-branch ψ paths via `parseBranch`, which is inside W5-2\'s stated scope ("the BuildMSA/parseBranch key assembly").',
    ported: 'no',
  },
  {
    suite: '_stat_kernel_q_density.test.ts',
    subject: '`AlignSubtree`\'s proposal density and its two auxiliary samplers — `AlignSubtree` ts/mcmc.ts:2292 (via `AlignSubtreeBreakdown` :1657), `SamplePaths` :310, `SampleMidpoint` :414, `logSampledMidpointPathProb` :526, `SampleSubtree` :41. Rust twins: `align_subtree_move` rust/src/engine/align/moves.rs:1227, `sample_paths` align/kernels.rs:917, `log_sampled_paths_prob` :945, `sample_midpoint_core` align/triad.rs:291, `log_sampled_midpoint_path_prob` :370, `sample_subtree` :412. Fixture: the 3-leaf Machine-Boss case `marginal_3leaf_…_01v10v1_target.json` (A=\'01\', B=\'10\', C=\'1\', 101 alignments) used only as the history/params source — its `log_z` is never read.',
    asserts: 'other',
    referenceTier: 'mathematics',
    reference: '★ THERE IS NO ASSERTED REFERENCE — all five `expect`s are `expect(true).toBe(true)` (lines 327, 344, 421, 545, 666) and the header says so in terms: "NOTE: this is a diagnostic. It prints stats and never fails (except for obvious infrastructure errors). Read the console output to interpret." What it COMPUTES and prints: (M1) empirical bucketed Q_emp(h\'|h) from 20k forward proposals and Q_emp(h|h\') from 20k reverse proposals off a materialised representative h\', bucketed by `multiLeafMatchKey` (experiments/oracle/boss-dp.ts), compared by eye to the kernel claim `logHR − targetRatio`; (M2a) `SamplePaths` empirical frequency vs the analytic Gibbs density `logPathTransProb − logPairAlignGapProb`; (M2b) `SampleMidpoint` empirical frequency vs `logSampledMidpointPathProb`.',
    successor: 'Not a transcription — a RE-POINTING, because the port must ADD the assertions the TS never made. M2a/M2b are straightforwardly assertable in Rust and their analytic references already exist there: `log_path_trans_prob` align/kernels.rs:703, `log_pair_align_gap_prob` engine/indel.rs:87, `log_sampled_paths_prob` align/kernels.rs:945, `log_sampled_midpoint_path_prob` align/triad.rs:370 ⇒ an in-lib `#[cfg(test)]` module in rust/src/engine/align/ asserting empirical-vs-analytic (TV or χ²) for both samplers. M1 additionally needs the state lumping (W5-2). `#[ignore]`d heavy lane (2 × 20k proposals + a 10k materialisation search).',
    size: 'M',
    blockers: 'W5-2 for M1\'s bucket key (`multiLeafMatchKey`, and note it lives in top-level experiments/oracle/boss-dp.ts, NOT under ts/ — the plan\'s D1/D2 attic lists do not name `experiments/`). M2a/M2b: nothing. ⚠ ALSO an owner/scope question, not a technical blocker: a suite whose every assertion is `expect(true).toBe(true)` has no verdict to reproduce, so "the Rust successor reproduces the TS gate\'s VERDICT" (W5-5\'s acceptance condition) is unsatisfiable as written. This is NOT a DROPPED-BECAUSE candidate under D-A — it is a row that needs assertions invented. ★★ M1 UNBLOCKED 2026-12-10 (W5-57): the PROPOSAL-level readout M1 really needed — port-debt H-9, NOT W5-2 — now EXISTS as `MoveChainOut::proposal_rows` behind `NativeRunConfig::record_proposals`: every proposal of the alignSubtree arm, ACCEPTED OR NOT, recorded at the accept test as (src key, tgt key, log pi(src), log pi(tgt), accepted, move_type). So `logQratio = log_hr - (ll_prime - ll)` is formable per proposal and M1 needs no further engine work. ⚠ The CELL is still owed: the channel is the prerequisite, not the measurement.',
    ported:
      'rust/src/engine/align/kernels.rs::the_path_sampler_draws_from_the_density_it_reports,only_a_two_sided_gap_region_gives_the_traceback_a_decision',
    fixture: 'transcribed',
    threshold: 'derived',
    provenanceWhy:
      'Fixture TRANSCRIBED: the reference\'s M2a does NOT use the oracle case — it builds a SYNTHETIC two-leaf history inline (`(a:1.0,b:1.0)r;`, lambda 0.3 / mu 0.4 / r 0.5, three MSA rows verbatim), and that is what is transcribed, rows, tree, branch lengths and parameters. Threshold DERIVED: the chi-squared critical value at p = 0.001 is a function of the degrees of freedom the fixture produces, so no number is chosen; it sits between a MEASURED clean baseline (chi2 91.47 on 87 dof, i.e. about its mean) and MEASURED perturbations (26799 / 6359 / 311.86 at p^2.0 / p^1.3 / p^1.05). The p = 0.001 level rather than 0.05 is a test-estate decision and is stated: this runs on every `cargo test`. PARTIAL by declaration, both halves measured: M2b is already discharged by W5-1\'s `sampler_distribution_tests`, and M1 is owed as debt row H-9 (it needs a proposal-level readout the engine does not have). See WROTE_THE_MISSING_ASSERTION for what the port decided.',
  },
  {
    suite: '_stat_kernel_q_density_bimodal.test.ts',
    subject: 'Identical to `_stat_kernel_q_density.test.ts` — same `AlignSubtree`/`SamplePaths`/`SampleMidpoint` subjects, same Rust twins. ✔ MEASURED: `diff` of the two files reports exactly ONE differing line (147) — the fixture name. Everything else, header comment included, is byte-identical; the header does not mention bimodality at all.',
    asserts: 'other',
    referenceTier: 'mathematics',
    reference: '★ SAME AS ITS TWIN: no asserted reference, five `expect(true).toBe(true)`. The ONLY thing that distinguishes this suite is the fixture: `marginal_3leaf_…_0101v01v01.json` (A=\'0101\', B=\'01\', C=\'01\'; log_z = −11.331019953825981; **2741** enumerated alignments) versus the twin\'s `…_01v10v1_target.json` (A=\'01\', B=\'10\', C=\'1\'; log_z = −9.619516084976244; **101** alignments). So the pair genuinely probes a small/peaked case and a 27× larger case — but by a changed string, with no code expressing the distinction and no assertion sensitive to it.',
    successor: 'Should NOT be a second Rust file. The two suites differ only in input, so the successor is ONE parameterised Rust test (a fixture list / `#[test_case]`-style loop) in the same in-lib `#[cfg(test)]` module as its twin, exercising both the 101-alignment and the 2741-alignment case. Marginal cost over the twin\'s row is XS once the twin is ported; the size below is the honest MARGINAL figure, not a re-port.',
    size: 'XS',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible. ★★ M1 UNBLOCKED 2026-12-10 (W5-57): the PROPOSAL-level readout M1 really needed — port-debt H-9, NOT W5-2 — now EXISTS as `MoveChainOut::proposal_rows` behind `NativeRunConfig::record_proposals`: every proposal of the alignSubtree arm, ACCEPTED OR NOT, recorded at the accept test as (src key, tgt key, log pi(src), log pi(tgt), accepted, move_type). So `logQratio = log_hr - (ll_prime - ll)` is formable per proposal and M1 needs no further engine work. ⚠ The CELL is still owed: the channel is the prerequisite, not the measurement.',
    ported:
      'rust/src/engine/align/kernels.rs::the_path_sampler_draws_from_the_density_it_reports,only_a_two_sided_gap_region_gives_the_traceback_a_decision',
    fixture: 'transcribed',
    threshold: 'derived',
    provenanceWhy:
      'Same cell as its twin, and that is MEASURED rather than assumed: the two files differ by exactly one line (147, the oracle fixture name), which feeds M1 only. Fixture TRANSCRIBED (the twin\'s synthetic M2a history); threshold DERIVED (same chi-squared at p = 0.001). The 2741-alignment case this suite exists for belongs to M1, which is owed as debt row H-9; measured, `sample_paths` over the whole 01v10v1 oracle tree yields ONE distinct tuple in 60 000 draws, so no oracle case can exercise M2a at all.',
  },
  {
    suite: '_stat_m1_fixture_validation.test.ts',
    subject: 'The convergence-diagnostic ESTIMATORS, exercised on REAL runner traces rather than synthetic ones: `convergenceReport` ts/diagnostics.ts:994 (which fans out to classical `rHat`, `vatsKnudsonRHat`, `effectiveSampleSize` summed as essGeyer, `lugsailESS`, `geweke`, `autoBurnIn`), plus `topologyTraceESS` / `alignmentTraceESS`. Traces produced by real `runMCMC` chains on a 4-leaf 12-column DNA fixture. Rust twins in rust/src/analysis/trace_diag.rs: `vats_knudson_r_hat:210`, `lugsail_ess:232`, `auto_burn_in:280`, `geweke:255` (PRIVATE fn), `alignment_trace_ess:302`, `topology_trace_ess:306`.',
    asserts: 'recovery',
    referenceTier: 'mathematics',
    reference: 'No external oracle — the reference is a CONSTRUCTED CONTRAST, and the suite\'s power is the discrimination not the absolute numbers. (1) 3 chains from the same start, all moves ⇒ rHatVK < 1.3; versus 3 chains FROZEN at branch-length scales 0.05×/0.2×/8× (branch-length moves off, ~11 nats of logL apart) ⇒ rHatVK > 1.5 AND > cvg+0.3, rHatClassical elevated, essLugsail collapsed. The header explains why the scales must be WIDE: logL is non-monotone in divergence, so scales clustered near bl×1-5 would land chains at the SAME logL and look converged. (2) A chain started at bl ×10 with branch-length moves ON relaxes upward ⇒ geweke |z| > 2, `autoBurnIn` finds a non-trivial cut, post-cut |z| smaller and stationary. (3) topo/aln trace ESS finite and in [1, N].',
    successor: 'An in-lib `#[cfg(test)]` module in rust/src/analysis/trace_diag.rs: generate the chains with `run_mcmc_native` / `engine_move_chain` (frozen-bl variants by zeroing the branch-length move weights) and run the Rust estimators. ⚠ TWO MEASURED ESTIMATOR GAPS must be closed first — `trace_diag.rs` has NO classical `r_hat` (Gelman-Rubin) and NO scalar `effective_sample_size` (the `essGeyer` sum); only the distance-based `distance_trace_ess:62` carries the Geyer loop. Both are small pure statistics. `geweke` is a private `fn` and needs widening or an in-module test. Likely fast enough to run un-`#[ignore]`d (7 chains × 400 iters).',
    size: 'M',
    blockers: 'nothing technical. ⚠ But this is the clearest row where W5-5\'s "reproduce the VERDICT, not the bytes" rule bites, and the suite says so itself: "the (scale, seed) pair is hand-picked to land a geweke-detectable transient that still settles within 400 iters; it was re-tuned (×6 s21 → ×10 s22, |z|≈13) when the canonical-sampler RNG order shifted the trace." A Rust chain is a different trace, so the transient fixture must be RE-TUNED, and the port must not silently relax the thresholds to make it pass.',
    ported: 'rust/src/analysis/trace_diag.rs::the_diagnostics_separate_converged_chains_from_pinned_divergent_ones,a_relaxing_chain_shows_a_geweke_transient_that_auto_burn_in_removes',
    fixture: 'transcribed',
    threshold: 'inherited',
    provenanceWhy:
      "Re-done 2026-12-06. The FIRST port of this cell authored its own fixture (different movers, indel rates, thinning and scale bound) and then paired it with the reference's inherited rHatVK > 1.5 threshold \u2014 the combination this register now refuses by name. Re-ported from the reference's fixture, config and SEEDS, and every one of its thresholds then passes UNCHANGED with no tuning: converged rHatVK 1.077 against < 1.3, separated 1.785 against > 1.5, transient |z| 33.50 -> 1.11. Because every mover here is inside the engine's bit-identical surface, the faithful port is also a composed-chain bit-identity probe: 6 of 7 chains reproduce the TypeScript trace to <= 5.1e-13 at every record (the 7th separates at an accept flip; debt row E-9).",
  },
  {
    suite: '_stat_makeTKFLogLikelihood_vs_boss.test.ts',
    subject: 'The target-likelihood ASSEMBLY — per-branch `logPairAlignGapProb` (ts/hmm.ts) + the per-node `(degree−1)·tkf92MarginalLengthLogProb` root-length correction + the Felsenstein column sum, i.e. `makeTKFLogLikelihood`\'s decomposition, which the test re-implements inline as `makeTarget` (lines 99-128) in two variants (TKF92-root vs ν-singlet `tkf92RegularizedSingletLogProb`). Rust twins: `log_pair_align_gap_prob` rust/src/engine/indel.rs:87, `tkf92_root_length_log_prob` (kernels/tkf92.rs), the single-class `log_sub` peel.',
    asserts: 'exact-enumeration',
    referenceTier: 'rust-already',
    reference: 'Brute-force enumeration: every MSA of ≤4 columns over A=\'01\', B=\'10\', C=\'1\' on `((A:0.25,B:0.55)P:0.12,C:0.80)R` at λ=0.08/μ=0.11/r=0.37, DEDUPLICATED by a canonical History hash (seqLens + sorted per-branch pairwise pairs — the header\'s point, that MSAs differing only in internal-only-column placement collapse to one History), then logSumExp\'d. Compared to the Machine-Boss exact log_z: `log_z_target_boss = −9.619516`, `log_z_proposal_oracle = −10.006333`. ★ BOTH VALUES ARE HARDCODED AND NEVER ASSERTED — the only `expect` in the file is `expect(true).toBe(true)` (line 235); the Δs are printed to the console and nothing fails.',
    successor: '★ A W3 golden `kernel`-family CELL is the natural home: "does the engine\'s enumerated log_z equal an independently-computed exact value" is exactly the `cli/golden_probes.rs` + `Derivation` + `Bound{Exact|Derived}` shape, and the oracle is ALREADY provenanced Rust — experiments/oracle/fixtures/cases/marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json carries `log_z_exact = -9.619516084976244` with `log_z_exact_oracle: "boss-codegen-rust"`, generated by experiments/oracle/rust-oracle/{forward_template.rs, regenerate-rust-oracle.sh}. (The hardcoded −9.619516 matches that fixture to 6 dp.) Alternative: an in-lib `#[cfg(test)]` enumeration test. Either way the port must ADD the assertion the TS never made.',
    size: 'M',
    blockers: 'nothing. The enumeration + dedup hash are self-contained, and the oracle is already a committed Rust-generated value rather than a TS computation. ⚠ One scoping note: the `..._01v10v1.json` and `..._01v10v1_target.json` fixtures are identical except `name` and `oracle_version` (same log_z, same 101 `per_alignment` entries), so only one needs to become a cell.',
    ported:
      'rust/src/engine/indel.rs::the_enumerated_log_partition_function_converges_to_the_machine_boss_value',
    fixture: 'transcribed',
    threshold: 'derived',
    provenanceWhy:
      'Fixture TRANSCRIBED: the committed oracle case itself — tree `((A:0.25,B:0.55)P:0.12,C:0.80)R`, A=\'01\' B=\'10\' C=\'1\', lambda 0.08 / mu 0.11 / r 0.37, the off-diagonal 1/k generator and uniform pi, and the exact value -9.619516084976244 read off `log_z_exact`. Threshold DERIVED throughout: two of the three assertions have NO tolerance (a truncated sum of positive terms cannot exceed the total, and must grow), the third is a geometric-decay ratio set between the MEASURED decay (9.74x / 5.54x / 5.36x) and a floor of 3x, and the headline Aitken extrapolation\'s ceiling of 5e-6 sits between the MEASURED clean residual (7.055e-7) and the raw un-extrapolated gap it must beat (1.497e-5). PARTIAL by declaration: the nu-singlet PROPOSAL variant is not carried — see WROTE_THE_MISSING_ASSERTION for why asserting it would pin a quantity no production path computes.',
  },
  {
    suite: '_stat_masco_sbc.test.ts',
    subject: 'The two MASCO structured-coalescent parameter moves — `mascot.NeSlide` (per-deme) and `mascot.migSlide` (between-deme), both `PositiveVectorSlide` ts/phylogeo/mascot.ts:185, term `mascotTerm` :249. Rust twins: `run_move` axis 57 (rust/src/engine/state.rs:5019, σ stored DIRECTLY — no ln→exp round-trip) and axis 58 (:5041), density `masco_log_density` rust/src/engine/timetree/densities.rs:2066. Fixture: K=2 demes, N=4 contemporaneous caterpillar leaves with a fixed alternating deme labelling (the demes are DATA).',
    asserts: 'sbc',
    referenceTier: 'ts-only',
    reference: 'The SBC truth `(θ⁰ = (Ne, migration), tree⁰)` is drawn from EXACTLY the term\'s own joint `T(θ,tree) ∝ exp(mascotTerm.logProb)` by self-normalised importance resampling — `drawTreePriorTruthSNIS` ts/__tests__/__test_helpers__/tree-prior-sbc.ts:98, with `caterpillarTree` :42 and a 2-component coalescent-scaled Exp envelope `{0.5, 1.5}·mean(1/Ne)` (the header records that a single component collapses the ESS). The GATE is rank uniformity: `normalisedRank` :152 → `histogramRanks` / `chiSquaredUniformity` (ts/experiments/sbc.ts:797/:813), 4 bins, χ² < 16.27 (= χ²₃,₀.₉₉₉) for each of Ne[0..1] and mig[0..1]; plus an IS-health floor, median Kish ESS > 2% of K.',
    successor: 'Port the SNIS/caterpillar/rank/histogram/χ² harness into a Rust test-support module FIRST — it is shared infrastructure that pays for the whole `_stat_*_sbc` family, not MASCO-specific — then an in-lib `#[cfg(test)]` module driving axes 57/58 through `run_move` against `masco_log_density` (which is `pub(crate)`, hence in-lib). `#[ignore]`d heavy lane (120 reps × 2000 IS proposals × 2500 chain iters; the suite is already env-tunable via MASCO_SBC_REPS/_K/_ITERS/_SEED_BASE and notes its counts pool across independent chunks).',
    size: 'L',
    blockers: 'nothing — and in particular ⚠ NOT W5-1. The header\'s own claim, quoted because it is TRUE and load-bearing: "A valid SBC draws the truth (θ⁰, tree⁰) from EXACTLY the joint the term defines, T(θ, tree) ∝ exp(mascotTerm.logProb) … This is correct even though MASCOT is a first-order APPROXIMATION to the true structured coalescent: the SBC only needs the truth and the posterior to come from the SAME distribution T." There is NO forward simulator in the loop, so `evolmoves simulate` (W5-1) is not a prerequisite here — worth stating explicitly, because every other `_stat_*_sbc` row is assumed to need it. The size is L only because of the shared-harness port; the MASCO-specific half is S.',
    ported:
      'rust/src/engine/timetree/densities.rs::the_masco_slides_equilibrate_to_their_own_conditional_posterior',
    fixture: 'transcribed',
    threshold: 'inherited',
    provenanceWhy:
      'Fixture TRANSCRIBED: the reference\'s own K=2 demes, N=4 contemporaneous caterpillar leaves with the fixed alternating labelling [0,1,0,1] (the demes are DATA), nSub=8, 1/Ne_k ~ Exp(1), M_kl ~ Exp(1), K=2000 importance proposals, R=120 replicates, 4 bins, and its 2-component coalescent-scaled envelope {0.5, 1.5}*mean(1/Ne) — whose header records that a SINGLE component collapses the ESS.  Threshold INHERITED (chi2_{3,0.999} = 16.27 and the median-Kish-ESS > 2 % of K floor, on the reference\'s own statistic and fixture). ★ SIZE CORRECTION: the row says \'L only because of the shared-harness port; the MASCO-specific half is S\'.  That harness landed in W5-46 and is reused UNCHANGED (draw_tree_prior_truth_snis / caterpillar_tree / snis_resample / normalised_rank / histogram_ranks / chi_squared_uniformity), so this shipped as S. ★ THE TREE IS THE DATA, which is what makes it the cheapest SBC in the family: the truth (theta0, tree0) is drawn from the term\'s own joint by SNIS, then the posterior chain FIXES tree0 and the deme labelling and moves only (Ne, migration).  The ranks test theta0 | tree0 against draws from p(theta | tree0) — valid because both come from the same T.  ⇒ NO forward simulator is in the loop, so W5-1 is not a prerequisite, which the row flags as true of this row alone. ⚠ The harness\'s root_age_prior_rate is passed 0.0, NOT a rate: MASCO is a COALESCENT, so its tree density is proper with no root-age prior (mascotTerm.logProb = neLogPrior + migLogPrior + density and nothing else); the harness uses the value only as an additive term on the envelope rate. ⚠ A fixed tree also makes this cell immune to W5-47\'s finding: with no structural move there is no second mode, so the engine\'s per-node root-length constant is identical in every state and cancels. ✔ CLEAN: chi2 = 3.67 (Ne[0]) / 3.47 (Ne[1]) / 2.60 (mig[0]) / 6.73 (mig[1]) against 16.27; chain ESS median 565 of 800 thinned draws; IS median ESS 343 of 2000 (17 %, against the 2 % floor). ⚠ ITERS/BURN/THIN are 30 000/10 000/25 against the reference\'s 2500/833/6, and the per-chain ESS is GATED — the W5-46 obligation: an inherited thinning is not a measured one. ✔ PROVEN TO BITE, AND LOCALISED: deleting the NeSlide\'s Jacobian z (axis 57) gives chi2(Ne[0]) = 56.00 with a steep monotone slope [12,16,28,64], failing on Ne[0] FIRST — the coordinate that axis moves.  Plus the W5-46 zero-sigma guard: acceptance bounded ABOVE as well as below, and a distinct-value floor.',
  },
  {
    suite: '_stat_mixdom_joint_db.test.ts',
    subject: '`mixdomOrderedTarget` ts/substmodels/mixdom.ts:433 through `withIndelOrdering`\'s BOTH-factors-owned base subtraction (ts/indel-ordering.ts:313, the `ownsSub=true` arm: `orderedFactorKey=\'substitution-felsenstein\'`, `ownedZeroFactors=[\'indel-pairhmm\']`, so `baseOwnedLL` subtracts BOTH logSub and logIndel). ℓ = `mixdomForwardLogZForOrdering` :416. Driven end-to-end through `runMCMC`: `alignBranch` (scored DECOUPLED + the onHistoryProposed correction) interleaved with `mixdom.resampleOrdering`, on a 2-leaf protein d3f1 chain. Rust twins: `MixDomResident` rust/src/engine/mixdom.rs:43, `mixdom_forward_logz_ordered` :416 (public wrapper `..._from_data` :593), `resampleOrdering` axis 88 at state.rs:2538/3971, the MixDom align arms in engine/align/moves.rs. Jest file is a thin wrapper; the chain is ts/experiments/stat-mixdom-joint-db.ts.',
    asserts: 'closed-form',
    referenceTier: 'rust-already',
    reference: 'Two candidate steady states scored EXACTLY per visited (H,ψ) bin and self-normalised over the visited support: π_full ∝ exp(mixdom) — the INTENDED target, ℓ replaces BOTH owned base factors — and π_buggy ∝ exp(base TKF92 + mixdom), the base-double-counted target the missing subtraction would sample. THREE gates, all needed because d3f1\'s low domain indel rates make the 2-leaf posterior ~0.985 concentrated on the gapless diagonal so the two candidates differ only on minor gapped states: tvFull < 0.010, tvBuggy > 0.008 (non-vacuity: the two targets are distinguishable), and tvFull < tvBuggy (~4× margin). Reverting the ownsSub subtraction flips all three.',
    successor: 'An in-lib `#[cfg(test)]` module in rust/src/engine/mixdom.rs driving axis 88 + the MixDom align arm. BOTH candidate scorers are already Rust-side — `mixdom_forward_logz_ordered` :416 for π_full and the base `engine_likelihood` / `engine_log_indel` for π_buggy — so only the (H,ψ) binning + TV harness is new. `#[ignore]`d heavy lane, but record the wall-clock: the TS d3f1 partition Forward is ~6 ms/iter (~6 min at 60k), which is exactly the kind of cell D-A\'s "Rust should never be slower" claim should be measured on. ★ Unlike its sibling _stat_indel_ordering_joint_db, this suite\'s SUBJECT does exist in Rust — the Rust engine implements precisely the both-owned MixDom form and nothing else.',
    size: 'M',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported: 'rust/src/engine/mixdom.rs::the_mixdom_chain_samples_the_subtracted_target_not_the_double_counted_one',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "Fixture AUTHORED (2-taxon DNA with two domains, where the reference is 2-leaf protein d3f1 with three), and the reason the reference's bound does not transfer: how close a correct chain gets to its own target is a property of the fixture. Threshold DERIVED, and the 2026-12-06 audit was right that it had never been stated as such \u2014 re-measured here: a correct chain sits at tv_full 0.0191, so the reference's 0.010 is BELOW the floor a correct sampler can reach on this fixture and would fail every run; with the owned-base subtraction removed the same run reads 0.2689. The 0.05 bound therefore sits at ~2.6x a measured baseline and ~5.4x below a measured break. \u26a0 The break figure is the one recorded when the cell was written, not re-run here.",
  },
  {
    suite: '_stat_mixdom_train_db.test.ts',
    subject: '`mixdomTrainTarget`\'s five parameter-operator groups (per-domain π / exchangeabilities, per-domain (λ,μ) slides, top-level ν, κ_main) — ts/substmodels/mixdom-train.ts:412 — scored by `mixdomForwardLogZForOrdering`. Rust twins: `run_move` arms 89 (freq) / 90 (exch) / 91|92 (indel κ, rate) / 93 (ν) / 94 (κ_main) at rust/src/engine/state.rs:4009,4042,4106,4157,4178 + `mixdom_forward_logz_ordered` (rust/src/engine/mixdom.rs:416) + `mixdom_estep_core`. The jest file is a thin wrapper around ts/experiments/stat-mixdom-train-db.ts.',
    asserts: 'importance-sampling',
    referenceTier: 'rust-already',
    reference: 'Self-normalised importance sampling from the prior: 160k draws θ_k ~ prior (π/ν ~ Dir(1), S ~ Gamma(1,1), λ ~ Exp(1), κ_d=λ/μ ~ U(0,1), κ_main ~ Beta(2,2)) weighted w_k = exp(ℓ), ℓ = `mixdomForwardLogZForOrdering(H,ψ;θ)` on a FIXED 4-leaf DNA (H, ψ). A 120k-iter param-only chain (the term\'s operators + the runner\'s exact accept rule `opLogHR + Δℓ + Δprior`) is compared on 8 bounded summaries; chain SE by 24-batch means; gate |chainMean − isMean| ≤ 4·combined SE (maxZ < 1.5), plus essIS > 200, accept > 0.1 and ≥1 data-informed summary.',
    successor: '`#[ignore]`d heavy lane `rust/tests/stat_mixdom_train_db.rs` driving arms 89-94 on a fixed (H,ψ) against an in-test IS loop; the IS weight is `mixdom_forward_logz_ordered`, the prior is `mixdom_param_prior`, and the prior DRAWS need only `sample_dirichlet`/`sample_beta`/Exp from `kernels/block_gibbs.rs`.',
    size: 'M',
    blockers: 'nothing — every ingredient (all six operator arms, ℓ, the E-step, the prior, the samplers) is already Rust-side. ⚠ the port must reproduce the TS driver\'s ROUND-ROBIN op schedule (`paramOps[it % paramOps.length]`, line 190) or use equal weights: the engine selects an arm by weight, and while DB is schedule-insensitive the calibrated maxZ≈0.57 is not.',
    ported: 'rust/src/engine/mixdom.rs::the_mixdom_training_operators_sample_their_own_posterior',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "Fixture authored, and the reason is measured: prior importance sampling refuses by name at ESS 2 of 120 000 on a structured fixture, while the unstructured fixture that gives a usable ESS CANNOT FAIL (deleting the frequency arm's Hastings improved the agreement to 0.058 from 0.220). Bound 0.35 reference-sd DERIVED from baseline 0.129 and a measured perturbation at 0.575.",
  },
  {
    suite: '_stat_mixdom_train_sbc.test.ts',
    subject: 'the same `mixdomTrainTarget` operator set + its priors + the generative model (ts/substmodels/mixdom-train.ts:412); generative model `simulateMixDom` (ts/substmodels/mixdom-simulator.ts:110). Thin wrapper around ts/experiments/stat-mixdom-train-sbc.ts.',
    asserts: 'sbc',
    referenceTier: 'ts-only',
    reference: 'Rank uniformity (Talts et al. 2018): per replicate draw θ* from the κ_d-clipped [0.6,0.85] prior, simulate data with `simulateMixDom` (the recon/vanishing-top-level limit: B ~ shifted-geometric(κ_main), each domain an INDEPENDENT per-domain TKF92 history on the same tree, columns concatenated in GENERATIVE chain order, empty domains reject-resampled), condition inference on that replicate\'s OWN (H, generative ψ) recovered by walking the chain-order MSA, run the param-only chain, then bin the rank of the true θ into 8 bins per summary. Gate: used > 34 of R=40 and max χ²(7) < 32 over 8 summaries.',
    successor: 'needs `simulateMixDom` ported into Rust (next to models/mixdom.rs or analysis/) together with `mixdomColumnOrder`, the reject-empty-domain conditioning and the generative-ψ recovery; then an `#[ignore]`d `rust/tests/stat_mixdom_train_sbc.rs` reusing row-1\'s chain driver. ⛔ NOT covered by W5-1: that is the plain TKF92 `simulate_history`, a different generative model.',
    size: 'L',
    blockers: 'port `simulateMixDom` (+ `mixdomColumnOrder` + the generative-ψ recovery). `grep -rn "simulate_mixdom" rust/src` is EMPTY. Land `_stat_mixdom_train_db`\'s Rust chain driver first — this suite reuses it per replicate.',
    ported: 'no',
  },
  {
    suite: '_stat_mixfrag_mixture.test.ts',
    subject: '`mixfragSamplingTarget`\'s `mixfragExtSlide` (per-fragtype r_f) + `mixfragWeightSlide` (ts/substmodels/mixfrag.ts:669). Rust twins: `run_move` arms 114/115 (rust/src/engine/state.rs:3340, 3371) + `mixfrag_indel_score` (rust/src/engine/indel.rs:167) + `mixfrag_log_prior` (rust/src/engine/submodels/config.rs:832) + `mixfrag_pair_trans_log` (rust/src/models/mixfrag.rs:85).',
    asserts: 'other',
    referenceTier: 'ts-only',
    reference: 'TWO halves. (1) DB = two-sampler agreement: the production slides vs an INDEPENDENT logit-RW reference chain written INLINE in the suite (`refPropose`, lines 88-97, with its own log((x\'(1-x\'))/(x(1-x))) Jacobian) targeting the SAME posterior (the term\'s prior + the `indel-pairhmm` override summed over 6 fixed simulated cherries); compares the LABEL-INVARIANT canonicalisation (fragtypes sorted by r ascending) component-wise, max|block − rw| < 0.03. (2) SBC = 80 replicates, truth r_f ~ U(0,1) / w ~ Dir(1), data = `simulateMixFragCherry` (ts/substmodels/mixfrag-sim.ts:61), canonical (rLo,rHi,wLo) ranks binned into 8, worst χ²(7) < 24.',
    successor: '`#[ignore]`d `rust/tests/stat_mixfrag_mixture.rs` driving arms 114/115. Half (1) is portable TODAY (the RW reference is trivial arithmetic over `mixfrag_indel_score` + `mixfrag_log_prior`); half (2) needs `simulate_mixfrag_cherry` ported next to rust/src/models/mixfrag.rs — a ~115-line walk that row-normalises the ALREADY-Rust `mixfrag_pair_trans_log`, not a new derivation.',
    size: 'M',
    blockers: 'port `simulateMixFragCherry` for the SBC half (`grep -rn "mixfrag" rust/src` shows only pair_trans_log / gap_prob / marginal_length — no simulator). The DB half has NO blocker and should ship first.',
    ported: 'no',
  },
  {
    suite: '_stat_phydyn_db.test.ts',
    subject: '`phydynTerm`\'s R_0 / γ / origin multiplicative log-space RW slides (ts/timetree/phydyn.ts:328) over `phydynLogDensity` (ts/timetree/phydyn.ts:157), N fixed. Rust twins: `run_move` arms 42 (R_0) / 43 (γ) / 44 (origin) — the code map is at rust/src/engine/state.rs:440 — plus `phydyn_log_density` (rust/src/engine/timetree/densities.rs:1290), `sir_phydyn_trajectory` (:1206), `phydyn_substeps_for` (:1281) and the term\'s logProb + hyperpriors at rust/src/engine/timetree/dispatch.rs:216-252.',
    asserts: 'importance-sampling',
    referenceTier: 'rust-already',
    reference: 'Independent self-normalised importance sampling from the prior: K=400k draws R_0 ~ LogNormal(ln2, 0.5), γ ~ Exp(1), origin ~ Exp(1) TRUNCATED to (rootAge, ∞) by letting the density\'s own −∞ zero the weight, each weighted by exp(`phydynLogDensity`) on a fixed dated 6-leaf tree. A 300k-iter chain driven by the term\'s own slides with the runner\'s accept rule is compared: the 3 marginal means to 1 decimal place (`toBeCloseTo(..., 1)`) and the binned marginal TV < 0.05 on each of R_0, γ, origin.',
    successor: '`#[ignore]`d `rust/tests/stat_phydyn_db.rs`: build a Mode-2 PhyDyn `EngineState` (via the existing `mode2_json` wire) with move weights restricted to arms 42/43/44 and run the in-test IS loop against `phydyn_log_density`. Only the Box-Muller/Exp draws and the TV binning are new code.',
    size: 'S',
    blockers: 'nothing — the density, the RK4 SIR trajectory, the substeps heuristic, the three slides and all three hyperpriors are already Rust-side.',
    ported: 'rust/src/engine/timetree/densities.rs::the_phydyn_slides_sample_their_own_posterior',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "Fixture adapted (contemporaneous where the reference is dated; N and substeps changed). The house 0.15/0.25 bound is validated by MEASUREMENT rather than assumed: baseline 0.041*sd over four seeds against a perturbed (Jacobian dropped) 0.197*sd, and the proposal was widened until the perturbation failed.",
  },
  {
    suite: '_stat_pinned_realign_db.test.ts',
    subject: 'the DP-6 "real S-1" PINNED-PAIR realign — `pinnedRealignSpans` (ts/cluster/pinned-realign.ts:79) wired as `columnCRPCap2Prior`\'s `proposeRealignAnchors` hook (ts/cluster/column-crp.ts:190, opt-in via `pinnedRealign: true` at :88), driven through TS `runMCMC` with the cap-2 partition frozen (`reassignWeight`/`pottsSlideWeight`/`alphaZWeight` all 0).',
    asserts: 'flux-balance',
    referenceTier: 'ts-only',
    reference: '★ a VISIT-RATIO gate, not an accept-flux one. Per visited span-alignment it asserts that each log visit-ratio\'s SIMULTANEOUS asymptotic 95% interval brackets 0 (`visitRatioIntervals`, ts/__tests__/__test_helpers__/visit-ratio.ts:15: a pilot/held-out split, Bonferroni z=3.0233 over ≤20 comparisons, lugsail batch-means variance of the delta-method influence INCLUDING the covariance with the shared reference). The exact span target is π*(h) = `makeTKFLogLikelihood(base)` (plain TKF92, ts/mcmc.ts) + `crpCap2LogDensity({S:M−2,P:1,M,K:M−1}, αZ=1.4)` (ts/cluster/cap2-crp.ts:41) — the CRP-over-columns term does NOT cancel because a span realign changes the column count M, while the coupling factor pPmarg(pins) and the Potts prior DO cancel on the reachable set.',
    successor: 'needs the S-1 pinned-pair realign KERNEL first — a DECLARED CAPABILITY GAP: rust/src/bin/evolmoves/commands/mcmc.rs:1252 dies "--tkfdp-realign (S-1 pinned-pair realign co-sampling) is not ported to the native binary (deferred-by-name)" and rust/src/engine/move_classes.rs:704-733 records TKF-DP as fixed-alignment in the engine. Under D-C (no capability losses) that port is owed regardless, and this suite is its gate. THEN also needs `crp_cap2_log_density`, the state lumping (W5-2), and a Rust `visit_ratio_intervals`.',
    size: 'XL',
    blockers: "THREE (was FOUR), in order: (1) ◐ HALF-DISCHARGED 2026-12-29, and CORRECTED — this said the `proposeRealignAnchors` seam and `pinnedRealignSpans` were both absent, with a grep to prove it; ✔ the SELECTOR is now ported as `rust/src/engine/submodels/tkfdp.rs tkfdp_pinned_realign_spans` / `tkfdp_select_pinned_realign_span` (I-31 slice 2, every cell a port of the reference’s own `pinned-realign.test.ts` describe), and the post-move relabel as `tkfdp_reassign_bookkeeping` (slice 1). ⛔ WHAT IS STILL ABSENT is the SEAM, and it is the larger half: `MoveCtx.sub_owner` forces `tkfdp` to `None` (align/moves.rs:451), so there is no `tkfdp_arm` and no `tkfdp_realign_fold` beside `cat_realign_fold`; the env-coord PLUMBING does exist (`uniform_admissible_log_env_coords_prob` takes the same `[colL, colR]` shape). ⚠ Ask the ‘has the port got the pieces?’ question of the ARM, not the socket; natively still refused today; (2) ⛔ DISCHARGED, CORRECTED 2026-12-15 — this said port `crpCap2LogDensity` because \"`grep -rn \\\"crp_cap2\\\" rust/src` is EMPTY\"; ✔ that grep returns 9 hits and `crp_cap2_log_density` is defined at `rust/src/engine/submodels/cap2_crp.rs:58`; (3) W5-2 — but EXTENDED, and ✔ re-verified: this suite's lumping is not `multiLeafMatchKey`, it is `historyKey` (lines 68-77) = the sorted per-branch pairwise pair list ‖ per-node seqLen, which `state_lumping.rs` does NOT supply; (4) a Rust `visit_ratio_intervals` — cheap, since `lugsail_batch_means_variance` already exists at rust/src/analysis/trace_diag.rs:155.",
    ported: 'no',
  },
  {
    suite: '_stat_raser_nu_db.test.ts',
    subject: '`raserPrior`\'s `nuSlide` operator (ts/substmodels/raser.ts:151) — the multiplicative log-space RW on the covarion switching rate ν. Rust twins: `run_move` arm 59 (rust/src/engine/state.rs:3158, documented as the raser LogSlideOperator on raser.nu) + `build_raser_compound_q` (rust/src/models/raser.rs:26).',
    asserts: 'grid-or-quadrature',
    referenceTier: 'rust-already',
    reference: 'A 61-point ν grid on [0.001, 6.0] where each point is a full 16-state (m=4 Γ classes × A=4 DNA) compound Felsenstein over a fixed 14-column 4-taxon history plus a Gamma(shape 2, rate 2) prior; the reference posterior is that grid\'s OWN normalised Riemann integral (mean, std, q25, q50, q75). The chain then runs 20k slide steps against a LINEAR INTERPOLANT of the grid — so the gate isolates the MOVE (≈60 likelihood evaluations total) — and the asserts are |mc − ref| on mean/median/q25/q75/std each within ~0.10-0.15·ref.std + 0.02, with three non-degeneracy guards on the reference itself.',
    successor: 'a cargo test (`rust/src/engine/submodels/site_classes.rs` test module, or `rust/tests/stat_raser_nu_db.rs`). ★ In Rust the interpolant is UNNECESSARY: driving arm 59 against the REAL likelihood for 20k iterations is cheap at A=4 / m=4 / 14 columns, which is a strictly STRONGER gate than the TS one — and it need not be `#[ignore]`d.',
    size: 'S',
    blockers: 'nothing — `build_raser_compound_q`, the per-column peel (`column_log_prob`, rust/src/kernels/felsenstein.rs:168), `yang_gamma_rates` (rust/src/numerics/gamma.rs:145) and the Gamma prior (`raser_scalar_prior`, rust/src/engine/submodels/config.rs:498; `log_gamma_pdf`, rust/src/kernels/block_gibbs.rs:112) are all Rust-side. Only the grid + Riemann normaliser are new, and they are trivial.',
    ported: 'rust/src/models/raser.rs::the_nu_slide_samples_its_own_posterior',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "MEASURED LOOSER THAN THE REFERENCE, and undeclared until the 2026-12-06 audit. The reference's tolerances are tighter than the port's and the port states no derivation for its own. This row is a KNOWN DEBT: the bound must be re-derived by measuring a clean multi-seed baseline AND a perturbation that breaks the thing the cell exists to catch, and set between them. Specifically: reference mean 0.10*sd+0.02 / q 0.12 / 0.15 / sd 0.15 vs the port's (0.15, 0.20). Threshold re-DERIVED 2026-12-06 (audit H-1): baseline 0.00086*sd mean / 0.0057*sd spread against a measured break (the nu slide's Jacobian dropped) at 0.600*sd. Bound now (0.10, 0.12), tighter than the reference; the first port used (0.15, 0.20) with no derivation.",
  },
  {
    suite: '_stat_raser_persite_db.test.ts',
    subject: '`raserPerSitePrior`\'s `siteNu.reassignGibbs` + `siteNu.weightGibbs` (ts/substmodels/raser-persite.ts:203) — the augmented (z, w) Gibbs over a FIXED finite ν-grid. Rust twins: `run_move` arms 112 (reassign) / 113 (conjugate weight) at rust/src/engine/state.rs:3310, 3327, plus `site_nu_reassign_sweep` (rust/src/engine/submodels/site_classes.rs:573), `site_nu_log_prior` (:555) and `nu_block_sizes`.',
    asserts: 'closed-form',
    referenceTier: 'rust-already',
    reference: 'The EXACT 2-column class-pair posterior, fully enumerated over all G²=9 cells with NO Monte-Carlo: P(z_0=a, z_1=b) ∝ E_w[w_a w_b]·f_0(ν_a)·f_1(ν_b), with the closed form E_w[w_a w_b] = (δ + 1[a=b])·δ / (Gδ·(Gδ+1)) under w ~ Dir(δ·1_G), and f_h(g) = exp(ColumnLogProb(col_h | `buildRaserCompoundQ`(ν_g))). The header states it is the same proof-grade, model-agnostic reference as `_stat_codon_site_omega_db`. Asserts: 0.5·TV over the 9 cells < 0.02, |P(z_0=z_1) − ref| < 0.02, and a non-degeneracy guard maxCell < 0.97.',
    successor: 'a cargo test in `rust/src/engine/submodels/site_classes.rs`\'s own test module (or `rust/tests/stat_raser_persite_db.rs`). 30k sweeps on a 3-taxon 2-column DNA fixture is fast in Rust ⇒ this one need NOT be `#[ignore]`d.',
    size: 'S',
    blockers: 'nothing — the only engine ingredients are `build_raser_compound_q` + `column_log_prob`; E_w is a two-line formula. ⚠ the port must honour the arms\' documented rng order (`site_nu_reassign_sweep`\'s two-phase order) and the TS loop\'s WEIGHT-then-REASSIGN order per iteration, which the engine\'s one-arm-per-move dispatch requires expressing as a deterministic 2-arm alternation.',
    ported:
      'rust/src/engine/submodels/site_classes.rs::the_raser_persite_gibbs_kernels_sample_the_class_pair_posterior',
    fixture: 'authored',
    threshold: 'chosen',
    provenanceWhy:
      "The fixture is the port's throughout (different grid, m, alpha and base Q) and the reason is MEASURED: on the reference-like fixture the per-cell likelihood spreads are 1.30/1.08, i.e. the posterior is essentially the prior, and a perturbation that makes the weight Gibbs ignore its occupancy counts PASSES. At alpha=0.1 with 4x branches the spreads are 5.16/1.80 and the same perturbation fails. The TV bound 0.02 is the reference's, on a fixture-independent class-pair comparison; the spread floors are derived from those measurements. \u26d4 RECLASSIFIED 2026-12-06 from 'inherited' to 'chosen', because the register's own guard refused the combination and was RIGHT to: the number equals the reference's, but a total variation is NOT fixture-independent \u2014 how large a TV a correct sampler shows depends on how peaked the posterior is, which is a property of the fixture. On a fixture of my own it is therefore a NEW bound, and calling it inherited borrowed an authority it does not have. KNOWN DEBT: re-derive against a measured perturbation, or transcribe the reference's fixture.",
  },
  {
    suite: '_stat_samplemidpoint_unbalanced.test.ts',
    subject: '`SampleMidpoint` (ts/mcmc.ts:414) checked against `logSampledMidpointPathProb` (ts/mcmc.ts:526) at UNBALANCED ancestor/descendant lengths (r=ACGT vs a=AC) with a balanced control (r=AC, a=AC). Rust twins: `sample_midpoint_core` + `log_sampled_midpoint_path_prob` in rust/src/engine/align/, already pinned bit-identical to TS (Δ = 0.00e+0) by the engine-logsub-parity triad gates.',
    asserts: 'closed-form',
    referenceTier: 'rust-already',
    reference: 'The analytic per-output density `logSampledMidpointPathProb`, used two ways: (a) a χ² of the empirical (phi_lm‖phi_mn) frequencies from N=30000 draws against exp(logThy)·N over cells with expected ≥ 5, and (b) max|the sampler\'s own RETURNED logProb − the calculator| over every realised draw. Also reports ΣexpLogThy as a normalisation check.',
    successor: '★ a cargo test that must ADD the assertion the TS suite never had. Put it in `rust/src/engine/align/`\'s test module next to the triad/midpoint tests: assert maxRealDiff == 0 exactly (the sampler returns its own density, so bit-equality is the right bar) and χ²/dof below a stated critical value.',
    size: 'XS',
    blockers: 'nothing mechanically. ⛔ But the suite is VACUOUS: after computing chi2, dof and maxRealDiff it logs them and then asserts `expect(true).toBe(true)` (line 143). Porting it faithfully reproduces a no-op, so the port needs a reviewer-approved threshold — the TS file never committed one.',
    ported: 'rust/src/engine/align/triad.rs::the_midpoint_sampler_draws_from_the_density_it_reports,sample_midpoint_returns_the_density_that_scores_its_own_split',
    fixture: 'authored',
    threshold: 'chosen',
    provenanceWhy:
      "The REFERENCE ASSERTS NOTHING (it ends on expect(true).toBe(true)), so the bound is decided here and is recorded in WROTE_THE_MISSING_ASSERTION; the fixture is a hand-written path rather than the reference's SamplePaths draw.",
  },
  {
    suite: '_stat_sbc.test.ts',
    subject: 'the alignment-sampling kernel end to end — `AlignSubtree` ONLY, topology and branch lengths frozen — under TS `runMCMC`, via the generic SBC harness `collectSBC` (ts/experiments/sbc.ts:761) at bandWidth 12 and subtreeExpansionProb 0.6. Rust twin: `align_subtree_move` (rust/src/engine/align/moves.rs:1227) + `align_subtree_record_splits`/`_rewind_splits` (:1065, :1116).',
    asserts: 'sbc',
    referenceTier: 'rust-already',
    reference: 'Rank uniformity of the truth\'s JOINT log-likelihood among the post-burn-in posterior samples — the ONLY default scalar (`defaultScalars`, ts/experiments/sbc.ts:97, returns `{logLikelihood}` computed by `makeTKFLogLikelihoodComponents`\'s logIndel+logSub at T=1; the header explains that discrete/ratio scalars tie-collapse on this fixture). Data from `SimulateHistory`. R=20 replicates × 1500 iters (burn 500, thin 50 ⇒ ~20 samples), K=4 bins, χ²(3) < 11.34 for every scalar in the rank map.',
    successor: 'an `#[ignore]`d `rust/tests/stat_sbc_align_subtree.rs` built on `engine_move_chain`. ⛔ Do NOT port `collectSBC` wholesale: it is 823 lines carrying replica exchange, GPU policy, wall-clock stop, resume-skip bookkeeping and a rich/full scalar menu that THIS suite never touches — port only the narrow slice (simulate → alignSubtree-only chain → rank one scalar → χ²).',
    size: 'L',
    blockers:
      '⛔ SETTLED 2026-12-09, and the settlement REVERSES what this row and doc/findings/sbc-alignsubtree-rank-zero-spike-2026-12-08.md previously said.  THE CAUSE WAS TIE HANDLING, not exchangeability and not the kernel.  ✔ MEASURED on the reference\'s own fixture: 76 % of simulated histories are GAPLESS, so the alignment posterior is an ATOM and 89 % of thinned samples equal the truth EXACTLY; the histogram is then decided by the tie convention alone, and three conventions give three different wrong answers on the SAME 400 chains — midrank (the TS reference) [0,0,19,1] chi2 52.40, one bin; strict #{x<t} (stat_harness::normalised_rank, what the first port used) [59,22,27,25,19,23,15] chi2 47.04, the famous spike at rank 0; a fair coin per tie (the obvious fix) [14,9,90,168,95,13,11] chi2 403.53, a central hump; and the CORRECT U0-jitter rank [57,55,63,56,48,59,62] chi2 2.64, FLAT.  ⇒ the kernel passes SBC on this fixture.  ⛔⛔ BUT THE CELL IS NOT SHIPPED, because it is MEASURED TO HAVE NO POWER: tempering the alignSubtree accept to pi^1.30 — a gross defect that demonstrably applies (acceptance 363936 -> 363452) — leaves the histogram at chi2 2.11, and scaling the rewind Hastings by 0.90 moves not a single bin.  Both are invisible because 89 % of ranks are set by the tie-break, which is uniform BY CONSTRUCTION however the sampler behaves.  A green rank cell here would assert nothing (the §H defect).  The reference\'s own header predicts this for its other scalars and points at the larger fixture of _ultrastat_sbc_long.test.ts, a SEPARATE row — that is where a powered alignSubtree SBC belongs.  ✔ TWO FACTS ARE GATED instead, in engine::align::moves::align_subtree_sbc_tests: the chain\'s autocorrelation time for this scalar is tau = 2.74 iterations (ESS 21 871 of 60 000) against a burn-in of 500 = 182 tau and a thinning of 50 = 18 tau — which REFUTES the published start-coupling explanation outright — and the chain\'s target IS the simulator\'s density with nothing added (|cur_ll - recomputed| = 0.000e0, prior spread 0.000e0, the W5-47 failure mode excluded).  ★ The shared fix is stat_harness::normalised_rank_with_ties plus a guard pinning that a fair coin is WRONG and that BINS must divide n+1 (the reference\'s K=4 over 21 ranks is 5/5/5/6, non-uniform by construction).  ⚠ The three shipped tree-prior SBC cells are UNAFFECTED: their truth is a continuous SNIS draw, so it never ties with a sample.',
    ported: 'no',  // SETTLED NOT-PORTED: see blockers — the rank cell is measured to have NO POWER
  },
  {
    suite: '_stat_sbc_indel.test.ts',
    subject: '`indelRatesPrior`\'s three indel-parameter slides (κ=λ/μ holding μ, the (λ,μ) rate scale, and r) — ts/substmodels/indel-rates.ts:111 — driven through TS `runMCMC` on a fixed 4-leaf history with every alignment/topology/branch-length move zeroed. Rust twins: the slice-4 `indelSlide` arms in rust/src/engine/state.rs (the arm whose adapt is documented at :295) + `log_indel_rates_prior`.',
    asserts: 'sbc',
    referenceTier: 'rust-already',
    reference: 'Rank uniformity (Talts et al. 2018), with NO external oracle: per replicate draw (λ*, μ*, r*) from the term\'s own κ-clipped prior, simulate a history with `SimulateHistory` (ts/simulator.ts:356, cap 400), reject near-empty-leaf replicates (a DATA-defined subset ⇒ still SBC-valid), resample ONLY the indel params for 1600 iters (burn 400, thin 4), and rank each truth among the posterior draws. Gate: K=4 bins, χ²(3) < 16.3 per parameter and worst < 16.3, with ≥ R−5 = 35 of R=40 replicates used.',
    successor: 'an `#[ignore]`d `rust/tests/stat_sbc_indel.rs` calling `simulate_history` (rust/src/analysis/simulator.rs:294 — a `pub fn`, and a validated port of ts/simulator.ts gated by `engine-simulator-parity`) IN-PROCESS. ⇒ it does NOT need W5-1\'s `evolmoves simulate` CLI surface, by exactly the in-process reasoning the owner\'s D-K decision used to lift that blocker off W2-4.',
    size: 'M',
    blockers: '★ `kappaRange` is TS-ONLY. `indelRatesPrior` takes `kappaRange?: [Real, Real]` (ts/substmodels/indel-rates.ts:46, applied at :118) and this suite pins [0.6, 0.9] in BOTH the truth draw and the chain — the header states that identity is what makes the SBC valid, and that the bare U(0,1) κ prior has infinite-mean length and OOMs the simulator at κ→1. `grep -rn "kappa_range" rust/src` returns NOTHING, and CLAUDE.md\'s remaining-P2 tail still lists "non-default kappaRange". The κ-clip must be ported into the Rust indel-rates prior first.',
    ported: 'no',
  },
  {
    suite: '_stat_sigma_invariance.test.ts',
    subject: 'the σ / φ_ln-invariance of `SampleMidpoint` (ts/mcmc.ts:414) composed with `ComposeSmideStatePaths` (ts/smide.ts:343), on a 2-leaf gapped DNA history. Rust twins: `sample_midpoint_core` + `compose_smide_state_paths` + `strip_path` in rust/src/engine/align/.',
    asserts: 'invariance',
    referenceTier: 'mathematics',
    reference: 'A STRUCTURAL identity with no statistics and no external oracle: over N=5000 draws, `ComposeSmideStatePaths(phi_lm_new, phi_mn_new)` must equal the INPUT `phi_ln` exactly — `expect(mismatches.length).toBe(0)`. The reason is that SampleMidpoint only re-attributes indels to the midpoint node m, which `StripPath` preserves, so the composed path is conditioned on the same σ. (The suite also reports the distinct-output count, which is the non-vacuity evidence.)',
    successor: 'a plain, NON-`#[ignore]`d cargo test in `rust/src/engine/align/`\'s test module. ★ It sits in the `_stat_` tier only because N=5000 was slow in TS; in Rust it belongs in the ordinary `cargo test` lane. CLAUDE.md\'s `\\sigmainvariance` cross-reference row cites this file by name as the empirical verification, so the register must RE-POINT that citation when the Rust test lands.',
    size: 'XS',
    blockers: 'nothing.',
    ported: 'rust/src/engine/align/triad.rs::sigma_invariance_holds_over_five_thousand_draws,the_split_recomposes_to_exactly_the_path_it_split',
    fixture: 'authored',
    threshold: 'n/a',
    provenanceWhy:
      "Fixture authored (hand-written path rather than a SamplePaths draw). The assertion is the reference's own structural one \u2014 zero mismatches, not a tolerance \u2014 and the port ADDS a distinctness floor so a degenerate draw cannot satisfy it vacuously. \u26d4 RECLASSIFIED 2026-12-06 to 'n/a': this cell has no tolerance at all. Its assertion is a STRUCTURAL identity \u2014 the recomposed path must equal the input path, zero mismatches \u2014 so there is no number to inherit or derive. That is the strongest outcome available, not an exemption.",
  },
  {
    suite: '_stat_simulator.test.ts',
    subject: 'the forward TKF92 simulator — `SampleRootLength` (ts/simulator.ts:47), `SampleEqmSequence` (:79), `ForwardSampleBranch` (:131), `SimulateHistory` (:356). Rust twins: `sample_root_length` (rust/src/analysis/simulator.rs:38), `forward_sample_branch` (:111), `simulate_history` (:294), `simulate_history_capped` (:383).',
    asserts: 'closed-form',
    referenceTier: 'rust-already',
    reference: 'FOUR kinds in one file. (a) the analytic root-length law P(L=0)=1−κ and E[L|L>0]=1/(1−ν) with ν=r+(1−r)κ, at 4σ binomial/geometric tolerance over N=20000; plus admissible-region throws (λ≥μ, r=1, r<0). (b) ★ the strongest: for a UNARY alphabet, the empirical P(|Y| ‖ |X|=Lx) from 30000 `ForwardSampleBranch` draws vs the normalised joint-pair-HMM Forward marginal F_joint(Lx,j)/Σ_k F_joint(Lx,k), built from `TKF92JointPairHMM` + `SmideForwardMatrix` + `FullEnvelope`, TV < 0.02 over three (λ,μ,r,t,Lx) cells. (c) structural: `isValidHistory` true, leaf seq set correct, pairwise endpoints within [0,L], and a finite non-positive logL under `makeTKFLogLikelihood`. (d) determinism: same seed ⇒ identical cigar-tree key; different seeds ⇒ divergent.',
    successor: '★ the test must live INSIDE `rust/src/analysis/simulator.rs`\'s own `#[cfg(test)]` module, because `sample_root_length` (:38) and `forward_sample_branch` (:111) are PRIVATE `fn` — only `simulate_history`/`simulate_history_capped` are `pub`, so a `rust/tests/` integration test cannot reach the two functions sub-tests (a) and (b) are entirely about. The alternative is widening them to `pub(crate)` and hosting it in `rust/tests/`.',
    size: 'M',
    blockers: 'nothing. ⛔ CORRECTED 2026-12-15 — this row claimed the (c) sub-test needs a Rust `is_valid_history` "which does NOT exist (`grep -rn \\"fn is_valid_history\\" rust/src` is EMPTY)". ✔ Re-running that EXACT grep returns ONE hit: `rust/src/engine/history.rs:456 pub(crate) fn is_valid_history(h, require_binary_tree) -> Result<(), HistoryFault>`, with its own `#[cfg(test)]` block. The claim was STALE, so this row is PORTABLE TODAY. Everything else was already unblocked: `tkf92_joint_log_transition` (rust/src/kernels/tkf92.rs:265), the SMIDE forward (`get_log_forward`, rust/src/kernels/smide.rs:241) and the full envelope are Rust-side, and the simulator itself is a validated port gated by `engine-simulator-parity`.',
    ported: 'rust/src/analysis/simulator.rs::sample_root_length_respects_the_kappa_cutoff,sample_root_length_matches_the_geometric_tail_mean,sample_root_length_refuses_lambda_ge_mu,sample_root_length_refuses_r_at_one,sample_root_length_refuses_negative_r,the_equilibrium_draw_converges_to_the_equilibrium,forward_sample_branch_is_the_identity_at_zero_length_with_r_zero,forward_sample_branch_descendant_length_is_the_m_plus_i_count,forward_sample_branch_matches_the_joint_pair_hmm_forward_marginal',
    fixture: 'transcribed',
    threshold: 'inherited',
    provenanceWhy:
      "The reference's OWN fixtures, seeds, draw counts and bounds, transcribed verbatim after " +
      "RUNNING the TypeScript original first (15/15 green, ~125 s), so the ground the bounds were " +
      "measured on travels with them. ★ PROVEN TO BITE, and the resolution is MEASURED not assumed: " +
      "driving `forward_sample_branch` at 2x the branch length fails EXACTLY the exactness cell " +
      "(TV 0.0984 vs the 0.02 bound) while the other 13 stay green — i.e. the structural cells are " +
      "BLIND to a wrong-law sampler. ⚠ A 5% branch-length error is BELOW the floor (true TV between " +
      "theory at t and at 1.05t is 0.0053/0.0091/0.0009 against a 0.02 bound), so a green run does NOT " +
      "exclude a small error; the per-cell table is in the test. ⚠ Cell 3 (t=0.1, r=0.9) needs k>2 to " +
      "breach and alone costs the TS suite 99.8 of its 125 s — the weakest discriminator is the " +
      "dearest. ★ TWO non-vacuity assertions were ADDED over the reference: the geometric-tail cell " +
      "requires count>0, and the M+I cell requires >=1 insert or delete across its 50 trials (with no " +
      "indel the identity path satisfies both equalities trivially). The 3 admissible-region cells are " +
      "`should_panic` pinned on the MESSAGE — an exit code cannot say which guard fired.",
  },
  {
    suite: '_stat_slice_branch.test.ts',
    subject: 'sliceBranchMove / sliceBranchMoveProposal — ts/mcmc-runner.ts:2685 (wrapper), :2633 (proposal); the Jacobian-folded scorer g̃(t)=logL(e^t)+logπ+t. Rust twin: rust/src/engine/topology/moves.rs:1366 slice_branch_move',
    asserts: 'grid-or-quadrature',
    referenceTier: 'mathematics',
    reference: 'A 4000-point midpoint-rule quadrature of p(ℓ) ∝ exp(logIndel+logSub − ℓ_RA − ℓ_RB) over ℓ∈[1e-3,12], with the integrand supplied by makeTKFLogLikelihoodComponents (ts/mcmc.ts); asserts empirical mean within 4% and variance within 10% of the grid moments, on a 2-leaf tree with the sibling branch + alignment frozen',
    successor: 'A cargo test (new rust/tests/stat_slice.rs, or an #[ignore]d lane) driving slice_branch_move and recomputing the quadrature in-test from make_peeled_log_sub(...).evaluate(ℓ) + indel_factor.log_indel(hT) + engine/target.rs:12 log_bl_prior — every integrand piece is already Rust-side',
    size: 'S',
    blockers:
      'a 3+-taxon REFERENCE.  ⛔ MEASURED 2026-12-04 (debt row E-8, GitHub #71): the suite\'s own 2-leaf framing cannot be ported, because a two-sequence alignment CRASHES `mcmc` on BOTH tiers with the identical `BranchSliding returned null` invariant message (3-taxon exits 0 on both), and the same fixture HANGS in-process — one iteration did not finish in ~20 minutes.  A 3-taxon tree has three branches, so the joint is 3-D and the 2-D `grid_reference_2d` helper does not reach it.  ⚠ W5-2 is SHIPPED and is NOT the blocker.',
    ported: 'no',
  },
  {
    suite: '_stat_slice_engine.test.ts',
    subject: 'ts/slice.ts:73 sliceSample (Neal stepping-out + sample-and-shrink) and ts/slice.ts:189 sliceSampleMulti (multi-sheet joint). Rust twin for the univariate half only: rust/src/engine/submodels/cat.rs:289 slice_sample + :262 slice_step_out',
    asserts: 'closed-form',
    referenceTier: 'mathematics',
    reference: 'Hand-written analytic targets, no engine at all: N(1.3,0.8²) mean/variance; the truncated normal E[X|X≥0.5]=φ(0.5)/(1−Φ(0.5))≈1.141; and a 3-sheet Gaussian mixture whose sheet marginals are P(k) ∝ e^{a_k} (the σ√(2π) factor cancels) plus the within-sheet N(μ_k,1) moments',
    successor: 'A cargo test module beside rust/src/engine/submodels/cat.rs\'s slice_sample (or an #[ignore]d lane). TWO Rust gaps: (a) slice_sample hardcodes (−∞,∞) at cat.rs:290 so the bounded/truncated case needs a bounds-taking variant — slice_step_out already accepts lower/upper, so this is a signature change not an algorithm; (b) sliceSampleMulti has NO Rust counterpart anywhere (grep for slice_sample_multi returns nothing) and must be ported from ts/slice.ts:189',
    size: 'M',
    blockers: 'port sliceSampleMulti (ts/slice.ts:189) and expose bounds on Rust slice_sample — both are self-contained, nothing upstream. ⚠ But see notes: sliceSampleMulti has zero production call sites, so this is the one row in the batch whose subject is dead code, and it may deserve an owner exception against D-A rather than a port',
    ported: 'no',
  },
  {
    suite: '_stat_strict_clock_prior.test.ts',
    subject: 'upDownOp({strict:true}) — ts/timetree/moves.ts:352, the κ↓=1 Jacobian exponent s^(N−2) — plus strictClockTerm (ts/timetree/clocks.ts:70) and constantCoalescentTermFixedNe (ts/timetree/coalescent.ts:398), driven through runMCMC at betaPower=0. Rust twins: the κ↓ branch is already there at rust/src/engine/state.rs:4939 (`let k_down = if m2.ucln { n_rates } else { 1.0 }`), density at engine/timetree/densities.rs:151 coalescent_log_density + :2002 lognormal_log_density + :2014 common_clock_rate',
    asserts: 'closed-form',
    referenceTier: 'mathematics',
    reference: 'Kingman closed forms on a 3-leaf contemporaneous tree: t_P ~ Exp(C(3,2)/Ne)=Exp(3/Ne) and gap (t_R−t_P) ~ Exp(1/Ne), independent; plus log ρ ~ N(M,σ²) for the single shared rate. Also asserts the all-rates-equal invariant exactly (maxRateSpread === 0). The header states the discriminating power: the UCLN κ↓=2N−2 exponent biases meanLogR by ~0.75 nat (mean only, variance unaffected)',
    successor: 'A cargo test driving EngineState::step() (rust/src/engine/state.rs:1549) with a hand-written mode2_json (ucln:false, w_node_height=w_times_scaling=w_up_down=1, w_root_height=w_clock_rate_slide=w_clock_rate_swap=w_ne_gibbs=0) and beta_power: 0 (adapt.rs:299 temper returns exactly 0.0 at β=0), reading s.mode2 node_times/clock_rates each step',
    size: 'S',
    blockers: 'nothing',
    ported: 'rust/tests/stat_timetree_priors.rs::the_up_down_jacobian_recovers_the_prior_under_both_clock_models',
    fixture: 'adapted',
    threshold: 'chosen',
    provenanceWhy:
      "The reference bounds a BINNED TOTAL VARIATION; the port bounds fractions of the reference sd via `assert_recovers`, so no number was copied and none could be \u2014 the two statistics are not comparable. The house constants are CHOSEN, not derived, and that is stated here rather than implied by the shared helper. Fixture adapted: topology and prior hyperparameters largely kept, node ages and some rates re-picked for the Rust fixture. KNOWN DEBT: these bounds should be re-derived against a measured perturbation, as the two Holmes-Rubin cells were.",
  },
  {
    suite: '_stat_timetree_clock_prior.test.ts',
    subject: 'upDownOp (UCLN κ↓=2N−2, ts/timetree/moves.ts:352) as the SOLE tree-height mover, plus clockRateSlideOp (:393) and clockRateSwapOp (:434) and uclnClockTerm (ts/timetree/clocks.ts:114). Rust twins: the same engine/state.rs:4915-4939 upDown arm (axis 22) and the UCLN rate arms 23/24 wired at engine/state.rs:2614',
    asserts: 'closed-form',
    referenceTier: 'mathematics',
    reference: 'Same Kingman closed forms (Exp(3/Ne), Exp(1/Ne)) for the ages — which here pin the up-down s^(−(N−1)) exponent, since times-scaling is DELIBERATELY excluded from this bundle — plus per-branch log ρ_n ~ N(M,σ²) pinning the clock-rate slide\'s e^δ Jacobian and the UCLN density',
    successor: 'Same cargo home as _stat_strict_clock_prior, with ucln:true and w_clock_rate_slide/w_clock_rate_swap = 1. Both suites are one parameterised cargo test with the ucln flag flipped; porting them together is cheaper than separately and keeps the κ↓ contrast (the thing either one can get wrong) visible in one file',
    size: 'S',
    blockers: 'nothing',
    ported: 'rust/tests/stat_timetree_priors.rs::the_up_down_jacobian_recovers_the_prior_under_both_clock_models',
    fixture: 'adapted',
    threshold: 'chosen',
    provenanceWhy:
      "The reference bounds a BINNED TOTAL VARIATION; the port bounds fractions of the reference sd via `assert_recovers`, so no number was copied and none could be \u2014 the two statistics are not comparable. The house constants are CHOSEN, not derived, and that is stated here rather than implied by the shared helper. Fixture adapted: topology and prior hyperparameters largely kept, node ages and some rates re-picked for the Rust fixture. KNOWN DEBT: these bounds should be re-derived against a measured perturbation, as the two Holmes-Rubin cells were.",
  },
  {
    suite: '_stat_timetree_mode2_recovery.test.ts',
    subject: 'The FULL composed Mode-2 target: TKF92 data likelihood over DERIVED branch lengths B_n=ρ_n·dur_n + constantCoalescentTermFixedNe + uclnClockTerm + timeTreeMovesTerm (ts/timetree/moves.ts:255) + timeTreeRateMovesTerm (:444) + alignSubtree, all through runMCMC; the 4-leaf dataset is forward-simulated by SimulateHistory (ts/simulator.ts:356)',
    asserts: 'recovery',
    referenceTier: 'mathematics',
    reference: 'The analytic coalescent×UCLN prior-mean total tree length E[Σ B_n] = E[ρ]·E[Σ dur] = e^{σ²/2}·2·Ne·H_{N−1} (weakly-informative 120-column data ⇒ the posterior must sit on the prior mean), asserted to within 25%, plus non-vacuity (alignSubtree and termOperator both propose AND accept) and varTotal > 0',
    successor: 'A cargo test: the coalescent truth draw (Exp(C(k,2)/Ne) waiting times), the UCLN rate draw, derived branch lengths, then rust/src/analysis/simulator.rs:383 simulate_history_capped (documented as the port of SimulateHistory) for the data, then EngineState::step() with mode2_json + w_align_subtree. The acceptance census is already in MoveChainOut (per_iter_move_type / per_iter_accepted)',
    size: 'M',
    blockers: 'nothing — and this is a PLAN CORRECTION worth acting on: the natural assumption \'a suite that forward-simulates needs W5-1\' is FALSE here. simulate_history / simulate_history_capped are already pub Rust (analysis/simulator.rs:294/383, MT19937-seeded) and callable in-process, so W5-1 (`evolmoves simulate`) is only needed if the harness is driven by spawn. W5-1 remains useful for fixtures, but it is not a blocker for this row',
    ported: 'rust/src/engine/timetree/state.rs::the_composed_dated_target_recovers_its_analytic_prior_mean',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "Fixture adapted. Bound 0.08 DERIVED: three-seed baseline 1.40/1.09/0.95 % against a measured Ne-doubling perturbation at 20.8 %. The reference's inherited 25 % would have passed a coalescent whose population size was wrong by a factor of two.",
  },
  {
    suite: '_stat_timetree_node_age_prior.test.ts',
    subject: 'nodeHeightSlideOp (ts/timetree/moves.ts:132) + timesScalingOp (:183) via timeTreeMovesTerm (:255) — the suite exists to pin the times-scaling s^(N−1) Jacobian exponent. Rust twins: axes 19/20/21 wired at engine/state.rs:2596, with the out-of-support reject at :4982',
    asserts: 'closed-form',
    referenceTier: 'mathematics',
    reference: 'Kingman closed forms, mean AND variance this time: t_P ~ Exp(3/Ne) (mean Ne/3, var (Ne/3)²) and gap ~ Exp(1/Ne) (mean Ne, var Ne²), read straight off the derived branch lengths B(A,P)=t_P and B(C,R)=t_R because the clock rate is identically 1. The header names the failure mode: a wrong exponent (e.g. BEAST\'s −2) biases the means by tens of percent',
    successor: 'Same cargo home; mode2_json with w_node_height=w_times_scaling=1, everything else 0, beta_power: 0',
    size: 'S',
    blockers: 'nothing',
    ported: 'rust/tests/stat_timetree_priors.rs::node_height_and_times_scaling_recover_the_kingman_prior',
    fixture: 'transcribed',
    threshold: 'chosen',
    provenanceWhy:
      "Fixture transcribed (the reference's 3-leaf tree, start ages, Ne and move set). The bound is a single 10 % relative tolerance where the reference uses absolute mean bands and variance intervals, so it is CHOSEN, not inherited. A measured 39 % perturbation is cited as evidence that 10 % catches comfortably, which is support but not a derivation.",
  },
  {
    suite: '_stat_timetree_root_height_prior.test.ts',
    subject: 'rootHeightSlideOp (ts/timetree/moves.ts:242) — the κ↑=1 scale case, logHR = δ — with nodeHeightSlideOp as the only other mover. Rust twin: axis 21 (rootHeightSlide) in the engine/state.rs:2596 term_axes block',
    asserts: 'closed-form',
    referenceTier: 'mathematics',
    reference: 'The same Exp(3/Ne) / Exp(1/Ne) Kingman pair, but the move set is deliberately {nodeHeightSlide, rootHeightSlide} with NO times-scaling, so the recovered gap (t_R−t_P) ~ Exp(1/Ne) is a statement about rootHeightSlide\'s Jacobian and window handling ALONE',
    successor: 'Same cargo home as the node-age sibling — but it MUST write mode2_json directly rather than go through rust/src/engine/timetree/state.rs:1682 derive_mode2_wire, because that deriver hardcodes w_node_height=w_times_scaling=w_root_height=w_up_down=1.0 (state.rs:1781). Routing this suite through the deriver silently re-enables times-scaling, which makes root-height-slide no longer the sole t_R mover and turns the gate vacuous while it still passes',
    size: 'S',
    blockers: 'nothing',
    ported: 'rust/tests/stat_timetree_priors.rs::root_height_slide_recovers_the_kingman_prior',
    fixture: 'transcribed',
    threshold: 'chosen',
    provenanceWhy:
      "Fixture transcribed (the reference's 3-leaf tree, start ages, Ne and move set). The bound is a single 10 % relative tolerance where the reference uses absolute mean bands and variance intervals, so it is CHOSEN, not inherited. A measured 39 % perturbation is cited as evidence that 10 % catches comfortably, which is support but not a derivation.",
  },
  {
    suite: '_stat_tkfdp_sbc.test.ts',
    subject: 'The cap-2 TKF-DP fixed-alignment sampler — columnCRPCap2Prior\'s three operators (ts/cluster/column-crp.ts:128: cluster.reassign / pottsSlide / alphaZSlice) over the joint (partition B, Potts H, concentration α_z). Rust twins exist: arms 109/110/111 at engine/state.rs:5277 (tkfdp_reassign_sweep) / :5285 (pottsSlide) / :5329 (alphaZSlice), with the target at engine/submodels/tkfdp.rs:440 tkfdp_log_prior and :364 tkfdp_sub_logl',
    asserts: 'sbc',
    referenceTier: 'ts-only',
    reference: 'Rank histograms of (α_z, H00, H01, P=#pairs) against Uniform, per-statistic χ² on 6 bins vs χ²_5(0.995)=16.75, plus a forward-simulator self-check (leaf-A marginal vs the Q0 stationary, dev < 0.02). ⚠ The jest file is a 51-line shell-out wrapper; the ENTIRE harness is ts/experiments/stat-tkfdp-sbc.ts (246 lines), which draws the truth from the FULL projective CRP + Gamma conditioned on {B cap-2} by JOINT rejection, draws H ~ N(0,σ_H²), and simulates each block\'s single-site or paired k²-CTMC down the tree',
    successor: 'A new #[ignore]d heavy cargo lane. Already Rust-side: kernels/felsenstein_paired.rs:57 build_pair_rate_matrix, kernels/block_gibbs.rs:54 sample_gamma_block + log_gamma_pdf, engine/submodels/cat.rs:39 crp_log_density, tkfdp_log_prior, tkfdp_sub_logl. MUST BE PORTED: sampleFullCRPBlocks (ts/cluster/cap2-crp.ts:76) with the cap-2 joint-rejection loop, crpCap2LogDensity (:41) and partitionSummary (:32), the bespoke down-tree column simulator (simColumn/simData), and the rank/χ² utilities (the script\'s own rankOf/chi2Uniform, or ts/experiments/sbc.ts:797 histogramRanks + :813 chiSquaredUniformity)',
    size: 'L',
    blockers: 'port sampleFullCRPBlocks + crpCap2LogDensity + partitionSummary + the rank/χ² utilities. Does NOT need W5-1 (the simulator is a bespoke fixed-alignment per-column CTMC, not SimulateHistory) and does NOT need W5-2 (no flux lumping). ⚠ Scope note: the script\'s chain is a BESPOKE uniform-over-3-ops driver with its own LL and prior, not the engine\'s weighted move selection, so the Rust port re-establishes the VERDICT (what W5-5\'s acceptance condition asks for), not the trajectory',
    ported: 'no',
  },
  {
    suite: '_stat_ts_prior_marginal.test.ts',
    subject: 'TreeScaling (ts/mcmc.ts:2995) and BranchSliding (ts/mcmc.ts:3027) via runMCMC under exponentialBranchLengthPrior (ts/priors.ts:1309) — i.e. whether the tree-scale Hastings ratio n·logα carries a hidden improper-uniform-prior assumption. Rust twins: engine/basic_moves.rs:126 tree_scale and :14 branch_slide, prior at engine/target.rs:12 log_bl_prior',
    asserts: 'closed-form',
    referenceTier: 'mathematics',
    reference: 'The analytic Exp(rate) law: mean = 1/rate (within 0.2) and a Kolmogorov-Smirnov L∞ distance from the Exp(0.5) CDF below 0.1, on one probe branch. Test 1 runs TreeScaling alone (the chain cannot leave the equal-length diagonal, so the Gamma(n,rate)/n argument gives the same per-branch mean); test 2 adds BranchSliding so the full iid-Exp marginal is reachable',
    successor: 'A cargo test driving tree_scale + branch_slide with bl_prior_rate = Some(0.5) and an in-test empirical CDF / KS statistic (pure arithmetic, nothing to port)',
    size: 'S',
    blockers: 'nothing substantive, one fixture detail: the 4-leaf fixture has EMPTY (length-0) leaf sequences — deliberately, so the likelihood is constant in branch lengths — which no parse_tree_and_msa path produces. The cargo test must construct the HistoryData/History struct directly (empty seqs, empty PairwiseAlignment per branch). The near-zero substitution rate (0.001) is a second, redundant safeguard and can be kept as-is',
    ported: 'rust/tests/stat_branch_length_prior.rs::tree_scale_alone_recovers_the_exponential_branch_length_prior,tree_scale_with_branch_slide_recovers_the_iid_exponential_marginal',
    fixture: 'adapted',
    threshold: 'derived',
    provenanceWhy:
      "Fixture adapted: the likelihood is switched from near-flat to fully off (beta_power = 0), declared and measured. The reference's |mean - 2| < 0.2 and KS < 0.1 are kept VERBATIM, and the port ADDS a derived KS-against-Gamma(6,3) < 0.025, from a measured minimum over neighbouring shapes (0.067/0.032/0.008/0.024/0.045 at k = 4..8).",
  },
  {
    suite: '_stat_yule_sbc.test.ts',
    subject: 'yuleTerm\'s conjugate λ-Gibbs — LambdaGibbsOperator at ts/timetree/yule.ts:88 (term at :153), drawing λ ~ Gamma(N−1, L+lambdaPriorRate) exactly — against yuleLogDensity (:34). Rust twins ALL EXIST: engine/timetree/densities.rs:200 yule_log_density, :211 root_age_log_prior, :173 yule_tree_stats, and the Erlang λ-Gibbs arm at engine/state.rs:4229',
    asserts: 'sbc',
    referenceTier: 'ts-only',
    reference: 'The truth (λ⁰, tree⁰) is drawn from the term\'s OWN exact joint T ∝ exp(yuleTerm.logProb) by self-normalised importance resampling — drawTreePriorTruthSNIS in ts/__tests__/__test_helpers__/tree-prior-sbc.ts (184 lines: caterpillarTree, intervalTreeLen, intervalAgesAsc, normalisedRank, the Exp(λk+rootRate) envelope mixture) — then λ⁰ is ranked among 1200 Gibbs draws and the 300 ranks are χ²-tested on 4 bins against 16.27, with an importance-sampling ESS health gate (> 5% of K)',
    successor: 'An #[ignore]d heavy cargo lane. The SAMPLER side is wholly Rust already (the four densities + the Erlang arm above). What must be ported is the SNIS truth-draw harness (ts/__tests__/__test_helpers__/tree-prior-sbc.ts) plus ts/experiments/sbc.ts:797 histogramRanks and :813 chiSquaredUniformity',
    size: 'M',
    blockers:
      'nothing — PORTABLE TODAY.  ⚠ A STALE-BLOCKER CORRECTION, 2026-12-09: this row previously named W5-2 (and in some cases asserted that a grep for the lumping returns NOTHING).  ✔ MEASURED: topology_key / alignment_key / state_key are at rust/src/analysis/state_lumping.rs:55/118/151 and were USED by W5-50; the SBC harness (draw_tree_prior_truth_snis, snis_resample, normalised_rank, histogram_ranks, chi_squared_uniformity, caterpillar_tree) is in rust/src/stat_harness.rs; simulate_history is at analysis/simulator.rs:294.  ⇒ that clause is dead.  Specifically: the blocker was \'port tree-prior-sbc.ts, SHARED with _stat_bd_sbc, so one port serves both\' — that port IS W5-46, which shipped the SNIS truth draw, the caterpillar builder, the 2-component envelope and the rank/chi2 utilities, and used them to port _stat_bd_sbc.  This row is its direct sibling and should reuse them unchanged.  ⛔ Its standing correctness note is UNAFFECTED and still binds: do NOT substitute a forward simulator for the SNIS draw — the crown-conditioned density\'s times-normaliser is theta-dependent, so a \'lambda0 ~ hyperprior, tree0 ~ forward process\' recipe targets the wrong joint.',
    ported:
      'rust/src/engine/timetree/densities.rs::the_yule_lambda_gibbs_recovers_the_prior_posterior',
    fixture: 'transcribed',
    threshold: 'inherited',
    provenanceWhy:
      'Fixture TRANSCRIBED: the reference\'s own constants (N=5, lambda ~ Exp(1), rootAgePriorRate 1, R=300 replicates, K=40 000 importance proposals, M=1200 lambda-Gibbs draws, 4 bins) and its SNIS truth draw, reusing W5-46\'s harness UNCHANGED.  Threshold INHERITED (chi2_{3,0.999} = 16.27, the reference\'s own, on its own fixture and statistic). ★ THE ROW WAS FREED BY A STALE-BLOCKER RE-MEASUREMENT, not by new work: its blocker read \'port tree-prior-sbc.ts — SHARED with _stat_bd_sbc, so one port serves both\', and that port IS W5-46. ★ THE REFERENCE WAS RUN FIRST and PASSES (135 s): \'Yule-SBC lambda: R=300 counts=[80,86,65,69] chi2=3.76 (min IS ess=33089/40000)\'. ★★ AND THE CROSS-TIER FINGERPRINT IS EXACT: the minimum importance-sampling ESS is 33089 on BOTH tiers — same rng stream, same proposals, same weights — which is ASSERTED (to within 1.0), so a drift in the harness, the envelope or the density fires it.  The same fingerprint appeared in W5-46\'s crBD cell (min=10 p05=928 median=4202 /50000 identical across tiers). ⛔ The envelope is SINGLE-component, and that is EXACT rather than a simplification: under a pure-birth process the interval conditional IS Exp(lambda*k + rootRate), which is why the IS ESS is 83 % of K where crBD needs a 2-component mixture. ⚠ NO exchangeability obligation here, structurally: with the tree fixed, lambda\'s conditional is the exact conjugate Gamma(N-1, treeLen + rate), so every Gibbs draw is INDEPENDENT — tau = 1 by construction.  That is why this cell gates no chain ESS while W5-46/-47/-48 all do. ✔ NON-VACUITY: a Gibbs move is ALWAYS accepted, so unlike the Metropolis siblings the tell for a dead move is not a 100 % rate but a FROZEN lambda — the per-chain distinct-value floor (> M/2) is the load-bearing assertion, alongside accepted == proposed. ✔ CLEAN: chi2 2.61, bins [82,82,68,68].  ✔ PROVEN TO BITE: dropping lambdaPriorRate from the Erlang rate (arm 25) gives chi2 135.60 with a steep monotone slope [158,71,44,27] — a lambda drawn systematically too large, exactly what removing the prior\'s contribution to the rate does. ⚠ Runs in 4.9 s against the reference\'s 135 s.',
  },
  {
    suite: '_ultrastat_chain_vs_oracle_3leaf.test.ts',
    subject: 'AlignSubtree (ts/mcmc.ts:2292) + SampleSubtree (ts/mcmc.ts:41), driven as a DIRECT hand-rolled chain (deliberately NOT runMCMC) at K=∞, 200k iterations, seed 20260522. Rust twins: engine/align/moves.rs:1227 align_subtree_move and engine/align/triad.rs:412 sample_subtree',
    asserts: 'exact-enumeration',
    referenceTier: 'ts-only',
    reference: 'A COMMITTED frozen JSON oracle: experiments/oracle/fixtures/cases/marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json — 101 per-alignment log_p entries with log_z_exact = −9.619516084976244, bucketed into 24 partial-order cells by tokensToMultiLeafPartialOrder + multiLeafMatchKey (experiments/oracle/boss-dp.ts:374/:395). Three assertions: the top-two-cell probability ratio within 5%, the accepted-flux ratio N(A→B)/N(B→A) within 5%, and TV < 0.10 (loose, because the moderate cells are under-visited at 200k)',
    successor: '✔ SHIPPED 2026-12-09 as `rust/src/analysis/state_lumping.rs::chain_vs_oracle_tests`, sharing `oracle_fixture_support` with W5-53. The CELL SPACE is ported on both sides (W5-52 the token half, W5-2 the history half, both now rendering through ONE multi_leaf_match_key). ⛔ PLAN CORRECTION on the DRIVER: it drives `run_mcmc_native`, NOT a hand-rolled `align_subtree_move` composition — that composition is not cheaply available (its MoveCtx is a 60-line selection assembly) and would not be bit-identical anyway, because `align_subtree_move` draws its accept from the FORKED CHILD rng where the reference draws from the PARENT. ⇒ the bounds are RE-DERIVED, as this row required. The accepted flux comes from `state_key_trace` (pushed on every accept), with the constant topology prefix stripped and its constancy asserted.',
    size: 'M',
    blockers:
      'nothing. ✔ 2026-12-09: W5-52 ported the FIXTURE-TOKEN -> key direction of the lumping (parseColumnToken / tokensToMultiLeafPartialOrder, boss-dp.ts) into rust/src/analysis/state_lumping.rs, which W5-2 did NOT cover — it ported the HISTORY -> key direction only, and both now render through ONE multi_leaf_match_key.  ⚠ A STALE-BLOCKER CORRECTION, 2026-12-09: this row previously named W5-2 (and in some cases asserted that a grep for the lumping returns NOTHING).  ✔ MEASURED: topology_key / alignment_key / state_key are at rust/src/analysis/state_lumping.rs:55/118/151 and were USED by W5-50; the SBC harness (draw_tree_prior_truth_snis, snis_resample, normalised_rank, histogram_ranks, chi_squared_uniformity, caterpillar_tree) is in rust/src/stat_harness.rs; simulate_history is at analysis/simulator.rs:294.  ⇒ that clause is dead.  ⇒ the W5-2 clause is dead; this is the narrowed, real precondition, and it is SHARED with _stat_alignsubtree_always_accept / _stat_alignsubtree_mh_vs_exact / _stat_atomic_alignnodes_gibbs / _ultrastat_db_3leaf_Kinf, so one small port serves five rows.  ⚠ The row\'s porting hazard still binds: the suite uses a DIRECT chain because runMCMC\'s extra selectMove draw shifts the rng trajectory (at this seed runMCMC reaches 5 of 24 cells, the direct chain 8).  A port through EngineState::step() inherits that draw, so it must call align_subtree_move directly or re-derive the 5%/5%/0.10 tolerances rather than inherit them. ✔ RESOLVED by re-deriving. ⚠ AND THE HAZARD\'S PREMISE IS MEASURED STALE: the header\'s "runMCMC reaches 5 of 24 cells" is from 2026-05; the production chain reaches 24 of 24 at 200k and 21 of 24 at 100k.',
    fixture: 'transcribed',
    threshold: 'derived',
    provenanceWhy: 'FIXTURE transcribed whole (the committed oracle JSON + a start history dumped from the live TypeScript parseTreeAndMSA, shared with W5-53). THRESHOLDS re-derived, because the DRIVER differs from the reference\'s hand-rolled chain: measured baseline over four seeds is ratio relErr 0.0036-0.0220, flux relErr 0.0010-0.0051, tv 0.0524-0.0567, and the perturbed values at pi^1.5 are ratio 0.0508 / flux 0.0017 / tv 0.0522. ⇒ the ratio bound sits between baseline and broken (0.05, which coincides with the reference\'s own number, arrived at independently); the flux bound is TIGHTENED 0.05 -> 0.02 (4x the measured baseline max, where the reference left ~10x slack); the TV bound stays 0.10 and is DECLARED BLIND. ⛔⛔ MEASURED NON-ASSERTIONS, in the cell: tv moves the WRONG WAY under tempering (0.0530 -> 0.0505 as the defect grows); the FLUX ratio is blind to tempering BY CONSTRUCTION (a pi^k chain is still detailed-balanced w.r.t. the tempered law — W5-33\'s lemma from the other side) and sees an ASYMMETRIC kernel instead; and the CELL COUNT, W5-53\'s sharpest pin at 100k, has NO power at 200k because the chain saturates the 24-cell support. The TOP-CELL RATIO is the statistic with power, responds monotonically (0.0220 / 0.0325 / 0.0508 / 0.0682 at k = 1.00 / 1.08 / 1.50 / 3.00), and its resolution floor is k ~ 1.5.',
    ported: 'rust/src/analysis/state_lumping.rs::the_top_cell_ratio_and_the_accepted_flux_match_the_exact_posterior',
  },
  {
    suite: '_ultrastat_db_3leaf_Kinf.test.ts',
    subject: 'AlignSubtree (ts/mcmc.ts:2292) driven at FULL envelope (K=Infinity) with a hand-rolled MH accept, over a 3-leaf ((A,B)P,C)R fixture; subtree chosen by SampleSubtree (ts/mcmc.ts:41, p=0.6). Rust counterpart: engine/align/moves.rs:1227 align_subtree_move.',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'The FROZEN exact enumeration in experiments/oracle/fixtures/cases/marginal_3leaf_..._01v10v1_target.json: every column-token alignment\'s log_p plus log_z, bucketed by lumping key into targetRef (test lines 97-108). The DB table then compares N(i->j accepted) vs N(j->i accepted) against the identity ratio 1.000, with targetRef\'s pi_j/pi_i printed alongside. Also a move-structure (rootNode|leaves) breakdown of accepted/rejected. ⛔⛔ CORRECTION 2026-12-10: this field previously implied three assertions (top-cell ratio within 5%, flux ratio within 5%, TV < 0.10) — those are _ultrastat_chain_vs_oracle_3leaf (W5-54), NOT this suite. THIS suite ASSERTS NOTHING: its last line is expect(true).toBe(true) and it is in ASSERT_NOTHING_TODAY. It PRINTS an occupancy table and a flux table and leaves the reader to draw the conclusion.',
    successor: '✔ SHIPPED 2026-12-10 as `rust/src/engine/indel.rs::the_chain_is_db_correct_and_samples_the_reachable_slice_exactly`, beside the W5-45 enumerator it reuses (it needs `engine_log_indel` + `engine_log_sub` over enumerated histories, which is that module). It drives `run_mcmc_native` and shares `oracle_fixture_support` with W5-53/-54/-55. ⛔ PLAN CORRECTION: the row routed it to `rust/src/engine/tests.rs` driving `align_subtree_move` DIRECTLY; that composition is not cheaply available (W5-54 measured why: it draws its accept from the FORKED CHILD rng where a hand-rolled chain draws from the PARENT, and its `MoveCtx` is a 60-line selection assembly), so the cell drives the production path and derives its bounds.',
    size: 'M',
    blockers: 'nothing — PORTED. ✔ 2026-12-09: W5-52 ported the TOKEN -> key direction into `rust/src/analysis/state_lumping.rs` (`TreeShape` / `count_leaves` / `find_top_colon` / `parse_child` / `parse_top_pair` / `parse_column_token` / `tokens_to_multi_leaf_partial_order` / `multi_leaf_match_key`), with the reference suite\'s 7-shape parser table and this fixture\'s 24 cells frozen cross-tier. The move, the fixture and the chain all exist (`align_subtree_move` engine/align/moves.rs:1233, `sample_subtree` engine/align/triad.rs:412), and — as this row already noted — `align_subtree_move` is `pub(crate)`, so the cell must live INSIDE `rust/src/`, not in `rust/tests/`.',
    fixture: 'transcribed',
    threshold: 'derived',
    provenanceWhy: 'FIXTURE transcribed whole (the committed oracle JSON + a start history dumped from the live TypeScript parseTreeAndMSA, shared with W5-53/-54/-55). THRESHOLDS derived. ⛔⛔ AND THE PORT FOUND WHAT THE SUITE WAS BUILT TO FIND AND NEVER ASSERTED. Its header names three readings — DB violated / DB holds and ratios match / DB holds and ratios wrong = "mixing is the issue" — and the third holds, measurably: (1) the ENGINE OWN per-cell marginal, enumerated over 445916 histories from engine_log_indel + engine_log_sub and sharing no code with Machine Boss, matches the oracle to |ln| = 2.3e-4, so the TARGET is right; (2) accepted flux is symmetric and |ln(n_ij/n_ji)| CONVERGES to 0 with chain length (A<->D 0.1395 -> 0.0533 -> 0.0022 at 200k -> 1M -> 4M), so DB holds; (3) against the conditional of the (|P|,|R|)=(2,2) internal-length slice the chain is exact, TV 0.0010; (4) it NEVER LEAVES that slice (18997/19000 samples) and the slice carries only 0.8081 of the posterior. ⇒ the TV ~ 0.053 that W5-53/-54/-55 absorb as a noise floor is the 0.19 of posterior mass OUTSIDE THE REACHABLE SET, not Monte-Carlo error and not an ESS floor; the reference own note that the floor "does NOT shrink with iterations (100k -> 0.0303; 300k -> 0.0300)" is this, observed and mis-attributed. ⚠ A MIXING defect, not a correctness one, and NOT specific to alignSubtree: every realign move mix measures the same 0.00-0.01% long-internal share. Bounds: flux < 0.5 (the estate OWN flux bound taken WITH its statistic; clean 0.1001) and TV(chain,slice) < 0.004 (POOLED over 3 seeds, because a single chain reads 0.00098-0.00330 against a pi^1.5 perturbation of 0.0063 — a 1.9x separation no single-chain threshold fits inside). Proven to bite on BOTH claims separately: the (deg-1)->deg target perturbation fails claim 1 at 0.2894; pi^1.5 fails claim 3 at 0.0072 while claim 2 correctly stays green. Resolution floor pi^1.08 (0.0023, passes). Write-up: doc/findings/realign-internal-length-mode-2026-12-10.md.',
    ported: 'rust/src/engine/indel.rs::the_chain_is_db_correct_and_samples_the_reachable_slice_exactly',
  },
  {
    suite: '_ultrastat_db_3leaf_finiteK.test.ts',
    subject: 'AlignSubtree under a BAND-LIMITED envelope — the surface under stress is MakePairGuide (ts/history.ts:1001) / MakeEnvelope (ts/history.ts:1140) at K=2 (binding), K=4, K=∞ on length-8 binary sequences. Rust twins: align_subtree_move (engine/align/moves.rs:1227) with band_width (engine/run.rs:226)',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'NONE — the detailed-balance identity itself, and the header says so in terms: "Model-independent: this test only checks N(i→j accepted) ≈ N(j→i accepted) at chain equilibrium … We do NOT need an oracle." The statistic is max |log(N(i→j)/N(j→i))| over all top-10-cell pairs with ≥30 accepted transitions in each direction, asserted < 0.5 for each K',
    successor: 'An #[ignore]d heavy cargo lane, sharing the lumping port with _ultrastat_chain_vs_oracle_3leaf (it imports only multiLeafMatchKey, not the oracle machinery) — so once W5-2 lands this is the cheapest of the two to stand up, and it needs no fixture at all',
    size: 'S',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::the_banded_envelope_is_detailed_balanced_at_every_width',
    fixture: 'authored',
    threshold: 'derived',
    provenanceWhy:
      "The reference's fixtures are binary-alphabet 3-leaf/6-leaf histories and a committed oracle JSON; the port runs one of two shared Rust DNA fixtures instead, so the fixture is AUTHORED. The 0.5 bound is the reference's number but is classified DERIVED rather than inherited, and the distinction is the statistic: `|ln(a/b)|` is STANDARDISED, with sampling sd about 2/sqrt(a+b), so its bound depends only on the per-pair COUNTS and not on the fixture \u2014 and the harness enforces a 30-count-per-state floor with top-16 selection, which is what makes 0.5 meaningful. MEASURED calibration: a correct chain assessed on 231 thin pairs reads 0.566, i.e. a breach produced by the pair count alone, which is the floor's whole purpose.",
  },
  {
    suite: '_ultrastat_db_mixed_labeled.test.ts',
    subject: 'runMCMC (ts/mcmc-runner.ts:3846) with the 5-move mixed cocktail alignSubtree 1.0 / pruneGraftAlign 0.5 / pruneGraft 0.5 / treeScale 0.5 / branchSlide 0.5, bandWidth Infinity, 100k iters, thinning 1, burnIn 5000, recordPerIter. Rust counterpart: engine/run.rs:546 run_mcmc_native.',
    asserts: 'flux-balance',
    referenceTier: 'mathematics',
    reference: 'NO external reference. The check is the chain\'s own reverse direction: for each move type m and each top state pair, N_m(i->j accepted) vs N_m(j->i accepted), expected ratio 1.000 because each augmented move is reversible w.r.t. pi x p_aux_m (header lines 10-15). Per-move-type breakdown is the point — it localises which move type is imbalanced. State key = topologyKey (bipartitions) :: multiLeafMatchKey alignment key.',
    successor: 'rust/tests/ is VIABLE here (unlike the isolated-kernel suites): run_mcmc_native (engine/run.rs:546), NativeRunConfig (:194) and MoveChainOut (engine/topology/moves.rs:1411) are all pub with pub fields, and MoveChainOut already carries sampled_histories, per_iter_move_type, per_iter_accepted and burn_in_records — exactly the three arrays this suite consumes. Lands as an #[ignore]d lane in a new rust/tests/stat_db_flux.rs. Needs W5-2 for the state key; nothing else.',
    size: 'S',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::every_move_type_is_separately_detailed_balanced',
    fixture: 'authored',
    threshold: 'chosen',
    provenanceWhy:
      "The REFERENCE ASSERTS NOTHING about its statistic here (its only `expect` is a non-vacuity floor on a collection size), so there was no bound to inherit and the port had to DECIDE one; the fixture is the shared Rust one. What was decided is recorded in WROTE_THE_MISSING_ASSERTION. \u26d4 Until 2026-12-06 two of these three shipped that decision with no declaration anywhere.",
  },
  {
    suite: '_ultrastat_db_multichain.test.ts',
    subject: 'runMCMC (ts/mcmc-runner.ts:3846), same 5-move mixed cocktail and same 3-leaf fixture as _ultrastat_db_mixed_labeled, but K=4 independent chains at seeds [20260523, 12345, 99001, 77777] x 50k iters each. Rust counterpart: engine/run.rs:546 run_mcmc_native.',
    asserts: 'invariance',
    referenceTier: 'mathematics',
    reference: 'NO external reference and no target density read. The chains are compared against EACH OTHER: per-state pi_emp across the 4 seeds with its coefficient of variation, and per-pair DB ratio N(i->j)/N(j->i) per chain with its CV across chains. The stated discriminator (header lines 9-12): high CV => slow mixing, low CV => structural (a real kernel defect reproducible across seeds).',
    successor: 'Same home as its sibling: an #[ignore]d lane in rust/tests/stat_db_flux.rs over run_mcmc_native, looping 4 seeds. Needs W5-2 for the state key. The CV arithmetic is ~20 lines. Note it does NOT use statCheckpointConfig despite being 4x50k, whereas its 100k sibling does — an inconsistency the port can drop by using Rust\'s own snapshot support or nothing at all.',
    size: 'S',
    blockers:
      'nothing — W5-2 SHIPPED (Phase B increment 10: `rust/src/analysis/state_lumping.rs` `topology_key`/`alignment_key`/`state_key`, with the TypeScript keys reproduced whole-string).  ⚠ The previous entry named W5-2 and went STALE the day it landed; a blocker nobody re-measures is how available work stays invisible.',
    ported:
      'rust/src/engine/topology/moves.rs::independent_chains_agree_on_the_state_frequencies',
    fixture: 'authored',
    threshold: 'chosen',
    provenanceWhy:
      "The REFERENCE ASSERTS NOTHING about its statistic here (its only `expect` is a non-vacuity floor on a collection size), so there was no bound to inherit and the port had to DECIDE one; the fixture is the shared Rust one. What was decided is recorded in WROTE_THE_MISSING_ASSERTION. \u26d4 Until 2026-12-06 two of these three shipped that decision with no declaration anywhere.",
  },
  {
    suite: '_ultrastat_per_state_db.test.ts',
    subject: 'THREE isolated single-move chains: AlignSubtree (ts/mcmc.ts:2292) at K=50 banded on the bimodal direct-repeat fixture 0101v01v01 (200k iters); PruneGraft (ts/mcmc.ts:1858) and PruneGraftAlign (ts/mcmc.ts:2944) on the 3-leaf 01v10v1 fixture (100k each), both with endpoints hand-picked by the test-local pickPruneGraftEndpoints (:384) and the RJMCMC Jacobian added by the test-local logLengthCorrection (:443). Rust counterparts: engine/align/moves.rs:1227, engine/topology/regraft.rs:139 prune_graft_forward, engine/topology/regraft.rs:353 prune_graft_align_forward.',
    asserts: 'closed-form',
    referenceTier: 'both',
    reference: 'The TARGET DENSITY evaluated by makeTKFLogLikelihood (ts/mcmc.ts:1224, = makeTargetLogLikelihood): the visit-ratio criterion visits(h)/visits(h_ref) ~ exp(logpi(h) - logpi(h_ref)), with the normaliser Z cancelling. Two DIFFERENT instruments: the AS third uses the shared visitRatioIntervals (__test_helpers__/visit-ratio.ts — Bonferroni-20 simultaneous intervals, lugsail batch-means variance, delta-method influence); the PG/PGA thirds use a test-local assertVisitRatios (:264) with its own autocorr+geyerTau and an uncorrected per-state 1.96*se. PG/PGA key includes branch lengths binned at 0.01 nat because those moves move continuous lengths.',
    successor: 'MUST be rust/src/engine/tests.rs (#[ignore]d heavy lane): prune_graft_forward, prune_graft_align_forward and align_subtree_move are all pub(crate), invisible to the external rust/tests/ crate. logpi is rust-already: engine/likelihood.rs:73 engine_log_sub + engine/indel.rs:117 engine_log_indel (or engine/target.rs:349 engine_likelihood), validated at 0.00e+0 / <=3.55e-15. The instrument is half-ported: lugsail_batch_means_variance ALREADY EXISTS at rust/src/analysis/trace_diag.rs:155 but is a PRIVATE fn (lugsail_ess/vats_knudson_r_hat are pub) => widen to pub(crate) and add the delta-method influence vector. Still to port: visitRatioIntervals (38 lines, shared by 3 suites), assertVisitRatios, pickPruneGraftEndpoints, logLengthCorrection, fixedTopologyKey, topoAlignBranchLenKey/branchLengthBin.',
    size: 'L',
    blockers: 'W5-2 (lumping) + the visit-ratio instrument (widen trace_diag\'s lugsail fn; port visitRatioIntervals once for all 3 of its consumers). PLUS a NAMED PORT GAP for the AS third specifically: its only distinct value over _stat_alignsubtree_db_visit_ratio is the EVOLMOVES_FWD_BUDGET linear-space-Forward A/B, and that axis has NO Rust engine surface — memory_budget is a parameter of the standalone kernels::smide::smide_forward_traceback_linear_space (:796) with ZERO engine callers, while engine/align/kernels.rs:478 smide_traceback is full-matrix only. Porting that third faithfully requires threading a Forward memory budget into the engine\'s align path first, which is an ENGINE change, not a test port.',
    ported: 'no',
  },
  {
    suite: '_ultrastat_sbc_long.test.ts',
    subject: 'runMCMC (ts/mcmc-runner.ts:3846) with alignSubtree-only (weight 1.0, all other moves 0), bandWidth 20, on a 4-leaf fixture ((a:1.0,b:0.8)e:0.6,(c:1.2,d:0.9)f:0.5)g at TKF92 lambda=0.3/mu=0.4/r=0.5; R=30 replicates x 5000 iters, burnIn 1000, thinning 100. Driven by runSBC (ts/experiments/sbc.ts:531). Rust counterpart: engine/run.rs:546 run_mcmc_native with only w_align_subtree nonzero.',
    asserts: 'sbc',
    referenceTier: 'both',
    reference: 'The PRIOR-PREDICTIVE draw from the forward TKF92 simulator: SimulateHistory (ts/simulator.ts, called at ts/experiments/sbc.ts:616) produces the truth history per replicate; the posterior sample\'s rank of the truth\'s scalar is then pooled over replicates and tested for uniformity by histogramRanks + chiSquaredUniformity (K=5, df=4, chi2_crit 14.86). Two scalars from richScalars (sbc.ts:222): logLikelihood and meanPairwiseIdentity.',
    successor: 'The REFERENCE HALF IS ALREADY RUST: rust/src/analysis/simulator.rs simulate_history (:294) / simulate_history_capped (:383) is a bit-identical port of SimulateHistory whose own module doc names it an "SBC prerequisite", and its v1 single-class dense-Q scope exactly matches this suite\'s 4-letter DNA Q (off-diagonals 0.1). What must be ported is the HARNESS: a new rust/src/analysis/sbc.rs carrying runSBC\'s replicate loop (sbc.ts:531-760), ranksByScalar/histogramRanks/chiSquaredUniformity (sbc.ts:781-823) and richScalars\' meanPairwiseIdentity (sbc.ts:226, a per-leaf-pair both/either column ratio over BuildMSA). Test lands as an #[ignore]d lane; rust/tests/ is viable since run_mcmc_native and simulate_history are both pub.',
    size: 'M',
    blockers: 'The SBC harness port (runSBC + ranks/histogram/chi-squared + richScalars.meanPairwiseIdentity). ⛔ W5-1 is NOT a blocker: the simulator already exists in Rust and the port is in-process, so no `evolmoves simulate` CLI surface is needed (the same reasoning the plan\'s D-K used to unblock engine-simulator-parity). W5-2 is NOT needed either — SBC ranks scalars, it does not lump states.',
    ported: 'no',
  },
  {
    suite: '_ultrastat_sbc_long_mixed.test.ts',
    subject: 'runMCMC (ts/mcmc-runner.ts:3846) on the IDENTICAL fixture/sizing/scalars as _ultrastat_sbc_long, but with the equal-weight three-move cocktail alignSubtree 1.0 / pruneGraftAlign 1.0 / pruneGraft 1.0 (treeScale and branchSlide stay 0). Adds sampleBranchLengthsPerReplicate: true. Rust counterpart: engine/run.rs:546 run_mcmc_native.',
    asserts: 'sbc',
    referenceTier: 'both',
    reference: 'Same as its sibling — the forward-simulator prior draw (SimulateHistory via ts/experiments/sbc.ts:616) with pooled rank uniformity (chi2_crit 14.86, K=5) on logLikelihood and meanPairwiseIdentity. The one reference-side difference: the truth\'s BRANCH LENGTHS are drawn per replicate from the fixed-total-length simplex (ts/experiments/sbc.ts:601) rather than fixed, because PGA/PG preserve total tree length while varying individual branches — the suite\'s own header (lines 77-83) states SBC fails even with a correct kernel if simulator and chain do not share that manifold.',
    successor: 'Rides on _ultrastat_sbc_long\'s harness: once rust/src/analysis/sbc.rs exists this is a move-weight variant plus ONE extra reference-side path — the sampleBranchLengthsPerReplicate fixed-total simplex draw (sbc.ts:601). Same #[ignore]d lane, three move weights nonzero instead of one.',
    size: 'S',
    blockers: 'The same SBC harness as _ultrastat_sbc_long, plus the sampleBranchLengthsPerReplicate simplex draw. That draw is a CORRECTNESS requirement of the gate (manifold matching), not an option — porting the harness without it yields a suite that fails against a correct Rust kernel.',
    ported: 'no',
  },];
