# CLAUDE.md - EvolMoves Project Guide

## ⚑ Keeping the project in sync — update these together

When implementation status changes — a feature ships, a file/flag is added, renamed,
or removed, a plan completes — update **all** of these in the SAME change so they never
drift (checking them is also the fast repo-tidy checklist):

- **CLAUDE.md** (this file) — the "Current state" landmarks, the LaTeX↔TS cross-reference
  table, and the implementation-status lists. **Bump the "last updated" date + test count.**
- **README.md** — user-facing Capabilities + Usage (what the tool does + how to run it).
- **`doc/plans/roadmap.md`** — the §2 feature-status matrix; flip `✗`/`~`/`✓`
  **with evidence** when a feature ships (don't leave a stale `✗` on shipped work).
- **`doc/plugin-author-guide.md`** — the plugin/extension reference; add a section when a
  new reusable pattern lands (e.g. the auxiliary-state-target composition helpers).
- **`doc/archive/landmarks.md`** — the landmark ARCHIVE (234 entries; this file keeps only the newest
  twelve).  ⛔ A new landmark goes in THIS file, never there; entries graduate when they age out.
  ★ And GREP IT before treating anything as open work — see the pointer at the end of this file.
- **Agent memory** (`~/.claude/projects/…/memory/`) — MEMORY.md index + topic files: record
  durable non-obvious facts, DELETE/UPDATE stale ones, keep index lines < ~200 chars (the
  index loads every session — bloat has a real cost).
- **CLI help** (`ts/options-spec.ts` `help:` strings) — MUST stay USER-FACING: what a flag
  does + valid values. NEVER reference roadmap feature-IDs (`F2.x`), LaTeX `\secref`,
  source-file paths, or issue numbers — those belong in code comments / the roadmap.
- **No "Mode 1" / "Mode 2" in USER-FACING text** (CLI help, CLI stderr, EvolBrew UI copy) — that is
  internal jargon for the free-branch-length vs dated-time-tree parameterisations. Say "free branch
  lengths" / "dated time-tree" (or similar plain language) instead. Fine in code comments. (Ian, 2026-07-03.)

**LaTeX (`doc/tex/main.tex`) is in a class of its own** — the definitive spec, edited ONLY
by written proposal + explicit approval (see the dedicated section below). If code and
LaTeX disagree, the LaTeX is right.

**Doc-hierarchy taxonomy** (so a tidy is a quick sort, not a survey). Each directory has a
`README.md` that is the authoritative, expanded policy — the summary here must stay in sync
with them:
- `doc/` root = the how-we-work guides + stable reference docs (methodology, debugging,
  plugin-author guide, migration playbook, the BEAST-compatibility matrix).
- `doc/plans/` = **ACTIVE** plans (work intended/in-progress, not yet finished). Graduates to
  `archive/` when its work fully ships. See `doc/plans/README.md`.
- `doc/proposals/` = **OPEN** design + LaTeX-amendment proposals (awaiting approval or not yet
  applied). An APPLIED / retracted / superseded proposal moves to `doc/archive/proposals/`.
  See `doc/proposals/README.md`.
- `doc/archive/` (+ `/proposals`) = completed / handoff / kickoff / retracted / superseded.
  Only grows. See `doc/archive/README.md`.
- `doc/findings/` = investigation results (the lab notebook). These **stay** — they are NOT
  archived when they age; a superseded finding gets a pointer to its successor, not a move.
  See `doc/findings/README.md`.

Move a doc onward **as its status changes** (don't let completed work pile up in `plans/`
or applied amendments in `proposals/`), prefer `git mv`, and **fix its in-repo path
references** (grep `doc/`, `CLAUDE.md`, `README.md`, code comments) when you move it.

## ⛔ HARD RULE: no closures that capture state or parameters (Ian, 2026-10-22)

**Closures that CAPTURE durable configuration/parameters or mutable state and are then STORED or RETURNED
are FORBIDDEN in this codebase.** They defeat serialization (checkpoint/resume, the ledger), engine
marshalling (the TS↔Rust config boundary), and debugging — every value buried in a closure is a value you
cannot read back, round-trip, inspect, or marshal. It lives in the repo (not machine-local agent
memory) so it travels with the code. If you find yourself writing a factory that returns an object whose
methods close over the factory's parameters, STOP.

**THE ANTI-PATTERN — never write this:**
```ts
export function exponentialBranchLengthPrior(rate: Real): LogTargetTerm {
  return { name, logProb: (state) => ... rate ... };   // `rate` is BURIED — unreadable, unserializable
}
```

**THE REQUIRED PATTERN — data is data; behaviour is a pure function keyed by a tag:**
- A term / operator / config object is **PURE DATA**: `{ kind: string, params: <plain JSON-cloneable data>, … }`.
  Every parameter is a readable FIELD (serializable, marshallable, inspectable).
- Behaviour lives in a **REGISTRY of PURE functions keyed by `kind`**; the consumer dispatches by tag
  (`IMPLS[t.kind].logProb(state, t.params)`) and NEVER stores a closure over the params.
- Canonical shape: **the Rust engine** — plain `struct`s (`NativeRunConfig`, `GtrModel`, `Mode2State`, …) +
  `match`-on-enum / the `SubFactor` dispatch. Rust gets this from the language; new TS should mirror it.

**What is NOT forbidden** (don't over-apply): transient inline lambdas that capture nothing durable and are
consumed immediately — `arr.map(x=>x+1)`, `.filter`, `.sort((a,b)=>a-b)`, `.reduce`, a one-shot `.then`.
A class **method** reading `this.params` (a public `readonly` field) is also fine — the state is a readable
field, not buried. The rule targets **buried state**, not the existence of functions.

**SCOPE — a GOING-FORWARD convention, not a retrofit mandate.** The **Rust engine already follows it**
(structs + enum/`match`). The existing **TypeScript** has ~60 closure-terms (a 2026-10-22 audit found 87),
but the TS is being RETIRED (the Rust port is the production engine), so they are NOT being retrofitted —
the one case that bit the TS↔Rust marshalling is handled by the direct-config `runMCMCViaEngine` driver
(`ts/mcmc-engine-driver.ts`) instead. **New code (TS or Rust) MUST comply:** config as fields/`params`,
behaviour dispatched by tag. *A params value you cannot read off the object is a bug.*

## Current state (last updated 2026-12-28)

★★ **WHERE THE WORK LIVES, ONE PLACE: `doc/plans/TODO.md`.**  The answer to *"what is
outstanding"* had fragmented across a roadmap, forty plan files, twenty-two proposals, six GitHub
issues, a forty-row debt register and a RETIRED internal task numbering.  That file INDEXES all of
them (it replaces none) and marks which plan files are finished.  ⚠ Read its nesting note first: we
are inside a detour within a detour — roadmap → Rust port → endgame → abstraction parity — and
"what is next" is always read innermost-first.

★ **NEXT STEP — EXECUTE `doc/plans/rust-endgame.md`.** It **SUPERSEDES
`doc/plans/rust-port-ts-retirement.md`**; ⛔ **do not follow the old one** — it is retained only for its
measurement trail and per-finding dispositions (it carries a SUPERSEDED banner naming its drifted claims).
The goal, in the owner's words (2026-11-22): **"Rust-native for everything below the web layer"** — **Rust
becomes the executable spec**, the web UI stays TypeScript but **imports the Rust/wasm engine instead of the
TS kernel**, and there are **NO capability losses** (every capability reachable from the TS CLI today stays
reachable natively).
⚠ **`doc/tex/` REMAINS the definitive specification and its amendment rule is UNCHANGED.** The "LaTeX is
definitive / **TypeScript** is the executable spec" rule stated below flips to *Rust* **only when the
retirement actually LANDS** — not now: until the TS kernel is deleted TypeScript still **is** the executable
spec in fact, so a Rust-vs-TS disagreement is still a Rust bug.
**Where to start:** the plan's **§6** (ordering, with reasoning) names the first increment and Phase A's
entry conditions; **§8's T-20** register holds the owner decisions. ★ **The register is EMPTY — all FIFTEEN
rows are DECIDED, and Phase A waits on NO owner answer** (`9b8d3f64` closed the last one, `#15`, by
RELEGATING O4b off the schedule: a third disposition the row had not offered). ⚠ An earlier version of this
paragraph said `#15` was OPEN and owed in Phase A; that was stale by one commit — re-read §8's table, not
this sentence. The rows are KEPT, not deleted, so the reasoning and the rejected options survive.
⛔ **Nothing there is the executor's to settle by proceeding.**
★ **OWNER DECISION (D-M, 2026-11-25): the TypeScript is ATTIC'd, NOT DELETED, until the very end.**
In the owner's words: *"I personally wouldn't **delete** the TypeScript version until the very end; I'd
just make sure nothing calls it … you might want to look at the code for some reason, or dig it out and
re-run it if some frozen value is corrupted."*  ⇒ the retirement step is a **MOVE to an attic**, proved
by an import guard (**W10-6**); the `git rm` is its own last step (**W10-8**), gated on W5+W12 being
done rather than on Phase E.  ★ It is not only caution: the golden tier's dominant risk (T-2) is
freezing a WRONG value, *"which makes the bug immortal"* — true only while the oracle is unrecoverable,
so the attic is that condition's mitigation.  ⚠ Two costs are named in the plan rather than absorbed:
the 53+18 differential suites move WITH their subject (a suite separated from it cannot be re-run
later), and an unbuilt attic ROTS — ✔ **W10-7 is DECIDED (owner, same day): keep it warm.**  *"do the nightly
TS-CLI invocation … I don't expect it to be inhabited for long."*  ⛔ Its SHAPE is load-bearing: a
few-iteration **`mcmc` run**, not `--version` (the stated use needs the KERNEL to execute, and a parser
smoke test stays green with the engine broken — T-3), from a smoke script **inside the attic** with its
own fixture (`ts/__tests__/__data__/` moves there too, so a check pointing at the live tree would break
on the move and be "fixed" into vacuity).  ONE job, no elaboration — the attic's end date is W10-8.

★★ **PHASE A IS COMPLETE — FOURTEEN increments shipped** (W1-1/-2 · W10-3 · W1-3 · W1-4 · W1-5 · W1-7 ·
W4-1/-2/-3 · W6.A-3/-6 · W6.D-3 + W6.A-17 (+ W6.A-18) · W6.A-5 · W5-6 · W12-0 · W10-5 · **W6.A-2**),
each with its own landmark below.  ★ **ALL THREE REGISTERS are built** — W5-6's 114-row stat register
(D12), W12-0's 336-row unit census (D13), and W10-5's 222-row refusal register (D11) — sharing one
census-test form: a population DERIVED from the filesystem or the Rust source, compared to the rows as
SETS in both directions, plus hand-written `STATED_COUNTS` the test re-derives exactly.  And **W6.A-2,
the one UNSIZED funded increment, is CLOSED**: `--summed-out-msa --gtr` is byte-identical and its
refusal is lifted, so **W3.A-2 can freeze that cell as a PARITY cell** — the sequencing obligation that
kept it in Phase A.
★ **PHASE B IS UNDER WAY — 15 increments shipped; TRACKS B-1, B-3, B-5, B-6 AND B-6b ARE COMPLETE** (B-7 is PARTIAL: the GPU tier now RUNS — see increment 11 — but its TS-kernel oracles remain).
★★★ **W12 HAS HIT ITS REACHABILITY WALL AND **W5 HAS STARTED** (2026-12-02).  ✔ MEASURED after
increment 110: of the **49 owed-and-unported D13 rows, ZERO are portable today** — every one of the
7 that were has been ported, and the only rows whose `blockers` now read as unblocked are the seven
**dynfield** suites, which are DECLARED DROPS (omitted by owner directive, not work at all).  **21 of
the 49 (43 %) cite W6.B**, i.e. a CAPABILITY must be ported before the assertion can be written.
⇒ the owner's ordering (*"unit suites, then statistical suites"*) continues at **W5**, where **53 of
the 114 are portable today**; pushing further on W12 alone would stall.  ⚠ This does NOT mean W12 is
nearly done — the 49 are still owed under D-B — it means their ORDER is forced.  Detail:
`doc/findings/port-debt-register.md` §G (re-measured, with the before/after table).
★ **The W5 register had NO `ported` field until 2026-12-02** — D12 is checked against it, so there
was nothing to check progress against; `W5-6b` added the field + `STAT_STATED_COUNTS` + three guards
mirroring W12's, including one W12 does not need: a ported `ASSERT_NOTHING_TODAY` suite must DECLARE
what assertion its port SUPPLIED (`WROTE_THE_MISSING_ASSERTION`), because nine of the 114 compute a
statistic and assert `expect(true).toBe(true)`, so "porting" one means DECIDING a threshold the
TypeScript never committed to.  ★★ **W5 is 79 of 114 — with 7 PERMANENT DROPS (the cap>2 dynfield family, omitted from the port
by standing owner directive) ⇒ 28 owed, and `portableAndOwed` is now ZERO: every W5 row that is
portable today has been ported.**  ⚠ That is NOT "W5 is nearly done" — the 28 are owed under D-A and
every one of them is BLOCKED, 21 of the W12 analogue on a capability that must be ported first.  It
means the W5 queue is EMPTY until a capability lands, which is exactly why the next work is the
capability ports rather than more cells.  ⚠ The figure this line carried was **75, stale by four**;
the register's derived count is the authority (`ts/stat-successor-register.ts`, re-derived exactly by
its census) and this prose is not.  (W5-52 freed four at once by porting the lumping's FIXTURE-TOKEN
half; W5-53/-54/-55/-56 took all four; W5-57 closed port-debt H-9, which UNBLOCKS W5-44's
Measurement 1; then `_stat_db_mixed_labeled_brlen` and `_stat_db_mixed_labeled_long`.)  ⚠ Read
`portableToday` (79) as *"is this row blocked?"*, NEVER as the work queue: it counts rows already
ported and the seven drops as well.  `portableAndOwed` is the queue figure, and both are CHECKED
literals.

★★★ **WHERE THE PORT STANDS — MEASURED 2026-12-27 from the three CHECKED registers, not estimated.**
**W6.B capability parity: 17 `C::Port` rows.  W12: 145 of 220 (9 declared drops).  W5: 80 of 114 (7
drops).**  ≈ **70 % by suite count** once drops are removed (225 of 318) — and that figure FLATTERS it,
because the mechanical middle is what is done.  ⛔⛔ **THE 17 CAPABILITY ROWS GATE BOTH BURN-DOWNS, and
both queues are nearly empty behind them:** W5's `portableAndOwed` is **ZERO** (every one of its 27 owed
rows is BLOCKED), and of W12's 66 owed rows only **NINE** are unblocked today, with 13 citing a W6.B
capability BY NAME.  ★ And the 17 split badly: **5 are [S] and must NOT be lifted** — every one is a
REFERENCE-DEFECT refusal (`--beta-power × --summed-out-msa`, `--families --gtr ×` a mixture (#73),
`--final-target × --weight-slice-branch` (#77), `marginal-likelihood --bmtr-defer-pendant` (#72),
`--rate4site ×` four per-column owners), so lifting one would mean reproducing a quantity the reference
computes WRONGLY — 6 are [M] (the summed-out × C-mixture realign fold, the `T_coup` replica axis, the
pooled shared-topology importance ratio, TKF-DP's `repair_bookkeeping`, the standalone codon chain, the
surviving `--replica`/`--summed-out-msa` members) and 6 are [L] (parallel `--rung-concurrency`, the two
TKF-DP realign rows, and `--auto`/`--chains`/`--asdsf`, which are ONE capability across THREE rows).
⇒ **the S-tier is EXHAUSTED; every genuine port left needs real engine work, not translation**, and the
two unstarted phases (W9's web repoint, W10's attic + import guard + `git rm`) sit after them.
⚠ Two caveats on the percentage: a W12 row counts as ported once it has *a* Rust home, and this estate
MEASURED 17 of 17 rows claiming existing coverage to be over-stated — so "ported" is a floor on work
DONE, never a ceiling on work REMAINING; and the denominators exclude 16 declared drops, which are
omissions by directive rather than completed work.

★★ **AND THE W12 BURN-DOWN IS RUNNING — 139 of 220 D13 rows PORTED** (owner directive 2026-11-29: *"Hold off on web.  Start porting unit suites, then statistical suites"* ⇒ W9 is DEFERRED, W12 first, W5 after).  See the consolidated landmark **"W12 burn-down, increments 14-110"** below for what the first twelve increments MEASURED; the headline is that **17 of 17 census rows claiming existing Rust coverage were over-stated, four of them covered nothing at all**, so a row's own routing prose is not evidence and each port must start from the subject.  ★ **B-6b —
the RE-BASELINE WINDOW — closed by W11-1/O5 WITHOUT a re-baseline**, because the row's premise
(*"changes-numerics BY DEFINITION"*) is MEASURABLY FALSE on this tree: all four named Audit properties
already held, so deleting TS moves no bit and the enumerated cost (cross-tier re-baseline, 95-min
certifying backstop, re-minting 9 cells) was not owed.  O5 was a SPECIFICATION + GATING exercise, XL →
S-M.  ⬜ Two tails named in its landmark: the 82 TS-referential order comments (a W10 bulk edit) and
`fsa/amap.rs`.  ★ **B-6 is
CLOSED: BOTH float-movers have landed** (**W6.A-13** the κ-slide HR, **W6.A-9** the trait prior's fold
POSITION), so the RULE-1 sequencing constraint no longer blocks **W3.A-2** or **W3.B-4**.  ⚠ Measured, each
re-baselined NOTHING — both are byte-neutral on every config tried and `golden verify` is unmoved — but
that is an OUTCOME, not a reason they could have been deferred: RULE 1 binds on whether a change CAN move a
float, which is not knowable before the measurement.  The B-1 increments: **W2-5** (track B-3,
the one the plan flags as irrecoverable-if-forgotten), **W2-1** (`--dump-engine-config`), **W2-2** (the
wasm tier's oracle — `npm run test:wasm-tier`, now a CI job) and **W2-6** (the export census).  ⇒ **the
wasm tier keeps an oracle after TS is deleted**, and the census says exactly how much of the surface that
covers: `chain` 64 / `needs-cell` 29 / `needs-probe` 26 / `io` 10 / `none-needed` 5.  ⚠ **W2-3 is NOT
made redundant by W2-2** — a chain digest proves AGREEMENT, a probe LOCALISES a disagreement.  The
remaining tracks (§6): **W2** (the wasm tier's oracle; until it
exists, deleting TS removes that tier's only oracle) and **W9** (repointing the web layer onto Rust/wasm),
plus the **B-6b RE-BASELINE WINDOW** (W11-1 / O5, the fixed shared Audit summation order), which must land
while the 1019-case `engine-logsub-parity` backstop still pins the fold order against an independent
implementation.  ⚠ Two Phase-A-adjacent tails remain OPEN and are not blockers: **W10-5's TASK-LIST half**
(closing #164, re-pointing #170/#174 — it needs the tracker, not the source), and **W12-0's review
critic**, which a usage limit cut off (see PHASE A increment 13's landmark — ⚠ Phase B now has an increment 13 too — for the four named, unverified
candidates).  ⚠ W12-0's census says the D13 population is **220, not the plan's 299** — read its landmark
before quoting either number, and ⛔ do NOT read the gap as 115 suites of saved work.  ⚠ `W4-8` is **OUT** of Phase A (its
three invariants attach to probes that do not exist — they are W4-7; see its PLAN CORRECTION).
⚠ **TWO NUMBERING NAMESPACES LOOK ALIKE — check which before chasing one.**  **GitHub issues** run
**#1–#70** (`gh issue view <n>`; 36 of them, and the #38–#54 block is the external-tester sweep), while
**"task #100–#198"** is a SEPARATE internal pending-task numbering — `gh issue view 190` does not
resolve.  This file cites both styles interchangeably, so a bare `#NNN` under 70 is probably GitHub and
over 100 is probably a task.  ★ TS-side REFERENCE DEFECTS now go to GitHub (#67/#68/#69/#70 were filed
2026-11-27 for defects that had been CLAUDE.md prose only) — because the plan's `TS defect (MEASURED)`
table is archived when the endgame completes, and a defect pinned by a gate still needs a durable record
to ACT on.  ⇒ pinning stops a regression; an issue is what lets someone fix it.

★★ **THE POST-RETIREMENT REFORM SWEEP — `doc/plans/post-retirement-reform-sweep.md` (owner
directive, Ian 2026-12-22).**  Matching reference behaviour we have MEASURED to be wrong or
suboptimal is ALLOWED — *"ok as long as we queue an audit and reform sweep for immediately after TS
is retired"* — but every instance must be TAGGED in the source with the greppable marker
**`FAITHFUL-NOT-OPTIMAL`** and queued there.  ⛔ It is a THIRD register, distinct from the two that
exist: `refusals.rs` tracks capabilities the native NARROWS and `deferral_census.rs` tracks work NOT
YET DONE, while this tracks **shipped, working, gated code that is deliberately WORSE because the
reference is**.  ⚠ Most members are DB-correct either way (a proposal choice, a float association, a
readout order), so no statistical gate will ever find them — the register IS the instrument.  And the
byte gates that certify the port are what will PROTECT each wart once TS is gone: they go red on the
fix.  ★ Its first task is **R-0**, a checked census over the marker (the `deferral_census.rs` shape);
until that lands the table is hand-maintained and a row is *true when written*.

★ **THE PORT-DEBT REGISTER — `doc/findings/port-debt-register.md` (opened 2026-12-02, Ian's ask).**
Everything MEASURED but deliberately NOT fixed now has ONE home: duplicated derivations, float-order
items left in place to avoid a re-baseline, guards narrower than their subject, instrument gaps,
capability divergences, and code-quality follow-ups.  ⛔ It is NOT a plan and schedules nothing — it is
what you read when the port is complete and the question is *"what did we decide not to do, and why?"*
⚠ It is HAND-MAINTAINED, so a row is *true when written*; re-measure before acting.  Making it a
CHECKED census (over the 54 `DEFERRED-BY-NAME` sites + the "NOT fixed" idiom, compared as SETS) is
itself row **D-9**.  ⇒ when you pin-rather-than-fix something, add a row THERE, not only in the commit
message.

⛔ **DO NOT TAKE WORK FROM THE PENDING-TASK LIST.** It predates this plan and points the wrong way: `#169`
still reads *"execute feature-parity tranches T1–T4 then retire TS"* — the SUPERSEDED plan's structure — and
`#148`/`#165`/`#170`/`#174` are likewise pre-plan labels. **Every one of them is re-pointed in the plan's
§7.4**; read a task only through that table, and take the next increment from §6.

The MCMC kernel is validated and all three test tiers are green — **497 suites / 5615 tests** (✔ tier-1 FULLY RE-MEASURED 2026-12-28: **373 / 3300 / 0 failures / 284.9 s** — exactly +1 suite / +12 tests over the 372 / 3288 measured 2026-12-26, which is `cited-absences.test.ts` and its twelve cells, the arithmetic even; the other two FULLY RE-MEASURED 2026-12-26: native-cli **123 / 1290** (⚠ ARITHMETIC: the FULL measurement was **122 / 1284** on 2026-12-26; +1 suite / +6 tests is `native-cli-summed-out-tempered`, measured on its own — re-measure the tier rather than adding to this again), backstop **1 / 1025**; the 452/5131 this line carried was stale by 43 suites because the native-cli tier had grown **86 → 122** since its last measurement and the headline was never moved) (the SUM of the three tiers below — ✔ every one of the three FULLY MEASURED, so this total is exact rather than the ±a-few it carried while the native-cli tier's figure was inherited arithmetic), measured as three
separately-run tiers.  ⛔ **"The fast suite" is NOT `npm test`**: `package.json`'s `test` script is a bare `jest`, so a **bare
`npm test` runs EVERYTHING** — the config's `testPathIgnorePatterns` excludes only `_stat_`/`_ultrastat_`/webgpu/web/env-dependent,
NOT the ~93-min `engine-logsub-parity` backstop or the native-cli suites, and both time out under full jest parallelism (the CO-10
lesson).  ★ **USE `npm run test:tier1`** (W10-3, 2026-11-23): `jest.config.tier1.mjs` SPREADS the base config's ignore array and appends the two heavy tiers, so the twelve patterns are READ rather than retyped and the recipe below is now a DESCRIPTION of that script rather than something to type. The sibling tiers are `npm run test:native-cli` (`--runInBand`) and `npm run test:backstop`; `ts/__tests__/test-tier-partition.test.ts` asserts the three EXACTLY PARTITION the estate (364 + 73 + 1 = 438, no overlap, no gap) so neither a leak nor a silent gap can hide.  And passing `--testPathIgnorePatterns` on the CLI **REPLACES** the config list, so
that recipe must re-state all **TWELVE** config patterns (✔ counted at `jest.config.mjs:46-53`; the easily-missed one is
`ledger-dynamodb-store` — omit it and the 0-skip property breaks) plus `engine-logsub-parity native-cli-`, or it silently pulls in
the hour-long `_stat_` suite):
**(1)** the ordinary fast suite, `engine-logsub-parity` + `native-cli-*` excluded — **373 suites, 3293 tests,
ZERO SKIPS, ~4.5 min** (✔ re-measured 2026-12-18 after I7c: 372/372 suites, 3289/3289 tests, **zero
failures** — +3 over I7b's 3286: the per-term slot census, its map-coverage sibling, and the
`NOT_A_STATE_SLOT` staleness guard.  ⚠ The run BEFORE it,
taken while the wasm build was still going, showed ONE red: `smide-forward-shim`, the documented
RSS-delta suite, which passes on the uncontended re-run — the self-inflicted-load case this file
already warns about, observed again.  Earlier the same day after I7b: 372/372, 3286/3286, 278.6 s;
+2 TESTS and +0 suites over the 372/3284 measured earlier still — the two
new cells are the cross-tier KIND census, added to the EXISTING `slot-vocabulary-parity` suite, so
the suite count is unchanged by construction rather than by coincidence.  +2 suites / +22 tests over
the 370/3264 recorded 2026-12-01 — the abstraction-parity batch added `slot-vocabulary-parity` and
`native-cli-spec-row-flags`) — ✔ re-measured 2026-12-01 at the end of the W12 burn-down batch (369/370 suites and
3263/3264 tests passed; the single red was the documented TIMING-FLAKY `smide-forward-shim` RSS-delta
assertion, which passes 15/15 in isolation — see the warning two sentences below).  ⚠ The test count is +3
over the 3261 recorded 2026-11-29 and the suite count is unchanged; the three came in with the W12 jest-side
work earlier in that burn-down, not from this batch, which is Rust-only.  ⚠ The SUITE count is unchanged by coincidence, not by inaction: **+1** (`webgpu-runner-census`, 7 tests, W2-8) and **−1** (`options-spec-dump-parity`, 1 test, retired when the option spec's authorship moved to Rust — it asserted the direction that no longer holds), netting 370 suites and 3255 + 7 − 1 = 3261 tests.  Earlier figure 2026-11-26 (+5 suites / +39 tests over the 2026-11-21 figure of 364/3204 = `test-tier-partition`, W10-3's tier-partition guard, 4; `golden-cell-argv`, W1-5's cross-tier renderer drift guard, 6; `golden-rebaseline-guard`, W1-7's re-baseline guardrail, 21; `stat-successor-register`, W5-6's register census, 5; `unit-census`, W12-0's unit census, 10; and `refusal-register`, W10-5's refusal census, 5).  ⚠ **EXPECT UP TO ONE RED on a first run, and it is probably not
you:** the same tier re-measured at 272.5 s hit ONE failure, the TIMING-FLAKY `smide-forward-shim` RSS-delta assertion
documented at the end of this paragraph.  Re-run **that suite alone** before treating a single red as a regression.
⚠ **A SECOND flaky member, measured 2026-12-09: `ledger-antispam`** (its hashcash PoW has a time
budget).  ⛔ And the usual CAUSE is self-inflicted: running tier-1 CONCURRENTLY with a cargo STAT
sweep saturates the box and turns both suites red at once — `npx jest smide-forward-shim
ledger-antispam` alone then reports **23/23**.  ⇒ either serialise the two tiers, or re-run the
named suites alone before reading a red as a regression.
★ The SKIP COUNT HAD NEVER BEEN ENUMERATED: the headline
carried "7 skipped" for weeks with only the 2 skipped SUITES documented and the 7 skipped TESTS never listed.
Measured, it was **6** in `ledger-dynamodb-store` (needs DynamoDB Local) + **1** in
`_diag_reattach_forward_breakdown`.  Per Ian (2026-11-21) *"it's preferable to move them to a different tier
rather than skip them"*: the 6 **moved to `npm run test:env`** — the tier its sibling `ledger-sqlite-store`
already sat in, where it is RUN with its setup rather than skipped, and where it belongs anyway (the old note
that it "can keep jest from exiting" made it actively harmful in the default run).  The 1 is **DELETED** — it
had NO tier to move to: it gated on a wasm export `engine_reattach_forward_probe` that `grep` finds NOWHERE,
so it had never run once, and the ~1e-14 reattachMtm logHR residual it was built to diagnose was CLOSED by the
Class A-F elimination (2026-09-27) through other means.  ⚠ The TS interface it read, `PGAForwardBreakdown`
(`ts/mcmc.ts:2391`), is LIVE and STAYS — `ts/multifamily-sharedtree.ts` consumes it.
(Earlier: +1 suite / +9 tests over the 2026-10-31 figure of 363/365 suites,
3191/3198 tests = `desym-single-source` (9), the task-#190 stage-2 TS drift guard).  Historical note: the 3190/3197 recorded before
2026-10-31 was 1 test short of what the stated tier-1 recipe actually collects, and neither gate added by the +I zero-generator
batch lands in this tier (the 2 skips are both SELF-gated + pre-existing: `ledger-dynamodb-store` needs DynamoDB, and
`_diag_reattach_forward_breakdown` gates on a `engine_reattach_forward_probe` wasm export that has never existed.  ⚠ ONE suite in
this tier is TIMING-FLAKY under full parallelism and passes in isolation: `ts/wasm/__test__/smide-forward-shim.test.ts`'s
`create-without-free grows process memory` compares RSS deltas, so a loaded box can put the no-free growth under its +80 MB
margin — re-run it alone before treating it as a regression);
**(2)** `npx jest engine-logsub-parity` **alone** — ✔ **1025/1025, 89 min** (re-measured 2026-12-18 after I8a, every `maxHRΔ` exactly `0.00e+0`; ⚠ the **1031** this line used to carry is STALE — `bf2db9c8` retired the 7 §29 gates) ✔ MEASURED 2026-11-27 against
the post-W6.A-9 engine, **every `maxHRΔ` exactly `0.00e+0`** — the certifying run for a shared-form change
(TS reaches this code over wasm, so had only Rust moved, these cases are what would have gone red).
+12 on 2026-11-27 = W6.A-9's two new describes: **§A5e** (6, trait × a second prior family — the fold
POSITION) and **§A5f** (6, trait × the K=1 topology movers — the reattach WEIGHT prior).
⛔ Never run it concurrently with other jest.  +7 on 2026-10-31 = the `P2 (+I) BLINDNESS REPAIR` describe,
see the +I zero-generator landmark below);
**(3)** `npm run test:native-cli` (= `npx jest native-cli- --runInBand`) — ✔ **FULLY RE-MEASURED 2026-12-26: 122 suites / 1284 tests / 4232 s (70.5 min), ZERO failures** after the six stale refusal pins below were repaired.  ⛔ It found **11 FAILING TESTS ACROSS 6 SUITES, ALL RED AT HEAD AND ALL ONE CLASS**: a refusal pin whose refusal an earlier increment deliberately RETIRED without re-running this tier (`--leaf-annotations`, `--diagnostics-json`, `--manifest`, `--nn-log-trajectories`, `--gtr`/`--sample-indel`/`--time-tree × --samples`, `--final-target × --gtr`, `marginal-likelihood --reattach-attach nn`, `--bmtr-defer-pendant`, `--weight-cat-topology`).  ★ Every one was RE-BASELINED STRICTLY STRONGER — runs-and-writes / runs-and-differs / byte-identical to the reference — never deleted and never loosened.  ⚠ The tier had grown **86 → 122 suites** since its last full measurement (36 added in 8 days), which is why it takes 70 min rather than the 40 recorded below; budget for that.  The stale arithmetic that follows is retained for its history only: — **86 suites** (✔ `ls ts/__tests__/native-cli-*.test.ts | wc -l`, verifiable in
seconds; 73 → 75 over the W8 flip batch, 75 → 76 on 2026-12-02 with `native-cli-clock-validation`, 76 → 77 on 2026-12-03 with `native-cli-rate-guards` (the
`--clock-sd 0` and prior-rate cross-tier refusal pins), and 77 → **78** on 2026-12-07 with `native-cli-front-door-flags` (21 tests, the W6.B S-row batch), and 78 → **79** on 2026-12-16 with `native-cli-marginal-likelihood-cross-tier` (6 tests, the port-debt I-1 cross-tier log p(D) cell) ⚠ **FULLY RE-MEASURED 2026-12-18 (I8a): 86 suites / 920 tests**, which RETIRES the arithmetic below — ⚠ and SUITES HAVE BEEN ADDED SINCE without the headline moving (`native-cli-electric-monk-owners` 2026-12-25, `native-cli-resume-model-coverage` 2026-12-26), so treat 86/920 as the last MEASURED figure and re-measure rather than adding to it — the tier had grown by 8 suites / 115 tests since the 2026-12-07 measurement and this headline was never moved. ⛔ It also found TWO suites RED at HEAD (`native-cli-mutsel-topology`, `native-cli-latent-state-refusals`), both attributed to earlier increments and repaired in I8a — see that landmark. The stale arithmetic: ⇒ **811** tests by ARITHMETIC over the 2026-12-07 full measurement — that suite is MEASURED at 5/5, the TOTAL is not re-measured) **/ 805 tests, 39.7 min** — ✔ **FULLY RE-MEASURED 2026-12-07** (78/78 suites, 805/805 tests, 2383 s) at the
end of the W6.B S-row batch, which RETIRES the long-standing *"the TEST count is INHERITED-ARITHMETIC … re-measure
before quoting it"* caveat this line carried: measured, it was **805** against an inherited 784, so every headline SUM
quoting that figure was **21 low**.  (Previously fully re-measured 2026-11-27 at 73/73 suites, 759/759 tests, 2362 s as
part of W6.A-2.)  ★ This retires a long-standing caveat: the figure carried here for weeks was *"≈745,
INHERITED-UNVERIFIED … the one tier figure nobody has re-measured"*, and the SUM in the headline above
inherited that caveat with it.  Measured, it was **759** — the inherited number was 14 low, so every
headline SUM quoting it was understated (re-measured 2026-11-19: +1 suite / +9 tests = `native-cli-zero-move-weight` (9), the task-#188 gate; before that 2026-11-01: +1 suite / +54 tests =
`native-cli-tranche0-guards` (53), the Tranche-0 guard-audit gate, + a net +1 in `native-cli-tuning-flags` where the vacuous
`max-branch-length` PARITY cell became a refusal cell plus a `--max-seq-length` parity cell; before that, +1 suite / +15 tests on 2026-10-31:
`native-cli-invariable-zero-generator`, the native-vs-**TS-CLI** per-iteration-trace +I gate; before that, +1 suite / +7 tests:
`native-cli-mixdom-exch-parity`, the native-vs-**TS-CLI** per-iteration-trace MixDom gate; 569 → 605 with the 2026-10-28
owner-composition sweep's new gates: 31 in `native-cli-combination-matrix` (82 s → ~142 s), 5 in
`native-cli-flag-surface` (incl. the COMPLETE-SURFACE TS-flag diff) and 2 re-baselined to parity cells in
`native-cli-electric-monk-mixture`; 605 → 609 with the four realign × `mixProfileGibbs` cells that
replaced the C-mixture `OPEN CANARY` pin;
the earlier "~14 min" is stale — Batch G's new gates dominate the tier: `native-cli-cmixture-moves` 274 s,
`native-cli-dated-bl-derive` 215 s, `native-cli-combination-matrix` 82 s, alongside the pre-existing
`native-cli-tkfdp` 250 s.  ⚠ `native-cli-tkfdp` PASSES in-band but times out under full jest parallelism).
Rust: **1052 cargo tests** (`cargo test --release --features cli --no-fail-fast`; ✔ FULLY re-measured 2026-12-28: **1052 passed / 0 failed / 73 ignored** across 32 binaries (the five-bug port added 27 cells to the 1024 measured 2026-12-27) (⚠ the headline literal **959** that stood here was stale by 65; re-measure, never add) (⚠ the **959 / 70** this line carried was a 2026-12-20 figure, stale by 63 tests — the per-increment landmarks had moved past it and the headline never followed; re-measure, never add) across 32 binaries — 950 (I11) → 952 (the `--families` F-4/F-5 commits) → 959 here (+2 pooled-stats, +1 flux determinism, +4 branch-length-bin), the arithmetic even; the one new `#[ignore]`d cell takes the stat lane 69 → 70.  ★ And the full cargo STAT tier is **70 passed / 0 failed**, re-run because the flux harness's pair SELECTION changed and that reaches all 23 of its call sites.  Earlier measurement, after I11: **950 passed / 0 failed / 69 ignored** across 32 binaries — 933 (I8c) → 941 (I10's refusal census, +8) → 944 (I9's shared source census, +3) → 950 (I11's global-state census +4 and BranchKey canonicality +2) — +4 over I8a's 929, the Mode-2 slide census. ⚠ The figure this line carried was **923, stale by SIX** — the I6b landmark had already measured **926** and this headline was never moved; +3 on top of that is the phase-4 prior-fold guards, which is the whole of I8a's addition. The realign branch-pick increment had taken it 917 → 923 (+6 `BranchPick`); I7d took it 914 → 917; I7c 911 → 914 across 32 binaries (+3 = the inverse-coverage census, the capture/restore round trip, the configuration-slot refusal); I7b itself was UNCHANGED at 911, +1 coverage census −1 retired self-disposing declaration, the arithmetic even; +22 over the 889 recorded 2026-12-17 (4 spec-population census + 3 `kernel_accept` + 5 `taxon_names` + 2 slot-vocabulary + 4 slot/trace scrapers + 1 `manifest_role` wire pin + 2 cap-guard + 1 engine-walk superset); ⛔ use `--no-fail-fast` — a plain run ABORTS at the first failing binary and reads like a short suite; (the W12 burn-down had taken it 376 → 820, i.e. doubled the estate); ✔ **the `--features "cli gpu"` figure is MEASURED (2026-12-21): 1008 passed / 0 failed / 75 ignored**,
against `cli`'s 994 / 0 / 73 ⇒ **exactly +14 tests and +2 ignored**.  ★ The old note called the figure
"STALE AND SELF-CONTRADICTORY" — it read "362" against a then-current 359 (+3) while the same sentence
said "the extra 14"; the **"extra 14" half was RIGHT**.  The gpu tier is GREEN (0 failures).
⚠ The operational hazard STANDS: a gpu build overwrites the same `rust/target/release/evolmoves` the
`native-cli-*` suites spawn, so rebuild `--features cli` immediately afterwards and re-check
`build-info` reports `cargo_features: ["cli"]` (done here).  The extra cases are the five
`wgpu_*_parity.rs` files + the gpu-gated `engine/tests.rs` cases — and that tier is
**green for the first time ever**, measured 2026-11-25: until then nobody had run the golden tier on a gpu
build at all, which is why a control test's unstated build premise could sit there undetected.  The figure is the SUM over all test binaries — the lib subtotal alone is 249, and the `[[bin]]` target now carries 3 — the `commands::mcmc::fingerprint_tests` resume-fingerprint drift guards, the FIRST tests in the native-binary crate; 289 → 303 on 2026-11-20 = the R1e batch-1 `cli` golden family, `rust/tests/golden_cli.rs` (7) + 3 `cli::golden` unit tests + 1 `golden_mcmc.rs` layer-order pin; 303 → 315 over 2026-11-20/21 = the #193/#194/#196 γ batch (3 `kernels::tkf92` domain-edge guards + 6 in `numerics::{math,gamma}`) plus the #196-followup batch (3 new `tkf92` high-precision/domain-edge guards − 1 deleted TAUTOLOGICAL test + 1 `golden_kernel` re-derived-bound pin); 315 → **347** on 2026-11-23/24 = the endgame's Phase-A increments 1-5 (W1-1/W1-2 + W10-3's profile DIAGNOSTIC + W1-3 path normalisation + W1-4's `{{outdir}}` sink + W1-5's byte-property normalisation gate); 347 → **348** on 2026-11-25 = `a_differing_toolchain_is_reported_as_a_candidate_cause_not_a_verdict`, which pins the branch the retracted feature-independence claim had left dead.  348 → **359** the same day = increment 9 (W6.D-3 + W6.A-17): the new `rust/tests/resume_snapshot_version.rs` (5, spawning the binary so the ORDER is gated on the real control flow), 2 `snapshot::version_tests`, 2 `cli::launch::tests`.  ⚠ **MEASURE the subtotals, do not itemise from memory**: `--list` gives `cli::golden::tests` **11 → 28**, `golden_mcmc.rs` **14 → 27**, `golden_cli.rs` 8, `golden_kernel.rs` 17, lib 249 — and an interim per-increment itemisation in this line summed to 339 against a measured 341, i.e. the breakdown was wrong while the headline was right.  Interim figures of 327/333/334/339 circulated mid-batch and are ALL WRONG — re-measure with the `--list` recipe, never inherit a count + the CI det-math clippy gate
(`cargo clippy --manifest-path rust/Cargo.toml [--features cli] -- -D clippy::disallowed_methods`).
(`ledger-dynamodb-store` used to be the cause of jest hanging without printing a summary; it is now in
the `test:env` tier, so that symptom should be gone from the default run. If a run still hangs with no
summary, suspect a stray process rather than this suite.)
Four env-dependent suites are now EXCLUDED from the default run (they failed on optional setup, never on kernel
changes — the chronic "4 failed suites" noise): `benchmarks.test` (needs fixtures on disk), `ledger-sqlite-store`
(needs the `better-sqlite3` native binding), `mcp-server` (needs the `@modelcontextprotocol/sdk` dev-dep), and
`ts/benchmarks/spec.ts` (a type/data module with no tests, permanently excluded). Run the first three, with their
setup in place, via **`npm run test:env`** (or target one by name); `npm run test:all` still runs everything.
Recent landmarks (do **not** re-open these as if open — they are done):

### ⛔⛔⛔ ELEVEN `--help` STRINGS TOLD USERS A SHIPPED CAPABILITY WAS UNAVAILABLE — the one refusal tier nothing guarded (2026-12-28)
Re-measuring the `--shared-topology-beta` W6.B row is what started this, and that row got a measured
reason of its own: **it conflates two capabilities of very different size, and the stated blocker
belongs to neither cleanly.**
- **⛔ (A) `--shared-topology-beta`'s blocker is OVERSTATED.**  It reads *"owes the pooled importance
  ratio, which this port does not compute"*.  ✔ `pooledCarriedEdgeScores` is literally **Σ_f over
  `scoreCarriedEdge`** — β × the per-family carried-homology logSub, with a −∞ short-circuit — and
  **every Rust piece already exists**: `CarriedClvScorer::score_edge` (the β-less twin the reference's
  own comment names), `enumerate_attachment_candidates`, `pick_proportional_log`, `selection_log_q`,
  **with the forward AND reverse selection ratio already assembled** at `attach.rs:324`/`:335` and again
  at `moves.rs:905`.  ⇒ what is missing is the POOLING across families — an assembly, not new
  machinery.  Plausibly **S-to-M**.
- **★ (B) `--shared-topology-mtm > 1` is the genuine M**: an OUTER-LEVEL multiple-try move — K tries
  each drawing a shared offset and realigning EVERY family, per-family pga-law weights pooled, a reverse
  set of the selected try's home weight plus (K−1) reverse offset tries, four tail terms counted once.
- **⛔ NOT PORTED HERE, deliberately.**  A biased sampler is the worst thing this register can let
  through, so the refusal stands until (A) has its own cross-tier gate.  ⚠ Sizing the pair as one M is
  what made the row look uniform; it is now two increments.  ★ Sized from the REFERENCE's producer, per
  [[size-a-port-row-from-the-reference-producer]] — 3 of 4 earlier sizings named a native component the
  reference does not use.
- **⚠ AND ONE SUSPICION I CHECKED AND DROPPED:** `st_topology_moves` is computed at `commands/mcmc.rs`
  and I could find no consumer by grep, which reads exactly like the silent-drop class.  ✔ It IS wired
  — `mcmc.rs:4478` → `sharedtree.rs:353` → `engine_shared_topology_step` — so the row's *"`--shared-topology-moves`
  ITSELF is supported"* claim is TRUE.  Worth recording that it was checked rather than reported.

Re-measuring the `--shared-topology-beta` W6.B row turned up a contradiction two lines apart: the
source comment said *"`--shared-topology-moves` is PORTED"* while the flag's own `--help` said
*"Not available in this binary (single-family)"*.  Pulling that thread found a population.
- **⛔⛔ `--help` IS THE WORST TIER FOR A STALE REFUSAL, AND IT WAS GUARDED BY NOTHING.**  The refusal
  register guards the `die()` messages; the D-9 census guards `DEFERRED-BY-NAME` comments.  **Help
  text had no guard at all** — and it is the tier a user reads *INSTEAD OF* trying the flag, so a stale
  *"Not available"* does not merely mislead a maintainer: it **suppresses a shipped capability at the
  point of use**.  ★ Nobody files a bug about a flag the tool told them it does not have.
- **✔ MEASURED BY RUNNING THE BINARY, not by reading: of the 17 flags whose help claimed
  unavailability, TEN RAN.**
```text
  --families            RUNS  "Multi-family: 2 families (1 primary + 1 via --families)"
  --shared-tree         RUNS  "Mode-b shared tree: 2 families on ONE tree (5 branches)"
  --family-workers      RUNS  accepted; families map serially, results identical
  --manifest            RUNS  WROTE 8398 bytes
  --diagnostics-json    RUNS  WROTE 1564 bytes {samples, iterations, finalLogLikelihood, stopReason, moves}
  --nn-log-trajectories RUNS  WROTE 1271 bytes
  --max-seconds         RUNS
  --adapt-ladder        RUNS  (with --replica)
  --ledger-tier         IMPLEMENTED — rejects only an unknown tier ("expected wasm-f64 or gpu-f32")
  --leaf-annotations    IMPLEMENTED — parses the file, rejects only a bad ROW FORMAT
  ---- genuinely refused, help correct (7) ----
  --auto  --chains  --asdsf  --trace-dashboard  --rung-concurrency  --s-coup  --ladder-coup
```
  With `--shared-topology-moves` that is **ELEVEN of twenty** help strings denying a shipped
  capability.  ⚠ `--families` is the sharpest case: the `die()` message beside it had ALREADY been
  corrected — its comment reads *"the parenthetical used to read '(it is single-family, like
  --families)', which is now false twice over: the binary runs multi-family, and `--families` is the
  proof"* — and **the help string two files away was left saying the opposite**.
- **★★ THE SINKS WERE VERIFIED TO WRITE, not merely to exit 0.**  `--manifest` /
  `--diagnostics-json` / `--nn-log-trajectories` are pure sinks, so exit 0 proves nothing: a port that
  accepted the flag and dropped it is the issue-#159 class these refusals existed to prevent.  Each
  was checked for a NON-EMPTY file with real keys.
- **⚠ AND THE EXIT CODE IS NOT THE INSTRUMENT.**  `--ledger-tier` and `--leaf-annotations` both exit
  **1** — on a bad VALUE and a bad ROW FORMAT respectively, which is what an IMPLEMENTED flag does.
  Reading exit codes would have scored both as refused; the probe reads the MESSAGE, which is the
  [[an-invalid-probe-reads-as-the-answer]] discipline applied to a help audit.
- **★★ THE GUARD IS THE FOLLOW-UP THIS FILE ALREADY NAMED** (the D-9 addendum: *"a check that no
  `--help` text claims a refusal the refusal register does not carry a live row for"*).
  `no_help_string_claims_a_flag_is_unavailable_unless_a_refusal_names_it` derives its population from
  `args.rs`'s own `(/// doc, #[arg(long = "…")])` pairing and requires each claimant to be NAMED by a
  refusal the binary can actually emit, using the register's existing **comment-aware** extractor —
  the scraper hazard this estate recorded (*"a scraper read `die()` in COMMENTS as real refusals"*) is
  already solved there, so it is reused rather than re-written.
- **⛔⛔ AND THE BITE PROOF CAUGHT A FALSE NEGATIVE IN MY OWN CHECK — the first version was satisfied by
  evidence of the OPPOSITE.**  Re-claiming unavailability on `--manifest` did NOT trip the
  *"some refusal names this flag"* test, because the binary carries `--manifest serialize: {e}` and
  `--manifest write {mpath}: {e}` — **I/O-error refusals that exist precisely BECAUSE the flag is
  implemented**.  ⇒ a mention test passes for every well-implemented SINK, i.e. exactly where this
  guard is most needed.  ★ The perturbation was caught only by the *second* assertion (the pinned SET),
  and a guard whose primary check is inert while a secondary one happens to cover it is one bad refactor
  from silent.  ⇒ the refusal must now also carry an unavailability IDIOM (*not ported* /
  *deferred-by-name* / *does not have* / …), so the check means what its name says.
  *A guard proven to bite has only been proven to bite on the case you tried.*
- **★ IT IS ONE-DIRECTIONAL ON PURPOSE.**  The converse — *every refused flag's help says so* — is NOT
  asserted: most refusals here are about flag COMBINATIONS (`--summed-out-msa × --align-aux uniform`),
  and a flag that is fine alone should not have to apologise in its own help.  A guard demanding that
  would fail on correct help, which is how a guard gets switched off.
- **★ PLUS A NON-VACUITY FLOOR THAT IS NOT DECORATION:** the scan asserts it found **>200**
  `#[arg(long = "…")]` attributes.  Reformat that attribute — a trailing comma, a multi-line form —
  and the line scan silently matches nothing and the census passes having checked **zero** flags.
  That floor is the only thing standing between this guard and vacuity.
- **⚠ WHAT IT DOES NOT CATCH, said plainly:** a help string that is wrong in some OTHER way.  It keys
  on the phrase *"not available in this binary"*, so a future author who invents a new way to say
  *"unsupported"* is invisible to it — the same bounded-idiom limit the D-9 census has.
- **★ THE D-9 DEFERRAL CENSUS FIRED ON ITS OWN, and its arithmetic was even:** `bin/evolmoves/args.rs`
  **10 → 7** (`STATED_TOTAL` **104 → 101**), because three of the rewritten help strings had carried a
  `deferred-by-name` marker for a flag that runs.  ⇒ the guard demanded the literal move deliberately,
  which is exactly its job.
- **⚠ AND THE REGISTER PROSE THAT QUOTES THAT TOTAL WAS ITSELF STALE BY EIGHT — the same class, found
  while fixing the class.**  `port-debt-register.md`'s D-9 row read *"**109 as of 2026-12-26**"* while
  the literal had already moved **109 → 107 → 104**.  ★ The census only ever checks the LITERAL, so
  prose quoting it is exactly as unguarded as the help text this increment is about.  Corrected, with
  the authority named (read the literal, not the sentence).
- **★ AND THE REWRITES SAY WHAT THE FLAG DOES, per this file's own CLI-help rule** (user-facing; no
  feature IDs, no `\secref`, no source paths, no issue numbers).  `--diagnostics-json` now names its
  actual contents; `--leaf-annotations` names its actual file format (`name<TAB>state`), which the
  old text never did because it believed the flag was refused.
- **⚠ AND THE COMMENT INTRODUCING THE BLOCK WAS STALE IN THE SAME WAY.**  It read *"the EIGHT flags
  below are PARSED so a command line copied from the TypeScript CLI gets a clear named refusal (exit 1)
  instead of a clap 'unexpected argument' abort (exit 2)"* — describing the whole group as
  refusal-only, when **nine of them now run**.  ⇒ corrected to say the block is MIXED, and to point at
  the new census as the thing that holds the line.
- **GATES:** cargo **1053 passed / 0 failed / 73 ignored across 32 binaries** (1052 + the new census,
  the arithmetic even) · the bin crate **50/50** re-run after the final edit · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy seam-gates **0** · typecheck **0** ·
  `native-cli-flag-surface` + `native-cli-front-door-flags` + `native-cli-mcmc-manifest` **51/51** ·
  the D-9 deferral census **4/4** after its literal moved · the 17-flag runtime probe and the bite
  proof above.  ⛔ **`[[bin]]` + `#[cfg(test)]` + doc ONLY** ⇒ no wasm rebuild and no backstop are owed,
  and this is a property of the surface rather than a skipped step: `args.rs` and `refusals.rs` are
  `[[bin]]`, and `engine/deferral_census.rs` — the one file under `rust/src/` lib — is declared
  `#[cfg(test)] mod` in `engine/mod.rs`, so the compiler excludes it from the non-test wasm build
  entirely.  ⚠ A rebuild was CONSIDERED and rejected on purpose: regenerating `WASM-PROVENANCE.json`
  against a different-but-equivalent artifact would assert that the engine moved when it did not,
  which is worse than not running it.
- **⚠ AND THE CLIPPY GATE'S OWN EXIT CODE NEARLY MISREAD AS A FAILURE.**  The batch ended `EXIT=1`,
  which is `grep -c "^error"` finding **zero** errors — grep exits 1 on no match.  That is the PASS
  condition.  The [[a-silent-gate-is-not-a-passing-gate]] family inverted: a gate that looks red while
  being green trains you to ignore red.

### ★★★ THE CITED-ABSENCE CENSUS — the registers checked that a cited path EXISTS and never that a symbol they call ABSENT still is (2026-12-28)
The queued survey finding, measured and closed.  `cited-paths.ts` has guarded *"this file exists"*
since it shipped; nothing guarded the opposite claim, which is the one that decides whether a row is
**WORK or a DUPLICATE** — *"`grep -rn 'multi_leaf_match_key' rust/src` returns nothing"* ⇒ *"no Rust
peer"* ⇒ *"this is a port task"*.
- **⛔ AN ABSENCE CLAIM ROTS BY CONSTRUCTION, which is why it needs a machine.**  Every increment that
  lands a symbol falsifies every row that said the symbol was absent, and nothing connected the two.
  ★ The asymmetry is the point: a stale EXISTENCE citation points at a file that moved; a stale
  ABSENCE citation **sends somebody to re-port code that is already there** and makes the burn-down
  read as more blocked than it is.
- **✔ THREE STALE CLAIMS ON THE DAY IT SHIPPED, all three now corrected in place:**
```text
  suppress-degree2.test.ts    "isValidHistory has NO Rust port"          W12-109 PORTED it:
                                                                        engine/history.rs:456, 13
                                                                        HistoryFault variants, LIVE at
                                                                        topology/moves.rs:666 and :1298
  fbd-sa-likelihood.test.ts   "observedInternalNodes and isValidHistory  HALF false - the validator
                               do NOT exist in Rust"                     exists; only the accessor is
                                                                        missing, and block (5) is already
                                                                        carried by this row's own cells
  oracle-constrained-dp-...   "W5-2 ... with no Rust peer today"         W5-2 SHIPPED:
                                                                        analysis/state_lumping.rs:409
```
- **★★ THE THIRD IS THE WHOLE ARGUMENT FOR MECHANISING IT.**  The stat register had **already recorded
  that exact correction** for its own `_stat_db_batch_reattach` row on **2026-12-15**, by hand — and
  the unit census carried the same dead claim for another **thirteen days**.  One register knew; the
  other had no way to find out.  ⇒ *a correction applied to one row is not applied to the claim.*
- **⛔⛔ THE GUARD'S OWN FIRST IMPLEMENTATION WOULD HAVE CERTIFIED EVERY CLAIM — `grep -E` DOES NOT
  SUPPORT `(?:`, AND IT FAILS SILENTLY.**  A probe built as `\b(?:fn|struct|…)\s+is_valid_history\b`
  returns **ZERO matches**; the identical probe with a capturing `(fn|struct|…)` returns **two**.  No
  error, no warning.  ⇒ a search built that way reports every absence claim as HOLDING — this guard
  exactly inverted, certifying the rot it exists to find.  The [[inherited-tolerance-cannot-fail]]
  shape, in a regex.  ✔ Caught only because ONE row's pattern already began `fn `, took a different
  code path, produced a capturing-group-free regex, and fired.
- **⛔⛔ THE CAUSE IS ERE-vs-PCRE, AND MY OWN SHELL CHECK IS WHAT MISLED ME: in this harness's shell
  `grep` IS A SHELL FUNCTION routing to a PCRE-capable tool, not `/bin/grep`.**  ✔ Pinned on one line:
  `/bin/grep -E '\b(?:fn|struct)\s+is_valid_history\b'` returns **0**, `/bin/grep -P` on the same
  pattern and file returns **1**.  `(?:` is a PCRE construct that **ERE does not have** — so my FIRST
  hypothesis was right, and the step that "refuted" it was the bad measurement: at the prompt the
  pattern matched, from `spawnSync` it did not, with the same bytes (diffed), the same `/bin/grep` on
  `PATH`, the same locale and the same cwd.  `type -a grep` ⇒ *"grep is a function"*, and it leaked a
  `ugrep:` error under one probe.  ⇒ **grep behaviour verified at this prompt does not describe the
  grep a script gets.**  *Measure the tool you will actually run* — the
  [[binary-sha-mismatch-proves-nothing]] family, one tool along.
  ★ The design answer removed the whole class: **match in JavaScript, never shell out.**  `(?:` is
  ordinary there, and locale, `--include` globbing and argv quoting stop being able to change the
  answer without changing the claim.
- **★ IT SEARCHES FOR A DEFINITION, NOT A MENTION — measured, not assumed.**
  `rust/src/analysis/simulator.rs:659` contains the words `fn is_valid_history` **inside a comment
  recording this very claim's retraction**.  A mention-based search reads that comment as the symbol
  existing.  ⇒ comments are stripped and the probe is `(fn|struct|enum|trait|const|static|type|mod|
  union)\s+<name>`.
- **★★ THE ANCHOR IS THE GREP COMMAND, NEVER A WINDOW AROUND THE VERB.**  A character window lets **the
  NEXT claim vouch for this one** — the line-window class this estate has paid for three times.  A grep
  command is self-delimiting: its needle is quoted and its target named inside it.
  ⛔ And the first version read the needle as *"the nearest quotes"*, which on one row matched
  `'yields a valid history'` — **ordinary prose** — and searched the Rust tree for an English sentence.
  A check that cannot fail reads exactly like a check that passed.
- **★★ REPORTED SPEECH IS NOT A CLAIM, and omitting that made the guard fire on the two rows that had
  ALREADY BEEN FIXED.**  Both 2026-12-15 corrections are written, correctly, as a quotation of the
  retracted sentence followed by the measurement refuting it.  A guard that reads the quoted half as
  live reports a row as stale **because it was fixed** — punishing the one practice the register most
  needs, and guaranteeing the guard gets switched off.
- **★ THE UNPARSEABLE LIST IS A WORK LIST, NOT A DUMPING GROUND — and shrinking it found two of the
  three.**  Four rows write the search unquoted (*"grep multi_leaf_match_key over rust/src/ returns
  nothing"*).  Reported as unparseable they were checked BY HAND, two were stale, and the extractor was
  then widened to read that form — so the declared list is now **EMPTY and pinned at zero**.
  ⛔ A guard that checks the claims it can read and ignores the rest reads as comprehensive and is not.
- **⚠ WHAT IT CANNOT CHECK, stated so nobody reads more into a green run: it checks the SEARCH, never
  the CONCLUSION drawn from it.**  `multifamily-mixfrag-sharing.test.ts` says *"grep for
  multifamily/multi_family/MultiFamily across rust/src returns NOTHING, so no module exists to point
  at"* — the grep **HOLDS** (no Rust item carries those names) while the inference is **STALE**: the
  driver is ported as `bin/evolmoves/sharedtree.rs` + `engine/topology/shared_topology.rs`, named
  `sharedtree` rather than `multifamily`, which is exactly why a name-based search cannot find it.
  ★ That row also **CONTRADICTED ITSELF** — its own `blockers` already read *"nothing — PORTED
  2026-12-21 (F-6)"*.  Found by hand; annotated, not silently fixed.
- **✔ PROVEN TO BITE**, naming the row, the field, the pattern, the `file:line` where the symbol
  actually is, and the row's own words.  ⛔ The register was copied first and restored from the copy
  (`sha256sum -c` OK) — `git checkout` would have discarded the uncommitted work in that very file,
  which is the mistake this file recorded on 2026-12-27.
- **★ AND THE CENSUS CAUGHT ITS OWN TEST FILE, twice over.**  The new suite's first run reported
  `cited-absences.test.ts` MISSING from the unit census — exactly as `unit-census.test.ts`'s own row
  records happening to it — then demanded `STATED_COUNTS.rows` 347 → 348 and `tooling-or-io` 91 → 92.
  Self-inclusion working, and the hand literals moving deliberately rather than drifting.
- **⚠ IT MOVED NO BURN-DOWN FIGURE, AND SAYING SO IS PART OF THE RESULT.**  ✔ Checked after the three
  corrections: `d13UnportedAndUnblocked` is still **1** and the stat register's `portableAndOwed` is
  still **0**.  All three stale claims sat in rows that were ALREADY ported or already carried no
  blocker — so the derived COUNTS were right while the PROSE was wrong.  ⇒ the original survey framing
  ("the registers understate the burn-down by ten rows") is **not** what this found; what it found is
  three false blocker sentences that would each have sent a reader to re-port existing code, plus a
  mechanical check so the next one cannot survive thirteen days.  ⛔ Do not quote this landmark as
  having unblocked anything.
- **✔ AND THE THIRD REGISTER NEEDS NO SIBLING — a clean negative, so nobody builds one.**  `refusals.rs`
  carries five *"does not exist"* phrases and **none is this claim class**: four are about a CAPABILITY
  not existing on either tier (the mirrored-refusal disposition) and one about a registry that does not
  exist YET.  Not one is *"grep for symbol X over rust/src returns nothing"*.  ⇒ the Rust register makes
  no checkable absence claim, so the census is correctly scoped to the two TypeScript registers.
- **GATES:** `cited-absences` + `unit-census` + `stat-successor-register` **37/37**;
  `test-tier-partition` **4/4** (it DERIVES its ignore patterns, so a new suite is absorbed rather than
  restated); **the FULL tier-1 suite re-measured 373 suites / 3300 tests / 0 failures / 284.9 s**, exactly
  +1 suite / +12 tests over 372 / 3288 — this suite and its twelve cells, the arithmetic even; typecheck 0;
  the bite proof and the byte-exact restore above.  ⛔ **`ts/` TEST
  INFRASTRUCTURE ONLY** ⇒ no wasm rebuild, no backstop and no cargo run are owed — a property of the
  change surface, not a skipped step.

### ⛔⛔ A CI JOB THAT HAD NEVER ONCE RUN — `wasm-tier` died at `wasm-pack: not found`, and the OBVIOUS fix would have MISDIAGNOSED the next failure (2026-12-28)
The port's merge to `main` fired `ci.yml` for the first time since the billing block, and `wasm-tier`
failed in **60 seconds**.  Not a code failure: `sh: 1: wasm-pack: not found`, **exit 127**.
- **★★ THE JOB HAD NEVER EXECUTED, AND THE TRIGGER IS WHY.**  `ci.yml`'s `push` is scoped to
  `[main, evolbrew]`, so the feature branch generated **no CI for the whole life of this job** — and
  `main` had been 1,115 commits stale since 2026-10-21.  W2-2 added the job; nothing ever ran it.
  ⇒ **a workflow job on a branch the trigger does not cover is an UNTESTED script**, however carefully
  it is written, and the longer the branch lives the less it resembles a gate.
- **⛔ IT WAS ONE OMITTED STEP, AND THE OTHER THREE JOBS ALL HAVE IT.**  `tier1`, `native-cli` and
  `backstop` each carry a `Set up wasm toolchain` step (`rustup target add wasm32-unknown-unknown` +
  the `wasm-pack` installer); `wasm-tier` — the one job whose entire purpose is the wasm artifact —
  did not.  ✔ Found by listing every job's steps side by side, which is a ten-second check nobody had
  reason to run while the job could not fire.
- **⛔⛔ AND FIXING ONLY THAT WOULD HAVE MOVED THE FAILURE TO A MISLEADING ONE, which is the half worth
  keeping.**  `verify.mjs`'s precondition `assertWasmFresh` compares the built artifact's **sha256** to
  the COMMITTED `WASM-PROVENANCE.json`.  ✔ MEASURED: this repo pins **no toolchain** for the wasm build
  — there is no `rust-toolchain.toml`, and the only rustc pin anywhere is the `perf` job's (to
  **1.96.0**, for the instruction-count baseline) against a local **1.101.0** / wasm-pack **0.15.0**.
  ⇒ a runner emits a different-but-equivalent artifact, the sha differs, and the check dies saying
  *"the wasm is the stale one … or the ENGINE changed deliberately: re-run write-provenance.mjs and
  commit the updated record"* — advice that, followed, breaks every OTHER machine.  **A precondition
  that misdiagnoses is worse than no precondition**, because its message is actionable and wrong.
- **★★ SO THE CI QUESTION IS ANSWERED DIFFERENTLY RATHER THAN SKIPPED — `--built-here`.**  The hazard
  `assertWasmFresh` exists for is T-4, *"you rebuilt native and forgot the wasm"* (three incidents).
  A fresh checkout plus a same-job build makes that **structurally unreachable**, leaving exactly one
  form of staleness — the artifact predating the source — which is observable with **no toolchain
  assumption**: every file under `rust/src` must be older than `rust/pkg/evolmoves_bg.wasm`.
  ⛔ **It ASSERTS; it is not a bypass**, and it fails by NAMING the offending source file.  A flag that
  merely switched the precondition off would re-open T-4 in the one place nobody would look.
  ⚠ It is deliberately NOT the default: on a developer box `git checkout` rewrites source mtimes, so
  recency alone would demand a rebuild after every branch switch.  **The sha record is the better LOCAL
  instrument and recency the better CI one; each is now used where it is sound.**
- **★ This also DELIVERS the staleness guard that was already NAMED-not-taken** in the 2026-12-27
  `--summed-out-msa × --replica` landmark (*"a one-line staleness guard in `write-provenance.mjs`
  (refuse when the artifact is older than the newest `rust/src` file) is NAMED, not taken here"*) — in
  `verify.mjs`, which is where the gate reads rather than where the record is written.
- **✔ PROVEN TO BITE, not merely to parse.**  `touch rust/src/engine/run.rs` ⇒ **exit 2** naming
  `rust/src/engine/run.rs` with both timestamps; the mtime was then restored with `touch -d` and
  verified **identical** (and the content sha unchanged) before any gate ran.
- **GATES:** three full verify runs, all green and MUTUALLY CONSISTENT — default sha path **4 of 7
  verified / 0 failures**, `--built-here` **the same four digits identical**, and
  `--perturb --built-here` reporting **4 failures ⇒ "the perturbation was detected"** (under
  `--perturb` a PASS is the failure).  `cargo test --test golden_mcmc` **29/29** — load-bearing, because
  `golden_mcmc.rs:1768` `include_str!`s `verify.mjs` to assert it imports no TS kernel module, so an
  edit to that file is gated by a Rust test.  `yaml.safe_load` OK, 8 jobs.  typecheck 0.  ⛔ **NO
  `rust/src` CHANGE** ⇒ no wasm rebuild and no backstop are owed — a property of the change surface.

### ★★ NINE BRANCHES ARCHIVED AND DELETED, AND THE RUST PORT IS ON `main` — 1,115 commits of it (2026-12-28)
Twelve remote branches went to **three**.  Nothing was deleted without first being either TAGGED or
MEASURED to be contained, and the two branches nobody had verified were verified here.
- **★ THE THREE THAT REMAIN, and why each stays:** `main` (now the port), `rust-port-p0-kernel-gaps`
  (the working branch), and ⛔ **`evolbrew` — a LIVE CI/deploy target** (`ci.yml` and the deploy
  workflow both name it in `push.branches`), so deleting it would break deployment, not tidy it.
- **★ THE MERGE WAS A FAST-FORWARD, measured not assumed.**  `git merge-base --is-ancestor
  origin/main origin/rust-port-p0-kernel-gaps` ⇒ **main had ZERO unique commits** against 1,115 the
  other way.  ⇒ no merge commit, no conflict resolution, and nothing on `main` could be lost, because
  there was nothing on `main` that was not already here.  ⚠ `main`'s last commit was 2026-10-21: it
  had been 1,115 commits stale for ten weeks.
- **⛔ THREE BRANCHES NEEDED NO TAG — they were already contained.**  `sweep/owner-composition-2026-10-28`,
  `fix/issue-54-interface-sweep` and `fix/issue-54-engine` each have **0 commits** not reachable from
  the port branch (`git rev-list --count <port>..<branch>`).  A tag would have been noise; deletion is
  a no-op on content.
- **★ SIX TAGS, each VERIFIED byte-identical to the tip it replaces** (`git rev-parse <tag>^{commit}`
  vs `git rev-parse origin/<branch>`, 6 of 6 OK) **and verified present on origin** before any
  deletion — the step that makes this reversible:
```text
  archive/nn-kernel-wontfix-2026-07          nn-kernel                      103 unique, 11,827 ins, 84 ts/ files
  archive/open-issues-2026-09                fix/open-issues-2026-09         13 unique — FULLY MINED, see below
  archive/muscle-competitive-plan-2026-09    claude/muscle-competitive-plan   1 unique, plan doc only
  archive/wip-tranche0-ungated-2026-11       wip/tranche-0-partial-ungated    1 unique, "DO NOT MERGE"
  archive/wip-t01-trait-fold-ungated-2026-11 wip/t01-trait-fold-ungated       1 unique, SUPERSEDED (below)
  archive/perf-bmtr-amortization-2026-07     perf/bmtr-deferred-amortization  1 unique, 9.6x UNPORTED (I-26)
```
- **★★ `nn-kernel` IS ARCHIVED ON ITS OWN AUTHORITY, which is the cheapest kind of disposition.**
  Its own last commit says *"F2.11 neural-guided proposals → wontfix (code parked on nn-kernel)"* —
  the branch is the parking lot the decision names, so archiving it executes a decision already taken
  rather than making a new one.  103 commits, and not one line of it is `rust/`.
- **★★ `wip/t01-trait-fold-ungated` IS SUPERSEDED, AND ITS OWN DIAGNOSIS IS WHY.**  It died on a
  weekly limit with the gate never run, leaving a note that the prescribed mechanism was incomplete:
  *"changing `full_prior_from_param`'s signature does NOT sweep in 77 inline (E+bl) folds, and the 6
  existing trait arms must DROP trait from `pp_no_bl` or they double-count."*  ✔ Both halves are now
  fixed, and fixed BETTER: `full_prior_from_param` today takes a **`PriorTerms` struct** rather than a
  wider signature (`timetree/dispatch.rs:1041`), and that file's own comment records the retired shape
  — *"callers passed a pre-folded `pp_no_bl: f64` scalar, so each arm re-spelled the fold"*.  The trait
  slot's fold POSITION is documented at `engine/target.rs:1039` (*"Folded AFTER the branch-length
  slot"*) and PINNED by a guard at `:1382-1391` plus a census at `:1837-1844`.  ⇒ W6.A-9 closed it; the
  WIP branch is a worse draft of shipped work.
- **⛔⛔ `perf/bmtr-deferred-amortization` IS THE ONE WITH REAL VALUE LEFT IN IT, and it is recorded
  rather than merged** — port-debt **I-26**.  A 9.6×-per-move, bit-exact, DB-validated amortization of
  the BMTR deferred move that is **in NEITHER tier**, and the native reproduces the UNAMORTIZED shape
  (`deferred_targets` runs `deferred_weight_prep` TWICE per candidate, each building the whole MSA and
  peeling every column).  ⚠ **A grep for the supporting primitive reads as "present" and is the wrong
  question**: `contentKeyedWholeTreePeel` landed independently and is live in seven TS files, but the
  per-move SHARING (`makeDeferredShared`) matches nothing anywhere.  ★ And `moves.rs`'s own comment
  already names a FREE bit-identical half — `tgt_home` is the same for every candidate in a direction
  and is *"recomputed per candidate anyway, as TS does"* — so half the win needs no faithfulness
  argument at all.  Not merged because all 14 of its files are `ts/`/`webgpu/`/WGSL, i.e. the tier
  being retired; the ALGORITHM is what was kept.
- **★ AND ITS COMMIT MESSAGE CARRIES TWO NEGATIVE RESULTS worth not re-deriving**: raising the BMTR
  trial-set size N does **not** raise acceptance or topology-change rate (the g-fold MTM Hastings
  cancels the extra tries), and the default **carried** external beats uniform on final logL **4/4
  seeds (+400..+1100 nats)** — even though a frozen-alignment sweep made uniform look ~2.8× better on
  RF jumps, which is exactly the kind of sweep result that would otherwise get re-run and re-believed.
- **⚠ CI NOW RUNS FOR THE FIRST TIME IN WEEKS, and that is a consequence of the merge rather than a
  separate event.**  `ci.yml`'s `push` trigger is scoped to `[main, evolbrew]`, so the port branch
  generated NO CI for its whole life; pushing to `main` fires `rust` / `wasm-tier` /
  `rebaseline-guard` / `tier1` / `native-cli` at once.  ✔ The repo is now **PUBLIC**, so
  GitHub-hosted minutes are free and the billing block that had every run failing at 7 s is gone.
  ⚠ `native-cli` is budgeted 240 min and was measured at **70.5 min on this box** — a 2-core CI runner
  is slower, so that ceiling is not generous.

### ★★★ FIVE UNMERGED BUG FIXES PORTED — a dead branch was holding five LIVE native defects, every one a silent wrong answer (2026-12-28)
A branch survey found `fix/open-issues-2026-09`: 13 bug fixes from 2026-09-01/02, **never merged to
`main` or to this branch**.  20 agents triaged all 13 against BOTH tiers with an adversarial verifier on
every still-missing claim (one, `iupac`, was correctly REFUTED — it IS present).  ⛔ **NOTHING was
cherry-picked**: the TS halves are present or superseded.  **Five were live defects in the SHIPPING
RUST ENGINE**, and the branch's value was telling us they exist.
- **⛔⛔ ALL FIVE ARE THE SAME CLASS: a plausible answer with EXIT 0.**
```text
  beastdates    io/beast_xml.rs:376 called `js_parse_float` (a JS-parseFloat emulation taking the
                leading numeric PREFIX) => ISO date `2011-05-03` became the integer year `2011`,
                silently corrupting tip ages, clock calibration and the dated-tree prior.
                ★ A CORRECT `parse_sampling_date` sat UNUSED in the same crate (io/decimal_year.rs:169),
                and the TS counterpart DOCUMENTS the opposite contract: "THROWS (never truncates)".
  pathalias     the mcmc CLI opened every sink without comparing paths => `--trace <the -i input>`
                exited 0 having OVERWRITTEN the only copy of the input alignment with TSV.
  scoremsa      score_msa checked residue COUNT but not IDENTITY (its own comment said "counts",
                the TS says "sequences") => two alignments of ENTIRELY DIFFERENT residues whose
                lengths matched scored a PERFECT SPS/TCS of 1.0000 (GitHub #47).
  postpred      posterior-predictive passed ONE `-m` model for every replicate => a chain that
                sampled indel rates or GTR reported from the WRONG predictive distribution (#46).
  output-resume both trace writers used `fs::write`, which TRUNCATES => `--resume --trace <same file>`
                DESTROYED the records of the run being continued.
```
- **★★ THE BEAST GAP WAS FIVE SUB-GAPS, not one.**  Rust had NO `parse_beast_date` at all: no calendar
  parsing, no `units` rescaling, no `direction="backwards"` negation, no forward/backward MIXING guard,
  and it SWALLOWED a NaN where the reference throws.  ⛔ Every expected value in the new gate is the
  TYPESCRIPT's own output, captured by running `parseBeastDate` — never re-derived from the Rust, which
  would be circular.  `2011-05-03` → **2011.3342465753424**, where the old native said **2011**.
- **★ THE PERTURBATION TAUGHT SOMETHING THE TESTS ALONE DID NOT.**  Reverting ONE call site back to
  `js_parse_float` turned the two END-TO-END tests red while the DIRECT unit test still passed — because
  a correct function reached through a reverted call site is still a correct function.  ⇒ a function gate
  proves the arithmetic; only an end-to-end gate proves the WIRING.  Both halves are in the suite.
- **⛔⛔ AND MY OWN HAND-WRITTEN HEADER WAS WRONG, which the compiler could never have caught.**
  Splitting the trace header out of the body, I typed `nn_accept\tnn_total` where the real columns are
  `alignment_distance\twall_clock_ms`.  It compiled; it would have silently changed the header of every
  trace file this project writes.  ✔ Caught by diffing my literal against `git show HEAD:` rather than
  trusting it.  *A string you retyped is a string you have not verified.*
- **⛔ A SECOND SELF-INFLICTED ONE, found only by MEASURING: the header vanished entirely.**  My first
  patch script aborted on a bad anchor BEFORE routing the write sites, so a later script removed both
  header pushes while the sites still called `fs::write` with a header-less body.  **`cargo build` was
  clean and the output was broken** — found by running the binary and counting header lines, not by
  reading the diff.
- **★★ `postpred` IS PORTED FOR WHAT THE SIMULATOR CAN REPRESENT, AND THE REST IS A DECLARED NARROWING
  (`port` 17 → 18, the honest direction).**  `indel.rates`, `indel.multiplier` and the `gtr.*` pair fold
  exactly; `mix.*` folds into a BLOCKY (C·A)² matrix and `rates.*` into a +Γ/+I RATE MIXTURE, and
  `simulate_history_capped` takes ONE dense `q_row_major` — with the dense assembly forbidden outright by
  [[blocky-matrix-stay-sparse]].  ✔ MEASURED that such a trace is REACHABLE: the native's own writer
  emits `rates.gammaAlpha`/`gammaK`/`invariantFraction`, and `SIMULABLE_FACTOR_PLUGINS` declares
  `c-mixture` simulable, so it is NOT tagged `param.unsimulable`.  ⇒ those traces are now REFUSED BY
  NAME, which is strictly better than the silent `-m` substitution it replaces.
- **★ PER-SAMPLE PARAMS RIDE ON `PpSample`, NOT IN A PARALLEL ARRAY** — a parallel vector could fall out
  of step and simulate replicate i under replicate j's parameters, a variant of the very bug being fixed.
  Here that is unrepresentable, and the compiler proved the change reached its ONLY construction site.
- **★ THE REFERENCE'S OWN GATE DESIGN, run and passed:** strip ONLY the `#=GF param.` lines from an
  otherwise identical trace — same histories — and the result MUST differ.  ✔ Both runs exit 0 and the
  TSVs differ; inert wiring would have been byte-identical.
- **⚠ TWO INVALID PROBES CAUGHT BY THEIR OWN GUARD.**  A PP comparison where BOTH sides exited 1 reported
  "IDENTICAL" from `cmp` on two error files (wrong model fixture), and a TS oracle run "PRESERVED" the
  trace only because it CRASHED first on an unrelated pre-existing CIGAR defect.  ⇒ both harnesses now
  assert exit-0-and-non-empty before comparing, and the resume oracle was read from the FIX'S OWN DIFF
  rather than from a run that never happened.
- **⬜ NAMED, NOT DONE:** the resumed trace's ITERATION NUMBERING still restarts (`(i+1)*thinning` from 1).
  The append half is unambiguous from the fix's own comment; the numbering half I could NOT establish
  because every TS oracle run on this fixture crashed, and guessing it would be exactly the "refusal
  written from a doc comment" error this file recorded six days ago.  Port-debt row, not a guess.
- **GATES:** cargo **1052 passed / 0 failed / 73 ignored across 32 binaries** (1024 at HEAD; +27 new
  cells — 7 beast-date, 7 path-collision, 5 residue-identity, 8 sample-params) · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy seam-gates 0 · typecheck 0 · jest **128/128** across the
  five TS-side suites · a **16-config byte-neutrality A/B** against the HEAD binary on the trace, `-o`,
  stdout, stderr AND exit code: **PASS=13 FAIL=0 BAD=3** (the three BAD are identical on BOTH binaries —
  invalid probes, reported as BAD rather than compared as missing files).  ⛔ **ENGINE SOURCE MOVED** ⇒
  wasm rebuilt + `WASM-PROVENANCE.json` regenerated in the SAME commit, `test:wasm-tier` reproducing
  **4 of 4** FROZEN trajectory digests.  ★ The ~93-min backstop is NOT owed, as a property of the surface
  rather than a skipped step: nothing here touches the MCMC chain's float path — the importer, the
  scorer and `posterior_predictive` are all pre/post-processing — which the 13-config A/B measures
  directly.

### ⛔⛔ `--summed-out-msa × --sample-cmixture` — THE PANIC IS GONE; AN 85-NAT TARGET DIVERGENCE IS NOT (2026-12-27)
The next W6.B `Port` row, re-measured before acting on it — and for the second time in two days the
recorded SYMPTOM did not survive.  No code ships here: what ships is a measured blocker replacing a stale
one, plus port-debt **I-23**.
- **⛔ THE ROW SAID THE NATIVE PANICS, AND IT DOES NOT.**  The `why` read *"the native PANICS at
  `engine/align/moves.rs:744` (exit 101) while the reference runs CLEAN"* — itself a 2026-12-25
  correction of a still earlier claim.  ✔ With the guard lifted the native **RUNS**: exit 0, a written
  trace, **7 distinct logL at `n=20` and 19 at `n=60`**.  An intervening increment closed the panic;
  ⚠ WHICH one is NOT established (the B3 proposal-space work and this session's nine-site target-factor
  fix are the candidates), and saying so beats attributing it to the increment that happened to find it.
- **★★ WHAT SURVIVES IS A WRONG VALUE AT THE INITIAL STATE, which is stronger evidence than a crash.**
  Cross-tier at `n=60`, **trace ROW 1**: `log_likelihood` native **−239.018** vs reference **−324.118** —
  **85.10 nat** — with `tree_height`, `total_tree_length` AND `alignment_length` **ALL IDENTICAL**.  That
  is the carried-likelihood signature (*the same state scored differently*), and at row 1 it is sharper
  still: the tiers disagree about the TARGET before any move is proposed, so no proposal, rng-phase or
  accept explanation can apply.  ⚠ `-o` is SAME at `n=20` and DIFFERS at `n=60` — the `-o`-is-blind trap
  again, and the reason the localisation reads the TRACE.
- **⚠ THE MECHANISM IS A HYPOTHESIS, NOT A MEASUREMENT, and it is labelled as one.**  `summed_out_ell`
  and `summed_out_aux_total_mode` each take a single `(q, pi)`; a C-mixture's loader returns a
  **PLACEHOLDER ZERO q** (its own comment says so), while the reference folds the mixture into
  `params.sub` as a BLOCKY matrix — cmixture is `folded-exclusive`, so TS's override-ownership check
  never fires and its summed-out target sees the real per-class generator.
- **⛔ AND THE OBVIOUS FIX IS BARRED BY THIS PROJECT'S OWN RULE**, which is what re-sizes the row.
  Passing the blocky generator means assembling the full `(C·A)²` exponential, which
  [[blocky-matrix-stay-sparse]] forbids by name.  So the auxiliary needs PER-CLASS handling — plausibly
  new machinery rather than the `SubSpace` rethread B3 established, which would make this row **L rather
  than M**.  ⚠ Re-size it only after measuring where the per-class work falls; the paragraph above is a
  reading.
- **GATES:** `[[bin]]`-only (one `why` string) plus two markdown files ⇒ no wasm rebuild and no backstop
  are owed — a property of the change surface, not a skipped step.  ★ The probe source was restored
  **byte-exact** (`sha256sum -c` OK) and rebuilt before any gate ran.

### ⛔⛔ `--final-target × --gamma/--invariable` PORTED — the row named the WRONG blocker, and the real one was NINE HAND-SPELLINGS of the target (2026-12-27)
The next W6.B `Port` row, re-measured before acting on it.  ✔ **32 cross-tier cuts BYTE-IDENTICAL on the
per-iteration TRACE *and* `-o`, across TWO fixtures** — 22 mixture cuts (`--gamma 4` / `--invariable` /
both × 4 seeds × 120-200 iterations, a mover-forced and a `--gtr` and a `--sample-indel` cut, five
controls, each run on a canonical AND an IUPAC fixture) plus 10 composition cuts (`--gamma 4` ×
{`--sample-mixfrag`, `--electric-monk`, `--time-tree`, `--bl-prior-rate`, `--weight-batch-reattach`,
the slide movers}) — strongly non-vacuous (alphaSlide up to **32/39** accepted, pInvSlide **29/36**,
ACCEPTING AND REJECTING, 17-92 distinct logL per cut).
**`port` stays 17; the row's SCOPE collapses from a whole rate mixture to one opt-in move.**
- **⛔ THE ROW'S STATED BLOCKER WAS MEASURABLY FALSE, and it named its own unblocker as a large project.**
  It said the target must peel at C=1 while the proposal peels at C=K *"and the two roles currently share
  one observation table whose width is `peel_blocks·A`; splitting it is the B3 obs-table derivation, not
  this seam."*  ✔ `obs_table` and `scorer_table` have been **SEPARATE FIELDS since B3** and merely held
  equal values, so `resync_obs_tables` can derive one at C=1 and the other at C=K in two lines.  ⚠ And on a
  canonical-residue fixture NEITHER is rebuilt: `rederive_blocks` returns `None` for the legacy family,
  whose replication branch serves any C — so the table was never the obstacle at all.
- **⛔⛔ THE REAL BLOCKER: TWO HAND-SPELLINGS OF THE TARGET'S SUBSTITUTION IDENTITY, each sitting beside a
  sibling that read the target space.**  `MoveCtx::sub_factor()` built its `SubFactor` from
  `self.q`/`self.pi`/`self.sub.mix` while its own neighbour `target_likelihood()` read
  `spaces.target().table()`; `apply_score_accept` took a loose `(q, pi, sub, table)` used at EXACTLY ONE
  line, three of them hand-spelled and the fourth from the space.  ★ Both are **inert for every shipped
  config** — the chain's and the target's `(q, pi, mix)` are the same values — and a SILENT WRONG ANSWER the
  moment `--final-target` made them differ: ✔ **2.58 nat off the reference after one realign accept, with
  `-o` BYTE-IDENTICAL.**  This is the estate's own highest-severity class (*"a move site RE-SPELLING a
  likelihood factor by hand"*), and `sub_factor`'s own doc comment describes that class.
  ⇒ fixed as a CLASS: each now reads the `TargetSpace`, so `apply_score_accept` and
  `fbd_sa_toggle_move` have no loose mixture in scope to pass by mistake — unrepresentable rather
  than merely fixed.  ★★ **AND A TENTH IS NOW A RED TEST RATHER THAN A MEASUREMENT**:
  `engine_likelihood_sites_read_the_target_space_substitution_factor` is the sibling of the existing
  INDEL-argument census, keyed on the owner-dispatch spelling that was wrong in 9 of 9 cases — the
  class-level fix the nine instances bought.  ✔ Proven to bite, naming the exact site and function.
- **★★ THE DIAGNOSIS IS THE REUSABLE HALF, and three measurements did it where reading could not.**
  **(1)** `-o` BYTE-IDENTICAL at `-n 3` while the trace logL differed by 2.58 nat, with tree height and
  total tree length identical at the first differing row ⇒ **the same state scored differently** — a
  carried-likelihood divergence, not a proposal one.  **(2)** The decisive **2×2**: a FROZEN history with
  only the mixture mover live (alphaSlide **23/25**, pInvSlide **22/25** accepted — the mixture genuinely
  moved) reports a **CONSTANT logL on BOTH tiers**, proving the swap target really does ignore the mixture;
  and a realign with the mixture FROZEN is byte-identical.  Only the COMBINATION diverged.  **(3)** After
  the first fix the divergence **MOVED** (first differing row 9→17, 3→15) instead of closing — this file's
  own recorded signature for *"the change is reaching one consumer of the quantity and not another;
  enumerate the consumers"*, which is what found the second site.
- **⚠⚠ A PER-MOVE ISOLATION NAMED A MOVE, AND ITS REALIGN CELLS WERE VACUOUS — read that table with care.**
  Running each mover alone, every one was SAME except `sliceBranch`.  ⛔ But `alignBranch` reached **ONE
  distinct logL in 60 iterations even at weight 8**, and `alignSubtree` two: a full-envelope Gibbs realign
  accepts and lands back on the same alignment on this fixture (this file already records that shape), so
  those SAMEs proved nothing.  ⇒ the DEFAULT-WEIGHT combination remains the load-bearing gate, and the
  isolation is a localiser, not a certificate.
- **★★ ONE NEWLY-REACHABLE CELL IS REFUSED, because the REFERENCE is the wrong tier there (GitHub #77).**
  `sliceBranchMoveProposal` takes **no `TargetConfig`** and scores `makePeeledLogSub` on the BASE
  `params.sub`, so under a mixture its slice density is the mixture-folded base while its own target is the
  single-class swap model.  `ts/factor-registry.ts:32-35` states the consequence in its own words — *"a
  WRONG STATIONARY LAW, not a rejected proposal"* — and `:74` unions `disablesMoves: ['sliceBranch']` into
  every `override-single-class` FACTOR PLUGIN; a `PluggableFinalTarget` is not a plugin, so it is the one
  override that rule does not reach.  ✔ MEASURED with a CLEAN ATTRIBUTION: byte-identical cross-tier with
  NO mixture (35 distinct logL), and **BOTH mixture members diverge once the move actually fires** —
  40.6 nat apart at iteration 1 with `--gamma 4`, and `--invariable` likewise at `--weight-slice-branch`
  1 and 8 (30 SliceBranch proposals on the reference's own table), freezing the native chain to 2 distinct values.  ⇒ refused by name (the `--beta-power ×
  --summed-out-msa` precedent — matching would mean sampling a law the reference documents as wrong), and
  the gate PINS that the reference still RUNS it, so the day it is fixed the cell goes red and the
  narrowing is lifted deliberately.  ⚠ `--weight-slice-branch` defaults to **0**: an opt-in only.
- **★★★ AND THE FIXTURE COULD NOT EXPRESS THE THING I CHANGED — AN IUPAC PROBE FOUND A PANIC THE WHOLE
  12-CUT SWEEP WAS BLIND TO.**  The lift's central mechanism is deriving the TARGET's obs table at C=1 and
  the PROPOSAL's at C=K.  ⛔ On a CANONICAL-residue fixture that mechanism NEVER RUNS: `rederive_blocks`
  returns `None` for the legacy family, both tables keep `aug == 0`, and the coherence assert OPTS OUT — so
  a mixture/table MISMATCH is silent there.  ✔ Re-run on a fixture carrying two `X` residues, the native
  **PANICS (exit 101)** on `--gamma 4` / `--invariable` / both while the reference exits 0, and the assert
  names BOTH widths: *"the table was DERIVED for an augmented space of 20 states, but this spec is 4
  block(s) × 20 base symbols"*.  ★ The backtrace named a FOURTH hand-spelling of the same class, in
  `run.rs`'s chain loop rather than in `run_move`: the `final_log_sub_untempered` readout paired `s.sub.mix`
  with `s.obs_table`.  ⚠ It was ALREADY wrong before the lift (the readout is the TARGET's untempered
  logSub, and under `--final-target` that is the swap model) — merely unreachable, and invisible on every
  canonical fixture.  ★★ Widening the sweep with that fixture then found THREE MORE sites in one
  pass — all three indel slides hand-spelled the same pair, which made `--final-target --gamma 4
  --sample-indel` DIVERGE on the canonical fixture AND PANIC on the IUPAC one.  ⇒ and widening once more to the compositions `--final-target` does NOT
  refuse found `--time-tree` too (the two Mode-2 dated arms) and, via the new census, a ninth in
  `fbd_sa_toggle_move`.  **NINE sites in all, across SIX distinct expressions.**  ⇒ the IUPAC fixture is the SHARPER INSTRUMENT here and is now in the gate and the
  sweep: it is the only configuration in which the two table roles genuinely differ in width, so it is the
  only one where the assert has teeth.  *A fixture that cannot express the mechanism certifies nothing
  about it, however many cuts it runs.*
- **⚠⚠ THREE INVALID PROBES, AND MY OWN A/B HARNESS LACKED THE GUARD ITS SIBLING HAD.**  A duplicate `-m`
  and a `--trait-ctmc` fed a TRACE file both exited **2** on BOTH binaries, and `cmp` on two MISSING files
  returns non-zero ⇒ two confident `DIFFER` verdicts that were argv errors; re-run validly, both are SAME.
  ⛔ The cross-tier harness already asserted exit-0-and-non-empty and the A/B harness did not — the same
  guard, absent from the second copy.  A third probe re-ingested a run's own `-o` to re-score it, which is
  not the same state (the `*` internal rows change the ingest) and matched neither tier.
- **⛔⛔ AND THE CLASS-LEVEL FIX INTRODUCED A DIFFERENT CLASS — `ctx.sub_factor()` IS NOT THE RIGHT
  DISPATCH EVERYWHERE, AND MY OWN CENSUS ADVISED IT.**  `MoveCtx.sub_owner` deliberately ZEROES
  `cat`/`branch_site_omega`/`tkfdp` (they are handed `&mut` to the diverting realign arms, and
  `SubOwnerRef` has a single lifetime parameter), so `ctx.sub_factor()` returns the DECOUPLED BASE for
  those three owners — which is exactly right for a realign/topology `cur_ll` refresh and exactly wrong
  for a TERM-OP or dated arm.  Routing all five term-op/dated sites through it therefore scored a
  DIFFERENT TARGET: ✔ MEASURED, `--sample-cat --time-tree` moved against the pre-change binary.
  ⇒ those five now take `(q, pi, mix)` and the table from `ctx.spaces.target()` while dispatching on the
  FULL local `sub_owner`; the realign sites keep `ctx.sub_factor()`.  ⛔ The census could not have caught
  it — it bans the chain-mixture pairing, not an owner mismatch — and its REMEDY TEXT told the next
  author to use `ctx.sub_factor()`, i.e. it would have propagated the bug.  Both the doc and the failure
  message now name the two cases separately.  ★ What caught it was the pre-existing
  `native-cli-combination-matrix` cell `cat × realign × Mode-2`, and the attribution took one command:
  the same argv against a HEAD-worktree binary.  *A guard that advises a remedy is part of the remedy —
  if the advice is wrong for a subset, the guard spreads what it was built to stop.*
- **⛔⛔ AND A DESTRUCTIVE RESTORE COST THE WHOLE FILE'S UNCOMMITTED WORK — `git checkout <file>` IS NOT
  AN UNDO FOR A PERTURBATION.**  Proving a new census bites means perturbing a site and restoring it; I
  restored with `git checkout rust/src/engine/state.rs`, which reverts to **HEAD** and therefore discarded
  every uncommitted edit in that file (sixteen of them), not just the one-line perturbation.  ✔ Recovered
  only because each edit was an anchored, asserted replacement recorded in the session, so the whole set
  could be re-applied mechanically and verified marker by marker.  ⇒ **copy the file first and restore
  from the copy** (`cp f f.safe` … `cp f.safe f`), then `sha256sum -c` it — which is what the second,
  successful bite-proof did.  The sibling of [[never-edit-by-string-index]], one tool along: the hazard is
  a command whose blast radius is the FILE when the intent was one LINE.
- **✔ BYTE-NEUTRAL, MEASURED NOT ARGUED: 30 of 30 compared configurations** identical to the pre-change binary on
  `-o`, the full `--trace --thinning 1`, stdout, stderr AND the exit code — every move family (base, gtr,
  +Γ4, +I, both, sample-indel, cat, raser, raser-persite, mixfrag, electric-monk, mixdom, summed-out,
  time-tree ± yule, cmixture, tkfdp, bl-prior, BMTR, a realign-heavy cut, trait ± forced movers) plus the
  three shipped `--final-target` siblings, on BOTH a canonical and an IUPAC fixture.  ⛔ That breadth is
  owed rather than generous: the fixes sit on EVERY move's target-factor path.  ⚠ A 31st configuration
  (`--sample-raser` on the IUPAC fixture) is REFUSED IDENTICALLY by both binaries — the pre-existing
  `composes_with_extended_leaf_obs: false` narrowing — and the harness reports it `BAD-CONFIG` rather than
  comparing two missing files, which is the exit-0-and-non-empty guard this increment added working.
- **GATES:** cargo **1024 passed / 0 failed / 73 ignored across 32 binaries** · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy seam-gates 0 · typecheck 0 · jest **173/173** across
  the five suites this reaches (`native-cli-final-target*`, `native-cli-combination-matrix`,
  `native-cli-owner-caps`, the 2026-10-28 sweep, `native-cli-mutsel-topology`, `native-cli-timevalid`)
  · the 22-cut mixture sweep + the 10-cut composition sweep + the 30-config A/B + a 13-cut
  diverting-owner A/B, all above.  ⛔ **ENGINE SOURCE MOVED** ⇒ wasm rebuilt + `WASM-PROVENANCE.json`
  regenerated in the SAME commit, `test:wasm-tier` reproducing **4 of 4** FROZEN trajectory digests.
  ★ The ~93-min backstop is OWED here and was RUN, not reasoned about: the TARGET factor's construction
  changed on a path TypeScript reaches over wasm.

### ★★★ `--trait-ctmc` × A BOTH-FACTOR OWNER — PORTED; the fold SPLITS inside the realign, and the lift exposed a bit doing DOUBLE DUTY (2026-12-27)
The measurement below sized this at M-to-L and said step 2 was the hard part.  ✔ It was, and it shipped.
**`port` 18 → 17.**  Port-debt **I-21 CLOSED** the same day it was opened.
- **✔ MEASURED: 10 of 10 cross-tier cuts BYTE-IDENTICAL on the per-iteration TRACE *and* `-o`** —
  `--mixdom` / `--sample-mixdom` / `--summed-out-msa` over {120, 200} iterations and 4 seeds, plus a
  realign-heavy and a trait-move-forced cut for each owner — where the SAME configurations sat a
  CONSTANT 2.78 nat apart before.  ★ Strongly NON-VACUOUS, read off the reference's OWN acceptance
  table: all three trait arms fire in EVERY cut (exch 2-24, freq 5-42, rate 5-28 accepted) and **REJECT
  as well as accept (7/8, 28/34, 38/40)**, so the accept ratio is genuinely evaluated rather than a
  100%-accept no-op; the realign folds run at 12-19 alignSubtree / 17-34 alignBranch / 16-39 alignNode.
- **⛔⛔ THE SUBTLE PART IS A SPLIT INSIDE THE REALIGN FOLD, AND IT WAS READ OFF THE REFERENCE RATHER
  THAN INFERRED.**  The fold has TWO base evaluations and the trait factor belongs to exactly ONE:
```text
  KERNEL decoupled base   CARRIES trait  stripFactorOverrides (mcmc-runner.ts:2269) deletes ONLY the keys
                                         a term NAMES in realignDecoupledFactors; MixDom names the sub +
                                         indel channels alone (indel-ordering.ts:344) => 'trait-ctmc'
                                         SURVIVES the decoupling.
  HOOK baseOwnedLL        MUST NOT       = makeTKFLogLikelihoodComponents (indel-ordering.ts:334)
                                         = {logIndel, logSub} ONLY; `los` is the OWNER's two factors
                                         minus their base, and trait is in neither term.
```
  ★ It cancels ANALYTICALLY across the kernel pair and NOT in f64 (a shared addend moves the fold
  SEED — the **Class-E** shape, now paid for six times), so it is folded at the reference's position
  rather than dropped as "constant".
- **⚠ AND THE `*cur_ll` SHORTCUT IS RETIRED IN BOTH FOLDS.**  `ts/indel-ordering.ts:351` RECOMPUTES
  `orderedLogLik` on the OLD history rather than reading `currentLL`.  The shortcut was exact only
  while `cur_ll` WAS the bare owner forward; once the target carries the trait term it is a different
  quantity, and a `cur_ll - trait` reconstruction would be a float subtraction the reference never
  performs.  ✔ Byte-neutral today, measured not argued.
- **★★★ THE LIFT EXPOSED A BIT DOING DOUBLE DUTY, and that is the reusable half.**
  `composes_with_trait` meant BOTH *"refuse the trait composition"* AND *"this owner's carried target
  is not an `engine_likelihood` call"* — and TWO censuses were deriving the second meaning from the
  first, **including the both-factor tempering census shipped hours earlier the same day**.  Flipping
  the bit to `true` would have EMPTIED their populations.  ✔ It failed LOUDLY rather than going quiet,
  because that census compares the two lists as SETS IN BOTH DIRECTIONS — a count-based check would
  have gone silent, which is the whole argument for set comparison.  ⇒ the structural fact is split
  out as **`OwnerCaps::owns_both_factors`** and both censuses derive from it.
  ⛔ *When a capability bit is read by a census for a STRUCTURAL fact, lifting the capability silently
  re-scopes the census.  Split the fact out BEFORE the lift.*
- **★ THE GUARD THAT REPLACES THE REFUSAL CATCHES THE SHAPE, NOT THE INSTANCE.**  NEW
  `every_both_factor_owner_has_an_arm_in_chain_target` reads `chain_target`'s own BRACE-MATCHED body
  (never a line window — the hazard this estate has paid for three times) and fails BY NAME when a
  both-factor owner has no dispatch arm, because the fall-through is `engine_likelihood` and the first
  accepted term-op outside that owner's two factors then CLOBBERS `cur_ll` with the base additive sum
  — which IS I-21.  ✔ Proven to bite; source restored byte-exact.
- **✔ BYTE-NEUTRAL for every non-trait run, MEASURED: 15 of 15** configurations identical to the
  pre-change binary on `-o`, the full `--trace --thinning 1`, stdout, stderr AND the exit code —
  including both owners' realign-heavy cuts (46-91 distinct logL, so the edited folds really ran).
  ★ PLUS a SECOND, different claim: **4 of 4 `--trait-ctmc` configurations WITHOUT a both-factor
  owner** (bare, trait-moves-forced, × `--sample-cat`, × `--gtr`) are byte-identical too — which is
  what proves `chain_target`'s fall-through arm IS the `engine_likelihood` call it replaced, argument
  for argument, on a chain where the trait factor is LIVE rather than absent.
  ⛔ `trait_ref = None` takes the UNCHANGED expression rather than `+ 0.0`: `(-0.0) + (+0.0)` is
  `+0.0`, different bits, so a blanket add would not have been byte-neutral (the I8a lesson).
- **★★ THREE PINS WENT RED AND ALL THREE WERE RE-BASELINED STRICTLY STRONGER**, which is the designed
  signal.  `native-cli-combination-matrix`'s three cells asserted the native REFUSES while the
  reference RUNS; they now require BOTH tiers at exit 0 AND the TRACE byte-identical AND `-o`
  byte-identical AND >10 distinct logL AND the reference's acceptance table to show a trait move
  firing.  ⛔ A bare exit-0 check would have been satisfied BY THE DEFECT — the pre-fix binary exits 0
  and writes a plausible file — and `-o` alone is measured blind to a 51-of-60-row trace divergence.
  The declaration census was likewise re-based from *"exactly these two rows refuse"* to *"the
  membership is EMPTY"*, the self-emptying shape, and its own doc had NAMED this lift as the thing it
  existed to make deliberate.
- **⚠ STILL OPEN, named not implied:** `composes_with_trait` is now `true` for all 15 rows, so the CLI
  `die` it drives is UNREACHABLE.  It is KEPT (it mirrors a live engine assert, and a future owner may
  genuinely be unable to carry the term) with its membership PINNED EMPTY and the register row
  re-classed `Port` → `CompositionGuard`.  Deleting the bit outright touches `CAPABILITY_MIRRORS`, a
  presence census and a unit test — its own increment, not a rider.
- **GATES:** cargo **1023 passed / 0 failed / 73 ignored across 32 binaries** (1022 + the new census,
  the arithmetic even) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy
  seam-gates 0 · typecheck 0 · `native-cli-combination-matrix -t trait-ctmc` **7/7** · the 10-cut
  cross-tier sweep + the 15-config byte-neutrality A/B above.  ⛔ **ENGINE SOURCE MOVED** ⇒ wasm rebuilt
  + `WASM-PROVENANCE.json` regenerated in the SAME commit (`7cabc596…` → `c8decf67…`),
  `test:wasm-tier` reproducing **4 of 4** FROZEN trajectory digests.  ★ The ~93-min backstop is OWED
  here and was RUN, not reasoned about: the two realign folds changed SHAPE on a path TypeScript
  reaches over wasm.  ★ Three guards fired on their own and each named its value: the D-9 deferral
  census (`commands/mcmc.rs` 42 → 41, `move_classes.rs` 16 → 13, `STATED_TOTAL` 109 → 105), the refusal
  census (`port` 18 → 17, `composition-guard` 8 → 9, and it REFUSED the re-classed row until its
  `size` was dropped), and — the one worth recording — `engine_likelihood_sites_read_the_resident_indel_factor`,
  which caught `chain_target` naming its parameter `indel` instead of the resident spelling.

### ★★ `--trait-ctmc` × A BOTH-FACTOR OWNER — the dropped factor MEASURED, and the fix is bigger than "fold a term" (2026-12-27)
The W6.B row carried its mechanism as an explicit HYPOTHESIS (*"consistent with, not proven; the exact
decomposition is what the port owes"*).  ✔ Measured.  Port-debt **I-21**.
- **★★ THE PROOF NEEDED NO TRAIT-PARAMETER BOOKKEEPING, which is why it was cheap.**  At the INITIAL
  state, both guards lifted, reading trace row 1:
```text
                                   native            reference          offset
  --mixdom --trait-ctmc        -168.80799329002153  -171.58795593319385  -2.77996264317232
  --summed-out-msa --trait-ctmc -198.58575408715032 -201.36571673032265  -2.77996264317233
```
  **TWO COMPLETELY DIFFERENT OWNER TARGETS DIFFER FROM THEIR REFERENCES BY THE SAME CONSTANT TO
  1e-14** — which can only be a shared ADDITIVE factor neither carries; no per-owner arithmetic error
  produces the same number in two unrelated target functions.  ✔ Corroborated by magnitude: a
  `--trait-ctmc`-only run gives `trait = -2.72771` at its OWN parameter draw, and the ~0.05 gap is a
  DIFFERENT DRAW (the owner's rng consumption shifts the trait seeding).  ⚠ Stated as what it is —
  the cross-owner identity is the proof, the trait-only run is corroboration.
- **⛔ THE SECOND HALF IS CONFIRMED BY READING:** the trait term-op arms (104-107) compute `new_ll` via
  `engine_likelihood` — the additive sum — and write `*cur_ll = new_ll` on accept, so even a correctly
  folded owner target would be CLOBBERED by the first accepted trait move.
- **⬜ AND THE SIZING CHANGED, which is the useful half for whoever takes it.**  Folding the term into
  `summed_out_target` / `mixdom_target` is now cheap (both became single dispatch points earlier the
  same day).  ⛔ What makes it M-to-L is step 2: the trait arms need a CURRENT-TARGET dispatch, and
  **`recompute_cur_ll` cannot serve because it is ALSO `engine_likelihood`** — which is exactly why
  `run.rs` carries explicit per-owner re-scores today.  Step 3 is threading `trait_ref` through the two
  realign folds, whose literal `None` is sound ONLY while this refusal stands.
- **⚠ THE FIX WAS NOT ATTEMPTED IN THE SAME SESSION, deliberately and not silently.**  A wrong-target
  regression in a both-factor owner is the silent-wrong-answer class this estate spends most of its
  gate budget on, and it needs its own cross-tier verification on three owners.  Both perturbed guards
  were restored **byte-exact** (`sha256sum -c` OK on each) and `git status` verified clean before
  anything shipped — the measurement is what ships here, and it converts a hypothesis into a fact that
  the next increment starts from.

### ★★ `--replica × --time-tree` LIFTED — the blocker was ONE FIELD, and the refusal that replaced it was OVER-BROAD (2026-12-27)
The LAST member of the `--replica` model-coverage row.  Its stated blocker — *"the native `--replica`
driver is Mode-1 only; carrying the dated tree state … is its own increment"* — did not survive
re-measurement, and neither did the refusal I first wrote to replace it.
- **★ EVERY PIECE WAS ALREADY BUILT BUT ONE FIELD.**  `MoveChainOut` already emitted `final_mode2`,
  `NativeRunConfig` already took `resume_mode2`, and `run.rs`'s restore already re-derived the
  Mode-2 DERIVED branch lengths from the restored (ages, rates) and re-scored `cur_ll` — that is the
  `--resume` path, shared verbatim.  Missing was a **`RungCarry.mode2` twin**: `Mode2State` is NOT a
  checkpoint resident (`declare_checkpoint_residents!` names FIELD GROUPS and it is a flat 216-field
  struct), so the generic `extra` channel carries nothing for it — which is why the SNAPSHOT uses its
  own bespoke `Snapshot.mode2`.  `carries.swap(c, c+1)` exchanges the whole struct, so the dated
  state rides an accepted swap for free.
- **⛔⛔ THE CARRY ALONE IS NOT ENOUGH, AND THE CONTRAST IS WHAT LOCALISED THE SECOND HALF.**  With the
  carry but no draw skip, the DEFAULT constant coalescent is byte-identical while **`--yule`
  separates at trace row 11 — the FIRST row past the first swap block**.  The tree-prior
  `sampleInitial` draws ran at EVERY block and then had their values OVERWRITTEN by the restore,
  burning rng the reference does not consume (TS `runMCMC` skips a term's `sampleInitial` when its
  slot is already in `resumeExtra`).  The coalescent is immune only because its fixed Ne draws
  nothing.  ★ That is **CO-7's rule, which `run.rs` already applied to `resume_sub_mix` and psi** —
  the tree prior was the family left out.  ⚠ Single-chain `--resume` is byte-identical either way:
  `resume_rng_hex` sets the ABSOLUTE stream position AFTER the draw phase (`run.rs:1126`), so the
  extra draws were being discarded anyway — checked at the line, not inferred from the comment.
- **✔ MEASURED: 14 cross-tier cuts byte-identical on the TRACE *and* `-o`** — every SIMPLE dated prior
  (coalescent / yule / birth-death / fbd / bdsky / bdsir / phydyn / epiinf / growth-exp /
  growth-logistic), strict clock, 3 seeds, n = 60/120/200 — with swaps genuinely ACCEPTED (0↔1 at
  17-83 %, 1↔2 up to 17 % on the longer runs).
- **⛔⛔ AND THE REFUSAL I FIRST WROTE FOR THE STRUCTURED PRIORS WAS OVER-BROAD BY MEASUREMENT — which
  is the reusable half.**  I inferred it from a doc comment (*"BDMM / MASCO / SEIR … are refused
  upstream"*) and shipped a blanket refusal on the three.  ✔ Re-measured with the guard lifted,
  `--masco` and `--bdmm` are **byte-identical at the default swap interval**.  What is real is a
  CONDITION: their slides adapt at `(iter+1) % 100 == 0`, a replica block runs from iteration 0, and
  `Mode2ResumeState` does not carry that adaptation ⇒ a block reaches the boundary iff its length is
  ≥ 100.  ★ **The boundary is MEASURED, not chosen**: SAME at `--swap-interval` 99, DIFFERS at 100
  (first differing row 118), and at 120 it diverges at **row 245 — just past the SECOND boundary**,
  which is exactly where a σ adapted inside block 1 first has to cross.  ⇒ the predicate is
  `min(swap_interval, iterations) >= 100`, DERIVED from the engine's own adapt rule.
  ⚠ *A refusal written from a doc comment is a guess wearing a citation.*
- **★★ THE GOLDEN DECLARED-NARROWING CELL WAS RE-POINTED FOR THE THIRD TIME, and it is now a
  CONDITION rather than a model.**  `mcmc/narrow-replica-time-tree` →
  **`mcmc/narrow-replica-masco-adapt-interval`**, whose argv sits ONE STEP past the measured boundary
  (`--swap-interval 100 --iterations 100`) — and because the refusal is config-time the cell costs
  nothing to verify.  Its needle moved from `Mode-1 only` to `REACHES THE ADAPTATION BOUNDARY`, and
  it additionally requires BOTH retired reasons to be ABSENT.  ✔ The reference RUNS that argv (exit
  0, with `mascot.NeSlide 5/5` and `migSlide 3/3` firing in its own acceptance table), so the
  declaration is checked rather than claimed.  The re-point travelled to all five places that name
  the cell plus the new content-addressed deme input.
- **⚠ AND A PRE-EXISTING DEFECT FOUND AS A CONTROL, recorded not fixed (port-debt I-20).**
  Classifying a `--time-tree --yule --replica -b 200` divergence needed the same run WITHOUT
  `--time-tree`, and that control diverges too: `--replica` with a nonzero `--burn-in` writes **1
  trace row natively against the reference's 161**, with `-o` SAME.  The native applies the burn-in
  PER BLOCK, so a burn-in larger than `--swap-interval` burns every block entirely.  ⚠ UNGATED — no
  suite passes `-b` under `--replica`, which is why it survived.
- **⚠ FIFTH INSTANCE OF [[never-edit-by-string-index]], and typecheck is what caught it.**  My
  `s[:i] + new + s[j:]` rewrite of a `mint.ts` entry ate a TABLE BOUNDARY — the `};` plus the next
  table's declaration — silently merging two `Record`s of different value types.  Nothing in the
  text looked wrong; `tsc` reported `Type 'never[]' is not assignable to type 'string'`.
  ⇒ recovered the removed lines from `git diff` rather than retyping them.
- **GATES:** see the commit.  ⛔ **ENGINE SOURCE MOVED** (`engine/run.rs`'s draw skip) ⇒ wasm rebuilt
  + `WASM-PROVENANCE.json` regenerated in the SAME commit.  ★ The ~93-min backstop is NOT owed, as a
  property of the surface: the skip is a BOOLEAN GUARD on a draw phase that only fires when
  `resume_mode2` is present, which no backstop case supplies, and it adds no float operation.

### ⛔⛔ `--summed-out-msa × --replica` — FOUR NATIVE DEFECTS FIXED, AND THE FIFTH BLOCKER IS A REFERENCE DEFECT (2026-12-27)
The `--mixdom` template applied one owner over.  All four native defects reproduce and are fixed;
what survives is **measured in the REFERENCE**, so both compositions stay refused and the reason is
replaced rather than the refusal deleted.  **GitHub issue #76**; port-debt **I-19**.
- **★ THE FOUR, each the `--mixdom` defect one owner over** — and the first three have nothing to do
  with tempering, which is why they are kept even though the composition stays refused:
```text
  1 POST-RESTORE RE-SCORE absent  ⇒ a RungCarry block fell through to the shared
    `recompute_cur_ll()` = base TKF92 on the decoupled q/pi (summed-out is not a `SubOwnerRef` tag).
  2 OVERLAY RE-DRAWN at every `EngineState::new` ⇒ draws the reference does not consume: it SKIPS
    `sampleInitial` for a slot already in `resumeExtra`, and `withAncestralSeqs` declares
    `ancestral.sequences` in its `stateSchema` (`ts/ancestral-target.ts:196`).
  3 SWAP ENERGIES were base fold + base indel, where the reference's own registration
    (`['substitution-felsenstein', seqOverride] + ['indel-pairhmm', () => 0]`) makes them `ell`, 0.
  4 THE TARGET WAS SCORED UNTEMPERED — a both-factor owner is not a `SubFactor` arm, so the
    2026-12-25 owner-arm tempering fix never reached it.  Cold-correct, a DIFFERENT LAW on a hot rung.
```
  ✔ With all four: byte-identical on the TRACE *and* `-o` at `--hot-temp 1.0` (every rung at
  `T = 1`) and on THREE of the FIVE tempered cuts.  ⚠ **Not "four of six"** — one of the six cuts
  IS the untempered `--hot-temp 1.0` one, and counting it as tempered would overstate the tempered
  evidence by a cut.  Separation at `-n 40 --hot-temp 1.0` went from
  **41.05 nats at row 11** to byte-identical.
- **⛔⛔ THE RESIDUAL IS THE REFERENCE'S, AND IT IS NOT A ROUNDING QUESTION: `log q(a|x,y) = +103.80`,
  a log-CONDITIONAL above zero.**  `TKF92JointPairHMM` tempers its substitution EMISSIONS by `T_sub`
  (`ts/tkf.ts:1264-1276`) ⇒ the auxiliary's NUMERATOR is tempered; `withAncestralSeqs`'s `cacheFor(p)`
  is keyed on **`params.sub` object IDENTITY** and `AlignmentAuxiliaryForwardCache` stores the
  `params` it was built with ⇒ ONE cache, built by the first (untempered) evaluation, serves every
  rung and the DENOMINATOR is never tempered.  ✔ MEASURED by instrumenting the reference at
  `--rungs 3 --hot-temp 4`: **ONE** cache build at `tSub=undefined`, then 44 evals at `tSub=2` and
  40 at `tSub=4`, reporting `+89.66` / `+103.80` against `+1.4e-14` / `−0.0038` from a normaliser
  recomputed with the LIVE params.  The reference's own doc says the value is *"normalized over
  alignments"* (`ts/alignment-auxiliary.ts:216`).
- **★ THE DECISIVE ISOLATION WAS `--beta-power`, NOT `--replica`.**  β enters as `T_sub = 1/β` on
  both tiers, so a SINGLE CHAIN reaches the same defect with no swap machinery: at `--beta-power 0.5`
  the reference's `seq` half is CONSTANT (`-198.58575408715035`) while `aux` moves `+2.8e-14 → +60.22`,
  and at `0.25` the reference prints a **POSITIVE final log-likelihood (+9.4674)**.  ⇒ that half is
  also REFUSED now — a NEW NARROWING of a composition both tiers RAN, taken on the ground that the
  reference's answer is not a probability (the #72 disposition).  ⚠ **The CONTROL is what makes it
  summed-out-specific rather than a `--beta-power` problem:** `--beta-power 0.5` is byte-identical
  cross-tier for base TKF92, `--gtr` and `--sample-indel`.  ⚠ `marginal-likelihood` is UNAFFECTED —
  it does not expose `--summed-out-msa`.
- **★★ THE CARRY BIT AND THE REFUSAL ARE NOW SEPARATE FACTS, and that is the design point.**
  `carried_across_replica_blocks` moves `false → true` (the overlay really does ride
  `RungCarry.extra` now), and the refusal lives in its OWN arm in `commands/mcmc.rs` AHEAD of the
  generic carry check.  ⛔ Leaving the bit `false` would have kept a user-facing message asserting
  *"its latent state is not carried across an inter-swap block boundary"* — a fact this increment
  made FALSE, i.e. the Pattern-8 shape this estate keeps paying for.  The SNAPSHOT bit stays `false`:
  the reference writes an UNRESUMABLE checkpoint here (issue #69).
- **⚠ MY OWN A/B REPORTED A FALSE DIFFERENCE — the invalid-probe trap, again.**  The `mixfrag` cell
  passed `--mixfrag <a path that does not exist>`; both binaries exited 1, wrote NO files, and
  `cmp -s` on two MISSING files returns non-zero — indistinguishable from a real divergence.  ✔ Re-run
  with a valid argv: byte-identical, as is `--sample-mixfrag`.  ⇒ the harness now asserts both sides
  wrote a NON-EMPTY file before comparing and reports `BAD-CONFIG` otherwise.
- **⚠ AND A MEASUREMENT THAT NARROWS THE 2026-12-25 ARTIFACT-HASH CLAIM, recorded rather than
  smoothed over.**  That landmark says *"a PLAIN `//` LINE COMMENT in a production file MOVES THE
  WASM ARTIFACT TOO"*, measured in `move_classes.rs` with a no-change-rebuild control.  ✔ MEASURED
  here, twice: two successful `build:wasm` runs either side of comment-only edits to `engine/run.rs`,
  `engine/summed_out.rs` (a `///` doc comment) and `engine/move_classes.rs` produced the
  **BYTE-IDENTICAL** `6d2fa72d989ac2c2…`.  ⇒ a comment edit *can* move the hash and *need not*;
  which it does is not predictable from the diff.  ⛔ **The RULE is unchanged and is the safe one:
  any edit to a production file under `rust/src/` owes a rebuild.**  What this forbids is the
  INVERSE inference — *"the hash did not move, so the rebuild was unnecessary"* — because the hash
  is not a reliable detector of whether source reached the artifact.  The behaviour claim is carried
  by the FROZEN trajectory digests either way.
- **⬜ STILL OWED, NAMED rather than implied:** even a FIXED reference would temper the auxiliary's
  EMISSIONS, and `summed_out_aux_total` builds its pair HMM at `T = 1`.  A real port gap — simply
  not measurable while the reference's own value is ill-formed, which is why it is recorded as
  port-debt **I-19**'s tail rather than guessed at here.
- **⛔⛔ AND A NEW INSTRUMENT HAZARD, MEASURED HERE: `write-provenance.mjs` STAMPS A STALE
  ARTIFACT WHEN THE WASM BUILD FAILED.**  ✔ Observed: `npm run build:wasm` exited **1** (the escape
  trap below) and the very next `node scripts/wasm-tier/write-provenance.mjs` exited **0**, recording
  the CURRENT git sha against the PREVIOUS artifact — i.e. a provenance file asserting that the
  committed source built this `.wasm`, which is exactly the question it exists to answer and exactly
  the fact it would then have got wrong.  ⚠ `test:wasm-tier` CANNOT see it: that gate compares the
  artifact ON DISK to its own record, and both sides had just been made consistent.  ⇒ chain the two
  commands with `&&`, never `;`, and READ the build's exit code — the
  [[a-silent-gate-is-not-a-passing-gate]] class, one tool along.  ⬜ A one-line staleness guard in
  `write-provenance.mjs` (refuse when the artifact is older than the newest `rust/src` file) is
  NAMED, not taken here: it changes a tool every gate depends on and deserves its own measurement.
- **⚠ AND THE `\uXXXX` ESCAPE TRAP, THREE times in one increment** — Rust needs `\u{XXXX}`, and
  `cargo build` does not compile `#[cfg(test)]`.  ✔ `cargo check --tests` caught the first two —
  and MISSED the third, because I edited `residents.rs` and did not re-run it; what caught that one
  was the WASM build failing.  ⇒ the cheap closing move is a GREP over every changed file for a
  bare `\uXXXX`, which is now what this increment ran before its final build.
- **★ FIVE GUARDS FIRED ON THEIR OWN AND EACH NAMED ITS VALUE**, which is them working: the
  both-factor tempering census (it read `summed_out_ell`, which does NOT temper, against an owner
  that had just become replica-carried — exactly the implication it exists to enforce), the
  uncarried-owner predicate row, the D-9 deferral census (`commands/mcmc.rs` 40 → 41), and BOTH
  refusal censuses.  ⛔ One of my two new register rows was a DUPLICATE and the census said so: the
  `--replica × --summed-out-msa` refusal is emitted through the SHARED
  `--replica is refused for {flag}: {why}` `die()`, and the register is keyed on the FORMAT STRING,
  so the member belongs in that row's `why` rather than in a row of its own.
- **★★ TWO REFUSAL PINS WENT RED, WHICH IS THE DESIGNED SIGNAL, and both were RE-BASELINED STRICTLY
  STRONGER rather than loosened.**  `native-cli-replica-model-coverage` and
  `native-cli-latent-state-refusals` each asserted the RETIRED reason (*"not carried across an
  inter-swap block boundary"*) for this member.  ⇒ both tables gained a per-row `needle` **and** a
  `retired` field, so each row now pins its OWN reason AND requires the one it must no longer give
  to be ABSENT.  ⛔ That second half is the strengthening: a shared needle cannot report a refusal
  whose REASON moved, which is exactly the event here, and `--summed-out-msa`'s reason has now moved
  once.  ⚠ The rule is this file's own and was paid for again: *a commit that rewords or lifts a
  refusal owes the tier that pins it.*
- **★ AND A THIRD STALE REASON, in `SNAPSHOT_REFUSED`, where BOTH halves had become false.**  It read
  *"has no `resume_*` field and no restore block; ⚠ it ALSO has a construction-time rng draw with no
  skip-on-resume guard"* — this increment built the restore (the generic slot channel + a
  post-restore re-score) and the guard (`resume_anc`).  Replaced with the reason that IS true: the
  reference writes an UNRESUMABLE checkpoint here (issue #69), so lifting would make the native a
  superset with no cross-tier gate, and the native is already the better tier because it refuses
  BEFORE writing anything.
- **⚠ AND THE FUNDED COUNT GOES **UP**, which is the honest direction and worth saying plainly:
  `port` **17 → 18**, because the `--beta-power` refusal is a NEW narrowing of a composition both
  tiers RAN and its class has to be `C::Port` — that class's disposition is *"the reference RUNS it
  and the native refuses"*, which is exactly the situation.  ⛔ My first draft classed it
  `MirroredRefusal`, which asserts *"the reference refuses this too"* — **false**, and a false
  disposition is the one thing a register reader cannot check.  Same class, same shape, as
  `marginal-likelihood --bmtr-defer-pendant` (#72).  The `--replica` member needs no row of its own:
  it is emitted through the SHARED `--replica is refused for {flag}: {why}` `die()`, and the register
  is keyed on the FORMAT STRING, so it belongs in that row's `why`.
- **GATES:** cargo **1022 passed / 0 failed / 73 ignored across 32 binaries** · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy seam-gates 0 · typecheck 0 · a **22-config
  byte-neutrality A/B** against the pre-change HEAD binary (`-o`, the full `--trace --thinning 1`,
  stdout, stderr AND the exit code) **PASS=22 FAIL=0** — every reachable configuration is unmoved,
  because the one thing the tempering fix changes is now refused.  ⛔ **ENGINE SOURCE MOVED** ⇒ wasm
  rebuilt + `WASM-PROVENANCE.json` regenerated in the SAME commit, `test:wasm-tier` reproducing
  **4 of 4** FROZEN trajectory digests.  ★ The ~93-min backstop is NOT owed, as a property of the
  surface rather than a skipped step: `temper_logsub(x, 1.0)` is an early-return identity adding no
  float operation on any path, and the 22-config A/B measures that directly.

### ⛔⛔ `--replica × --mixdom` LIFTED — the row's CANDIDATE MECHANISM was RIGHT and named ONE of FOUR defects (2026-12-27)
The last `--replica` model-coverage member with a named mechanism (port-debt **I-17**).  Its recorded
signature reproduced EXACTLY — the trace separates at **iteration 11**, the first past the first swap
block, with tree height / total tree length / alignment length **IDENTICAL** and `logL` off by
**0.830894 nats** — and the candidate it named was the FIRST of four, each hidden behind the one
before it.  **The `--replica` row now has ONE member left: `--time-tree`.**
- **⛔⛔ THE FOUR, in the order they became visible.**
```text
  1 POST-RESTORE RE-SCORE gated on the BESPOKE `resume_mixdom` channel ⇒ a RungCarry block fell
    through to the shared `recompute_cur_ll()` = base TKF92 on the DECOUPLED q/pi.  ⇒ the 0.830894.
  2 SUPPLIED-ψ PRE-INSTALL gated the same way ⇒ `EngineState::new` burned a variable number of
    SamplePaths draws seeding a ψ the restore then replaced.  With (1) fixed the separation MOVED
    to iteration 13 — a re-phased move stream, not a wrong value.
  3 SWAP ENERGIES were the base fold + base indel, where the reference routes the swap's untempered
    components THROUGH MixDom's own overrides ⇒ logSub IS the ordered logZ, logIndel is EXACTLY 0.
  4 THE TARGET WAS SCORED UNTEMPERED at every accept site — MixDom is not a `SubFactor` arm, so the
    2026-12-25 "the nine owner arms now temper" fix never reached it.
```
- **★ (1) AND (2) ARE ONE SHAPE: A GATE THAT NAMES A CHANNEL INSTEAD OF AN EVENT.**  MixDom's state
  has THREE restore channels — the bespoke `resume_mixdom` (`--resume` + the coupled `--families`
  driver) and the GENERIC `resume_extra`/`resume_adapt` pair (`RungCarry`, which carries every
  declared resident) — and both gates named only the first.  ⇒ both conditions are now the UNION
  (*"a restore happened"*), so a fourth channel inherits the behaviour instead of having to remember
  it.  ⚠ Both were LATENT at HEAD: `--resume` sets `resume_mixdom` too, so the bespoke branch won.
- **⛔⛔ (3) IS INVISIBLE TO THE PER-ITERATION TRACE, which is the reusable half.**  A differing swap
  decision at the LAST block boundary moves only `-o`, so the symptom was a cold trace
  **byte-identical to the reference** beside a final history whose branch lengths were another
  rung's.  ★ The tell was ARITHMETIC, not a comparison: the trace's own last-row
  `total_tree_length` (4.5619058580775) did not match the `-o` tree's (4.3665), while two CONTROLS
  (`--sample-cat`, bare `--replica`) matched exactly.  *When a run's two output layers disagree with
  EACH OTHER, the defect is downstream of the chain.*
- **★ A CONTROL SEPARATED (4) FROM THE REST BEFORE IT WAS BUILT.**  At `--hot-temp 1.0` — every rung
  at `T = 1`, so no tempering anywhere — the tiers were ALREADY byte-identical on BOTH layers with
  swaps at **100 %/100 %**.  That identified tempering as the sole remainder rather than leaving a
  fourth hypothesis to chase.  ✔ The reference's shape is read off its own registration, not
  inferred: `ts/substmodels/mixdom.ts` registers the ordered forward as a
  `'substitution-felsenstein'` override with `'indel-pairhmm'` overridden to a constant 0, and
  `ts/mcmc.ts:1148` applies `temperSubLogL(invT_sub, subOverride(…))` to an override's RESULT exactly
  as to Felsenstein's ⇒ the reference's MixDom target **is** `orderedLogZ / T_sub`.
- **⛔ (4) SPLIT ONE EVAL INTO TWO IN THE REALIGN FOLD, and the cold rung is why it was ever one.**
  TS's kernel logHR scores the decoupled base at the RUNG's temperature while the hook's
  `baseOwnedLL` is `makeTKFLogLikelihoodComponents`, which pins all three temperatures to 1 — so the
  two coincide ONLY at `T = 1`.  The fold carried a single `base` pair for both, which is the
  cold-rung corner.  ⚠ The reference's own note (`ts/indel-ordering.ts`) records that the resulting
  cancellation is APPROXIMATE on a hot rung; the port reproduces that shape rather than improving on
  it, because the target is the reference's chain and not a better one.
- **✔ MEASURED AFTER ALL FOUR: SIX cross-tier cuts byte-identical on the TRACE *and* `-o`** —
  `--hot-temp` 1.5/2/4 × seeds 3/7/11 × n 40/80/120, `--mixdom` AND `--sample-mixdom` — with swaps
  ACCEPTED up to **100 %/75 %**, 14-40 distinct logL, and all six MixDom param arms firing and
  accepting on the reference's own table (`mixdomExchGibbs` 5/5, `mixdomKappaMainGibbs` 2/2,
  `resampleOrdering` 1/1, `mixdomFreqGibbs` 2/2, `mixdomIndelRateScale` 1/1, `mixdomNuGibbs` 1/1).
  ⛔ **THE GATE'S CUT IS `--hot-temp 1.5`, NOT THE DEFAULT LADDER**, and that is load-bearing: at the
  default (`4`) this fixture's swaps accept **0 %/0 %**, so defect (3) — whose only symptom is a
  differing swap decision — is UNREACHABLE there.  *A ladder that never swaps cannot test a swap.*
- **✔ BYTE-NEUTRAL, MEASURED NOT ARGUED: 21 of 21 configurations** identical to the pre-change binary
  on `-o`, the full `--trace --thinning 1`, stdout, stderr AND the exit code (base · gtr · +Γ4 · +I ·
  sample-indel · cat · raser · raser-persite · partition · mixfrag · electric-monk · summed-out ·
  bl-prior · time-tree · mixdom · sample-mixdom · cmixture · tkfdp · replica × {base, cat, raser}),
  plus **three `--checkpoint`/`--resume` cycles identical including the CHECKPOINT BYTES** and the
  coupled **`--families --sample-mixdom`** driver identical on every family's output.
  `temper_logsub` early-returns at `t_sub == 1.0`, and the only route to a non-1 `t_sub` for this
  owner was a hot `--replica` rung — so the neutrality is structural as well as measured.
- **★★ AND A CENSUS HOLE CLOSED WITH IT — the one that let (4) ship.**
  `sub_tempering_reachability` enumerates `SubFactor` ARMS, so it was GREEN throughout: MixDom has no
  arm for it to read.  NEW
  `every_both_factor_owner_target_either_temperS_or_is_kept_out_of_replica` covers the BOTH-FACTOR
  owners, with its POPULATION **derived** from the `composes_with_trait == false` bit the trait
  census already pins (that bit means exactly *"this owner's carried target is not an
  `engine_likelihood` call"*), compared to the declared mapping as a SET in both directions, and the
  tempering status read from the target function's own **BRACE-MATCHED body** — never a line window,
  the hazard this estate has paid for twice.  ✔ PROVEN TO BITE, naming the owner and its target.
- **★ AND THE `IndelFactor` GUARD WAS WIDENED WITH A DERIVATION, NOT AN EXEMPTION.**
  `engine_likelihood_sites_read_the_resident_indel_factor` fired on the fold's new untempered base
  — correctly, since `&indel_u` is not one of its permitted spellings.  ⛔ Adding the spelling alone
  would hand a future author a four-character way to smuggle an `IndelFactor::Rates { .. }` literal
  past the guard, so the name is PINNED to its derivation: every `let indel_u` in the scanned
  producers must read `indel_factor.untempered()`.
- **★★ THE DECLARED-NARROWING GOLDEN CELL WAS RE-POINTED FOR THE SECOND TIME IN ONE DAY, AND THAT IS
  THE DESIGN WORKING.**  `mcmc/narrow-replica-mixdom` failed at its `exit-code` layer exactly as its
  own committed note predicted (*"when the mixdom carry is ported the exit code moves to 0 … it must
  then be RE-POINTED to a surviving member or, if none survives, re-minted as a parity cell"*).  It
  asked `--sample-raser-persite` until that owner lifted, then `--mixdom`, and is now
  **`mcmc/narrow-replica-time-tree`** — the SOLE survivor at that date.  ⚠ STALE within a day: `--time-tree` lifted 2026-12-27 and the cell is now **`mcmc/narrow-replica-masco-adapt-interval`**, pinning a measured BOUNDARY rather than a model.  ⛔ Its needle moved with it, from *"not
  carried across an inter-swap block boundary"* to **`Mode-1 only`**: the two conjuncts of the SAME
  guard carry different reasons, and this cell has now been re-pointed BETWEEN them, so pinning the
  reason rather than the exit code is load-bearing here specifically.  ✔ MEASURED first that the
  reference RUNS `--replica --time-tree` at exit 0, so the narrowing is real rather than inherited.
  The re-point travelled to all five places that name the cell (`INDEX.json`, `golden_mcmc.rs`'s
  regen control, `scripts/golden/mint.ts`'s four per-cell tables, and this file).
- **GATES:** cargo **1022 passed / 0 failed / 73 ignored across 32 binaries** (1021 + the new
  both-factor census, the arithmetic even) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved** after the re-point · both clippy seam-gates 0 · typecheck 0 · the 21-config +
  3-resume-cycle + families byte-neutrality A/B above · `engine-logsub-parity -t "MixDom"` **31/31**
  (the families this change can reach; the full ~93-min backstop is NOT owed, as a property of the
  surface rather than a skipped step — `temper_logsub(x, 1.0)` is an early-return identity adding no
  float operation on any path the backstop takes, which the 21-config A/B measures directly).
  ⛔ **ENGINE SOURCE MOVED** ⇒ wasm rebuilt + `WASM-PROVENANCE.json` regenerated in the SAME commit,
  `test:wasm-tier` reproducing **4 of 4** FROZEN trajectory digests.

### ★★ THE RESUME ROW IS NOT A PORT GAP AT ALL — `port` 18 → 17, and the two members fail on DIFFERENT LEGS (2026-12-26)
With `--sample-mixfrag` ported, the resume row's four survivors were re-measured against the
reference.  **NONE is a capability the reference has** ⇒ re-classed **`C::Port` →
`C::MirroredRefusal`**, `port` **18 → 17**, `mirrored-refusal` **37 → 38**.
- **✔ MEASURED, and the four split TWO ways rather than one:**
```text
  --masco / --bdmm / --seir-phydyn   reference REFUSES UP FRONT at --checkpoint, by name
                                     ("--checkpoint / --resume does not yet support --time-tree")
  --summed-out-msa                   reference ACCEPTS --checkpoint, exits 0, WRITES a snapshot,
                                     then DIES on --resume: "unknown StateSlot kind: 'AncestralSeqs'"
```
- **⛔⛔ AND MY FIRST MIRROR CELL TESTED THE WRONG LEG — which is the finding.**  It probed
  `--checkpoint` for all four and went RED on `--summed-out-msa`, because the reference **exits 0**
  there.  ★ Read carelessly that looks like *"not a mirror after all, re-class it back"*; measured
  properly it is the **`--weight-timevalid-slide` shape**: BOTH tiers fail and **the NATIVE IS THE
  BETTER ONE**, because it refuses BEFORE writing anything where the reference leaves an unresumable
  file behind and a user who believes they have a resumable run (GitHub issue **#69**).  ⇒ the cell
  is per-member on which LEG it probes, and the register records the two dispositions separately
  rather than calling four members one thing.
- **★ The mirror claim is asserted against the REFERENCE's own sentence, never inferred from the
  native message** — the row-14 discipline.  Two non-zero exits are not evidence of a mirror: on this
  fixture a dated owner can fail for its own precondition.  And the shared `die()` now SAYS the
  reference refuses it too, so a reader is not sent to work measured not to exist.
- **★ THE D-9 DEFERRAL CENSUS FIRED ON ITS OWN, twice, and the second catch was a USER-FACING
  STRING.**  `STATED_TOTAL` **109 → 107**: the lifted replica refusal (`commands/mcmc.rs` 41 → 40)
  and — the one worth recording — `--checkpoint`'s **`--help` text** (`args.rs` 11 → 10), which still
  told users that *"--partition / C-mixture / MixFrag / trait / electric-monk chains are refused"*
  after every one of them had been lifted.  ⛔ A stale refusal in `--help` is worse than one in a
  comment: it is the tier a user reads INSTEAD of trying the flag, so it suppresses a shipped
  capability at the point of use.  ⚠ The census caught it only because the sentence happened to
  carry the `DEFERRED-BY-NAME` marker — a stale help string without one would still be invisible.
- **GATES:** cargo **1021 passed / 0 failed / 73 ignored across 32 binaries** ·
  `native-cli-resume-model-coverage` **20/20** (the 4 refusal cells + their 4 new reference-leg
  twins) · `native-cli-resume` + `native-cli-latent-state-refusals` **22/22** · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy seam-gates 0 · typecheck 0.  ⛔ **`[[bin]]`-only**
  plus one `#[cfg(test)]` census literal ⇒ no wasm rebuild and no backstop are owed.

### ★★ ONE RESIDENT CLOSED TWO REFUSALS — `--replica × --sample-mixfrag` LIFTED AS A SIDE EFFECT (2026-12-26)
Measured immediately after the MixFrag resident landed, because the two carries share a channel.
**`--replica` is now refused for TWO members** (`--mixdom`, `--time-tree`), down from twelve this
morning.
- **★ THE MECHANISM IS THE POINT, NOT LUCK: `RungCarry.extra` and `Snapshot.extra` are the SAME
  `capture_sampled_slots()` channel.**  So the ONE missing piece — MixFrag having no checkpoint
  resident at all — was the ONE blocker for BOTH carries, and the replica refusal closed with no
  replica-side work.  Its text said so without anyone acting on it: *"has no RESIDENT, so it is
  absent from `RungCarry.extra` and resets at every swap-block boundary"*.  ⇒ when a resident lands,
  **re-measure every refusal whose stated reason is "no resident"**, not just the one being worked.
- **✔ MEASURED at `--rungs 3 --swap-interval 10 -n 200` (20 swap blocks): byte-identical to the
  reference on the per-iteration TRACE *and* `-o`.**
- **⛔⛔ THE CUT IS `-n 200`, NOT THE SUITE'S USUAL 40, AND THE ACCEPTANCE TABLE IS WHY.**  ✔ At 40
  the run IS byte-identical — but only `mixfragExtSlide` proposes (1/2) and the WEIGHT slide never
  fires, so the weight half of the latent never leaves its start value and *"silently reset at every
  swap boundary"* is a **NO-OP for it**.  At 200 BOTH slides fire and accept (**ext 5/6, weight
  7/7**) and swaps run at **30 %** rather than saturating, so a REJECTED swap is reachable too.
  ★ Third time in one day that a byte-identical green had to be re-cut before it meant anything —
  after `--branch-omega`'s move WEIGHT and `--sample-mixfrag`'s resume CUT POINT.
- **⚠ AND A USER-FACING `--help` STRING WAS ASSERTING A FALSE FACT.**  `--checkpoint`'s help ended
  *"--partition / C-mixture / MixFrag / trait / electric-monk chains are refused (I3b,
  DEFERRED-BY-NAME)"* — every one of those was lifted on 2026-12-19/26.  Corrected to name what is
  still refused (`--summed-out-msa` + the structured dated tree priors).  ★ A stale refusal in a
  `--help` string is worse than one in a comment: it is the tier a user reads instead of trying.
- **GATES:** cargo **1021 passed / 0 failed / 73 ignored** · `native-cli-replica-model-coverage` +
  `native-cli-latent-state-refusals` + `native-cli-flag-surface` **50/50** · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy seam-gates 0 · typecheck 0.  ⛔ **`[[bin]]`-only**
  (`commands/mcmc.rs`, `args.rs`, plus `refusals.rs` which is a `#[cfg(test)] mod`) ⇒ no wasm rebuild
  and no backstop are owed — a property of the change surface, not a skipped step.  ✔ The probe
  source was restored **byte-exact** (`sha256sum -c` OK) and rebuilt before any gate ran.

### ★★ MIXFRAG GETS A CHECKPOINT RESIDENT — the last resume gap, and it was STRUCTURAL not arithmetic (2026-12-26)
The one item row 16 left owed, sized S with the recipe written out.  `--sample-mixfrag --resume` now
reproduces a straight run BYTE-IDENTICALLY at the cut that was MEASURED to differ.
- **⛔⛔ THE GAP WAS THAT THERE WAS NOTHING TO NAME.**  `declare_checkpoint_residents!` names
  **FIELDS**, and MixFrag's state lived as **FOUR loose `EngineState` fields** (`mixfrag` /
  `mixfrag_sample` / `mixfrag_sigma` / `mixfrag_window`).  With no resident struct there was nowhere
  to hang a `SampledSlots` impl ⇒ `capture_sampled_slots()` carried NOTHING for MixFrag ⇒ the restore
  never fired ⇒ a resume restarted the mixture from the start value while the rng stream continued.
  ★ So the fix is a CONSOLIDATION, not a serialisation: `MixFragResident { sampled, adapt, cfg }`.
- **⛔ THE SLOT IS DECLARED ONLY WHEN THE MIXTURE IS SAMPLED, and that is the reference's own shape
  rather than a convenience.**  `mixfragSamplingTarget` owns `mixfrag.mixture`; the FIXED
  `mixfragIndelTarget` (`--mixfrag`) registers NO slot.  A fixed mixture is CONFIGURATION rebuilt
  from argv, and adopting it from a checkpoint would let a checkpoint silently override the user's
  flags — the `gtr.normalize` distinction I7c drew, applied to an indel owner.  The packing is the
  reference's own `mixtureToSlot`: `[r_1..r_F, w_1..w_F]`, length 2F.
- **✔ MEASURED at the cut row 16 recorded as DIFFERING:** straight-400 vs 150+250 is **byte-identical
  on `-o` AND on the whole checkpoint**, and it is non-vacuous in the way that matters — BOTH halves
  of the latent moved (exts `0.05 → 0.059`, weights `0.35 → 0.580`) and the `adapt` group carries a
  genuinely ADAPTED σ (`0.409` against the `0.3` init) with live windows `[(17,13),(10,10)]`.
- **✔ BYTE-NEUTRAL, MEASURED NOT ARGUED: 8 of 8 configurations** identical to the pre-change binary on
  `-o` AND the full `--trace --thinning 1` (base · gtr · +Γ4 · sample-indel · cat · electric-monk ·
  **mixfrag FIXED** · **mixfrag SAMPLED**).  A four-field consolidation reaching `run_move`'s
  destructure, both slide arms and the σ-adapt is exactly where "structural" deserves measuring.
- **⛔⛔ THIRD RECORDED INSTANCE OF THE I7a TRAP, and it cost a full census round.**  The resident was
  first appended beside its `impl_resident_state!` siblings at line 2509 — **BELOW** the file's first
  column-0 `#[cfg(test)]` at 2383.  It compiled and ran correctly, so the chain was right and the
  resume worked, while **every source census was blind to it**: three guards failed at once reporting
  the resident as not implementing `SampledSlots` and as "no longer carrying a `sampled` group".
  ⇒ fixed by correct PLACEMENT (above the cut, with the reason written at the site), never a smarter
  predicate — the I7a remediation, applied again.
- **★ THREE MORE GUARDS FIRED ON THEIR OWN AND EACH NAMED ITS VALUE**, which is them working: the
  unowned-slot literal **31 → 30** (`mixfrag.mixture` adopted — the arithmetic even);
  `every_resident_separates_sampler_state_from_adaptation_state` demanded a DECLARED reason for the
  missing `prior` group (MixFrag's one hyperparameter, α₀, is the sampling term's `weightConc` in the
  reference, so it lives in `cfg.sample.weight_conc`; a one-field `prior` group would put the same
  number in two places); and `SHAPE_EXCEPTIONS`' `MixFragSampleCfg` entry went STALE — ★ its own text
  had DESCRIBED the defect (*"spread across FOUR `EngineState` fields … bare arrays, the same shape
  as `guarded_log_sigma`"*) without anything acting on it.
- **★★ AND A REFUSAL PIN WENT RED FOR THE SECOND TIME IN ONE DAY, in the cell whose own comment had
  warned about exactly that.**  `native-cli-resume`'s clean-error contract needs a GENUINELY-deferred
  family, and its comment already read *"the set keeps shrinking"* — it had been re-pointed AT
  `--sample-mixfrag` that morning when `--mixfrag`/`--trait-ctmc`/`--electric-monk` lifted, and this
  increment lifted the member it had just been pointed at.  ⛔ RE-BASELINED STRICTLY STRONGER: it now
  names `--summed-out-msa` (the one survivor reachable from that suite's base config — the other
  three are structured DATED priors needing `--dates` + a deme map), pins that member's OWN measured
  reason rather than the generic `deferred-by-name`, and ADDITIONALLY requires both mixfrag forms to
  RUN with the snapshot's `extra` carrying `mixfrag.mixture` as a `RealArray` whose weights sum to 1.
  ⚠ A bare exit-0 check would pass against a binary that accepted `--checkpoint` and wrote a snapshot
  carrying nothing for MixFrag — which is precisely what it did until this increment.
- **⚠ A JEST GOTCHA WORTH KEEPING:** `toHaveProperty('mixfrag.mixture')` reads the dot as a PATH
  separator, so it looks for `extra.mixfrag.mixture` and FAILS on a slot that is present.  The key
  genuinely contains a dot — every reference slot name does — so these assertions must use
  `Object.keys(...)` or the array form.
- **GATES:** cargo **1021 passed / 0 failed / 73 ignored across 32 binaries** · the 14
  `native-cli-resume*` / mixfrag / latent-state suites **83/83** · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy seam-gates 0 · typecheck 0 · the 8-config
  byte-neutrality A/B above.  ⛔ **ENGINE SOURCE MOVED** ⇒ wasm rebuilt + `WASM-PROVENANCE.json`
  regenerated in the SAME commit, `test:wasm-tier` reproducing **4 of 4** FROZEN trajectory digests.
  ★ The ~93-min backstop is NOT owed, as a property of the change surface: the consolidation moves
  fields and adds a slot codec, changing no float operation on any path — which the 8-config A/B and
  the four frozen digests measure directly.

### ★★ `--sample-tkfdp × --replica` LIFTED — the cost figure was the wrong CONFIGURATION (2026-12-26)
The twelfth and last member of the `--replica` model-coverage row, and the only one that had been
kept on **COST rather than on evidence**: *"UNMEASURED — kept on COST (the 742 s / `--rungs 4`
class)"*.  ✔ Re-measured, it lifts.
- **✔ MEASURED at `--rungs 3 --swap-interval 10 -n 40` (FOUR swap blocks), `lg-c10.json`:** the two
  tiers are **BYTE-IDENTICAL on the per-iteration TRACE *and* `-o`**, and the reference takes
  **233 s**, not 742.  ★ The 742 s is a `--rungs 4` number — the cost objection named the wrong
  CONFIGURATION, not the wrong order of magnitude, and one rung was the whole difference.
- **⛔ STRONGLY NON-VACUOUS, which is the half the eleven sibling lifts had to be re-run to get:**
  swap acceptance **0↔1 100 %, 1↔2 75 %** (so hot history genuinely reaches the cold rung) and the
  owner's OWN movers accepted — `cluster.reassignColumns` **4/4** and `cluster.pottsSlide` **4/4** —
  with 26 distinct logL over 40 iterations.
- **⛔⛔ A CHEAPER CUT WAS MEASURED AND REJECTED, and that is the reusable half.**  At
  `-n 20 --swap-interval 5` the run is byte-identical too and **three times cheaper** (TS 38.8 s).
  ✔ But the reference's acceptance table there shows `cluster.pottsSlide 1/2` and **NO
  `cluster.reassignColumns` row at all** — the reference omits a move with zero proposals.  The
  TKF-DP latent is BOTH the Potts matrix AND the column partition, and **a partition that never
  moves from its seed makes "silently reset to seed" a NO-OP** — precisely the `--branch-omega`
  vacuity trap this file recorded one increment earlier, one owner over.  ⇒ the gate pays the extra
  ~6 minutes to exercise the whole latent.  ⚠ Raising `--weight-tkfdp-reassign`/
  `--tkfdp-reassign-subsample` to force it at the short cut was tried and is NOT a cheap cut: it
  made both tiers dramatically slower (the probe exceeded a 600 s budget).
- **★ It is ALSO the first cross-tier evidence that `SubFactor::TkfDp` tempers correctly at
  `temperature_sub != 1`.**  That arm gained `temper_logsub` on 2026-12-25 and shipped byte-neutral
  with NO replica evidence — precisely because this owner was the one its reachability guard
  fenced.  The fence is now gone and the invariant holds because the ARM tempers.
- **★ TWO GUARDS FIRED ON THEIR OWN AND WERE RE-BASELINED, never loosened.**
  `move_classes::uncarried_owner_predicates_follow_the_rows` used tkfdp as its
  SNAPSHOT-but-not-REPLICA witness; it now asserts BOTH carries and keeps the CONFIG→presence half
  (a `tkfdp_json` config must be SEEN as the tkfdp owner at all), which is the half the hand lists
  it replaced used to get wrong.  And `native-cli-latent-state-refusals`' `carryCases` row flipped
  `replica: 'refused' → 'runs'`.
- **⚠ THREE MEMBERS SURVIVED AT THE TIME** (`--sample-mixfrag`, `--mixdom`, `--summed-out-msa`, plus
  `--time-tree`), each on its own MEASURED reason.  ⚠ **STALE within the day**: `--sample-mixfrag`
  lifted with the MixFrag resident and `--mixdom` lifted with the four-defect fix (both landmarks
  above), leaving `--summed-out-msa` and `--time-tree`.
- **GATES:** cargo **1021 passed / 0 failed / 73 ignored across 32 binaries** · the new parity cell
  + `native-cli-latent-state-refusals` green · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved** · both clippy seam-gates 0 · typecheck 0.  ⛔ **ENGINE SOURCE MOVED**
  (`engine/move_classes.rs` — the capability table is production data) ⇒ wasm rebuilt +
  `WASM-PROVENANCE.json` regenerated in the SAME commit, `test:wasm-tier` reproducing **4 of 4**
  FROZEN trajectory digests.  ★ The ~93-min backstop is NOT owed, as a property of the surface: the
  engine diff is ONE declarative `bool` field plus doc comments, and no float operation changed —
  which the four frozen digests measure directly.

### ⛔⛔ THE FULL `native-cli` TIER WAS RED AT HEAD — 11 TESTS, 6 SUITES, ONE CLASS, AND THE TIER HAD GROWN 86 → 122 (2026-12-26)
Three stale refusal pins turned up in one session while burning down W6.B rows, so the whole tier was
run rather than guessed at.  ✔ **FULLY MEASURED: 122 suites / 1284 tests / 4232 s (70.5 min)** — and
**11 tests across 6 suites were FAILING AT HEAD**, every one the same class.
- **⛔⛔ THE CLASS: a refusal pin whose refusal an earlier increment deliberately RETIRED, in a commit
  that did not re-run the tier that pins it.**  Not one is a regression; every one is a capability that
  SHIPPED and a gate that still asserted its absence.  ★ That failure IS the designed signal — a
  refusal pin should go red the day its refusal is retired — but only if somebody runs it.
```text
  --leaf-annotations (variadic)                 PORTED 2026-12-24   native-cli-mcmc-manifest
  --diagnostics-json / --manifest /
  --nn-log-trajectories                         PORTED 12-23/12-25  native-cli-front-door-flags
  --gtr / --sample-indel / --time-tree
    composed with --samples                     v2 SHIPPED 12-25    native-cli-samples
  --final-target x --gtr                        PORTED 2026-12-25   native-cli-final-target
  marginal-likelihood --reattach-attach nn      RETIRED 2026-12-23  native-cli-marginal-likelihood-chain
  --bmtr-defer-pendant / --weight-cat-topology  PORTED 2026-12-20   native-cli-faithfulness-nits
```
- **★ EVERY ONE RE-BASELINED STRICTLY STRONGER, never deleted and never loosened**, and the stronger
  form is the same in each case: a lifted flag is a SINK or a LEVER, so a port that accepted it and
  did nothing (the issue-#159 silent-drop class — precisely what the original refusals existed to
  prevent) would satisfy a bare exit-0 check.  ⇒ runs-AND-WRITES-a-non-empty-file (the three
  front-door sinks), runs-AND-DIFFERS-from-the-no-flag-run (`--final-target`, `--bmtr-defer-pendant`,
  `--weight-cat-topology`), or BYTE-IDENTICAL-to-the-reference (`--samples` v2, which is the whole
  content of v2 — a v1-shaped file with no `#=GF param.<slot>` block passes exit-0 and fails here).
  `--leaf-annotations` keeps its ARITY claim as an ARRAY-shape assertion, so a single-valued port
  still fails at the two-pair arity.  `--reattach-attach nn` keeps a refusal but is re-pointed and
  additionally asserts the message does NOT say *"not ported"* — a sentence that would send a reader
  to work measured not to exist.
- **⚠ THE TIER HAD GROWN 86 → 122 SUITES since its last full measurement** (✔ `git log --diff-filter=A`:
  36 added in 8 days), so it now costs **70 min, not the 40** this file recorded — which is part of why
  nobody ran it.  The headline total moves **452 / 5131 → 495 / 5597**, all three tiers re-measured.
- **★ THE REUSABLE RULE, now paid for the seventh time in one session:** *a commit that rewords, lifts
  or retires a refusal owes the tier that pins it.*  ⛔ And the cheap partial defence is not a targeted
  `-t` run: four of these six suites have nothing to do with the flag that changed (a `--samples`
  reword broke `front-door-flags`; a `--final-target` port broke `tranche0-guards`).  What finds them
  is running the tier, and at 70 min that is a deliberate cost to budget rather than a reflex.
- **GATES:** the six repaired suites **127/127** · tier-1 **372 suites / 3288 tests** (⚠ ONE red on the
  first pass, the documented TIMING-FLAKY `smide-forward-shim` RSS-delta assertion, **15/15 on the
  uncontended re-run** — the case this file already warns about) · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · typecheck 0.  ⛔ **TEST-ONLY plus one `#[cfg(test)]` prose edit**
  (`refusals.rs`) ⇒ no wasm rebuild and no backstop are owed.

---

## ⛔ THE LANDMARK ARCHIVE LIVES IN `doc/archive/landmarks.md` — GREP IT BEFORE RE-OPENING ANYTHING

The **234 older landmarks** that used to sit here moved to **`doc/archive/landmarks.md`** on 2026-12-27.
Only the newest 12 remain above.

★★ **WHY**: this file is loaded into EVERY session AND every subagent.  It had grown to **1,463,893
chars ≈ 401k tokens**, of which **97 % was landmark archive**.  In a programme whose adversarial reviews
have twice been truncated by usage limits — losing findings both times — that was a large recurring tax
on exactly the parallel work that closes the port faster.  After the split this file is ~112k chars
≈ 31k tokens: **a 92 % reduction**, with nothing deleted.

⛔⛔ **THE ARCHIVE IS STILL LOAD-BEARING AND YOU MUST CONSULT IT.**  Its entries are the record of work
that is DONE, and this file's own standing instruction is *"do not re-open these as if open"*.  That
instruction now requires an explicit step:

```sh
grep -n "<capability or flag>" doc/archive/landmarks.md    # BEFORE treating anything as open work
```

★ Specifically, grep it when you are about to: re-open a closed investigation; act on a plan row or a
refusal `why` (this estate has measured MANY stale blockers — the landmark usually records the fix);
re-derive a measurement; or write up a finding that may already have one.

⚠ A grep that finds nothing is NOT proof the work is new — landmark titles are prose, so try the flag
name, the file name AND the symbol.  Content is byte-identical to what was here; only the location moved.
