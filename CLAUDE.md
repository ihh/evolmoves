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

## Current state (last updated 2026-12-18)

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
TypeScript never committed to.  **W5 is 75 of 114 — with 7 PERMANENT DROPS (the cap>2 dynfield
family, omitted from the port by standing owner directive) ⇒ 32 owed, and 2 of those portable
today** (W5-52 freed four at once by porting the lumping's FIXTURE-TOKEN half; W5-53/-54/-55/-56 took all four; W5-57 closed port-debt H-9, which UNBLOCKS W5-44's Measurement 1).  ⚠ Read `portableToday` (77) as *"is this row blocked?"*, NEVER as the work queue: it
counts rows already ported and the seven drops as well.  `portableAndOwed` is the queue figure, and
both are CHECKED literals.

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

The MCMC kernel is validated and all three test tiers are green — **452 suites / 5128 tests** (the SUM of the three tiers below — ✔ every one of the three FULLY MEASURED, so this total is exact rather than the ±a-few it carried while the native-cli tier's figure was inherited arithmetic), measured as three
separately-run tiers.  ⛔ **"The fast suite" is NOT `npm test`**: `package.json`'s `test` script is a bare `jest`, so a **bare
`npm test` runs EVERYTHING** — the config's `testPathIgnorePatterns` excludes only `_stat_`/`_ultrastat_`/webgpu/web/env-dependent,
NOT the ~93-min `engine-logsub-parity` backstop or the native-cli suites, and both time out under full jest parallelism (the CO-10
lesson).  ★ **USE `npm run test:tier1`** (W10-3, 2026-11-23): `jest.config.tier1.mjs` SPREADS the base config's ignore array and appends the two heavy tiers, so the twelve patterns are READ rather than retyped and the recipe below is now a DESCRIPTION of that script rather than something to type. The sibling tiers are `npm run test:native-cli` (`--runInBand`) and `npm run test:backstop`; `ts/__tests__/test-tier-partition.test.ts` asserts the three EXACTLY PARTITION the estate (364 + 73 + 1 = 438, no overlap, no gap) so neither a leak nor a silent gap can hide.  And passing `--testPathIgnorePatterns` on the CLI **REPLACES** the config list, so
that recipe must re-state all **TWELVE** config patterns (✔ counted at `jest.config.mjs:46-53`; the easily-missed one is
`ledger-dynamodb-store` — omit it and the 0-skip property breaks) plus `engine-logsub-parity native-cli-`, or it silently pulls in
the hour-long `_stat_` suite):
**(1)** the ordinary fast suite, `engine-logsub-parity` + `native-cli-*` excluded — **372 suites, 3286 tests,
ZERO SKIPS, ~4.6 min** (✔ re-measured 2026-12-18 after I7b: 372/372 suites, 3286/3286 tests, **zero
failures**, 278.6 s; +2 TESTS and +0 suites over the 372/3284 measured earlier the same day — the two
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
**(2)** `npx jest engine-logsub-parity` **alone** — **1031/1031, ~93 min** ✔ MEASURED 2026-11-27 against
the post-W6.A-9 engine, **every `maxHRΔ` exactly `0.00e+0`** — the certifying run for a shared-form change
(TS reaches this code over wasm, so had only Rust moved, these cases are what would have gone red).
+12 on 2026-11-27 = W6.A-9's two new describes: **§A5e** (6, trait × a second prior family — the fold
POSITION) and **§A5f** (6, trait × the K=1 topology movers — the reattach WEIGHT prior).
⛔ Never run it concurrently with other jest.  +7 on 2026-10-31 = the `P2 (+I) BLINDNESS REPAIR` describe,
see the +I zero-generator landmark below);
**(3)** `npx jest native-cli- --runInBand` — **78 suites** (✔ `ls ts/__tests__/native-cli-*.test.ts | wc -l`, verifiable in
seconds; 73 → 75 over the W8 flip batch, 75 → 76 on 2026-12-02 with `native-cli-clock-validation`, 76 → 77 on 2026-12-03 with `native-cli-rate-guards` (the
`--clock-sd 0` and prior-rate cross-tier refusal pins), and 77 → **78** on 2026-12-07 with `native-cli-front-door-flags` (21 tests, the W6.B S-row batch), and 78 → **79** on 2026-12-16 with `native-cli-marginal-likelihood-cross-tier` (6 tests, the port-debt I-1 cross-tier log p(D) cell) ⇒ **811** tests by ARITHMETIC over the 2026-12-07 full measurement — that suite is MEASURED at 5/5, the TOTAL is not re-measured) **/ 805 tests, 39.7 min** — ✔ **FULLY RE-MEASURED 2026-12-07** (78/78 suites, 805/805 tests, 2383 s) at the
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
Rust: **911 cargo tests** (`cargo test --release --features cli --no-fail-fast`; ✔ re-measured 2026-12-18 after I7b — UNCHANGED at 911 across 32 binaries, +1 coverage census −1 retired self-disposing declaration, the arithmetic even; +22 over the 889 recorded 2026-12-17 (4 spec-population census + 3 `kernel_accept` + 5 `taxon_names` + 2 slot-vocabulary + 4 slot/trace scrapers + 1 `manifest_role` wire pin + 2 cap-guard + 1 engine-walk superset); ⛔ use `--no-fail-fast` — a plain run ABORTS at the first failing binary and reads like a short suite; (the W12 burn-down had taken it 376 → 820, i.e. doubled the estate); ⚠ **the `--features "cli gpu"` figure is STALE AND SELF-CONTRADICTORY and was NOT re-measured here:**
it read "362" against a then-current 359, i.e. +3, while the same sentence said "the extra 14" — both
cannot be right, and the absolute is wrong now anyway since the lib count has moved.  RE-MEASURE before
quoting; ⛔ not done in this increment because a gpu build overwrites the same
`rust/target/release/evolmoves` the 73 `native-cli-*` suites spawn.  The extra cases are the five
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

### ★★★ THE ABSTRACTION-PARITY AUDIT, and Phase 1: three live divergences the port had no gate for (2026-12-18)
Owner directive: *"a pure appreciation of the TypeScript code … all the abstractions, all of the
polymorphism … write it down, and then go looking through the Rust very carefully and see if it's
implemented there"*, then *"identify all the gaps … make a plan for abstractifying the Rust. Then
execute that plan"*, with the binding rule *"there should be no sunk costs fallacy here. Just
because you spent a long time implementing things the wrong way in Rust does not let you off the
hook for doing it the right way now."*  Catalogue:
`doc/findings/typescript-abstraction-catalog-2026-12-17.md` (sections A-W, independently reviewed).
Plan + gap analysis + execution log: `doc/plans/rust-abstraction-parity.md`.
- **★★ THE BASELINE, and it is the whole finding in one line.**  ✔ MEASURED: TypeScript 126,979
  lines with ~25 interfaces-with-implementors; Rust **126,786 lines with SEVEN traits** — one of
  which is this session's own work.  `RateMatrix` has 1 Rust impl against 3 in TS.  There is **no
  Move or Operator trait at all**: the reference's 87-implementor abstraction is a **93-arm match in
  a 3,369-line `run_move`**.  ⇒ *the port expressed as DATA AND CONTROL FLOW what the original
  expressed as ABSTRACTIONS, and then grew to the same size.*
- **⛔⛔ THE FORCED ORDERING the audit found, and it is why phase 3 did not start first.**  Slot NAMES
  must be canonical BEFORE a generic checkpoint channel lands, or the format freezes the wrong
  vocabulary into every file on disk.  ✔ MEASURED: **9 of 24** Rust slot names exist nowhere in the
  reference — and the `SampledSlots` doc asserts the opposite (*"These are the TypeScript slot
  names"*), Pattern 8 in code written this same session.  Eight are renames (`tree.ne` →
  `coalescent.Ne`, `partition.q` → `partition.rates`, `branchOmega.gridOmegas` →
  `branchSub.classParams`, the three `cmixture.*` → `mix.*`, `mixdom.kappaMain` → `mixdom.top.kappa`,
  `mixdom.domDist` → `mixdom.top.nu`).  ★ **The ninth is a different state DECOMPOSITION:**
  `mixdom.domains` is ONE flat interleaved array where the reference has THREE separately-shaped
  slots (`mixdom.indel`, `mixdom.sub.frequencies`, `mixdom.sub.exchangeabilities`) ⇒ a checkpoint
  one tier writes is unreadable by the other, and a per-slot linkage the reference can express has
  no Rust slot to name.  ⚠ And the guard that claims to check this — `the_declared_names_are_the_
  typescript_slot_names` — asserts over **4 of 11** implementors, exactly the four that already agree.
- **⛔ `slot_names()`/`sampled_slots()` have ZERO production consumers** — only tests.  That makes
  the rename free, and it says the trait is a declaration nothing reads: the same shape as
  `8058f4ee`'s `ResidentCheckpoint`, which is **superseded, not extended**, under the no-sunk-costs
  rule.
- **★★ I1 — FIVE CHAIN-DEFINING FLAGS EXISTED IN CLAP WITH NO SPEC ROW, so they were unreachable
  through a manifest on BOTH tiers.**  ✔ MEASURED by diffing the built binary's `mcmc --help`
  against `options_spec_table.rs`: **12** flags have no row; 7 are native-only tooling and
  **5 are chain-defining** — `--beta-power` (the single-rung stepping-stone primitive, the subject
  of this week's tempering rework) and `--weight-trait-{exch,freq,rate,bssvs}`.  ⛔ The spec IS the
  manifest vocabulary: `launch` refuses a manifest naming an option with no row, `manifest_role`
  lives only there, and the web UI reads it ⇒ the five carried no `manifest_role` and could not ride
  in a replay.  ✔ Both proven chain-defining against a control (`--beta-power 0.5` and, with the
  trait term resident, `--weight-trait-exch 5` each change the output).
- **★★ AND ALL FIVE WERE ALREADY DECLARED ON THE TYPESCRIPT SIDE — this is drift between two
  registries, not a native extension.**  ✔ `ts/phylogeo/trait-ctmc.ts` declares
  `cliFlag: '--weight-trait-rate'` on its own `MoveDescriptor`s, and `traitCTMCTerm` has accepted
  `exchWeight`/`freqWeight`/`rateWeight`/`bssvsWeight` since it was written; ✔ `runMCMC` has declared
  AND VALIDATED `betaPower` in [0,1] all along.  What was missing in TypeScript was the spec row and
  one hop in `run-analysis.ts`.  ⚠ **A spec row WITHOUT the wiring would have been worse than the
  gap**: the TS CLI registers commander options GENERICALLY from the spec, so a row alone makes it
  parse `--beta-power` and silently ignore it — the issue-#159 silent-drop class.  Rows and wiring
  are one change for that reason.
- **⚠ The measured population is wider than the five:** **14** `MoveDescriptor.cliFlag` declarations
  have no spec row, and **12 exist on NEITHER tier** — at least one (`--weight-mix-exch`) is a STALE
  rename of the shipped `--weight-cmixture-exch`, i.e. the web Moves panel offers a flag that does
  nothing.  That is the same two-registry drift seen from the other side, and it is the census's
  business, not the cross-tier gate's.
- **★ The existing clap-vs-spec guard is in full house style and compares DEFAULTS ONLY**, so a flag
  with no row contributes no pair and it passed with all 12 discrepancies present.  ⇒ a sibling
  POPULATION census (both directions as SETS, `STATED_COUNTS` re-derived, a `NATIVE_ONLY_MCMC_FLAGS`
  escape list whose reasons carry a length bar).  ⛔ The bar for that list is *the flag exists on the
  native tier only*; ★ `--gpu` is the counter-example that makes it a rule rather than a habit — a
  top-level global exactly like `--fast`/`--reproducible`, and it DOES carry a row, because the TS
  CLI has it.  Being a global is not the reason; having no other tier is.
- **★★ I2 — THE NATIVE WROTE A FILE ITS OWN PARSER COULD NOT READ, AT EXIT 0.**  ✔ MEASURED on a
  tree-less Stockholm whose first row is named `a:one`: the native exits **0** and writes
  `#=GF NH (…,(a:one:0.0011…,d:0.304…)anc_4:…)anc_5;` — and **re-reading that file fails** with
  `parse_tree_and_msa: no branch length for edge (2,5)`, a message about an edge, from a file the
  tool itself produced.  ✔ The same round trip fails for `:` `,` `(` `)` `;`.  The reference refuses
  all of them at ingest by name with a remedy (`assertNewickSafeTaxonNames`); the port had no check.
  ⇒ `rust/src/io/taxon_names.rs`, applied UNCONDITIONALLY at ingest as the reference applies it.
- **⚠⚠ TWO PROBES WERE INVALID AND THE CONTROL CAUGHT BOTH.**  (a) The obvious FASTA fixture makes
  the native exit 1 on the SAFE control too (it cannot read a bare FASTA at all — the W6.A-20 gap),
  so the divergence reads as agreement.  (b) `]` is the one character the native's Newick reader
  TOLERATES, so the first probe round-tripped cleanly and looked benign; it is refused anyway,
  because the reference refuses it and the tolerance is a property of one parser, not of the format.
  ⚠ And WHITESPACE is unreachable through Stockholm — `a b ACGT…` is read as taxon `a` with sequence
  `b ACGT…`, which the reference refuses as *"not aligned (unequal lengths)"*, NOT as a taxon name ⇒
  a whitespace row in the cross-tier gate would pass or fail for an unrelated reason, so it is
  covered by the cargo unit tests, which can supply a name a file format cannot.
- **★★★ I3 — A NaN ACCEPTANCE RATIO SILENTLY REJECTED, at 94 sites.**  `x < NaN` is false in
  IEEE-754, so `accept_draw < log_accept` turned a NaN — a kernel bug, a `(−∞)−(−∞)`, a density that
  failed to normalise — into an ordinary rejection: exit 0, a plausible output file, and an
  acceptance rate nobody has a baseline for.  The reference THROWS at every accept site
  (*"AlignSubtree returned NaN logHR (kernel bug)"*, *"Term operator '{op}' produced NaN
  logAccept"*).  ⇒ ONE `kernel_accept` — the port of the reference's single `kernelAccept`, which it
  routes even the plugin-operator path through — replacing the expression at **94 inline sites, 76
  of them in `state.rs`**, the term-operator arms the reference explicitly unifies.
- **⚠⚠ AND THE FIRST PASS COVERED 55 OF THE 94 — the exact failure the change exists to fix,
  committed on the change that quotes it.**  The 94 are not spelled alike: the draw is a bound
  `accept_draw` (55), a bound `ad` (21), or INLINE `rng.random().dln()` (18).  A regex keyed on the
  NAME found 55 and left 39 — *"a guard added to one copy is a guard the next copy does not have"*.
  ★ What found the rest was changing the question from *"where does this spelling appear?"* to
  *"who calls `respects_length_cap`?"* — a population derived from the CALLEE, which has no caller
  outside the accept path.  **Derive the population from the thing being guarded, never from the way
  a call site happens to be written.**
- **★ `#[track_caller]`, not a move-name argument:** the panic reports the CALL SITE's `file:line`,
  which localises more precisely than the reference's hand-written names and — unlike a label passed
  at 94 sites — cannot drift from the move it claims to name.  ⛔ SHORT-CIRCUIT ORDER IS LOAD-BEARING
  and is pinned by a test: `respects_length_cap` INCREMENTS `LENGTH_CAP_REJ`, which §I1 R4 reports as
  `lengthCapRejections`, so evaluating it on an already-rejected draw would inflate a user-visible
  counter — a readout defect with no trajectory effect, i.e. exactly the kind a byte-identity gate
  cannot see.  ⚠ ONE accept stays inline and says why: `engine_branch_slide_chain` is a standalone
  §P2 validation driver with no `CapCfg` to route.

- **★★ PHASE 2 (I5) — NINE of twenty-four Rust slot names existed NOWHERE in the reference, and the
  trait's own doc asserted the opposite** (*"These are the TypeScript slot names … the point is to
  speak the reference's vocabulary"* — Pattern 8, in code written the same session).  Six are plain
  renames (`tree.ne`→`coalescent.Ne`, `partition.q`→`partition.rates`,
  `branchOmega.gridOmegas`→`branchSub.classParams`, three `cmixture.*`→`mix.*`), two flatten a nested
  namespace (`mixdom.kappaMain`→`mixdom.top.kappa`, `mixdom.domDist`→`mixdom.top.nu`).  ★★ **The ninth
  is a different state DECOMPOSITION, not a rename:** `mixdom.domains` is ONE flat interleaved
  `[ins_rate, del_rate, freq…, exch…]` array where the reference splits the same state across THREE
  separately-SHAPED slots (`mixdom.indel` ndom×2, `mixdom.sub.frequencies` ndom×A,
  `mixdom.sub.exchangeabilities` ndom×A(A−1)/2), each filled by its own loop in `mixDomSlotsFromParams`.
  ⇒ a checkpoint one tier writes is unreadable by the other, a per-slot linkage the reference can
  express has no Rust slot to name, and a cross-tier slot census cannot be written at all.
  ⛔ **THE RENAMES ARE SCOPED PER METHOD, not per file, and that is load-bearing:** `trace_entries`
  reuses some of the SAME strings as TRACE COLUMN names, a different and user-visible vocabulary —
  `tree.ne` and `mixdom.kappaMain` each appear in both, so a file-wide replace would have silently
  re-baselined every trace-comparing gate.
- **★ The reference's vocabulary is FROZEN in Rust as `REFERENCE_SLOT_NAMES` (111 names, transcribed
  while the reference exists), with `slot-vocabulary-parity.test.ts` comparing it to a LIVE extraction
  both directions for as long as `ts/` survives** — the W2-5 shape: the durable half is the list, the
  cross-tier half certifies it.  The census scans every `fn slot_names` body walked from the
  FILESYSTEM (the sibling residents census was blind to two residents for exactly the reason a
  hand-written file list goes stale).  One direction FAILS; the other is COUNTED, because the port is
  incomplete by plan and failing on it would be noise.  ✔ Proven to bite: reverting one rename fails
  both cells naming `tree.ne`.
- **★★ PHASE 3a (I7a) — SIX residents carried sampler state and declared NONE of it** (no
  `SampledSlots` impl at all).  Five shipped: `site_omega`, `site_nu`, `branch_site_omega`,
  `mutsel_sites`, `trait_model`.  ⛔ That is a different gap from a mis-named slot: an ABSENT
  declaration is a resident whose state no consumer can ENUMERATE, so a generic checkpoint channel
  built on this trait would carry nothing for them and a resume would silently reset those latents.
  ⚠ The SIXTH (`summed_out`) is declared outstanding by a SELF-DISPOSING test, for a reason that is
  not effort: `ancestral.sequences` declares kind **`AncestralSeqs`**, a SEVENTH codec kind
  `SlotValue` does not have, so adding it widens a type every resident shares.
- **⛔⛔ AND THE FIVE EXPOSED A PREDICATE BUG IN AN EXISTING CENSUS.**  `residents.rs` derived its
  trace population as *"every field whose type implements `SampledSlots`, **i.e.** every field that HAS
  trace entries to contribute"*.  ✔ That `i.e.` is FALSE — the resident split had already MEASURED 16
  residents with a `sampled` group against 10 that trace, which is why `declare_trace_residents!` has a
  sibling.  All five new impls return an EMPTY `trace_entries()` BY CONSTRUCTION, so each made that
  census fail with a message **false in both halves**.  ⇒ the population is now *"contributes a trace
  column"*, read from the impl's own body.  ✔ Verified no existing declared resident is dropped: all
  ten pre-existing impls trace, all five new ones do not.
- **⛔⛔ THREE SCRAPERS, ONE SELF-MATCH, IN A SINGLE INCREMENT — so the fix belongs UPSTREAM.**  The
  synthetic fixtures these scrapers are tested against live in the source tree, and `Bad1` exists
  precisely to declare a slot it never emits; each scraper in turn read its file whole and reported the
  NEGATIVE CONTROL as a production defect.  (This estate had already been bitten twice: a `#[test]`
  counter matching its own needle, then matching the COMMENT explaining the first.)  ⇒ the
  production-only truncation lives in the SHARED source reader, so the next scraper inherits it without
  knowing it exists.  ★ And the rule needs no test of its own: those fixtures are a STANDING negative
  control — if it stops working the census goes red naming `a.b`.
- **⚠⚠ THAT RULE THEN HID ALL FIVE IMPLS THE INCREMENT EXISTS TO ADD.**  ✔ MEASURED: the script
  APPENDED them to end-of-file and both files' `#[cfg(test)]` sits well before the end (`config.rs`
  2096 of 2319), so every new impl fell BELOW the cut and became invisible — silent coverage loss,
  reintroduced by the fix for the self-match.  The repair is correct PLACEMENT, not a smarter
  predicate: production impls belong above the test module.  Rust does not care; a census does.
  ⚠ **The order in which the two surfaced was LUCK** — had the positions gone unchecked, the first fix
  alone would have left the increment GREEN with its five additions unmeasured by the census shipped
  beside them.
- **★ NEW: a DECLARATION-CONSISTENCY census** — `slot_names()` and the KEYS of `sampled_slots()` must
  be the same list, which nothing checked for ANY resident.  Covers all fifteen implementors by reading
  source, where the sibling name census asserts over four hand-written instances.  ⚠ Named honestly as
  **NOT a round trip**: there is no `restore_slots` yet, so there is nothing to compare a restored
  resident against.  ✔ The unowned-slot literal moved **85 → 71**, the five having adopted exactly
  fourteen reference slots — arithmetic that comes out even, which is itself the check.
- **★ I9 (first target) — THE RESIDENT CENSUS READ 6 OF 44 ENGINE FILES FROM A LIST, and two
  workarounds existed because of it.**  `residents.rs::sources()` was six hand-written
  `include_str!`, and its own note records it had ALREADY drifted once (`summed_out.rs` +
  `trait_ctmc.rs` missing ⇒ the shape census blind to two residents a prior increment had just
  split, in those very files) — repaired by adding two entries, which works until the next file.
  ⚠ **MEASURED, the list is COMPLETE TODAY** (every production resident and every production
  `SampledSlots` impl is in one of the six), so the walk fixes nothing about coverage now; it removes
  the next instance of a class that has already produced one measured blind spot here.
  ★ **What it DOES fix today, enumerated by the compiler:** `mixdom.rs` was chained in as a SPECIAL
  CASE at **two** sites (`impls_sampled_slots`, `trace_entries_body`), each with a comment saying
  `sources()` *"deliberately does not list"* it — not a design, just the list being incomplete with
  two hand-written compensations.  Both DELETED: a walk needs no exceptions, and every exception was
  a place the list had to be remembered.
- **⚠ AND THE BORROW CHECKER FOUND A PERFORMANCE BUG worth knowing before converting the other 14
  lists.**  `sources()` was `include_str!` — FREE, compile-time — and a walk is disk I/O, with
  several consumers calling it inside a loop over `EngineState`'s fields ⇒ the naive version re-reads
  44 files PER FIELD.  It is now behind a `OnceLock`, which fixes the cost and the lifetime together
  (the scrapers return `&str` INTO the source; a `String` built per call dies at the end of the
  closure).  ⇒ swapping `include_str!` for a walk is not free, and the naive version is quadratic in
  a way nothing else would have flagged.  ★ The conversion is **PROVEN NON-NARROWING** — every file
  the six named must still be reached, the walk must reach MORE than six, and the production-only
  truncation must hold — because a walk that silently covered LESS would make every census in the
  module quietly weaker while staying green.  **GATES:** cargo **911 / 0** (+1) · `golden verify`
  unmoved · both clippy seam-gates 0 · ⛔ TEST-ONLY (every hunk inside `#[cfg(test)] mod
  resident_shape_census`), so no wasm rebuild is owed — a property of the diff, not a skipped step.
- **★★ I12 — THE PRIOR ADMITTED N-ARY BLOCKS AND THE LIKELIHOOD TRUNCATED THEM.**  In
  `tkfdp_sub_logl` the pair marginal reads `block_idx[0..2]` while the excess loop subtracts
  `p_smarg` for EVERY member, so a 3-member block scores one subtraction with no term in the marginal
  to match it — and `tkfdp_log_prior` routes the same block through the GENERAL `crp_log_density`,
  which accepts size 3.  ⚠ **LATENT, not live, and that is why the repair is the reference's THROW and
  not an n-ary implementation:** ✔ MEASURED, a 40-iteration `--sample-tkfdp` chain on `lg-c10.json`
  runs to completion at exit 0 with the guard in place.  ⛔ **What was missing is a CONSUMER-side
  guard** — this file's existing cap assertion
  (`the_reassign_sweep_keeps_the_partition_well_formed_within_the_cap`) guards the PRODUCER, i.e. it
  says the sampler never builds such a block, not that the consumer survives one; a block from a
  resumed checkpoint, a hand-built wire or a future sampler was unguarded.
- **⚠⚠ AND THE CONTROL WAS VACUOUS TWICE, each time for a reason reading the code had not given me.**
  ✔ (1) At an ALL-ZERO Potts slot a two-member block scores **bit-identically** to all-singletons
  (`−13.534917932275313` both): zero coupling makes `pPmarg(c0,c1)` exactly `pSmarg(c0)+pSmarg(c1)`
  and the excess vanishes.  **Every `h_slot` in that test module is all-zero**, so no test there
  exercised the pair-coupling path at a coupling that does anything.  ✔ (2) A CONSTANT non-zero slot
  is no better — it moves the score by 2 ULP, because the slot is the packed Potts matrix over the
  **ALPHABET** (`A(A+1)/2 = 10` for DNA, NOT a per-column-pair table) and a constant `H` is
  **gauge-equivalent to zero coupling**.  ⇒ only a NON-UNIFORM `H` reaches the path, and the control
  now asserts BOTH the exact zero-coupling reduction (an equality — the three terms cancel) and a live
  non-uniform coupling.  **GATES:** cargo **910 / 0** (+2) · a real `--sample-tkfdp` chain exit 0 with
  the guard silent · `golden verify` unmoved · both clippy seam-gates 0 · wasm rebuilt + provenance
  regenerated, `test:wasm-tier` **4 of 4**.  ★ Unlike I7a the artifact hash DID move (the assert is in
  live code), so here the digest check is a real measurement rather than a tautology.
- **★ I4 — `manifest_role` IS A TYPE NOW, and the regenerated TypeScript proves it changed nothing.**
  484 rows moved from `&'static str` to a real `ManifestRole` enum.  ⛔ It is the field with the
  MEASURED gap: it decides whether an option BINDS a run's identity (the checkpoint fingerprint, the
  posted manifest and the ledger's binding-key partition all read it), and in Rust it had **ZERO
  readers** — only the serializer — and no value guard, so a typo compiled, serialised and shipped.
  TypeScript has BOTH a production reader and a value-guard test ⇒ a **dies-with-the-reference** item,
  not an absence.  ★ The gate is available because the emitted TypeScript is DERIVED
  (`gen-options-spec.mjs` reads `capabilities --what options`, i.e. serde JSON), so
  `rename_all = "kebab-case"` keeps the wire spelling and regenerating
  `ts/options-spec.generated.ts` is **BYTE-IDENTICAL across all 484 options** — the proof it is a pure
  representation change rather than a reading of the diff.
- **⚠ AN ENUM PROTECTS THE DOMAIN, NOT THE ENCODING** — the reusable half.  Making a bad value
  unwritable is what the enum is for, but it says NOTHING about what each variant SERIALISES to, and
  that string is read by the generated TypeScript, by every posted manifest and by the ledger
  partition.  ✔ Renaming `NonBinding`, or dropping the `rename_all`, would compile **and regenerate
  cleanly** while silently reclassifying every non-binding option.  ⇒ replacing a string with a type
  closes the typo hole and OPENS a rename hole, and only the second is invisible to the compiler; the
  three wire spellings are pinned with a round-trip assertion.  **GATES:** cargo **908 / 0** (+1) ·
  `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved · both clippy seam-gates 0 · typecheck 0 ·
  the options-spec drift gate **13/13 across 2 suites**.
- **⛔⛔ I7b — THE SLOT CODEC REGISTRY IS EXTENSIBLE, AND THE PORT READ IT AS ONE FILE'S FOUR.**
  `slots.rs` asserted the value space *"is `ts/priors.ts`'s registered codec set, exactly:
  `RealArray`, `IntegerArray`, `StringMap`, `RealMap`"*.  ✔ MEASURED by scraping every
  `registerSlotCodec(` call under `ts/`: there are **SIX kinds across THREE files**, and two are
  registered by **PLUGINS** — `ts/ancestral-sampling.ts` → `AncestralSeqs`, `ts/indel-ordering.ts`
  → `BranchPaths`.  ⇒ the sentence did not merely round down; it scoped the registry to one file and
  so described the port as COMPLETE against a set it was two kinds short of.  Pattern 8, in the
  module whose whole job is to speak the reference's vocabulary.
- **★ AND IT DISSOLVES THE PREVIOUS INCREMENT'S "OUTSTANDING" ITEM rather than merely fixing it.**
  I7a declared `SummedOutResident` outstanding because `ancestral.sequences` needs kind
  `AncestralSeqs`, *"a SEVENTH codec kind … a decision, not a transcription"*.  ✔ With the registry's
  real extent measured it IS a transcription — the reference registers that kind, in a file the
  earlier scan never read.  ⚠ The two plugin kinds share ONE wire shape (`{intKey: number[]}`) and
  are kept as TWO variants anyway, because the cross-tier census is a SET EQUALITY over `kind()` and
  a tagged union would let the port claim a kind it cannot distinguish.
- **⛔⛔ A SEVENTH MISSING DECLARATION, in a resident I7a's census counted as COMPLETE.**
  ✔ MEASURED: `MixDomResident` declared **five** slots and holds **six** pieces of sampled state —
  `MixDomResumeState` carries ψ (it must; `resampleOrdering` drifts it) and `slot_names()` never
  mentioned it.  The reference calls it `indel.ordering`.
- **★ THE CONSISTENCY CENSUS STRUCTURALLY COULD NOT SEE IT, and that is the reusable point.**
  `every_impl_declares_exactly_the_slots_it_emits` compares `slot_names()` to the KEYS of
  `sampled_slots()` — it checks the declaration is SELF-consistent, which a declaration omitting a
  field IS.  ⇒ **completeness must be measured against something OUTSIDE the declaration**, and the
  resume mirror is exactly that: an independently-derived answer to *"what state must survive a
  checkpoint"*.  A census comparing a declaration to itself passes while a resident under-declares.
- **★ NEW: the COVERAGE census — the generic channel cannot be NARROWER than the hand list.**
  `every_checkpoint_resident_can_declare_its_state`: a resident in `declare_checkpoint_residents!`
  with no `SampledSlots` impl is one the generic path would carry NOTHING for, so the restore would
  not fire and the resume would succeed with that state **RESET**.  ✔ It would have failed naming SIX
  residents before I7a and ONE before this increment.  ⚠ It checks ENUMERABILITY, not restorability
  — nothing yet says the state can be put back; that needs `restore_slots` and a round-trip.
- **⚠ AND IT LIFTS NO RESUME REFUSAL, stated rather than implied.** `summed-out` keeps its
  `SNAPSHOT_REFUSED` row unchanged: still no restore block, and the independent blocker that row
  names — the overlay is DRAWN AT CONSTRUCTION with no skip-on-resume guard — is untouched.
- **⚠ THE VALID PERTURBATION WAS NOT THE OBVIOUS ONE.** Renaming the impl's type breaks COMPILATION,
  so no test runs and cargo reads like a short suite (the trap this file already records).  What
  bites is reproducing the REAL I7a defect — moving the impl BELOW the `#[cfg(test)]` cut, which
  compiles and legitimately hides it from the production-only scraper.
- **GATES (I7b):** cargo **911 / 0 across 32 binaries** — unchanged, **+1** coverage census **−1**
  retired self-disposing declaration, the arithmetic even · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy seam-gates 0 · typecheck 0 · the unowned-slot
  literal **71 → 69** (two slots adopted; 71 − 2 = 69 exactly) · the slots.rs self-count **11 → 10**,
  which FIRED on its own when the outstanding test was deleted.  ⛔ **ENGINE SOURCE MOVED** ⇒ wasm
  rebuilt + `WASM-PROVENANCE.json` regenerated in the SAME commit, `test:wasm-tier` **4 of 4**
  reproducing their FROZEN digests.  ★ Unlike I7a the artifact hash DID move
  (`53a730ce…` → `e3b2e58e…`), so here the digest check is a real measurement rather than a tautology.
- **GATES (phases 2 + 3a):** cargo **907 passed / 0 failed** (`--no-fail-fast`; 901 → 903 with I5's two
  census tests, → 907 with I7a's two scraper self-tests, the consistency census and the
  outstanding-item declaration) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **UNMOVED across both
  increments** · jest `slot-vocabulary-parity` + `unit-census` **14/14** · typecheck 0 · both clippy seam-gates **0** (lib and cli) ·
  and BOTH censuses **PROVEN TO BITE**: reverting one rename fails the vocabulary cells naming
  `tree.ne`, and the perturbed file was restored **byte-exact** afterwards.  ⛔ **ENGINE SOURCE MOVED
  in both**, so each carries a **wasm rebuild + `WASM-PROVENANCE.json` regenerated in the SAME
  commit**, with `npm run test:wasm-tier` **4 of 4 digest-bearing cells** reproducing their FROZEN values.  ★ That digest check is the direct measurement
  that neither increment moved a bit — a trajectory digest covers every move and every accept of a
  whole chain — and it is load-bearing here precisely BECAUSE the changed declarations have no
  production consumer: without it, "nothing reads these" would be a reading of the code rather than a
  number.
- **★★ AND FOR I7a THE WASM ARTIFACT IS BYTE-IDENTICAL, which is stronger than the digest
  check.**  ✔ MEASURED: regenerating `WASM-PROVENANCE.json` after the rebuild changed ONE field,
  `git_commit` — both `evolmoves_bg.wasm` hashes are unchanged at `1c0aecb22a3f1532…`.  ⇒ the five
  impls are dead-stripped (nothing calls them) and every census is `#[cfg(test)]`, so the trajectory
  digests had to match: they are computed by the SAME BINARY.  ⚠ Worth stating as a property of
  THIS increment and not a general one — I5 moved the string constants and its artifact DID change,
  which is why that increment needed the digest check to be a measurement rather than a tautology.
- **GATES:** cargo **901 passed / 0 failed** (`--no-fail-fast`; +12 over the 889 baseline = 4 census
  + 3 `kernel_accept` + 5 `taxon_names`) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved** · clippy det-math seam **lib 0 / cli 0** (⚠ the `cli gpu` gate was NOT run — a gpu
  build overwrites the same `rust/target/release/evolmoves` the native-cli suites spawn; stated as
  a skipped step, not a passing one) · typecheck 0 · tier-1 **371/371 suites, 3283/3283 tests, ZERO failures** — ✔ GREEN for the first time in this tree, since five of those suites were red at HEAD (see the bullet above) · the three touched
  `native-cli` suites **33/33** · the wasm tier **4 of 4 digest-bearing cells** reproducing their
  FROZEN values · and a pre-vs-post binary **A/B over 30 configurations** covering every move
  family, byte-identical on `-o` AND the full `--trace --thinning 1`, all non-vacuous (9-59
  distinct logL).  ⛔ **ENGINE SOURCE MOVED**, so the batch carries a **wasm rebuild +
  `WASM-PROVENANCE.json` regenerated in the SAME commit**.  ⚠ The ~91-min `engine-logsub-parity`
  backstop is **NOT owed**, and that is a statement about the change surface rather than a skipped
  step: its predicate is *"can a float move"*, and `kernel_accept` returns a bool computed from the
  same expression with no float arithmetic changed — pinned by a unit test over a grid, by the
  types, and by the 30-config A/B, with the wasm-tier digests as the direct cross-tier measurement.
- **⛔⛔ AND THE RUN THAT CHECKED ALL THIS FOUND TIER-1 WAS NOT GREEN AT HEAD — FIVE pre-existing red
  suites, four of them one cause.**  ✔ Each attributed by stashing the session's changes and
  re-running: all five fail identically without them, and two further suites are PARALLELISM-FLAKY
  (they pass serially).  ⚠ This file records the tier as *"370/370 suites, 3271/3271 tests, ZERO
  SKIPS"* — stale, and reds have been shipping under it.  The four trace to the 2026-12-15 λ≥μ batch
  and to one sentence in its own landmark: *"✔ All NINE shipped model files declare `insrate: 0.01,
  delrate: 0.01`"*.  It repaired those nine; **the population is not nine** — it also holds INLINE
  model fixtures declaring the same thing (`cli-raser-switch-count`, `native-cli-final-target`) and
  the TESTS that asserted the retired clamp (`cli.test.ts`'s *"warns when insrate >= delrate"*,
  `native-cli-loadmodel`'s *"λ≥μ adjustment"* case).  The fifth is the same shape from the
  2026-12-16 tempering batch: a `unit-census` row cites
  `stepping_stone.rs::recover_beta0_uses_untempered`, which that batch DELETED.  ⇒ all five
  repaired — fixtures now declare `delrate = λ·1.1` bit-identically, the two stale assertions
  RE-POINTED to what replaced the clamp — and the re-pointing surfaced a measured shape difference:
  at λ≥μ **TypeScript THROWS while the wasm entry point returns an `{err}` object**, so a cross-tier
  refusal assertion must name BOTH signals.  ★ The class is [[hand-maintained-list-drift-class]]
  applied to FIXTURES, and the register built to catch it (`unit-census`) was itself red, so it
  could not report.
- **⚠ TWO OF MY OWN MEASUREMENTS FAILED THE SAME WAY while chasing that, and both read as an
  ABSENCE.**  `grep` returns NOTHING on a file `file(1)` classifies as `data` (this repo's
  heavily-annotated TS trips it) — three greps for text `head` plainly showed came back empty; and a
  `| head -8` truncated a combined jest run's FAIL list so a failing suite read as passing, which is
  why the count above is five and not the four first written.  ⇒ use `grep -a` here, and when a tool
  reports an absence, check the TOOL before the code.

### ★★ THE RESIDENT SPLIT — "which of my fields are sampled" is now a FIELD, and five censuses now bite (2026-12-17)
Owner directive: *"Separate adaptation state from sampler state per-resident as the trait lands … Things
that are separate in the spec should be separated in the code … There should be a consistent pattern used
across all such cases, and ideally it would be codified."*  Proposal + live tracker:
`doc/proposals/rust-term-abstraction.md`.  Every resident struct is split into
**`sampled` / `adapt` / `prior` / `cfg`** sub-structs, so the question each consumer used to re-derive is a
field.  Byte-neutrality MEASURED per increment: a pre/post binary A/B over **27 configs**, on `-o` AND the
full `--trace --thinning 1`, stdout, stderr and exit code — **all byte-identical, all non-vacuous** (5-109
distinct logL), every split resident exercised by at least one config and 4 controls carrying none.
- **⛔⛔ THE SPEC'S OWN DISTINCTION, and it is NOT "auxiliary".**  An *auxiliary* variable (state paths
  φ, `u_f ~ U(0,1)`; `main.tex:437-438, 2551, 3279-3304, 4223-4257`) is drawn INSIDE one proposal, enters
  the Hastings ratio and is MARGINALIZED OUT — DB holds on the augmented space.  An *adaptation*
  parameter (σ_κ, σ_s, σ_r, block K/S; `main.tex:3923, 3936, 4030, 4047, 6478`) persists ACROSS iterations,
  enters NO Hastings ratio and is in NO target — correct by *"diminishing adaptation"*, which the spec
  states five times.  ⇒ they are separate for OPPOSITE reasons and the code now says so.
  ★ Three residents get a DECLARED no-adapt exception for a mathematical reason: their moves are Gibbs
  draws from the exact conditional, which carry no tunable proposal width — an empty `adapt` struct would
  assert they have adaptation state that happens to be empty.
- **⛔ `sampled_slots()` IS NOT `self.sampled`, and the difference is load-bearing.**  The slot MAP mirrors
  `ts/priors.ts`'s registration list (the cross-tier census contract) — and TS registers `gtr.normalize`
  there even though it is CONFIGURATION, *"so the term reads it as a field rather than capturing it in a
  closure"* (its own words).  ⇒ the TS slot map is a SERIALIZATION SURFACE, not an answer to "what does
  this chain sample", and a checkpoint must not restore a config-carried slot as sampler state mid-chain.
- **★★ THE RULE THE SPLIT MADE STATABLE.**  ✔ MEASURED both ways, field for field: `GtrResumeState` is
  EXACTLY `GtrSampled ∪ GtrAdapt` (10 fields) and `CatResumeState` EXACTLY `CatSampled ∪ CatAdapt` (4).
  ⇒ **a checkpoint carries `sampled` + `adapt`; `prior` and `cfg` come from the command line** — the
  §3 distinction applied, not a second convention: restoring a step size RESUMES THE KERNEL (legitimate),
  restoring a prior would let a checkpoint silently OVERRIDE the user's flags (the run-identity
  fingerprint's job to REFUSE).  ⚠ Before the split the rule could not be written down: it was a
  hand-written ten-field list per resident with nothing relating it to anything.
- **⛔⛔ THE POPULATIONS DIFFER, in both directions, so ONE declaration could not serve both.**  ✔ MEASURED
  over `EngineState`'s own fields: **16 residents carry a `sampled` group and only 10 contribute trace
  entries.**  SIX have sampler state and emit NO trace column (`site_omega`, `branch_site_omega`,
  `mutsel_sites`, `site_nu`, `trait_model`, `summed_out`); `mode2` traces while having no `sampled` group
  at all.  ⇒ `declare_trace_residents!` gained a SIBLING, `declare_checkpoint_residents!`.
- **★ THE FORGOTTEN-RESIDENT CLASS, closed by MEASUREMENT.**  Deleting `cat` from the trace declaration
  makes the new census fail BY NAME, while the **old slot census reports 6 passed / 0 failed on the same
  deletion** — a resident could be added to `EngineState` and silently never traced with all seven
  slot-census tests green.  The writer's hand-written 11-element array is now DERIVED from the one
  declaration.
- **⛔⛔ AND THE CENSUS WAS BLIND TO THREE RESIDENTS — found by a population FLOOR, not by reading.**  An
  omitted resident simply does not appear, so nothing fails without a count to fail against.  All three
  are [[hand-maintained-list-drift-class]] INSIDE the census built to close it: `sources()` omitted
  `summed_out.rs` and `trait_ctmc.rs` (so the shape census had never seen `SummedOutResident` or
  `TraitModel` — two residents the previous increment split, in those very files); `struct_body` matched
  only `pub struct`, blinding every body-reading test to a `pub(crate)` resident, which `TraitModel` is;
  and `resident_shape_violations` matched only `pub <group>:` at three sites, so with the first two fixed
  it reported a correctly-split `TraitModel` as having NO `sampled` group.  ⚠ A FOURTH of the same shape
  in my own tooling: the derive pass matched `[A-Za-z]+(Sampled|Adapt)`, which excludes digits, so
  `Gy94Sampled`/`Gy94Adapt` were skipped — the compiler caught that one.
- **⛔ `captured_in_snapshot` was a BOOL nothing tied to a restore path**, and the dangerous direction is
  `true`: a row claiming it with no mechanism behind it means the CLI ACCEPTS `--resume` and the state
  silently RESETS — a chain continuing from a state it never had, exit 0, plausible output.  A row
  claiming `false` with a mechanism available is only a narrowing, refused by name.  ⇒ two censuses, read
  from the `OWNER_CAPS` const AT RUNTIME (no source scraping): `true` ⇒ the resident is in the checkpoint
  declaration (9 owners, all backed); and a covered-but-still-refusing owner must be DECLARED with a
  reason in `SNAPSHOT_REFUSED`, whose rows go STALE the day a bool flips, so the list empties itself.
  An UNMAPPED owner is a hard PANIC — defaulting either way makes a census quietly cover less than it claims.
- **⚠ The CANONICAL-ORDER property, because a checkpoint is a FILE.**  EIGHT fields in those groups are
  `FxHashMap`s, so a naive serialization has bytes that depend on hash order — this estate's
  canonical-enumeration rule applied to a file instead of a float sum.  `canonical_map` writes a SORTED
  `Vec` of pairs; not a new decision (`SlotValue::StringMap` and `CatResumeState` already do it by hand),
  but now a FUNCTION rather than something each resume state remembers.  Proven to bite BY TYPE.
- **⛔⛔ AND THE INSTRUMENT HAD TO BE TESTED, after "failures: 0" twice meant a BUILD ERROR.**  Perturbing
  a REAL resident (moving `freq_win` into `GtrSampled`; adding `a_pi` to `GtrResumeState`) breaks
  COMPILATION — measured, 2 errors — so no test runs and cargo's output reads like a passing census.  ⇒
  every scanner is a PURE function over a source string or a field list, driven over SYNTHETIC input where
  a violation compiles because it is data.  The rename case is pinned separately: it must fail on BOTH
  sides rather than netting out.
- **★ SHAPE CORRECTIONS the proposal took, each from a measurement:** `EngineState → Vec<Box<dyn Term>>`
  is WRONG (the GTR accept arm does `gm.adapt.freq_win.0 += 1`, which `&dyn Term` cannot reach — a trait
  object forces a downcast at ~85 float-bearing sites), replaced by one declaration generating the
  enumeration with the arms keeping concrete access; and increment 4's mechanism is NOT `set_slot` — a
  checkpoint wants the WHOLE groups, and a string-keyed setter would add a THIRD naming vocabulary
  (after the TS slot names and the Rust field names) with nothing checking it.
- **⚠ STILL OWED, named not implied:** the restore is NOT yet routed through the generic path — the
  `Snapshot` still carries 16 hand-written `resume_*` fields and 14 restore blocks, and **10 of the 14
  rebuild DERIVED state (`q`/`pi`) or call `recompute_cur_ll()`**, so the flip is not pure transport.  The
  five refusals (site-nu, partition, cmixture, summed-out, tkfdp) stand until it lands; `summed-out` costs
  more than transport (a construction-time rng draw with no skip-on-resume guard).  `Mode2State` is
  re-scoped: not a 4-way field split but **one `Term` per tree prior** (12, matching
  `ts/timetree/tree-prior-registry.ts`), declared in `NOT_YET_SPLIT`.  And `adapt` is INCOMPLETE by
  construction — the LIVE adapted step sizes live in `EngineState::guarded_log_sigma`, a flat per-op-code
  array (37 refs in `state.rs`); a resident's `sigma` is only the SEED, and increment 6 absorbs it.
- **GATES:** cargo **889 passed / 0 failed / 69 ignored across 32 binaries** (`--no-fail-fast`) ·
  `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **UNMOVED throughout** · clippy seam gate 0 errors, 0 new
  warnings · the 27-config byte-identity A/B **PASS=27 FAIL=0 BAD-CONFIG=0**.  ⛔ Engine source moved, so
  the batch carries a **wasm rebuild + `WASM-PROVENANCE.json` regenerated in the SAME commit**, with
  `npm run test:wasm-tier` **4 of 4 digest-bearing cells** reproducing their FROZEN values — a trajectory
  digest covers every move and every accept of a whole chain, so that is a direct measurement that the
  split moved no bit.

### ★★ TWELVE MORE DEGENERATE-PARAMETER GAPS — the census was blind BY TYPE and BY NAME (2026-12-16)
The group-B tail of the guard sweep.  Every one is the same shape the batch above it found: a value
the reference REFUSES BY NAME and the native accepts, producing a plausible file at exit 0 — or, in
one case, a panic.  ✔ All twelve MEASURED native-vs-reference on `protein-clean4.stk` at n=20:
```text
  --coalescent-ne 0          native 0 ( 4 distinct logL)   reference 1  constantCoalescentTermFixedNe: Ne…
  --indel-rate-prior-mean 0  native 0 ( 2 — a FROZEN chain) reference 1  --indel-rate-prior-mean must be > 0
  --bdsky-intervals 0        native 0 ( 3)                 reference 1  bdskyTerm: intervals must be >= 1
  --bdsir-intervals 0        native 0 ( 3)                 reference 1  bdsirTerm: intervals must be >= 1
  --bdmm-intervals 0         native 0 ( 4)                 reference 1  bdmmTerm: intervals must be >= 1
  --masco-ne-intervals 0     native 0 ( 4)                 reference 1  mascotTerm: neIntervals must be >= 1
  --adapt-weights-interval 0 native 101 (a PANIC)          reference 1  moveWeightAdaptInterval must be >= 1
  -n 0                       native 0 (WROTE AN OUTPUT FILE) reference 1  --iterations must be a positive…
  --thinning 0               native 0                      reference 1  --thinning must be positive
  --fbd-removal-prob 2       native 0                      reference 1  fbdTerm: removalProb in [0,1]
  --tkfdp-sigma-h 0          native 0                      reference 1  columnCRPCap2Prior: sigmaH…
  --tkfdp-alphaz 0           native 0                      reference 1  columnCRPCap2Prior: alphaZ…
```
- **⛔ THE CENSUS WAS BLIND IN TWO INDEPENDENT WAYS, and both are now closed with their evidence.**
  **(a) BY TYPE** — `prior_fields()` matched `: f64,` only, so a prior behind an **`Option`** could
  never enter the population whatever it was called; that is where `--indel-rate-prior-mean` (a
  FROZEN chain — two distinct logL over 20 iterations, empty stderr) and `--coalescent-ne` sat.  The
  census's own failure message is about *"a DEGENERATE prior and a silently frozen chain"*, which is
  literally what it could not see.  **(b) BY NAME** — the name rule (`prior` / `_conc` / `_alpha` /
  `_sd`) has now failed TWICE: `_conc` was added when two Dirichlet concentrations turned out not to
  be called "prior", and `_ne` is added here because a FIXED population size is a hyperparameter
  under none of the other three.  ⚠ A name rule cannot be proved complete; what it can do is grow on
  evidence, so each clause now cites the defect that bought it.
- **⬜ A TENTH, found by asking what the name rule still does NOT reach:** ✔ `--fbd-removal-prob 2`
  ran natively at exit 0 against `fbdTerm: removalProb must be in [0,1], got 2`.  It is a
  PROBABILITY, so none of the five patterns touches it, and it sat BESIDE four guarded sampling
  fractions without being one of them.  Guarded now — in the OWNER-GATED table, not beside its
  neighbours, because those rows fire for ANY `--time-tree` run and a flag only `--fbd` reads would
  then refuse a configuration the reference runs.  ⚠ TWELVE probability-like fields are outside the
  census entirely; all twelve are now PROBED (the four source-guarded rho rows refuse on both tiers
  behaviourally), so that population is closed rather than merely enumerated.
- **⛔⛔ AND THE FOLLOW-UP QUESTION WAS A NARROWING ACROSS FORTY-TWO ROWS.**  The Mode-2
  hyperparameter table was gated on `--time-tree` ALONE: a flag only ONE tree prior reads refused a
  configuration the reference RUNS.  ✔ MEASURED on three — `--time-tree --bdsky-rho 2` /
  `--fbd-sampling-fraction 2` / `--bdmm-rho 2` with NO owner flag each exit 1 natively against the
  reference's exit 0.  ★ The predicate is DERIVED from the term name each row already carries
  (`"bdskyTerm" => bdsky`, …) rather than a 42nd hand-written column, and an UNMAPPED term is a hard
  PANIC — defaulting to `true` restores the narrowing silently, `false` deletes the guard silently,
  and both look exactly like a working table.  ⚠ The SECOND instance of the narrowing the sibling
  table's `owner_on` column was added to stop hours earlier, in the table nobody re-checked.
- **★ THE COUNT GUARDS ARE A TABLE, and the anti-over-refusal control is the reason.**  ✔ MEASURED,
  SEVEN counts are LEGAL at zero on BOTH tiers — `--site-omega-classes 0`, `--raser-persite-grid 0`,
  `--cat-aux-classes 0`, `--slice-steps 0`, `--pendant-tries 0`, `--bmtr-candidates 0`,
  `--gtr-block-size 0` — so a blanket *"every count must be ≥ 1"* would have deleted seven shipped
  configurations.  Four of those are pinned as explicit LEGAL cells in the gate, beside the six
  refusing rows.  ⚠ The two pre-existing raser guards were standalone `if`s and are folded into the
  same table byte-neutrally — the census reads the TABLE, so a guard written beside it is invisible
  to the check that found the gap.
- **★ A THIRD escape hatch, and it is CHECKED rather than trusted:** `GUARDED_OUTSIDE_THE_TABLE`
  carries `clock_sd`, whose guard has a conditional TERM NAME (`strictClockTerm` vs `uclnClockTerm`)
  and shares its block with a finiteness check on `clock_mean`, so it does not fit a single-domain
  row.  Each entry names a NEEDLE the census asserts is still in the file — without that the list
  would be an unchecked free pass, which is the failure mode a declaration list invites.  ★ And the
  census's PLACEHOLDER bar fired on its own first use: the three dynfield rows shipped with a
  58-character reason and the test named them (`the declaration for dyn_dynfield_arch_conc is a
  placeholder, not a reason`).  The same `> 80` bar now applies to BOTH escape lists, or the
  cheaper one becomes the one everybody uses.  The three
  `dyn_dynfield_*` scales go in `DECLARED_UNGUARDED` instead: the cap>2 family is refused by name,
  so a guard there could not be reached.
- **⚠⚠ MY OWN PROBE HARNESS PRODUCED FOUR FALSE "ALREADY REFUSED" READINGS, in two shapes, and both
  are worth more than the fixes.**  (1) **Duplicate argument**: the harness set `-n 20 --thinning 1`
  and then appended the flag under test, so `-n 0` and `--thinning 0` came back as **exit 2** —
  clap's duplicate-argument error, which reads exactly like a refusal until the message is read.
  Both are in fact LIVE gaps, found only on re-probing with the flag passed once.  (2) **`-o
  /dev/null`**: `--sample-site-omega` and `--sample-raser-persite` write a `<output>.*.tsv` sidecar,
  so the reference died `EACCES … '/dev/null.site-omega.tsv'` — a refusal with nothing to do with
  the flag.  Re-probed with a real path, BOTH tiers exit 0 and the two are not gaps at all.
  ⇒ **an invalid probe does not announce itself**, and in a sweep it reads as the ANSWER.
- **★ THE TKF-DP TAIL — TWO MORE, and it took THREE probes because the first two were INVALID.**
  ✔ Settled at `-n 3` on `-m lg-c10.json` **with a defaults CONTROL**: `--tkfdp-sigma-h 0` and
  `--tkfdp-alphaz 0` run natively at exit 0 against `columnCRPCap2Prior: … must be positive finite`.
  ⚠ Probe 1 used `-m lg.json`, so BOTH tiers refused the MODEL, not the flag.  ⚠ Probe 2 ran at
  `-n 20` and the native hit a **300 s timeout (exit 124)** — which reads like a hang CAUSED by the
  flag until the control shows a DEFAULTS chain still running at 254 s on the same fixture.
  ★ And the control earned its keep BOTH ways: `--tkfdp-pair-cache-max 0`, whose probe-2 reading was
  also 124, runs at exit 0 on BOTH tiers at `-n 3` — **not a gap**.  Two identical readings, one
  real and one an artifact, indistinguishable until a control ran.
- **⛔ The only PANIC in the set is the one a user is most likely to hit:** `--adapt-weights
  --adapt-weights-interval 0` exited 101 because the engine divides by the interval.  Its message is
  the reference's own, with a SEMICOLON and no `term:` prefix, so it keeps its own `if` rather than
  being bent into a table whose format string would have to lie about it.
- **⚠ A COST THE CELLS SURFACED, recorded rather than absorbed:** the two TKF-DP rows drive a
  C-MIXTURE chain three times each, and at the helper's default `-n 6` the suite went from ~2 s to
  **over 7 minutes** with a leg still running past the 300 s per-cell timeout — which would have
  failed the cells AS A TIMEOUT, the one failure shape that says nothing about the guard under test.
  ⇒ a row may now carry its OWN iteration count (the TKF-DP rows use `-n 2`; measured back to
  114 ms).  ⛔ It had to be a PARAMETER on the helper, not something the row appends to its extra
  argv: the helper already passes `-n`, and a second copy is clap exit 2 — the artifact that hid two
  of today's gaps, re-encountered while fixing them.
- **GATES:** `native-cli-owner-prior-guards` **37/37** (17 f64 rows × 3 legs, 6 count rows × 3 legs, four Mode-2 owner-gate cells,
  the panic row, the run-control pair, TWO coverage checks comparing each table to its cell list as
  SETS, and the four LEGAL-zero controls) · `refusal-register` 5/5 after `sites 249→251`,
  `rows 224→226`, `mirrored-refusal 20→22` in a deliberate visible edit · cargo **871 passed / 0 failed** (69 ignored = the STAT tier) · `golden
  verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved · clippy seam-gate 0 · typecheck 0.
  ⛔ The diff under `rust/src/` is `bin/` only, so no wasm rebuild and no backstop are owed.

### ★★★ `marginal-likelihood` WAS INTEGRATING THE EVIDENCE FOR A TREE THE USER DID NOT SUPPLY (2026-12-16)
Port-debt **I-1 CLOSED.**  This subcommand's ONLY output disagreed with the reference by **~47 nats**
(native −39.67 / reference −90.49 on `protein-clean4.stk`, seed 42), and two earlier rounds of repair
had matched its CONFIGURATION without closing the gap.  ✔ The cause was **ONE LINE**:
`commands/marginal_likelihood.rs` called `suppress_degree2_nodes` on the parsed history, which DELETES
an internal node and a branch — so it reported `log p(D)` for a **different model** than the one given.
The reference's arm (`ts/cli/evolmoves.ts` → `parseStockholmLenient`) suppresses nothing.
- **✔ AFTER: BIT-IDENTICAL, not "within Monte-Carlo error".**  `logMarginalLikelihood` AND every
  `logIncrement` match to the BIT at seeds 42 / 7 / 11 (**−90.488363894 / −89.414583964 /
  −87.735589439**).  The per-rung chains are the same chain, so a tolerance here would be a number
  nobody measured.  ⇒ the REFERENCE did not move — it was right throughout; the native moved onto it.
- **⛔ THE COMMENT WAS A PATTERN-8 CLAIM ABOUT THE OTHER TIER.**  It read *"suppress degree-2 nodes
  exactly as TS … matching `assembleInitialHistory` so the stepping-stone chains start from the TS
  initial history"*.  `assembleInitialHistory` is the **`mcmc`** ingest path — the claim is TRUE at
  `commands/mcmc.rs:568`, which cites it correctly and gates on Mode-1, and was copied into a
  subcommand where it is false.  ✔ The class is CLOSED by measurement: those are the only two
  `suppress_degree2_nodes` call sites in the whole `[[bin]]`.
- **⚠⚠ BOTH CHEAP PROBES REFUTE IT, which is why it survived twice.**  ✔ The INITIAL STATE cannot see
  it — as-parsed **−169.735825** vs suppressed **−169.735824**, a 1e-6 difference (TKF92 is not
  Chapman-Kolmogorov, so merging a degree-2 node is *near*- but not exactly neutral).  ✔ The
  MOVERS-OFF control cannot see it — with `--weight-align/-spr/-spra 0` the tiers were **0.23 nats**
  apart, ordinary chain noise, because a frozen alignment makes the extra node's factor nearly
  constant.  The defect lives in the chain's EQUILIBRIUM and only with the realigning movers running.
- **★ WHAT SETTLED IT: making the REFERENCE reproduce BOTH numbers, not reading either tier.**  The
  same TypeScript `runMCMC`, same seed, same β=1, on the same fixture gives mean untempered logL
  **−87.47 on the tree AS PARSED** and **−39.99 with the root suppressed** — the whole 47 nats, from
  one call, with the port out of the loop entirely.
- **⛔ THE TEMPERING LEAD THE ROW CARRIED IS WITHDRAWN AS THE EXPLANATION.**  It proposed that base
  TKF92's PER-TRANSITION tempering biases every hot rung.  ⚠ It cannot produce what was measured: the
  four increments' gaps were +0.50 / +4.40 / +14.11 / +31.81 against Δβ of 0.0098 / 0.0894 / 0.2841 /
  0.6167 — **50.4 / 49.2 / 49.7 / 51.6 nats per unit β**, the signature of a likelihood shifted by a
  CONSTANT at every rung (what deleting a node does), not of a β-dependent scheme.
  **⚠ AND THE OBVIOUS FOLLOW-UP IS EASILY OVER-READ.**  ✔ On this fixture the native's chain is
  BYTE-IDENTICAL at β = 1.0 / 0.5 / 0.0.  ⛔ That is NOT "β does nothing": ✔ the acceptance table is
  `treeScale 9/9`, `branchSlide 15/15` at BOTH β — the only two movers β reaches accept **100 %**
  either way, so nothing could flip.  With the realign movers OFF, where they are sometimes rejected,
  β DOES move the chain (total tree length 0.4375 at β=1 vs 0.4234 at β=0).  ⇒ fixture, not port.
  What it DID expose is now **debt row I-2**: ✔ in
  `ts/mcmc-runner.ts` the β-scaled `evalLL` reaches exactly TWO consumers, `treeScale` and
  `branchSlide`; every alignment/topology kernel builds its own UNTEMPERED target.  The native mirrors
  this exactly.  ⇒ a stepping-stone rung tempers only the BRANCH-LENGTH dimension — a REFERENCE
  modelling question (and an owner-level re-baseline of both tiers), not a port gap.
- **⇒ THE REGRESSION THAT WAS MISSING, now built:**
  `ts/__tests__/native-cli-marginal-likelihood-cross-tier.test.ts` — the FIRST cell anywhere that
  compares the two tiers' **log p(D)**.  Every prior gate on this subcommand pinned FLAGS and
  DEFAULTS; none pinned the number, which is the whole output.  ⛔ Its non-vacuity cell is
  load-bearing and encodes the trap: it asserts the movers DOMINATE the configuration the equality is
  measured under (78.9 nats above movers-off), because a movers-off cell is GREEN against this defect
  — and a second one pins that the FIXTURE has a degree-2 root at all, since on a tree without one the
  suppression is the identity and every cell above would pass with the defect present.
- **⛔ AND `--json` WAS PARSED AND IGNORED, in the same subcommand.**  The native printed JSON
  unconditionally, so a command line copied from the reference WITHOUT the flag got this
  subcommand's PRIMARY OUTPUT in the wrong format, at exit 0.  ✔ Fixed: `--json` emits the object,
  the plain form emits the reference's own `log p(D) = x ± y (bootstrap SE, N replicates)` line —
  pinned BYTE-EQUAL to the reference's, with a non-vacuity leg requiring the flag to CHANGE the
  output (a cell without it passes on a binary that still ignores the flag).
- **★ AND THE `--json` OBJECT ITSELF WAS FOUR KEYS AGAINST THE REFERENCE'S THIRTEEN** — a script
  reading `K`, `seed`, `priorRate` or `perRungAcceptanceTotals` off it got `undefined` with no error
  anywhere, the silent-drop class in the one output that is actually parsed.  ✔ All thirteen now
  emitted in the reference's own order.  ★ The sharpest new assertion falls out of it: because the
  per-rung chains are bit-identical, the two tiers' **per-rung accepted/proposed counts must match
  EXACTLY** — a cross-tier claim about the CHAIN that no other cell here makes.  ⚠ `elapsedSec` is a
  WALL CLOCK on both tiers, so the gate checks it for presence and finiteness and never for equality;
  comparing it would be a test of how busy the machine is.  ⚠ ONE residual stays declared: the
  `{:.4}` half-to-EVEN vs `toFixed` half-AWAY tie convention (the 30-site class).
- **✔ PROVEN TO BITE:** re-adding the one `suppress_degree2_nodes` line turns all three seed cells
  RED naming the divergence (`inc[0]` expected −0.8849715384708841, received −0.38863503115141285)
  and the `--json` cell red, while the movers-dominance cell correctly stays GREEN — it is a
  reference-only PRECONDITION check, not the discriminator.
- **⚠ Found by diffing the two tiers' `--help` DEFAULT TABLES (not by reading either):**
  `--iters-per-rung` defaulted to **1000** against the spec's **500** — a third member of the
  wrong-default class this subcommand has produced, after `--weight-scale` and `--weight-branch`.
  FIXED.  ⚠ And `reject_multifurcating` STAYS: ✔ measured, on `(A,B,C,D);` the reference dies with an
  UNCAUGHT exception + stack trace inside `runSteppingStone` while the native refuses by name — the
  better tier on an input neither supports, and unlike the suppression it changes no model.
- **⛔⛔ AND TWO GATES WERE ALREADY RED BEFORE ANY OF THIS, both left by the three commits that
  wired the flags — neither was re-run.**  ✔ MEASURED on the PRE-fix binary: (a)
  `native-cli-parity`'s `N-marginal-likelihood` two-hop cell failed at **−34.08 vs −113.65 (79.6
  nats)**, because wiring the move-weight DEFAULTS changed the native's chain while that cell's wasm
  reference leg still drove `w_tree_scale: 1, w_branch_slide: 1` and nothing else; (b)
  `refusal-register` failed with **5 undispositioned refusals** and 1 stale row — the guard-table
  rewording plus the four new `die()` sites those commits added.  Both are REPAIRED here (the parity
  cell re-baselined with its weights pinned and its wasm leg's own `engine_suppress_degree2_nodes`
  REMOVED; five register rows written).  ★ **The parity cell's suppression is the gate-blindness
  mechanism in one line: it was green through the whole divergence because its reference leg had been
  made to suppress TOO.  A two-hop gate is only as right as the leg it is matched to.**
  ⇒ run the gates that SPAWN a subcommand when you change that subcommand's defaults; a green
  targeted `-t` run on the suite you edited does not cover the suites that consume it.
- **⚠ ONE residual, declared not hidden:** the bootstrap **`logSE`** still differs in its last ~2
  digits (seed 42: native `0.14027957017768794` vs reference `…697`, ~7e-16 relative) while the
  ESTIMATE is bit-identical — a float-order difference inside the bootstrap's resample reduction, in a
  DIAGNOSTIC.  Named in the register, not asserted by the gate, not chased here.

### ★★ THE MINIMAL ENVELOPE'S DB FIX WAS RUST-ONLY, AND THE OWNERSHIP FIX WAS TS-ONLY (2026-12-17)
The 30 backstop failures that were NOT the tempering change's.  ✔ Attribution MEASURED cell-by-cell
(every §X1/§X2 cell printed byte-identical values before and after that change), then both causes
fixed.  ⛔ **Both are the same shape: a fix applied to ONE tier, with the gate left asserting
equality.**  §X2 had been red since 2026-12-12 and §29 since 2026-12-15, unread, because the
commits that made them red declined the backstop.
- **⛔ §X2 + §X1 (23 cells) — the TS side of the minimal-envelope DB fix.**  ★ OWNER REVERSAL: the
  divergence was recorded in `rust-endgame.md` as *"must NOT be fixed onto the Rust"*; Ian reversed
  it — *"I'd rather be retiring typescript code than fixing it in parallel, but in this case fixing
  it is probably correct just in case we need to test something else against it"*, and on the
  alternative of pinning the divergence in the gate, *"asserting a divergence is mad"*.  THREE
  defects, each already documented IN THE TS SOURCE as known-unfixed: the pin PREDICATE
  (`{j,x,NEAR,i,k}` → `{x, FAR(x,l,n)}` — simultaneously too strong and too weak, pinning 406 of
  ~500 columns on BB12029); the single pin set (now forward from `H` over `(l,n)`, reverse from
  `H'` over `(i,k)` — one shared set let the reverse score FINITE where `q(H'→H) = 0`); and
  `wHome`, where `Number.isFinite(wHome) ? wHome : -Infinity` turned a `+inf` home weight into
  weight ZERO, so `logSumExp` DROPPED it and the move ACCEPTED against a true `q = 0`.
  ⇒ §X2 **39/39**, §X1 **36/36**, `_stat_db_minimal_envelope` 7/7, default-path suites 136/136.
- **⚠ AND THE §X1 HALF CORRECTED A SPLIT I HAD JUST MADE.**  I filed §X1 (`maxHRΔ` EXACTLY
  `0.00e+0` with one accept differing) as a SEPARATE cause from §X2's 14.8-nat density gap, and
  wrote that into the register.  ✔ FALSE: the `wHome` sign bug is not pin-specific — any `-inf`
  reverse density sends `wHome` to `+inf`, and the membership guard fires on a FINITE BAND with no
  minimal envelope at all.  One fix closed both.  **The fix proved it; the reasoning had not.**
- **⛔⛔ §29 (7 cells) — a LIVE cross-tier divergence, not a gate problem.**  ✔ MEASURED:
  `--time-tree --bl-prior-rate 10` exited **0** natively and WROTE a plausible output file —
  scoring an iid exponential prior on branch lengths a dated run DERIVES (`B = ρ·duration`), i.e. a
  TRIPLE-COUNT against the genealogy prior (durations) and the clock prior (rates) — against the
  reference's exit 1.  `7f8e2397`'s ownership fix had been TS-ONLY.  ⇒ the native guard is the
  other half; ✔ both controls still run (`--time-tree` alone, Mode-1 `--bl-prior-rate` alone).
- **★ The 7 gates are RETIRED, not re-baselined** — they asserted engine==runMCMC on a composition
  NEITHER tier now permits, so their green had been coming from the defect.  Same shape as the F4.4
  non-vacuity cell.  Replaced by a LIVE assertion that the composition is REFUSED.
- **⛔ THE RULE THAT LET ALL THIRTY ACCUMULATE, and it is in this file:** *"no engine source change
  ⇒ no backstop owed"* is sound for wasm STALENESS and FALSE for the backstop — a **jest** suite
  whose reference leg calls `buildTargetConfig`, so a TS-only validator change reaches it with no
  Rust edit at all.  The predicate is **"does the change move EITHER leg?"**  ⚠ And a deliberate
  tier divergence must be declared IN THE GATE in the same commit; recorded only in a plan doc, it
  is indistinguishable from a regression.

### ★★★ TEMPERING WAS ON THE WRONG MODEL, IN ONLY SOME MOVES — and β=0 was secretly load-bearing for TEN prior cells (2026-12-16)
Owner correction: *"we very clearly discussed having tempering apply to the substitution model but
not the indel model; my assumption was that this would apply to all moves … It should … apply
universally to the substitution model only."*  ⇒ port-debt **I-2 was MIS-FILED by me as a reference
modelling QUESTION; it is a DEFECT**, on two independent axes.
- **⛔ WHAT WAS WRONG.**  `betaPower` was documented as *"the F4.4 linear β-power on the TOTAL
  likelihood"* and applied as ONE multiplier at `mcmc-runner.ts`'s `evalLL` (+ the term-op `newLL`
  site), with native twins at three `apply_score_accept*` sites.  So it (1) tempered the INDEL
  model, and (2) reached only `treeScale` / `branchSlide` / the term-op arm, because every alignment
  and topology kernel builds its own target from `iterParams`.  ⇒ a rung at β<1 mixed kernels
  reversible w.r.t. DIFFERENT laws and had no single stationary distribution.
- **★★ THE FIX IS TO STOP BYPASSING THE MECHANISM THAT ALREADY EXISTED.**  `getTempSub(params)` →
  `invT_sub·logSub` is applied INSIDE `makeTargetLogLikelihood` (native: `temper_logsub(…,
  mix.t_sub)` inside `engine_likelihood`), so it is substitution-only BY CONSTRUCTION and reaches
  every move automatically — and `runReplicaMCMC` already drives it per rung (`temperatureSub:
  Tsub[c]`).  `betaPower` was the ONE knob going around it.  ⇒ β now enters as `T_sub = 1/β` at ONE
  site per tier (`baseParams`; `state.rs`'s `mix.t_sub`), and the total-likelihood multipliers
  are DELETED.  ✔ β=1 is byte-identical by construction (`temperSubLogL(1,x)` returns `x` by
  identity; `temper(1,ll)` was already the identity) — MEASURED by `golden verify` unmoved.
- **⚠ THE ESTIMATOR'S STATISTIC HAD TO MOVE WITH IT, or the fix is silently wrong.**  A rung now
  samples `p_sub^{β_k}·p_indel·p(θ)`, so `r_k = E[f^{Δβ}]` has **f = p_sub**.  Both tiers re-peel the
  UNTEMPERED `logSub` per sampled history.  ⇒ `log p(D)` RE-BASELINES **−90.49 → −64.71**,
  bit-identical cross-tier on the estimate, every rung increment AND the per-rung acceptance counts.
- **★ AND THAT CLOSED THE I-1 TAIL AS A SIDE EFFECT.**  The old code recovered β>0 rungs by dividing
  the chain's RECORDED total by β while β=0 used a different series (the reference re-PEELED each
  history) — two routes for one quantity, the carried-vs-recomputed seam.  ONE route now ⇒ the
  ~7e-16 `logSE` difference is GONE: both tiers read `0.08691711056620122`.  ⛔ My register note had
  blamed *"float-order inside the resample reduction"* — a GUESS stated as a finding, and WRONG: a
  localisation probe feeding both tiers the SAME synthetic rungs gives bit-identical estimator AND
  SE, which is now a permanent gate so the next SE divergence localises in one run.
- **⛔⛔ THE BIG FINDING: `β=0` WAS DOING DOUBLE DUTY, AND TEN PRIOR-RECOVERY CELLS DEPENDED ON THE
  SECOND MEANING WITHOUT SAYING SO.**  It meant *"the stepping-stone reference rung"* AND *"turn the
  likelihood off"*.  Those cells document themselves as **"belt AND braces"** — empty sequences PLUS
  β=0.  ✔ **The belt does not exist**: empty sequences remove `logSub` but NOT `logIndel` (TKF92
  still scores the empty→empty alignment per branch, and that score depends on the BRANCH LENGTH —
  under a time-tree, on the very ages/rates being recovered).  β was carrying all ten alone.
  ⇒ 6 Rust sites + 5 TS cells now set an EXPLICIT indel-off (`indel_off` / `electricMonkIndelTarget()`).
  ✔ PROVEN: `stat_branch_length_prior` FAILED under the change and passes 2/2 with the explicit
  switch (its own header records the cost of losing it — *"a stable, plausible, wrong answer"*, mean
  1.84 vs 2.0); TS `_stat_timetree_clock_prior` recovers `meanP 0.3310/0.3333, varLogR 0.2494/0.25`.
- **⚠ A SECOND BYPASS LOOKED WORSE AND IS FENCED — I was one step from an 18-site refactor on a
  false premise.**  Only **1 of 10** `SubFactor` arms applies `t_sub`; the nine OWNER arms drop it,
  where the reference tempers them.  ✔ UNREACHABLE: both routes to a non-1 `T_sub` refuse exactly
  those owners (`marginal-likelihood` accepts none; replica carries only `--sample-raser` /
  `--sample-mutsel` / `--sample-gy-omega`, which are precisely the three that take the FOLDED arm).
  ⛔ The deferral's wording — *"an exotic combination"* — is what nearly misled me; it is not exotic,
  it is fenced, and that is now CHECKED (`move_classes.rs::sub_tempering_reachability`, with an
  unmapped arm a hard panic and a non-vacuity leg on the three replica carries).
- **⛔ A SERDE TRAP, caught by a panic:** β=0 ⇒ `T_sub = ∞`, and `format!` renders that `inf`, which
  is NOT valid JSON (serde would write `null`, equally unreadable) — the same non-finite trap W2-1
  hit with `--dump-engine-config`.  ⇒ β is carried as **β ITSELF** (finite on all of [0,1]) and the
  infinity reconstructed engine-side.
- **⚠ The two-hop `native-cli-parity` leg had to be re-matched AGAIN** (it reimplemented the old
  statistic) — second time this month for the same cell, and this time caught BEFORE shipping.
  *A two-hop gate is only as right as the leg it is matched to.*
- **⬜ ONE SCOPE QUESTION LEFT OPEN DELIBERATELY:** the owner's wording reads as a statement about
  tempering IN GENERAL, and `temperatureIndel` (the MC³ replica axis) still tempers indel per
  transition.  This fix covers `betaPower`, which is what the report that prompted it was about;
  removing the MC³ indel axis is a larger, DB-gated change and is NOT assumed here.
- **⛔⛔ CORRECTION, SAME DAY — THE FIRST CUT DELETED 5 MULTIPLIERS OF 47 AND LEFT β SPELLED TWICE.
  The backstop found it; nothing else could have.**  The engine carried TWO independent β channels:
  the pre-existing `X5Cfg.beta_power` → `EngineState.beta_power` → `temper(bp,·)` at **~39 term-op
  accept arms + the dated SA toggle + the ESJD target + the recorded logL**, and the NEW
  `X5Cfg.beta_sub` → `mix.t_sub`.  ✔ `run.rs` set BOTH ⇒ a native β<1 run with any parameter slide
  computed `temper(β, β·logSub + logIndel)` — substitution tempered TWICE, indel ONCE.  ✔ A direct
  `engine_move_chain('{"beta_power":β}')` got the opposite: `beta_sub` fell to serde-default 1.0, so
  the engine kept the RETIRED semantics while TS had moved.  Two symptoms, one root cause.
  **⛔ WHY THE CROSS-TIER log p(D) CELL WAS GREEN THROUGHOUT:** `marginal-likelihood` samples NO
  parameters, so its chain reaches `apply_score_accept` (fixed) and **never a term-op arm**.  The
  bit-identical result was measuring the one path the change had touched — the fixture, not the
  gate, was the blindness.  **★ FIXED STRUCTURALLY:** `temper()` and `EngineState.beta_power` are
  **DELETED**, so β has ONE spelling and ONE point of application (`temper_logsub` inside
  `engine_likelihood`); an arm cannot bypass β by forgetting a multiplier that no longer exists.
  `MoveChainOut.log_likelihood_untempered_thinned` is deleted too (it carried a TEMPERED value under
  that name once β moved inside the likelihood — Pattern 8), with its dead twin
  `stepping_stone.rs::recover_untempered_rung`.
- **⚠ AND THE F4.4 2b GATE'S OWN LEG REIMPLEMENTED THE RETIRED STATISTIC IN TYPESCRIPT** (`÷β` for
  β>0, a second series for β=0), so it certified the old semantics after both tiers had moved.
  **THIRD two-hop leg this month** to need re-matching to its own subject; re-pointed at
  `engine_run_mcmc_native` + `engine_log_sub`, the same shape as the `native-cli-parity` leg.
- **⛔⛔ AND THE F4.4 GATE'S FIXTURE HAS NO HOMOLOGY — a NEW gate-blindness entry.**  ✔ MEASURED:
  `gappedDna`/`gappedProt`/`gappedProt8` as handed to `engine_move_chain` carry `pairs: []` on EVERY
  branch, so every MSA column is a SINGLETON and `logSub == Σ log π(residue)` — a CONSTANT.
  `engine_log_sub` is BIT-IDENTICAL at 0.01× / 1× / 1.5× / **100×** branch lengths.  ⇒ β, now the
  SUBSTITUTION temperature, **cannot flip an accept there by construction** — and the old
  non-vacuity cell (*"β=0.3 accept pattern ≠ β=1"*) was **WITNESSING THE DEFECT**: it passed only
  because β scaled `Δ logIndel`, which the chain does move.  ★ Replaced by a SHARPER assertion, the
  exact law `cur_ll(1)−cur_ll(β) = (1−β)·logSub` against a Σ log π computed in the test (no shared
  code), at β ∈ {0, 0.3, 0.7} to 1e-9, with the fixture precondition `matchPairs == 0` asserted so a
  future fixture gaining homology fails LOUDLY instead of going quietly weak.  ⚠ ⇒ that gate's nine
  cross-tier cells also compare two tiers scaling a CONSTANT; what validates β against a MOVING
  logSub is `native-cli-marginal-likelihood-cross-tier`, whose movers build homology.
- **⛔ 30 OF THE BACKSTOP'S 42 FAILURES ARE NOT THIS CHANGE'S** — β=1 chains are provably untouched
  (`temper(1,·)` / `temper_logsub(·,1)` are early-return identities).  21 §X2 + 2 §X1 come from the
  Dec 12-13 minimal-envelope DB fixes (up to **3.46 nats**, `accMismatch` 5 — a one-sided
  re-baseline), 7 §29 from `7f8e2397`'s ownership guard.  ⇒ port-debt **I-4**.  ★ **THE RULE THAT
  FAILED IS IN THIS FILE:** *"no engine source change ⇒ no backstop owed"* is sound for wasm
  STALENESS and FALSE for the backstop — it is a **jest** suite whose reference leg calls
  `buildTargetConfig`, so a TS-only validator change reaches it with no Rust edit at all.  The
  predicate is **"does the change move either leg?"**, not "did `rust/src/` move?".
- **GATES:** cargo **872 passed / 0 failed / 69 ignored across 32 binaries** (`--no-fail-fast`; 871 baseline +2 new guards −1 deleted dead test) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
- **⛔ AND `cargo test` ABORTS AT THE FIRST FAILING BINARY, so the first run of this batch never
  reached the lib at all** — `stat_timetree_priors` failed 3/3 and cargo printed `error: test
  failed`, which truncates the output in a way that reads like a short suite.  ★ CLAUDE.md already
  records this for the GPU tier's explicit `--test A --test B --test C` form; it applies to the
  PLAIN fast lane with no `--test` flag.  ⇒ use **`--no-fail-fast`** when the question is "is the
  suite green".  ⚠ And **"cargo lib 703/0" is not "cargo green"**: the lib is ONE binary of 32, and
  every `stat_*` integration cell, golden tier and CLI gate lives in `rust/tests/*.rs`.
- **⛔ THE β=0 DOUBLE-DUTY SWEEP WAS PARTIAL: 14 SITES, NOT TEN.**  Three more read β=0 as
  "likelihood off" and were missed because no targeted `-t` run touches them —
  `rust/tests/stat_timetree_priors.rs` (which says so in its own doc comment),
  `engine/timetree/state.rs`'s test helper, and `ts/__tests__/timetree-moves.test.ts`.  All three
  now switch the indel model off EXPLICITLY.
  **UNMOVED** · `native-cli-parity` + the cross-tier cell **78/78** · `mcmc.test` +
  `posterior-stepping-stone` **40/40** · `timetree-moves` 6/6 · `stat_branch_length_prior` 2/2 ·
  `_stat_timetree_clock_prior` 1/1 · both clippy seam-gates 0 · typecheck 0.  ⛔ **ENGINE SOURCE
  MOVED**, so this owes — and carries — a **wasm rebuild + `WASM-PROVENANCE.json` regenerated in the
  SAME commit**, plus the full `engine-logsub-parity` backstop (its **P2 F4.4** family gates exactly
  this).

### ★★ OWNERSHIP WAS DECLARED IN TWO PLACES, SO EACH VALIDATOR SAW HALF (2026-12-15)
`--time-tree --bl-prior-rate 10` ran on BOTH tiers, exit 0, stderr EMPTY — scoring an iid
Exp prior on branch lengths that are DERIVED (`B = ρ·dur`), on top of the coalescent prior
on durations and the UCLN prior on rates: a TRIPLE-COUNT of the same quantity.
- **⛔ THE ROOT CAUSE IS NOT A MISSING GUARD — the guard exists and is wired.**
  `validateTreePriorOwnership` (`priors.ts:1035`, called from `mcmc-runner.ts:2148` on the
  live path) throws on >1 `ownsTreePrior`.  What was missing is the DECLARATION, and the
  reason it was missing is structural: **ownership is declared on two DIFFERENT objects
  depending on which resource it is.**
  | fact | declared on | so it is visible to |
  |---|---|---|
  | `ownsSubstitution`, `ownsIndel` | `FactorPluginDescriptor` (the REGISTRY) | `checkFactorExclusivity` (reads descriptors, at CLI time) |
  | `ownsTreePrior` | `LogTargetTerm` (the RUNTIME OBJECT) | `validateTreePriorOwnership` (reads terms, at runner start) |
  | who supplies the BRANCH-LENGTH prior | **nowhere** | **nothing** |
  ⇒ the CLI-time check cannot see the tree prior, the runtime check cannot see the factors,
  and neither could see this.  ★ Ian's framing is the fix: *"plugins currently register CLI
  arguments, so they also should be able to register ownership"* — one `claims` field on the
  descriptor, `build()` stamps `term.claims`, both checks read the SAME field.  Designed in
  `doc/proposals/centralized-ownership-registry.md`; DEFERRED to Rust-only, because the TS is
  being retired and a new TS abstraction would be built for the attic.
- **★★ AND THE FIRST FIX DID NOT WORK, which is the reusable half.**  Declaring
  `ownsTreePrior` on `exponentialBranchLengthPrior` left the CLI still at exit 0.  The
  validator was fine — ✔ handed both terms directly it throws.  Instrumenting the live path
  (`OWNERS-PROBE`) showed the Mode-2 term the CLI registers is **`constantCoalescentFixedNe`**,
  and only `constantCoalescentTerm` declared ownership.  ✔ MEASURED across all 13 tree-prior
  modules: **EVERY `*Fixed*` variant omitted it** — `yuleTermFixedLambda`, `birthDeathTermFixed`,
  `fbdTermFixed`, `bdskyTermFixed`, `bdsirTermFixed`, `phydynTermFixed`, `seirPhydynTermFixed`,
  `epiinfTermFixed`, `bdmmTermFixed`, both `growthCoalescent*TermFixed`.  Their docs call them
  "for DB tests", but `constantCoalescentFixedNe` is what the PRODUCTION CLI uses when Ne is
  seeded from the coalescent MLE ⇒ the validator had been blind to the DEFAULT Mode-2 prior all
  along, and two genuine genealogy priors in their fixed forms would not have clashed either.
  **⇒ a factory VARIANT silently omitting a declaration its sibling carries is invisible to
  every gate, because the gate exercises the sibling.**
- **FIXED:** 12 declarations.  ✔ The defect now exits 1 naming BOTH owners; ✔ Mode-1
  `--bl-prior-rate` alone and Mode-2 `--time-tree` alone both still exit 0.
- **GATES:** tree-prior tier-1 **33 suites / 350 tests** · the 4 `native-cli` suites that
  mention both flags **107 tests** · typecheck 0.  ⛔ TS-only — no `rust/src/` change, so no
  wasm rebuild and no backstop are owed (a consequence of the change surface, not a skipped step).
- **⛔⛔ AND A CORRECTION TO THE λ≥μ LANDMARK BELOW: `doc/tex/` STILL DOES NOT BUILD, and the
  reason recorded there was right.**  I claimed twice that it builds and once that the
  `algpseudocodex.sty` note described "a different state".  ✔ MEASURED: run with stdin
  attached, `pdflatex` BLOCKS on its interactive `?` prompt — **2 s of CPU over 10136 s
  elapsed**, `main.pdf` a truncated partial write `pdfinfo` cannot page-count.  Run
  `-interaction=nonstopmode </dev/null`, the FIRST error is `algpseudocodex.sty' not found`,
  exactly as recorded.  That error is RECOVERABLE (LaTeX prompts; EOF pushes past it), so the
  run reaches l.2887 and dies on a SECOND, genuinely fatal error — which is what I mistook for
  the blocker.  ⇒ **always build the spec `-interaction=nonstopmode </dev/null`; a detached
  build hangs instead of failing, and a partial `main.pdf` reads as success.**
- **★ The second error WAS real and is FIXED:** `\sigmainvariance` is defined at `:233` as
  `{$\sigma$-invariance}` — it carries its OWN math delimiters — and `:2887` wrapped it again
  as `$\sigmainvariance$` ⇒ `$$\sigma$-invariance$`.  Exactly ONE site was wrapped (`:3320`
  is correctly bare).  ✔ VERIFIED IN ISOLATION, independent of the missing package: the old
  form fails `! Missing $ inserted.` rc=1, the fixed form compiles rc=0 and renders
  `σ-invariance-preserving`.  ⚠ The `\indelhyper` amendment and this fix remain
  BUILD-UNVERIFIED until the package is installed (`tlmgr` cannot: `verify_checksum: -5`).

### ★★★ THE λ≥μ CLAMP, AND THE NON-TERMINATING TRIAD LOOP IT HID (2026-12-15)
A `--minimal-realign-envelope` A/B measured at ~22 min ran for 18+ hours.  The chain had not
slowed down — it had STOPPED, in a loop whose only exit is a draw that can never be taken.
- **⛔⛔ THE DEFECT: `rng() < NaN` is FALSE in IEEE-754, so a NaN probability silently selects
  the `else` branch EVERY time.**  `triad_restore_null_state` (`engine/align/triad.rs`) re-inserts
  geometric null states until the DIRECT step is drawn (`if k == i { break }`).  With `pk0 = NaN`
  the via-null branch is taken forever, and each trip did `restored.insert(0, …)` ⇒ **O(n²)** on a
  buffer growing by one.  ✔ MEASURED at the hang: `trip=1000000, i=0, k=7`, the buffer reading
  `'\a' <repeats 200 times>` (0x07 = `TRIAD_ID`) — ~1.86 MILLION consecutive null states.
- **✔ The cliff is ONE proposal.**  Bisection by exact measurement: n=23600 → 1118 s, n=23800 →
  HUNG; then from the 23600 checkpoint `+150→6 s, +157→6 s, +158→TIMEOUT` ⇒ **iteration 23758**.
  `--checkpoint` writes `rng_hex` (the MT19937 stream position), so `--resume +1` reproduces it
  exactly — that is what made a one-proposal bisection possible at all.
- **⛔⛔ THE CAUSE IS A NEGATIVE BRANCH LENGTH, *not* branch magnitude — and my first attribution
  was WRONG.**  I recorded "the triad matrix evaluates to NaN at that magnitude".  ✔ MEASURED: the
  matrix is FINITE at every `(ell_y, ell_z)` to **1e34**, including the exact hang state.  What
  produces NaN is `t < 0`:
  ```text
    t_mn       #NaN of 169
     0.000e0        0        zero is fine
    -1.000e-12     41        ANY negative value, however tiny
    -1.000e2       68
  ```
  `sample_midpoint_core` computes `t_mn = t_ln − t_lm`; once the stored split exceeds its branch,
  `t_mn < 0`.  ⇒ the guard belongs at the SOURCE: `compute_tkf_indel_logs` now asserts `t >= 0`,
  naming the offending length.  ✔ Iteration 23758 now fails in **0 s, exit 101**, printing
  `negative branch length t=-0.6284143230575485`, where it used to run forever.
- **★★ AND `t_ln = 0` COMES FROM A MISSING MAP ENTRY, not from a float cancellation.**  I first
  wrote this up as "a tree-scale sum re-derives `t_ln`" — a hypothesis stated as a finding.  The
  real mechanism is one line in `split_and_align`:
  `None => *h_ln.branch_length.get(&make_branch_key(l, n)).unwrap_or(&0.0)` — **an ABSENT branch
  silently defaults to length 0**, so `t_mn = 0 − t_lm = −t_lm`.
  ★ The discriminator was in the evidence and I read past it: `|t_mn|` and `t_lm` are the **same
  f64 to the bit** (`3fe41bf85abbd844`).  A cancellation lands on exactly `−t_lm` by coincidence;
  a missing-key default produces it BY CONSTRUCTION.  Consistent: the gdb frame is
  `split_and_align(l=9, m=15, n=12, …)` and the snapshot has **no (9,12) branch at all**.
  ⚠ **INFERRED, NOT YET INSTRUMENTED** — and the open question is bigger than the default: *why is
  the rewind splitting a branch that is not in the history?*  That is a structural defect in
  `align_subtree_rewind_splits`; the `unwrap_or` only converted it into a silent `t_mn < 0`.  The
  assertion makes it LOUD; it does not explain it.
- **⛔ THE ENABLING CONDITION: `--bl-prior-rate` defaults to 0 on BOTH tiers**, which
  `doc/tex/main.tex` itself calls *improper-uniform*.  The likelihood saturates past a few
  substitutions, so nothing restrains branch length: ✔ lengths ran **1.3e6 → 3.3e22 → 6.3e32**
  with `logL` FLAT at ≈−5670 and the alignment unchanged at ~578-780 columns.
- **✔ HYPOTHESES REFUTED BY MEASUREMENT — do not re-open:** memory leak (RSS **+0.00 MB over 90 s**);
  a growing per-iteration scan (the incremental cost per iteration DECLINES 56.0→55.2→54.5 — a
  quadratic would rise); blocked on I/O (`cpu/elapsed` = 1.00-1.01 on all six); DP size
  (`--max-seq-length 450` did NOT fix it); **branch length per se** (the 3.3e22 state measures
  **9.33 G Ir, 47.2 ms/iter** — *faster* than healthy, which refuted my own causal claim); ₂F₁ series
  convergence; Padé squarings.  ★ Ian's own wager ("a branch-length or sliding move") was refuted
  by the stack: it is `align_subtree_rewind_splits`.
- **THE λ≥μ CLAMP (the condition that let the chain reach that state).**  `if lambda >= mu { mu =
  lambda * 1.1 }` — an ad-hoc silent rewrite with a magic constant, at 4 sites, 2 per tier.
  ✔ **All NINE shipped model files declare `insrate: 0.01, delrate: 0.01`**, so the clamp fired on
  EVERY one and `delrate` was a **dead field across the entire fixture corpus**.
  ⛔ Ian (2026-12-15): *"it is safest to have the parser reject if lambda>=mu even if the caller is
  not seeking lambda or mu"* ⇒ the refusal is **UNCONDITIONAL, in the parser**, not at the binding
  call sites.  A file declaring `λ ≥ μ` is not a valid model file, and whether a given caller reads
  the field does not change that.  (I first shipped the per-call-site design, measuring that 7 of 12
  callers discard the rates; Ian overruled it — correctly: a per-caller obligation is exactly the
  drift class this repo keeps paying for.)
- **★ BYTE-NEUTRAL BY CONSTRUCTION, and MEASURED:** `0.01 * 1.1` has bits `3f86872b020c49bb`, and
  the JSON literal `0.011000000000000001` parses to EXACTLY those bits (`0.011` is one ULP off).
  So the nine files now DECLARE what the clamp was producing ⇒ **6/6 configs byte-identical** to the
  pre-change binary on `-o` AND the full `--trace --thinning 1`.
- **⛔ CORRECTION — TS WARNED; the NATIVE dropped it.**  I reported the rewrite as silent on both
  tiers.  ✔ TS prints *"Warning: insrate (0.01) >= delrate (0.01); adjusted delrate to 0.011000"*;
  the native's stderr is **0 bytes**.  That dropped warning is a separate port-faithfulness defect.
- **★★ THE GOLDEN RE-BASELINE — 34 cells, and EVERY frozen answer bit-unchanged.**  Ian approved it
  explicitly.  The golden tree keeps CONTENT-ADDRESSED copies of its inputs, three of which declared
  `λ == μ`, so the new refusal rejected them: **14 cells FIXTURE STALE** (10 kernel + 4 mcmc).
  ⚠ **The generator HARDCODES those paths**, and its sha256 is recorded in all 30 kernel cells ⇒ the
  generator-sha guard turned EVERY kernel cell `GOLDEN UNTRUSTED`, widening the re-baseline from 14
  to 34.  That is the same price W4-1 paid, and it is the guard working.
  ✔ After re-addressing (`9293e049→cd3ecd72`, `f91d6ccd→3712ac6a`, `0de85233→efa34662`),
  regenerating all 30 mpmath oracles and re-minting 30 kernel + 4 mcmc cells:
  **`golden verify` exit 0 `KNOWN DEFECT=3 OK=41`, identical to HEAD**, and **14/14 frozen answers
  BIT-UNCHANGED** — only `date`, `file`, `git_sha`, `question_digest` moved.  A per-file assertion
  pins that **`delrate` is the ONLY key that changed** in each input, so "the substitution content is
  untouched" is checked rather than claimed.
- **⚠ A FALSE ALARM IN MY OWN INSTRUMENT, worth recording:** the answer-diff first reported "4 mcmc
  artifacts MOVED".  Every sha and value was identical — the snapshot JSON had round-tripped Python
  tuples into LISTS, so `("a", None) != ["a", None]`.  Caught only by printing before/after instead
  of trusting the verdict.  *Normalise both sides through the same round-trip before comparing.*
- **O(n²) → O(n):** all four `insert(0, …)` prepends (`triad.rs` ×2, `kernels.rs` ×2) are now
  `push` + ONE `reverse`.  ⚠ `smide_traceback` has an EARLY return (`NoTracebackPathError`) that
  must reverse too — I nearly shipped it returning a reversed vector.
- **GATES:** cargo **851 passed / 0 failed** (⚠ a RE-MEASUREMENT: the 848 recorded at §X4 was stale
  from the intervening commits — ✔ my diff moves ZERO `#[test]` lines, so none of the +3 is mine) ·
  `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` · both clippy seam-gates 0 · typecheck 0 · new gate
  `indel-rate-domain` 3/3, **proven to bite**: substituting the one-ULP-off `0.011` fails ONLY the
  bit-identity test while `insrate < delrate` stays green — so the weak assertion alone would have
  passed a silent re-baseline · both tiers refuse `λ==μ` and `λ>μ` at exit 1 on a shared needle.
  ⛔ **ENGINE SOURCE MOVED**, so this owes — and carries — a wasm rebuild + `WASM-PROVENANCE.json`
  regenerated in the SAME commit.
- **⚠ The spec build could NOT be verified**, and that is a limitation not a pass: `pdflatex` fails on
  a missing `algpseudocodex.sty` at line 8, and ✔ the UNMODIFIED `main.tex` fails identically ⇒ a
  pre-existing toolchain gap.  Every macro the new paragraph uses is already in use in the file and
  both `\secref` targets resolve, but that is inspection, not a build.

### ★★★ §X4 — the alignment envelope was MASKED per cell, never ITERATED (2026-12-12)
Ian: *"visits?  The alignment envelopes are designed so as to be fast to iterate over.  They
shouldn't need to be calling visits all the time."*  Correct, and the code said so in its own
comments.  `doc/findings/envelope-iteration-not-membership-2026-12-12.md`.
- **⛔ `build_probspace_forward_matrix_enveloped` sized BOTH loops at the full `(lx+1)×(ly+1)`
  rectangle** and masked each cell with THREE calls to the VIRTUAL `env.visits(i, j, state)`
  (`&dyn Envelope` ⇒ non-inlinable), then paid a 3-way row-max compare and a 3-way rescale multiply
  on every one of those cells too.  ✔ MEASURED on BB12029 `nniAlign`: the band is **3-17 %
  occupied**, so 83-97 % of the iterations were on cells that are never written.
- **★ THE ACCESSOR ALREADY EXISTED ON BOTH TIERS, WITH NO CONSUMER.**  `ts/envelope.ts` carries
  `coordBounds {xbegin, xend, xreach}` saying it is exposed *"to the band-compact / accelerated
  Forward"*; ✔ its ONLY reader is `requireFullEnvelope`, an assertion.  The Rust port dropped the
  field from the trait, and the kernel header asserted *"a genuinely banded envelope is the
  band-compact path (it loops the contiguous `xbegin[j]..xend[j]` band directly)"* — ✔ `grep`:
  NOTHING outside `envelope.rs` read those bounds.  **Pattern 8**, in the one place a reader checking
  for an accelerated path would stop looking.
- **⛔⛔ MY FIRST FIX WAS REFUTED BY MEASUREMENT, and that is the reusable part.**  The obvious
  repair — bound each row by its first and last live column — ✔ covers **93-98 %** of the rectangle.
  `CoordEnvelope` stores per-`y` ranges over `x`, so the band is contiguous along **i per j** (the
  axis the DP has on the OUTSIDE) and a sparse scatter along **j per i** (1000-1500 non-contiguous
  lanes per call).  ⇒ the band must be **TRANSPOSED, not hulled**.
- **SHIPPED:** `Envelope::coord_band() -> Option<CoordBandRef>` (default `None`; only `CoordEnvelope`
  returns `Some`, so `TransposedEnvelope`/`LocalAlignmentEnvelope`/`StatePathEnvelope` correctly keep
  the masked arm).  The enveloped Forward transposes the band into a per-`i` CSR of live `j` ONCE, in
  O(live) integer work with no virtual call, and iterates it — compute, row-max and rescale alike;
  the per-lane predicate is `CoordEnvelope::visits` inlined verbatim as integer compares.
  ⚠ **NO occupancy threshold, deliberately** (the no-invisible-clamps rule): the CSR costs ~2 integer
  ops per LIVE cell against 3 virtual calls per RECTANGLE cell and `live ≤ rect` always, so the
  transpose is never the slower of the two.
- ⚠ **The span is the HULL of `[begin,end)` and `[end,reach)`, not `[begin, max(end,reach))`** —
  load-bearing, because §X2's PASS 3 MIN-composes a feeding row's `begin` and `end` INDEPENDENTLY,
  so `begin` can end up ABOVE `end`.
- **✔ MEASURED (callgrind, Ir — deterministic, no CPU isolation needed):**
  ```text
    minimal-realign envelope      HEAD             X4          ratio
      Envelope::visits         110,349,460        46,044       2396×
      enveloped Forward (self) 187,257,339    74,097,083        2.53×
      whole process          2,586,005,977 2,363,057,807      −8.62 %
    --band-width 20            82,111,973        32,828       2501×  (visits)
                            2,281,335,720 2,164,635,426      −5.12 %  (process)
  ```
  ★ `visits` does NOT go to zero and the residual is the right SHAPE: ~46 K is the §X1 reverse-path
  membership guard, which tests a PATH not a grid.  A zero there would have meant the guard was lost.
  ⚠ **18.6 M Ir off a ~193.6 M minimal-envelope `nniAlign` attempt — about 9.6 %.**  Real, not
  transformative: the DP's remaining gap to BAli-Phy is arithmetic on the LIVE cells.
- **★★ AND IT CHANGES WHAT THE F2.10 PIN IS WORTH BY 257×, which matters more than the speedup.**
  ✔ MEASURED, four cells, `nniAlign`-only, pin OFF (full envelope) vs pin ON:
  ```text
                full envelope     minimal envelope      the pin saves
      HEAD      2,586,483,133       2,585,614,478          0.034 %
      FIXED     2,586,063,641       2,363,252,374          8.616 %
  ```
  ⛔⛔ **At HEAD the pin saved NOTHING (0.034 %)** — the earlier −3 % was the full move mix; isolated
  to the move the pin governs it is ~zero.  ⇒ the pre-§X4 position was not "a cost win offset by a
  mixing loss", it was a **3× RFdist/sec LOSS for nothing measurable**.  ★ The full-envelope column
  is the CONTROL and behaves: 0.016 % between binaries on a path the change does not touch.
  ⚠ **THE F2.10 VERDICT DOES NOT FLIP** — 8.6 % against 0.34× RFdist/sec is still a bad trade, and a
  move-proposal change is judged on RFdist/sec never on cost ([[minimal-envelope-topology-mixing-loss]]).
  What changed is that the cost side is now REAL, so a DISCRIMINATING-PIN variant that recovers most
  of the mixing could be a net win where before it could not have been.
- ⚠ **SCOPE, stated rather than implied: the DEFAULT chain is UNAFFECTED.**  `band_env` returns
  `None` at `band_width = Infinity` with no pins, so a default run takes
  `build_probspace_forward_matrix` and never called `visits` at all.  This helps
  `--minimal-realign-envelope` and a finite `--band-width` only.  ⚠ Two sibling full-rectangle
  sweeps are NAMED, not fixed, because ✔ measured they have no native caller (`wasm_api.rs` + tests
  only): the log-space `SmideForwardMatrix` (already GENERIC over the envelope, so its predicate at
  least inlines) and the linear-space traceback's `scan_lane`, which pays 3 × O(rect) virtual
  `visits` at ctx-build time.
- **★ THE GATE IS A DIRECT TWO-ARM BITWISE COMPARISON, not a tolerance against an oracle:**
  `probspace_band_compact_is_bit_identical_to_the_masked_sweep` runs the SAME inputs through BOTH
  arms and compares the WHOLE retained state — every `f` cell, every `cum_scale`, `log_forward_internal`
  — by `to_bits()`, over 48 fixtures (2 alphabets × 7 sizes incl. `lx=0`/`ly=0` × up to 4 band shapes
  incl. the §X2 minimal band).  A test-only `MaskOnly` wrapper, whose sole effect is not to expose
  `coord_band()`, forces the generic arm.  ⚠ It carries its OWN non-vacuity floor (≥ 8 fixtures must
  confine to under half the rectangle) so it cannot pass by comparing two full sweeps.
- **GATES:** cargo FAST **848 passed / 0 failed** (+1 = the new bitwise gate) · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy seam-gates 0 · typecheck 0 ·
  **byte-identity HEAD-vs-§X4 on 8 configurations** (default / minenv / band20 / band20+minenv /
  band8 / localenv / localenv+band20 / nniAlign-only+minenv), `-o` AND the full `--trace --thinning 1`,
  all non-vacuous (12-13 distinct `logL`).  ⛔ **ENGINE SOURCE MOVED** (`rust/src/kernels/`, and
  `wasm_api.rs` calls the changed fn), so this owes — and carries — a **wasm rebuild +
  `WASM-PROVENANCE.json` regenerated in the SAME commit**, with `npm run test:wasm-tier`
  **4 of 4 digest-bearing cells** verified against the frozen values (`base-dna 3596ac42a66ac461`…),
  0 failures — the strongest available cross-tier proof the transpose moved no bit.

### W6.A-22 — a `.` or `~` gap character PANICKED the release binary (2026-11-25, found by W6.A-5's review)
Found by the W6.A-5 adversarial review (5 lenses → 43 candidates → 3 refute-by-default verifiers each,
117 agents) and verified independently before fixing.  ⛔ **`.` is the STANDARD Stockholm/Pfam
insert-gap character, so this was reachable from a plain `mcmc -i <pfam.sto>`.**
- **MECHANISM: two different gap sets, four lines apart, in `io/mod.rs parse_tree_and_msa`.**
  `is_gap_token(t, gap_char)` is a SINGLE character (every caller passes `'-'`); `decode_residue` three
  lines later tests the CENTRAL `DEFAULT_GAP_CHARS` (`-`, `.`, `~`) and returns **-1** for all three.
  So a `.` was not a gap by the first test, the decoder said -1, and the only thing in the way was a
  `debug_assert!` — ✔ MEASURED **compiled out of the shipped binary** (`build-info`:
  `debug_assertions: false`), the exact shape Batch C ⑨ converted two of to `assert!` *"precisely
  because the builds are not equivalent"*.  Then `idx as u32` = **4294967295**, truncated to **255** in
  the leaf fill ⇒ *"observed symbol 255 is outside the observation table"*, **exit 101**.
- **✔ MEASURED with a control that proves the measurement has power:** a 4-taxon protein Stockholm whose
  only unusual character is a `.` ⇒ native **101**, reference **0**; same for `~`; the `-` control
  **0 on both and byte-identical**.  `--strict-input` could not help (`.`/`~` are GAPS, not unknown
  residues).  `marginal-likelihood` panicked identically.  ⚠ `--electric-monk` was IMMUNE — its sibling
  parser passes `gaps_as_missing = true` so the decoder returns the WILDCARD, not -1, which is why the
  comment above `parse_tree_and_msa` could credit that sibling with *"always doing it correctly"* while
  describing a broken function.
- **★ FIXED STRUCTURALLY, not by making the two tests agree:** the gap decision is DERIVED ONCE per row
  into a mask that BOTH loops consume.  ⛔ The second half of the defect is why that matters — the
  COLUMN loop had its own gap test, so a `.` was marked PRESENT for a residue the sequence did not
  contain, a length/column disagreement an error-free parse would never reveal.
- **★ The reference's predicate, ported:** `ts/msa.ts` is
  `const isGap = decodeChar ? (c) => !isPlaceholder(c) && decodeChar(c) === -1 : (c) => c === gapChar`
  plus `seq.filter(x => x !== -1)` — under a tolerant decoder the gap test IS *"the decoder says -1"*.
  The 2026-10-28 sweep adopted `decode_residue` and inherited its -1-for-gap return but **ASSERTED the
  -1 unreachable** instead of porting the matching predicate: a half-ported change, not a decision.
- **✔ AFTER:** all three gap chars exit 0 on both tiers with **byte-identical** output, and the native
  gives the SAME answer for all three.  2 cargo gates, both halves proven to bite (the residue half
  reproduces `4294967295` by name; the column half fails on the ALIGNMENT comparison).
- ⚠ **NOT fixed and NOT this item's:** `marginal-likelihood`'s VALUE still differs cross-tier (native
  `-304.830604` vs TS `-171.8375`) — but the `-` CONTROL differs **identically**, so that is a
  pre-existing `marginal-likelihood` divergence unrelated to gap characters.
- **Also from that review, each verified before acting:** `init.rs` still declared the tolerant decode
  DEFERRED-BY-NAME **in the file that implements it** (the increment had retired the same stale claim in
  the test header and in `model.rs` but not there — *a deferral list is only as honest as its
  least-recently-read copy*); my `encode_with_gaps` note claimed it was *"kept because the codon path
  and other callers still take it"* — ✔ both halves false, there is NO codon caller and exactly ONE
  caller; my *"could not re-read its own writer's output"* was false (`init` reads **FASTA only**, the
  writer emits **Stockholm**, so no round trip exists); and `uses_extended` is read by ONE of **FIVE**
  consumers, not four — the fifth being `wasm_api.rs:1554`, which serializes only `parsed.history` and
  so **cannot carry the flag across the WASM boundary at all**, making W6.A-19 a direct input to W9.
  ⚠ One finding was REFUTED by a control I added: `calibrate-weights` reporting a 100%-frozen chain on
  degenerate input does the same on the CLEAN control, so it is a fixture artifact.
- **★ And a NEW NARROWING of my own, declared rather than left silent:** a **non-BMP** character now
  refuses BY NAME.  The port is ASCII/BMP-faithful by a pre-existing repo-wide declaration
  (`sequence.rs`), and for an astral character the tiers differ in COUNT — ✔ MEASURED, reference `arnxx`
  (TWO wildcards, JS iterating UTF-16 code units) vs native `arnx` (ONE scalar), a DIFFERENT alignment
  at exit 0 on both.  W6.A-5's tolerant decode had turned a LOUD refusal into that silent divergence;
  matching instead would mean porting UTF-16 indexing through the encoder AND `n_cols`, i.e.
  re-litigating a declared scope for input that is not biological sequence.
- **GATES:** cargo **361** / 0 · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved · tier-1
  **368/368 suites, 3239/3239** · `native-cli-{init,parity,electric-monk,summed-out}` **98/98** · all
  three clippy seam-gates 0 · typecheck 0.

### Rust-endgame Phase B, increment 15 — W8-4 + W6.A-15: the web registry emitted natively, and a silent auto-imply (2026-11-29)
Plan §3 W8-4, track **B-4** — step (3) of W8-7's flip order, the one it puts LAST because it touches
the web build.
- **⛔ THE ROW UNDERSTATES THE SCOPE: three of the registry's six fields had no Rust home.**  It reads
  as "point the prebuild at the binary", but `registry.json` is not `all_plugins()` — it also carries
  `REGISTRY_SCHEMA_VERSION`, the **closed 9-row `outputTypeTable`** (every plugin `outputs` key
  resolves against it) and `baseModels`.  All three are now data in `cli/web_registry.rs`.  ⚠ Small
  (2.5 kB) but load-bearing: a plugin declaring an output the table cannot resolve renders a BLANK
  panel with no error anywhere, which is why a cargo gate now checks every output resolves.
- **★ WHY IT CANNOT WAIT FOR RETIREMENT:** `scripts/emit-registry.ts` imports
  `ts/plugin-registry-index`, so on the day `ts/` moves to the attic the web build loses the file it
  **cannot start without** — `loadRegistry()` throws and the app renders nothing.
- **⛔ THE ARTIFACT IS COMMITTED, AND `predev`/`prebuild` ARE DROPPED.**  Pointing them at the binary
  would make `npm run build` in `web/` require a cargo toolchain — the exact coupling the flip order
  flags.  A committed artifact + a drift gate keeps the web build dependency-free.  ⚠ The trade is
  named: a descriptor edit no longer shows up in the web until `npm run gen:web-registry` is re-run,
  and the gate is what turns forgetting into a red test rather than a silent stale UI.
- **⚠ `gitSha` IS `null` BY DESIGN, and the reasoning is the interesting part.**  W1-5's
  `--no-provenance` discipline says a committed artifact must not carry a wall-clock/HEAD field.  But
  ✔ measured, `gitSha` IS consumed twice — stamped into every manifest `App.tsx` builds, and shown in
  the UI footer.  So nulling it loses information.  ⛔ The alternative is worse: a sha frozen at the
  last regeneration would make the footer **name a build you are not running**.  **Absent is honest;
  stale lies.**  `--git-sha` stays available for a live regeneration.
- **⚠ `evolmovesVersion` is passed IN, not taken from the crate — a divergence REPORTED, not
  resolved.**  The repo carries TWO disagreeing versions (`Cargo.toml` **0.1.0**, `package.json`
  **1.0.0**) and `App.tsx` stamps this into every manifest.  Emitting `CARGO_PKG_VERSION` would
  silently change what every web-built manifest records — a reconciliation nobody has made, arriving
  as a side effect of moving a generator.  The generator passes `package.json`'s value, so the flip is
  behaviour-neutral; which number is canonical is a release-engineering decision.
- **⛔ BYTE-IDENTITY ACROSS TIERS IS UNAVAILABLE — measured, and pinned as a checked fact so nobody
  writes a gate that cannot pass.**  The reference's plugin objects carry **32 distinct key orders
  across 42 plugins** (they follow each TS object literal) and are not even all subsequences of one
  canonical order; a fixed Rust struct emits ONE.  ⚠ Worse than the options spec's 7 orders.  ⇒ the
  cross-tier gate compares SEMANTICALLY and the committed file adopts the uniform Rust order — which
  is strictly better for a version-controlled artifact, since every future regeneration diffs cleanly.
  ✔ Content was byte-for-byte the same SIZE (79 908 both), i.e. a pure permutation.
- **★★ A JS/JSON BOUNDARY TRAP, caught by my own gate going red: `'k' in obj` and "k is in the JSON"
  are different questions.**  A TS descriptor literally carries `outputDocs: undefined` — the key
  EXISTS on the JS object (so `Object.keys` reports it) while `JSON.stringify` DROPS it.  Comparing
  the live object against parsed JSON reported *"'outputDocs' missing"* for 5 plugins that are in fact
  identical.  ⇒ **JSON round-trip the reference before a key-presence comparison**; the same family as
  `10 === 10.0` being true in JS and false for a typed comparison, which bit W8-7b one increment ago.
- **★ The root `.gitignore`'s bare `registry.json` matched at ANY depth**, so it also caught
  `web/public/registry.json`.  Anchored to `/registry.json`.  ⚠ Its stated reason — *"carries a
  churning gitSha"* — is precisely the property this design removed, which is a pleasing confirmation
  that the determinism decision addressed the real blocker rather than working around it.
- **The DURABLE gate is cargo-side, deliberately.**  The cross-tier comparison against
  `emit-registry.ts` is the only thing that can catch the three tables being transcribed WRONG — and
  it **dies with TypeScript**.  After that the byte gate is the generator vouching for itself (T-2).
  So four cargo tests pin the structural contract: 9 output types, both base models, 42 plugins, every
  plugin output resolving, and the injected `version` (41 registry keys vs the dump's 40), each with a
  non-vacuity floor.
- **★ AND IT CLOSED TWO MORE ROWS.**  **W8-6** (*"expose `impliesTimeTreeMessage` on the Rust descriptor
  struct"*) was already satisfied by W8-7b's widening — which **unblocked W6.A-15**, fixed here: ✔ measured,
  `--yule`/`--birth-death`/`--fbd` auto-implied `--time-tree` with **EMPTY native stderr** against TS's
  one-line note.  ⛔ Not cosmetic — that note is how a user learns their run just became a DATED analysis,
  which changes what every output MEANS.  ✔ After: byte-identical to TS on three priors, `-q` still
  silences it.  ★ The message is DERIVED from the registry so the 12 wordings cannot drift; only the
  flag→field binding is local (clap forces it), so a cargo guard pins the POPULATION and names the
  `if/else` chain as what to update.  ⚠ That chain is faithful ONLY because tree priors are mutually
  exclusive — TS's `selectTreePrior` refuses two at once, as does the native census.
- **⛔ And W8-5 is CLOSED AS A MEASURED NO-OP, its premise false.**  It says `evolmoves build-info`
  *"already emits exactly this class of fact"*; ✔ `build-info` carries **NONE** of kernel-provenance's
  three fields (`hash`/`commit`/`dirty`) and **structurally cannot** know the WASM hash, since it
  describes the NATIVE binary's own compile.  Re-sourcing would LOSE the attestation.  ★ The motive does
  not apply either: `scripts/emit-kernel-provenance.mjs` imports **only Node builtins**, so it survives
  the retirement untouched.  ⚠ The one real observation, recorded: W2-2's committed
  `WASM-PROVENANCE.json` already carries the same three facts for a different consumer (ledger RUNTIME
  vs test-tier STALENESS).
- **GATES:** cargo **414**/0 (+6) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved · tier-1
  **370/370 suites, 3261/3261** · `registry.test` 32/32 · the three censuses 19/19 · the full
  `native-cli` tier **75/75 suites, 770/770 tests** · the 10 tree-prior suites **285/285** · all three clippy seam-gates 0 · typecheck 0 · ✔ drift gate proven to bite
  (hand-editing the committed registry fails naming the line).  ⚠ **`cd web && npm run build` was NOT
  run — `web/node_modules` is absent in this environment.**  The build no longer depends on `ts/` or
  on cargo (it reads a committed file), and `web/src/registry.ts` is untouched, but that is reasoning,
  not a measurement, and is stated as such.  ⛔ No engine source touched — no wasm rebuild, no backstop.


### Rust-endgame Phase B, increment 14 — W8-1b/W8-2/W8-3: the option spec is AUTHORED IN RUST (2026-11-29)
Plan §3 W8-1b/W8-2/W8-3, track **B-4**.  ★ **OWNER DECISION, 2026-11-29: *"authorship moved to Rust
now."***  The 479-entry option spec used to be authored in `ts/options-spec.ts` and dumped INTO the
crate; the arrow now points the other way.
- **⛔ THE ROW'S OWN PROPOSAL COULD NOT SHIP, and that is why the decision mattered.**  W8-1b says to
  DERIVE the spec from the clap definitions in `args.rs`.  ✔ MEASURED: **three keys have NO clap
  representation** — `manifestRole` (which decides whether an option binds a run's identity: the
  checkpoint fingerprint and the posted manifest read it), `group` (11 UI headings; `args.rs` uses
  `help_heading` **zero** times), and the camelCase `key`.  Deriving from clap means inventing
  attributes for all three first.  ⇒ the authored source is **`rust/src/cli/options_spec_table.rs`**, a
  Rust table where those three keys have a first-class home, and **`options_spec_data.json` is DELETED**
  — it existed only to carry TypeScript's answer into the crate.
- **★ THE FLIP IS PINNED AS SEMANTICALLY IDENTICAL, which is the only safe way to move an authored
  artifact.**  All **479 entries × 10 keys** compared pre- vs post-flip: **0 discrepancies, ORDER
  identical, both `parseArg`s intact**.  Order is load-bearing — it is the clap/commander registration
  order, so it IS the `--help` listing order on both tiers — and a cargo gate now pins that each
  command's block stays contiguous, because a future "tidy" that sorted the table would silently
  reorder every help screen.
- **★ PLAN CORRECTION: the 3 web + 8 `ts/` consumers needed NO re-pointing.**  W8-2 budgets for that
  work; it was not owed.  `ts/options-spec.ts` keeps its `OPTION_SPECS` export and becomes a thin
  wrapper (**663 → 200 lines**) over the generated data, so every consumer compiles untouched — ✔
  measured by typecheck + tier-1, not assumed.
- **⚠ `parseArg` CANNOT be generated**, which is why the old dump always carried the note *"minus
  parseArg"*: it is a FUNCTION and the generated module is data.  Exactly 2 of 479 specs have one (both
  `parseFloat`, both `consensus-alignment`), read at exactly ONE call site.  They are reattached by
  `command:key`, with a module-load check that THROWS if a renamed option would silently lose its
  parser — the failure mode a data/behaviour split invites.
- **The emitted file is COMMITTED, deliberately:** the web build must not depend on a cargo binary
  existing, which is the exact coupling W8-4 flags as *"breaks the web BUILD"*.  A committed artifact
  plus a regenerate-and-diff check keeps the web build dependency-free while still making drift red.
- **⚠ THE DRIFT CHECK LIVES IN THE `native-cli` TIER, NOT TIER-1, and the reason is T-17.**  It needs
  the binary, because the binary is what projects the table.  Hosting it in tier-1 would mean either a
  false red on a fresh checkout or — far worse — a **silent skip in the tier most people run**.  ✔
  Proven to bite: editing the authored table without regenerating turns 2 of its 6 tests red, naming
  the first differing line, while the order test correctly stays green.
- **★ One of its six tests exists because a generator must not vouch for itself:** a byte compare only
  proves the file equals the renderer's own output, so a renderer that dropped a field would be
  byte-identical and silently wrong.  A second test compares the committed DATA against the binary
  **entry by entry, both directions** — the shape the sibling registry gate needed one increment
  earlier, where a key-UNION comparison was green over 798 discrepancies.
- **⚠ Field types stay `&'static str`**, which is what made the move provably behaviour-neutral.
  Giving `kind` / `manifestRole` / `command` real Rust enums — so a typo becomes a compile error, the
  one thing a JSON blob could never offer — is a REAL follow-up, NAMED in the table's header rather
  than smuggled into the flip.
- **The W8-1 round-trip tests were REWRITTEN, not deleted.**  Their subject (a committed JSON blob to
  round-trip against) no longer exists, so they now assert what is still true: the projection carries
  all ten keys, every `help` string is substantive (a present-but-EMPTY help would satisfy the old
  key-presence check while destroying the surface CLAUDE.md governs), and `(command,key)` is unique.
- **★ And the W12-0 unit census fired on its own, twice, in the two ways it was built to:** the deleted
  suite's row went STALE, and that row's `subject` cited two files this increment removed — the
  dangling-citation guard naming both.  `STATED_COUNTS` moved 337→336 rows / `tooling-or-io` 91→90 in a
  deliberate edit.
- **★★ A SECOND GUARD FIRED — and it exposed a COVERAGE HOLE IN A TEST NAMED "COMPLETE SURFACE".**
  `native-cli-flag-surface`'s complete-surface probe read `ts/options-spec.ts` as TEXT and scraped it
  with `/command: 'mcmc'[^}]*?cliFlag: "(--[a-z0-9-]+)/g`.  Moving the 479 entries out made it match
  NOTHING — caught only by its own `expect(flags.size).toBeGreaterThan(300)` **tripwire**, without which
  it would have reported *"0 undefined flags"* and been **permanently vacuous**.  ⛔ And the scrape was
  ALREADY wrong: the pattern required `cliFlag: "` to be followed IMMEDIATELY by `--`, so it **missed 9
  of 375** — every option with a SHORT alias, i.e. `-i/--input`, `-m/--model`, `-o/--output`,
  `-n/--iterations`, `-s/--seed`, `-t/--thinning`, `-b/--burn-in`, `-q/--quiet`, `-v/--verbose`: the
  most-used flags in the CLI, never probed by the test whose whole premise is that a hand-maintained
  table *"can only pin the flags someone remembered"*.  ⇒ it now reads the spec as DATA
  (`import { OPTION_SPECS }`), probing **375** rather than 366; ✔ all nine newly-probed flags are in
  fact defined natively, so the hole was latent, not a live divergence.  ★ The reusable point: **a
  source-TEXT scrape depends on where the data happens to live AND on how it happens to be quoted** —
  and a non-vacuity floor is what turns that dependency into a red test instead of a silent one.
- **GATES:** cargo **408**/0 · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved · tier-1
  **370/370 suites, 3261/3261** (−1 suite / −1 test = the retired `options-spec-dump-parity`) · the
  full `native-cli` tier **74/74 suites, 765/765 tests** (+1 suite / +6 tests = the new
  regenerate-and-diff gate) · all three clippy seam-gates 0 · typecheck 0.  ⛔ No engine source touched —
  no wasm rebuild, no backstop.


### W5-48 — `_stat_masco_sbc`: the MASCO slides, and a row that was L only for a harness that now exists (2026-12-09)
**W5 is 68 of 114.**  `mascot.NeSlide` (axis 57) and `mascot.migSlide` (axis 58) ranked against the
term's own joint.  `rust/src/engine/timetree/densities.rs::masco_sbc_tests`.
- **★ SIZE CORRECTION, and it is the third increment in a row to be paid for by W5-46's extraction.**
  The row reads *"the size is L ONLY because of the shared-harness port; the MASCO-specific half is
  S"* — that harness landed two increments ago and is reused UNCHANGED
  (`draw_tree_prior_truth_snis` · `caterpillar_tree` · `snis_resample` · `normalised_rank` ·
  `histogram_ranks` · `chi_squared_uniformity`), so this shipped as **S**.
- **★ THE TREE IS THE DATA, which is what makes it the cheapest SBC in the family.**  The truth
  `(θ⁰, tree⁰)` is drawn from `T(θ, tree) ∝ exp(mascotTerm.logProb)` by SNIS; the chain then FIXES
  `tree⁰` and the deme labelling and moves only `(Ne, migration)`.  So the ranks test `θ⁰ | tree⁰`
  against draws from `p(θ | tree⁰)` — valid because both come from the same `T`.  ⇒ **NO forward
  simulator is in the loop**, so W5-1 is not a prerequisite, which the row flags as true of this row
  alone among the `_stat_*_sbc` family.
- **⚠ The harness's `root_age_prior_rate` is passed `0.0`, NOT a rate.**  MASCO is a COALESCENT, so
  its tree density is proper with no root-age prior — `mascotTerm.logProb` is
  `neLogPrior + migLogPrior + density` and nothing else.  The harness uses the value only as an
  additive term on the ENVELOPE rate, so `0.0` is the correct spelling of "there is no such prior"
  rather than a degenerate one.
- **⚠ A fixed tree also makes this cell immune to W5-47's finding**, which is why it needed none of
  that increment's care: with no structural move there is no second mode, so the engine's per-node
  root-length constant is identical in every state and cancels.  ⇒ **no tilt, and that is consistent
  rather than lucky.**
- **✔ CLEAN:** χ² = 3.67 (Ne[0]) / 3.47 (Ne[1]) / 2.60 (mig[0]) / 6.73 (mig[1]) against 16.27; chain
  ESS median 565 of 800 thinned draws; IS median ESS 343 of 2000 (17 %, against the reference's 2 %
  floor).
- **✔ PROVEN TO BITE, AND LOCALISED:** deleting the NeSlide's Jacobian `z` (axis 57) gives
  **χ²(Ne[0]) = 56.00** with a steep monotone slope `[12, 16, 28, 64]` — failing on `Ne[0]` FIRST,
  the coordinate that axis actually moves.  Plus the W5-46 zero-sigma guard (acceptance bounded
  ABOVE as well as below) and a distinct-value floor.
- ⚠ `ITERS`/`BURN`/`THIN` are 30 000/10 000/25 against the reference's 2500/833/6, and the per-chain
  ESS is GATED — the standing W5-46 obligation that an inherited thinning is not a measured one.
- **GATES:** cargo FAST **835/0** unchanged (the cell is `#[ignore]`d) · cargo STAT **57 passed / 0
  failed** (+1, 132 s) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1
  **370/370 suites, 3271/3271 tests** · all three clippy seam-gates 0 · typecheck 0 ·
  `stat-successor-register` 12/12 after `ported 67→68`, `fixtureTranscribed 14→15`,
  `thresholdInherited 9→10`, `portableAndOwed 4→3` · the tier census 4/4.  ⛔ **TEST-ONLY** — one
  additive `#[cfg(test)]` module; the perturbed `state.rs` was restored **byte-exact**.

### ★★★ W5-47 — `_stat_fbd_sa_sbc`: the integrated FBD-SA kernel, and a REFERENCE tilt that survived every obvious remedy (2026-12-08)
**W5 is 67 of 114.**  The three `(d, ε, ψ)` slides running ALONGSIDE the reversible-jump
leaf↔sampled-ancestor toggle, ranked against the clean conditional posterior.
`rust/src/engine/timetree/densities.rs::fbd_sa_sbc_tests`.
- **★ THE ROW'S NAMED SOFT DEPENDENCY WAS W5-46's DELIVERABLE**, so this is the test of whether the
  extraction paid: `snis_resample` / `normalised_rank` / `histogram_ranks` /
  `chi_squared_uniformity` are reused UNCHANGED.
- **★ THE TRUTH DRAW IS THE CLEAN CONDITIONAL FORM.**  In FBD the sampling times `(t_f, t_g)` are
  **DATA**, so at fixed times there is NO θ-dependent times-normaliser — the subtlety that forced
  W5-46's crBD truth to be drawn from the full joint.  ⇒ SNIS over
  `p(θ, structure | t_f, t_g)` with the proposal `θ ~ prior, mode ~ Bern(½), t_p ~ U(t_f,t_g)`, so
  the weight is simply `density − log q(structure)`.
- **⛔⛔ THE FINDING — A MODE-DEPENDENT LIKELIHOOD CONSTANT THE TRUTH DRAW OMITTED.**  An empty
  history kills `engine_log_sub` and the per-branch indel loop, but NOT the per-NODE term
  `−(deg−1)·tkf92_root_length_log_prob(0, …)` — and the two modes have **DIFFERENT NODE SETS**:
  `Σ(deg−1)` is **2** in SA mode against **3** in leaf mode.  It is constant in `(d, ε, ψ)` and in
  the node times, so it cancels in every slide's accept ratio — but **NOT between the MODES**, so a
  truth drawn from `fbd_log_density_sa` ALONE scores a different mode balance than the chain.
- **✔ MEASURED, and the diagnosis is the reusable part: it survived BOTH obvious remedies.**  Rank
  bin 0 read **92 of 300** against an expected 75 for `d`, across TWO independent seed bases,
  pooling to **χ²(d) = 15.68** over 600 replicates (p ≈ 0.001) — and it was **UNMOVED by 6× the
  burn-in** (120 000/60 000, chain ESS 982 of 1200) and **UNMOVED by decoupling the chain's
  structure start from the truth's**.  ⇒ *a mis-specified reference and a slow chain produce the
  same histogram*, so neither experiment could have found it; what found it was asking what differs
  BETWEEN THE MODES.  ✔ With the constant added the signature is GONE: `d = [66, 85, 82, 67]`
  χ² 3.92, `ε` 6.53, `ψ` 3.07.  ★ Same verdict, reached the same way, as W5-27's first-order
  quadrature — **suspect the oracle before the kernel**.
- **⛔⛔ NON-VACUITY FOR THE RJ HALF, which is what separates this from a crBD cell:** the three
  slides would rank perfectly uniformly on a chain whose TOGGLE never fired.  ✔ pooled
  **P(SA) = 0.3394** and **300/300 replicates VISIT BOTH MODES**, both asserted.  Plus W5-46's
  zero-sigma guard — acceptance bounded ABOVE as well as below, and a distinct-value floor.
- **✔ PROVEN TO BITE, AND LOCALISED:** deleting the serial-rate slide's Jacobian `ln(ψ′) − ln(ψ)`
  (arm 33) gives **χ²(ψ) = 193.55** with a steep monotone slope `[6, 48, 76, 170]` while `d` (3.49)
  and `ε` (3.60) stay CLEAN.  ★ The per-parameter rank histogram names WHICH move broke; a pooled
  scalar cannot.
- **⚠ TWO CONSTRUCTION DIFFERENCES, both declared, both in the safe direction.**  (1) **No separate
  `t_p` resample** — the toggle's own `sa→leaf` arm draws exactly `t_p ~ U(t_f, t_g)`, so `t_p`
  refreshes on a flip rather than every fourth iteration.  ⛔ The obvious alternative is WRONG:
  `w_node_height` would, in SA mode, slide the sampled ancestor's own **sampling-date** age (debt
  row H-8).  (2) **The chain's structure start is drawn FRESH**, and `run_mcmc_native` already
  re-seeds `(d, ε, ψ)` from their hyperpriors — so the chain is independent of `θ⁰`, removing the
  exchangeability coupling behind the alignSubtree spike.
- ⚠ `ITERS`/`BURN` 120 000/60 000 against the reference's 8000/2000 is NOT needed for correctness
  (the tilt is unmoved by burn-in); it is kept from the diagnosis because it buys a chain ESS of
  982 of 1200 draws against 583 of 1000.  The per-chain ESS is GATED, as in W5-46.
- **GATES:** cargo FAST **835/0** unchanged (the cell is `#[ignore]`d) · cargo STAT **56 passed / 0
  failed** (+1, 125 s) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1
  **370/370 suites, 3271/3271 tests** · all three clippy seam-gates 0 · typecheck 0 ·
  `stat-successor-register` 12/12 after `ported 66→67`, `fixtureTranscribed 13→14`,
  `thresholdInherited 8→9`, `portableAndOwed 5→4` · the tier census 4/4.  ⛔ **TEST-ONLY** — one
  additive `#[cfg(test)]` module; the perturbed `state.rs` was restored **byte-exact**.

### ★★★ W5-46 — `_stat_bd_sbc`: generative SBC of the crBD slides, and the thinning that had to be MEASURED (2026-12-08)
**W5 is 66 of 114.**  `rust/src/engine/timetree/densities.rs::bd_sbc_tests`, on a NEW shared SBC
harness in `stat_harness.rs` (`draw_tree_prior_truth_snis` · `caterpillar_tree` ·
`interval_ages_asc` / `_tree_len` · `snis_resample` · `normalised_rank` · `histogram_ranks` ·
`chi_squared_uniformity`) — extracted BEFORE a second copy existed, since four rows want it.
- **★★ IT ANSWERS THE QUESTION THE PREVIOUS INCREMENT LEFT OPEN.**  The alignSubtree SBC finding's
  scope correction said the rank-0 spike should NOT be assumed to generalise to the parameter-space
  SBC rows.  ✔ MEASURED: it does not.  **χ²(d) = 1.12, χ²(ε) = 4.19** against 16.27, bins
  `d = [68,78,74,80]` and `ε = [76,89,69,66]` against an expected 75.
- **⛔⛔ BUT THE OBLIGATION THAT CORRECTION ATTACHED FIRED ON THE FIRST REAL RUN.**  At the reference's
  own `ITERS 9000 / BURN 3000 / THIN 6` the thinned `d` series has a **median ESS of 91 of 1000
  draws** — an integrated autocorrelation time of ~11 thinned steps — so its draws are nowhere near
  independent and the rank null does not hold at its own settings.  ⛔ **Thinning alone cannot fix
  that**: ESS is a property of the CHAIN, so thinning only shrinks `n`.  ⇒ the chain is LENGTHENED to
  60 000 / 10 000 / 50, measured **p05 492 / median 679 of 1000**, and the ESS is GATED — a check the
  reference does not have.
- **★ A CONSTRUCTION DIFFERENCE that is an IMPROVEMENT, found by measurement.**  The reference starts
  its chain AT the truth; ✔ `run_mcmc_native` **RE-SEEDS `(d, ε)` from the hyperprior** and the wire's
  values do not survive.  For SBC that is the better construction: a chain started at the truth makes
  `(θ⁰, θ_1, …, θ_S)` a stationary MARKOV sequence — reversible but NOT exchangeable — which is
  exactly the coupling behind the alignSubtree spike.
- **★ WHY THE PRODUCTION CHAIN CAN EXPRESS THIS TARGET** where the FBD-SA row's first cell could not:
  ✔ with an EMPTY history `engine_log_sub` has no column to peel and `engine_log_indel`'s per-branch
  loop is empty, leaving only the per-node `−(deg−1)·tkf92_root_length_log_prob(0, …)` — a CONSTANT in
  `(d, ε)` and in the node times, so it cancels in every accept ratio and every rank.  Checked, not
  assumed.
- **⛔⛔ AND A NO-OP THAT REPORTS 100 % ACCEPTANCE — the W5-7 zero-rate class in a new place.**  With
  `bd_slide_sigma` left at serde's `0.0` BOTH slides are exact no-ops: **9000 proposed / 9000
  ACCEPTED**, exit 0, `log_hr = 0.0000` every iteration, and the chain never leaves its seed.  ⇒ the
  cell bounds the acceptance rate **ABOVE as well as below** (100 % is the tell, not an absence of
  moves) and asserts a per-chain distinct-value floor.  ⚠ TS's default is `initialSigma = 0.3`
  (`birth-death.ts:340`); serde's is 0.
- **✔ PROVEN TO BITE:** deleting the diversification slide's Jacobian `ln(d′) − ln(d)` (arm 31) gives
  **χ²(d) = 214.32** and χ²(ε) = 147.17 — 13× and 9× the critical value — with a monotone SLOPE,
  `d = [14, 36, 71, 179]`.  ★ That slope is the diagnostic a rank histogram gives and a pass/fail
  scalar does not: a biased sampler tilts it, a mis-scaled one makes it U-shaped or humped.
- **⚠ A SELF-INFLICTED HAZARD, caught by the additive-only diff check:** my `sed` for the slide width
  matched a **PRE-EXISTING wire elsewhere in the same file**, inserting a DUPLICATE JSON key into an
  unrelated cell (`bd_slide_recovery_tests`, which already sets `bd_slide_sigma` further down).  Same
  class as [[never-edit-by-string-index]], by PATTERN rather than index.  ⇒ `git diff -U0 | grep '^-'`
  before believing an edit was additive.
- **GATES:** cargo FAST **835/0** unchanged (the cell is `#[ignore]`d) · cargo STAT **55 passed / 0
  failed** (+1, 64 s) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1 **370/370
  suites, 3271/3271 tests** · all three clippy seam-gates 0 · typecheck 0 ·
  `stat-successor-register` 12/12 after `ported 65→66`, `fixtureTranscribed 12→13`,
  `thresholdInherited 7→8`, `portableAndOwed 6→5` · the tier census 4/4.  ⛔ **TEST-ONLY** — purely
  additive, 0 deletions in engine source; the perturbed `state.rs` was restored **byte-exact**.

### ★★★ THE PERF GATE — an instruction COUNTER, because every correctness gate here is blind to cost (2026-12-10)
Ian: *"any instrumentation or observability enhancements we add to the engine don't slow it down … perhaps
we should build in performance checks earlier."*  ⛔ **The gap is structural, not an oversight: every
correctness gate in this estate is a BYTE-IDENTITY gate, and a byte-identical chain that runs twice as slow
is byte-identical.**  `scripts/perf/instr-gate.mjs` + `rust/examples/perf_probe.rs` +
`scripts/perf/instr-baseline.json`; `npm run test:perf`.
- **⛔ THE TOOL EXISTED AND THE GATE DID NOT, and the bench says so in its own header.**
  `rust/benches/engine_chain.rs` measures the right thing and is explicitly *"NOT a CI gate (shared-runner
  timing is too noisy for an absolute-threshold gate)"* — correct, and it leaves a measurement TOOL with
  nothing enforcing it.  ⚠ Its baselines also live in **gitignored `rust/target/criterion/`**, so they are
  machine-local and die on `cargo clean` — which is how its `p2-pre` figure drifted **~2×** (dna4 54 → 40.25
  ms, protein8 840 → 416.80) with no signal at all.
- **★★ THE INSTRUMENT IS A COUNTER, NOT A CLOCK, and that is what makes it gateable unattended.**
  callgrind counts retired instructions, which for a deterministic program is a deterministic number.
  ✔ MEASURED on the in-memory probe, four runs on a LOADED box: **spread 380 Ir in 4,157,460,618 = 9.1e-8**.
  ⇒ no CPU isolation ([[timed-ab-needs-cpu-isolation]]), no quiet machine, no tolerance fitted to noise.
- **⚠ The determinism is a property of the PROBE, not of callgrind — which is why the probe exists rather
  than reusing the binary.**  ✔ The same count taken over the native CLI spreads by **0.087 % / 0.138 %**:
  the nondeterminism is in the I/O, parse and allocator paths, NOT the engine.  A gate pointed at the CLI
  would need a ~1 % band; this one does not.
- **★★ THE MEASURED ANSWER TO THE QUESTION THAT PROMPTED IT.**  W5-57's proposal recorder sits in
  `align_subtree_move`'s hot path and I argued it was *"inert when off"* — a reading of the code, not a
  number.  ✔ MEASURED: `record_proposal` costs **2,656 Ir over a whole 150-iteration chain = 6.4 parts per
  million**, ~16 instructions per call (a TLS borrow, a bool test, a return).
- **★ PROVEN TO BITE ON EXACTLY THE FEARED DEFECT.**  Planting the realistic instrumentation mistake —
  building the two state keys BEFORE testing the armed flag — gives **+1.047 %, exit 1**, and the
  per-function delta report names **`_int_free` +463,972 · `memcpy` +266,177 · `malloc` +234,756 ·
  `realloc` +29,304**: the signature of allocating two discarded `String`s per call.
- **★ THE DELTA REPORT IS THE POINT, and the first version did not have it.**  `--annotate` initially
  printed the most EXPENSIVE functions — the same list whether or not anything regressed, i.e. it named the
  hot path, not the change.  ⇒ the baseline carries a **40-function profile** (3 kB) and the report sorts by
  **|delta|**, flagging a function absent from the baseline as `[NEW]`.
- **★★ A SECOND METRIC, because one counter is blind to LOCALITY.**  Ir cannot see a change that grows a
  struct or adds an indirection.  ✔ MEASURED: `--cache-sim=yes` is **BIT-IDENTICAL run to run (all nine
  counters)** for +45 % harness runtime ⇒ the blind spot is CLOSEABLE, not merely nameable.  The gate also
  tracks **last-level data misses** (DLmr+DLmw) on a wider band (2 %), since that population is ~1000×
  smaller than Ir and a legitimate change moves it proportionally more.
- **⛔ FOUR DISTINCT VERDICTS, because the right response to each differs** (the `cli/golden.rs` shape):
  **ok** 0 · **REGRESSED** 1 · **FIXTURE STALE** 3 (the probe's trajectory DIGEST moved — comparing the cost
  of two chains that did DIFFERENT WORK is not a measurement, so it is reported, never costed) ·
  **TOOLCHAIN CHANGED** 4 (a different rustc legitimately emits a different count; that is not a
  regression).  All four verified to fire.
- **⛔⛔ THE GATE BUILDS THE PROBE, and that rule was bought with a poisoned baseline.**  While writing it I
  reverted a planted regression in the SOURCE, re-baselined, and froze the **PERTURBED binary's** count —
  because the restore never rebuilt.  Nothing in a measurement of a stale binary says it is stale, and a
  wrong baseline is worse than none: it certifies the regression as the new normal.  ⇒ `buildProbe()` runs
  cargo first, every time (incremental ⇒ ~free when up to date).
- **★ THE BENCH AND THE PROBE SHARE ONE SOURCE, so drift is UNREPRESENTABLE rather than tested.**
  `rust/benches/shared/fixtures.rs` is `include!`d by both, so the two instruments measure the same work by
  construction — the [[hand-maintained-list-drift-class]] closed structurally.  ⚠ It lives in a SUBDIRECTORY
  because cargo auto-discovers `benches/*.rs` as bench targets; and it uses `std::hint::black_box`, not
  criterion's, because the example has no criterion dependency.
- **⚠ THE BAND IS A JUDGEMENT, NOT A STATISTIC, and says so in the header rather than implying otherwise.**
  At 9.1e-8 measured noise ANY band from 1e-6 up is "huge compared to the noise"; 0.5 % is a decision about
  what is worth failing a PR for.  ⇒ the delta is **PRINTED ON A PASS TOO**, so sub-threshold creep is
  visible — a 0.3 % regression every increment is how an engine gets slow with no single change to blame.
- **⚠ NAMED LIMITS, not glossed:** the probe measures the library-DEFAULT **Audit** ExecMode (the native CLI
  runs Throughput, and a probe measuring it would conflate a numerics-tier switch with a cost regression);
  it costs ~23 s (protein) + ~6 s (dna) per run; and a missing valgrind is a **hard refusal**, with even the
  `--skip-if-absent` opt-out printing that NOTHING WAS MEASURED ([[a-silent-gate-is-not-a-passing-gate]] —
  this estate has already shipped a GPU tier where 8 of 13 scripts SKIPped at exit 0).
- **GATES:** `npm run test:perf` **ok on both configs at +0.000 %** on both metrics · cargo FAST **847/0
  unchanged** · all four verdicts verified to fire · the planted regression restored **byte-exact**.
  ⛔ **ADDITIVE AND TEST-ONLY** — a new example, a new script, a new baseline, plus a pure extraction from a
  bench that is in no test tier; no engine source moved, so no wasm rebuild and no backstop are owed.

### ★★★ W5-57 — `_stat_db_report`: the PROPOSAL-level channel (port-debt H-9 CLOSED), and the report's own z-score measured to be the WRONG STATISTIC (2026-12-10)
**W5 is 75 of 114.**  The register calls this row *"NOT a kernel gate"* — a 34-line wrapper that spawns
a 356-line generator and asserts `fs.existsSync` plus three heading regexes.  What made it worth an
increment is what it NEEDED: a readout no shipped channel supplied.
`rust/src/analysis/trace_diag.rs::the_report_reproduces_the_reference_and_its_z_score_is_the_wrong_statistic`.
- **★★★ THE ENGINE CHANNEL — port-debt row H-9, CLOSED, and it was named by TWO register rows.**  The
  chain records only the ACCEPTED trajectory (`run.rs` pushes `state_key_trace` under `if accepted`;
  `EngineState::step` returns `(move_type, log_hr, accepted)`), so a REJECTED proposal left no record
  of WHAT was proposed — and `Q` is a property of the PROPOSAL.  NEW `MoveChainOut::proposal_rows`
  behind `NativeRunConfig::record_proposals`: `(src key, tgt key, log π(src), log π(tgt), accepted,
  move_type)` per proposal, written at `align_subtree_move`'s accept test — the one point where BOTH
  endpoints and both their log-targets still exist, which is EXACTLY the reference's
  `onProposal(h_pre, h_proposed, …, breakdown)` payload.
- **★ It is the `LENGTH_CAP_REJ` shape, deliberately** — a thread-local, zero move-arm surgery beyond
  one call — and **trajectory-neutral BY CONSTRUCTION**, which is stronger than "measured neutral":
  the call sits AFTER `accepted` is bound, reads only values that already exist, returns `()` and
  consumes no rng, so there is no path by which it could reach a float or a draw.  ✔ MEASURED anyway:
  **14 configs byte-identical** pre-vs-post on every layer, including an **alignSubtree-ONLY
  400-iteration chain (400 proposed, 55 accepted) identical on `-o`, the full trace, move-stats,
  both streams and the exit code** — the cell that actually exercises the hook 400 times.
- **⛔ The arm census is DECLARED, not implied** (`proposal_rows_move_types`, pinned by
  `the_proposal_recorder_census_is_declared`): exactly ONE arm is wired, because a recorder that
  silently covered some arms and not others would make an EMPTY pair table indistinguishable from a
  move that never proposed.  ⚠ And the recorder carries MORE than H-9 sized: the FULL key (not the
  lumped one — a visit count compared to a DENSITY needs the fine key, the W5-33 rule) and a
  first-seen history SNAPSHOT per distinct state, bounded by the **355** distinct states rather than
  the 200 000 proposals, so the report can still render each flagged state's MSA.
- **★★ THE CHAIN IS REPRODUCED EXACTLY, and that is the port's faithfulness evidence.**  ✔ The
  reference was RUN FIRST and passes in **800 s**: `Distinct states visited: 355`, `ref ratio
  8.874e+10`, `Biased states (|z|>3, visits ≥ 3): 17`.  The port matches **all three**, and its 17
  flagged rows match the reference's published catalog **ROW FOR ROW** — visits, logπ to 3 dp, z to
  2 dp, in the reference's own |z| order — **in 10.2 s (79×)**.
- **⛔⛔ THE FINDING: THE REPORT'S OWN z-SCORE IS THE WRONG STATISTIC, AND THE GENERATOR NAMES ONLY THE
  SMALLER HALF.**  Its comment blames *"naive Poisson sigma which ignores MCMC autocorrelation"*.
  ✔ MEASURED: that accounts for **2 of 17**.  The dominant term is that a z-score is a NORMAL
  approximation to a Poisson count and **15 of the 17 flagged states have an EXPECTED COUNT BELOW
  ONE**, where it is simply invalid — `σ = √expected` divides by ≈0, so a state seen 3 times against
  an expectation of 0.003 reads **z = 110**.  Only **2** of the 17 lie in the regime where the
  approximation holds (`expected ≥ 10`), and those two are exactly the autocorrelation inflation
  (median **τ = 1.98** ⇒ σ×1.41; z 3.15/3.08 → **1.70/1.78**).  Of the **75** states with
  `expected ≥ 10`, only 2 are flagged; a batch-means σ estimated FROM THE DATA leaves **1**.
- **★ And it connects to a SHIPPED cell: W5-33's occupancy gate PILOT-SELECTS states with ≥30 visits,
  which is exactly this trap avoided.**  Same fixture, same alignSubtree-only chain, same full-history
  key — the two cells are the same question asked with and WITHOUT the guard, so this one measures
  what the guard buys.
- **★ PROVEN TO BITE, including on a defect two shipped cells are blind to.**  A **`π^1.08` accept
  temper — the defect W5-53 and W5-54 both measured TV to be BLIND to — fails the FIRST assertion**
  (`distinct states visited`), so the cross-tier state-count transcript is a sharper instrument than
  an aggregate TV on this fixture.  A recorder that skipped REJECTED proposals (the defect the channel
  exists to fix) fails too.
- **⚠ A DECLARED NON-BITE, measured rather than reasoned.**  `full_state_key` sorts branches
  LEXICOGRAPHICALLY on the decimal packed `BranchKey`, because the reference's is `[...h.tree].sort()`
  — a JS `Array.sort` with NO comparator — ✔ confirmed in the reference's own live output, whose tree
  table reads `134217732, 2, 201326596`.  ★ SECOND instance of the W5-2 landmine, in a different
  function.  ⇒ I claimed it is identity-only; ✔ MEASURED by switching to a numeric sort: **every key
  STRING changes and NOT ONE number does** (355 / 4578 / 17 / 15 / 1 / 75 / 2 / 1.98, all identical).
  So it is pinned because a tidy would break a cross-tier key comparison, NOT because a report number
  depends on it — and the NODE sort beside it is numeric, so the two sorts in one function differ.
- **⚠ Fewer rows than iterations, and that is FAITHFUL:** 217 of 400 on the census fixture, because
  `align_subtree_move`'s three STRUCTURAL rejects return before a proposal exists — which is exactly
  what the reference skips, its hook opening `if (breakdown === undefined) return`.  That the ported
  chain then reproduces its visit counts row for row is the confirmation.
- **⚠ PLAN CORRECTION:** the row's successor field proposed rebuilding the two-endpoint shape *"from
  the sampled-history stream"*.  That could not have worked — the stream is accepted-only, so a
  rejected proposal has no target and no density in it, and the per-pair `nProp` table is precisely
  the part that needs them.  The row's diagnosis (no `onProposal` hook in Rust) was right; its
  proposed workaround was not.
- **GATES:** cargo FAST **847/0** (+1, the fast-lane census; the report cell is `#[ignore]`d) · cargo
  STAT **64 passed / 0 failed** (+1, 10.2 s) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved** · tier-1 **370/370 suites, 3271/3271 tests** · all three clippy seam-gates 0 ·
  typecheck 0 · `stat-successor-register` 12/12 after `ported 74→75`, `fixtureTranscribed 21→22`,
  `thresholdDerived 40→41`, `portableAndOwed 3→2` · the tier census 4/4 after declaring the module
  (34 → 35) and SPLITTING the fast-lane census test into its own module (the W5-36 precedent —
  `no_stat_tier_module_is_only_half_ignored` refuses a declared stat module holding a non-ignored
  test) · W2-1's `SERIALISED_FIELD_COUNT` fired on the new config field and was bumped 109 → 110
  deliberately.  ⛔ **ENGINE SOURCE MOVED**, so this owes — and carries — a **wasm rebuild +
  `WASM-PROVENANCE.json` regenerated in the SAME commit**, with `npm run test:wasm-tier` **4 of 4
  digest-bearing cells** verified against the frozen values.

### ★★★ W5-56 — `_ultrastat_db_3leaf_Kinf`: the chain is DB-CORRECT, samples its own target EXACTLY, and is still 8× wrong — because a FIFTH OF THE POSTERIOR IS UNREACHABLE (2026-12-10)
**W5 is 74 of 114.**  The suite ASSERTS NOTHING (`expect(true).toBe(true)`) — it prints an occupancy
table and a flux table and leaves the reader to draw the conclusion.  Its own header names the three
readings those tables are for: *DB violated ⇒ kernel bug · DB holds AND ratios match ⇒ correct · DB
holds and ratios WRONG ⇒ "mixing is the issue"*.  ✔ The third one holds, and the port makes the whole
decomposition executable.  `rust/src/engine/indel.rs::the_chain_is_db_correct_and_samples_the_reachable_slice_exactly`.
Full write-up: **`doc/findings/realign-internal-length-mode-2026-12-10.md`**.
- **★★★ THE FINDING, in four measured parts.**  **(1) The TARGET is right** — the engine's OWN
  per-cell marginal, enumerated over **445 916** histories from `engine_log_indel + engine_log_sub`
  and sharing no code with Machine Boss, matches the committed oracle to
  **`|ln(engine/oracle)| = 2.3e-4`**.  **(2) DB HOLDS** — accepted flux is symmetric and
  `|ln(n_ij/n_ji)|` **CONVERGES to 0 with chain length**: A↔D **0.1395 → 0.0533 → 0.0022** at
  200 k → 1 M → 4 M.  **(3) The chain samples the conditional of the region it occupies EXACTLY** —
  TV against the `(|P|,|R|) = (2,2)` internal-length slice law is **0.0010**, right to ~2 significant
  figures on all eight top cells INCLUDING the four it appears to get badly wrong: cell
  `0@1,1@0,2@0` slice 0.00336 vs chain 0.0033; `0@0,1@1,2@0` slice 0.00154 vs 0.0015.
  **(4) It NEVER LEAVES that slice** — ✔ 18 997 of 19 000 samples — and the slice carries only
  **0.8081** of the posterior.
- **⛔⛔ ⇒ THE `TV ≈ 0.053` THAT W5-53/-54/-55 ABSORB AS A NOISE FLOOR IS THE ~0.19 OF POSTERIOR MASS
  OUTSIDE THE REACHABLE SET.**  Not Monte-Carlo error, not an ESS floor, and running longer cannot
  touch it: `TV(chain, oracle) = 0.0530` against `TV(chain, slice) = 0.0010`, a **54× ratio**.
  ★ The reference suite's own note that the floor *"does NOT shrink with iterations (100 k → 0.0303 ;
  300 k → 0.0300), 3x iters, no improvement = ESS-, not n-, limited"* is THIS, observed and
  mis-attributed — and I repeated that attribution in the W5-53 landmark.  Both are corrected below.
- **⚠ NOT SPECIFIC TO alignSubtree.**  ✔ Every realign move mix measures the same long-internal share
  of **0.00-0.01 %** and the same cell ratios (`subtree` / `subtree+branch` / `subtree+branch+node` /
  `branch+node`: 0.10-0.26 on the same four cells).  It is the realign FAMILY.
- **⚠⚠ A HYPOTHESIS OF MINE WAS REFUTED MID-INVESTIGATION, and the measurement is what caught it.**
  The obvious reading is *"those cells need long internal sequences"*.  ✔ MEASURED FALSE: splitting
  each cell's mass by `max(|P|,|R|) > 2` shows the two worst cells draw only **0.4 %** of their mass
  from long-internal histories.  The confinement is to `(2,2)` **exactly**, not to "short internals" —
  their mass sits one indel away and is still never visited.  ⇒ *measure the attribution; do not infer
  it from the direction of an effect.*
- **⛔ A MIXING defect, NOT a correctness one**, recorded as debt rather than fixed: claims 1-3 say the
  sampler is right about everything it can reach.  ⛔ And NOT a reason to tighten W5-53/-54/-55 — those
  bounds sit above a STRUCTURAL bias, so tightening them would make three cells flaky while detecting
  nothing.
- **★ PROVEN TO BITE ON TWO DIFFERENT CLAIMS, which is the point of decomposing at all.**
  ```text
    perturbation                      |ln(eng/oracle)|   TV(chain,slice)   flux worst|ln|
    clean                                      0.00023            0.0010           0.1001
    accept tempered to π^1.08                  0.00023            0.0023           0.1335   PASSES
    accept tempered to π^1.50                  0.00023          0.0072 ✗           0.3228   FAILS
    (deg−1) written as deg                     0.28945 ✗               —                —   FAILS
  ```
  The target perturbation fails claim 1 naming *"the target, not the sampler, is the thing to look at
  first"*; the tempering fails claim 3 while **claim 2 CORRECTLY stays green**, because a tempered
  chain is still detailed-balanced with respect to the tempered law.  ⚠ Resolution floor stated:
  `π^1.08` passes at 0.0023.
- **★ AND ASSERTION (4) IS WRITTEN TO FAIL IF THE DEFECT IS FIXED.**  If the internal-length mode is
  ever unstuck, `TV(chain, oracle) > 5 × TV(chain, slice)` goes red and says so by name — because
  W5-53/-54/-55 would then carry bounds calibrated against a bias that no longer exists.
- **⚠⚠ A BOUND OF MINE WAS WRONG AND A PERTURBATION CAUGHT IT.**  I first set the flux bound to 0.30,
  *"2× headroom"* over the clean 0.1001 — and `π^1.5` then FAILED it at 0.3228, which would have been
  a WRONG VERDICT (a tempered chain must not trip the DB check).  The error: `0.1001` is a MAX over
  ~40 pairs whose marginal members carry only ~200 transitions, where `|ln(a/b)|` has sampling sd
  ≈ `2/√(a+b)` ≈ 0.14 — so the max of 40 such draws sits near 0.37 by chance.  ⇒ the bound is the
  estate's OWN `|ln(a/b)| < 0.5`, taken WITH its statistic rather than re-derived.  **A bound on a
  max-over-pairs statistic must come from the WORST pair's count, not from the observed max.**
- **★ The TV bound is POOLED over three seeds, and that was forced by measurement:** a single chain
  reads 0.00098-0.00330 over four seeds against a `π^1.5` perturbation of 0.0063 — a **1.9×**
  separation no single-chain threshold fits inside without being flaky.  Pooling shrinks the sampling
  part by ~√3 and leaves a BIAS where it is (the W5-40 construction).
- **⚠ PLAN CORRECTIONS:** the row's `reference` field described *"three assertions: top-cell ratio
  within 5 %, flux ratio within 5 %, TV < 0.10"* — those are **W5-54's**, not this suite's, which
  asserts nothing; and the row routed the cell to `rust/src/engine/tests.rs` driving
  `align_subtree_move` DIRECTLY, which W5-54 already measured is not cheaply available.  It lives
  beside the W5-45 enumerator it reuses.
- **GATES:** cargo FAST **846/0** unchanged (the cell is `#[ignore]`d) · cargo STAT **63 passed / 0
  failed** (+1, 290 s) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1 **370/370
  suites, 3271/3271 tests** · all three clippy seam-gates 0 · typecheck 0 ·
  `stat-successor-register` 12/12 after `ported 73→74`, `fixtureTranscribed 20→21`,
  `thresholdDerived 39→40`, `portableAndOwed 4→3` · the tier census 4/4 after re-stating the
  `boss_log_z_tests` budget 14.5 → 305 s.  ⛔ **TEST-ONLY** — `engine/align/moves.rs` and
  `engine/indel.rs`'s production half restored **byte-exact** after four perturbations.

### ★★★ W5-55 — `_stat_atomic_alignnodes_gibbs`: the two "oracles" are ONE ORACLE, and WHICH STATISTIC HAS POWER DEPENDS ON THE DEFECT (2026-12-09)
**W5 is 73 of 114.**  AlignNodes ALONE as a single-branch Gibbs kernel — `delete_branch` →
`align_nodes` → `state_path_to_pair_align` → `add_branch`, uniform branch, ALWAYS accept, no
Metropolis step at all.  Every other oracle cell here drives `alignSubtree`; this isolates the ATOM
underneath it.  `rust/src/analysis/state_lumping.rs::atomic_alignnodes_gibbs_tests`.
- **★★ THE CLOSEST CROSS-TIER AGREEMENT IN THE BURN-DOWN.**  The reference was RUN FIRST (49 s):
  `samples 19500 · cells 24/24 · TV 0.0542 · π_A 0.5465 π_B 0.4078 ratio 1.3400`.  The port reproduces
  **every one of those to four decimal places**, in **2.4 s** — unsurprising, since the composition is
  the same four calls in the same order, but it is the strongest evidence yet that the hand-composed
  Rust chain IS the reference's chain.
- **⛔ The reference ASSERTS NOTHING** (`expect(true).toBe(true)`, *"diagnostic only"*), so the port
  DECIDES — `WROTE_THE_MISSING_ASSERTION`, three statistics with derived bounds.
- **⛔⛔⛔ THE FINDING: THE TWO COMMITTED "ORACLES" ARE THE SAME LAW.**  The suite's header proposes a
  three-way reading — *chain ≈ TARGET (standard TKF92) vs ≈ PROPOSAL (the ν-singlet preset) vs
  neither* — and the register repeats that description in two rows.  ✔ MEASURED: `…_01v10v1.json` and
  `…_01v10v1_target.json` hold **the same 101 alignments with BIT-IDENTICAL `log_p`**, the same
  `log_z` AND the same `log_z_exact`, differing only in `name` and `oracle_version`
  (`"(tkf92-target-rebake)"`).  `TV(target, proposal) = 1.8e-15`.  ⇒ the corpus supplies ONE law and
  the discrimination is unavailable from it.  ⚠ **NARROWED by two further measurements: the presets do NOT
  coincide — the base file was simply never a ν-singlet enumeration.**  (a) W5-45 established that its
  `log_z_exact = −9.619516084976244` IS the standard-TKF92 partition function, because the ENGINE
  (which computes standard TKF92) enumerates to it.  (b) The ν-singlet value is **−10.006333**, a
  different number, and ✔ it exists ONLY as a hardcoded constant at
  `_stat_makeTKFLogLikelihood_vs_boss.test.ts:137` — no committed fixture carries a `log_z_proposal`
  field.  ⇒ **the mislabel is in the SUITE HEADERS and the register prose, not in the data**, and the
  corpus has never held the ν-singlet enumeration those four suites wanted to compare against.
  ⬜ **What is left for the owner is narrower:** (i) `…_target.json` is byte-duplicate data under a
  second name whose `oracle_version` is a hand-written string with NO generator in `regenerate.sh`, so
  it cannot be regenerated — keep both files or collapse to one and re-point the three cells that read
  it?  (ii) Should the ν-singlet per-alignment enumeration be BAKED, which is what would make those
  suites' central question answerable?  (W5-45 declared the ν-singlet out of scope on different
  grounds: it is the PROPOSAL preset, so asserting it pins a quantity no production path computes.)  The coincidence is PINNED, so a re-bake that separates them fails the cell and
  puts the reading back on the table; both register rows are corrected.
- **⛔⛔ AND THE SECOND FINDING OVERTURNS THE PREVIOUS INCREMENT'S LESSON: WHICH STATISTIC HAS POWER
  DEPENDS ON THE DEFECT'S SHAPE, not just on the fixture.**  ✔ MEASURED by scaling the branch length
  inside `align_nodes`'s own transition matrix (a Gibbs kernel drawing from a WRONG conditional):
  ```text
    ell×1.00   tv 0.0542   ratio 0.0016   cells 24   clean
    ell×1.02   tv 0.0533   ratio 0.0000   cells 24
    ell×1.10   tv 0.0495   ratio 0.0024   cells 24
    ell×3.00   tv 0.1361 ✗ ratio 0.0087   cells 24
    ell×0.20   tv 0.0939 ✗ ratio 0.0002   cells  8 ✗
  ```
  **The TOP-CELL RATIO — the ONLY statistic with power in W5-54 — is INERT here**, reading 0.0002
  under a 5× wrong branch length.  ★ The reason is structural: W5-54's defect was an accept
  TEMPERING, which re-weights the dominant cells AGAINST each other, and a ratio is exactly what that
  moves; THIS defect shifts mass between few-column and many-column cells, so the top two move
  TOGETHER and their ratio survives.  ⇒ **TV and the SUPPORT SIZE are the statistics with power here,
  and they were the blind ones there.**  The three oracle cells in this module are COMPLEMENTARY, not
  three spellings of one check — which is the answer to "why port the third one".
- **⚠ TV moved the WRONG WAY again at the mild perturbations** (0.0533 / 0.0495 against a clean
  0.0542) — third occurrence in three increments.  The resolution floor is stated: this cell resolves
  a GROSS wrong conditional, not a few-percent one.
- **★ BOUNDS DERIVED** from a four-seed baseline (`tv 0.0536-0.0552`, sd ≈ 0.0007; `ratio relErr
  0.0016-0.0070`; `cells 23-24`) against the measured broken values: TV **0.07**, cells floor **22**,
  ratio **0.02**.  ⚠ The TV margin over baseline is only 1.27× — fine here because the baseline spread
  is 0.0007, i.e. 25 sd, which is why the sd is recorded next to it.
- **★ AND THE TIER CENSUS OVERRULED ME, for the second time in the burn-down.**  I declared the module
  `#[ignore]`d out of habit; `the_stat_tier_budget_is_stated_and_non_trivial` REFUSED it — at 2.4 s it
  is below the 3 s fast-lane budget, so it belongs where it runs per-PR.  Moved rather than weakening
  the guard to fit the cell (the W5-31 precedent).
- **⚠ TWO PLAN CORRECTIONS:** it cannot live in `rust/tests/` (`delete_branch`/`add_branch`/
  `align_nodes`/`History` are all `pub(crate)`), and it is NOT `#[ignore]`d.  ⚠ Also faithful by
  measurement, not assumption: the reference passes the original alignment as a guide *"just for
  completeness"* and says so — at `band_width = ∞` the guide is inert, so the port passes `None`.
- **GATES:** cargo FAST **845/0** (+1 — the cell is in the FAST lane) · cargo STAT **62 passed / 0
  failed** unchanged · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1 **370/370
  suites, 3271/3271 tests** · all three clippy seam-gates 0 · typecheck 0 ·
  `stat-successor-register` 12/12 after `ported 72→73`, `fixtureTranscribed 19→20`,
  `thresholdDerived 38→39`, `portableAndOwed 5→4` · the tier census 4/4 (STAT_TIER_MODULES unchanged
  at 34).  ⛔ **TEST-ONLY** — one additive `#[cfg(test)]` module; `engine/align/kernels.rs` restored
  **byte-exact** after four perturbations.

### ★★ W5-54 — `_ultrastat_chain_vs_oracle_3leaf`: the TOP-CELL RATIO is the statistic with power, and the FLUX is blind BY CONSTRUCTION (2026-12-09)
**W5 is 72 of 114.**  Same fixture and oracle as W5-53, deliberately — what it adds is the two LOCAL
statistics W5-53 measured the aggregate TV to be blind to.
`rust/src/analysis/state_lumping.rs::chain_vs_oracle_tests`, sharing a new `oracle_fixture_support`
module with its sibling so both cells bucket into ONE cell space by construction.
- **★★ THE REFERENCE WAS RUN FIRST and PASSES in 217 s** — `TV 0.0527 · top-cell ratio target 1.3421
  emp 1.3629 (relErr 1.5 %) · DB flux 9355/9319 = 1.004 · 23 of 24 cells · acceptance 96.2 %`.  The
  port reproduces every one: `tv 0.0530 · ratio 1.3717 (relErr 0.0220) · flux 9368/9349 (0.0020) ·
  24 cells · 104 057 accepts vs 103 771`, in **8.8 s**.
- **⚠ THE ACCEPTANCE FIGURES RECONCILE EXACTLY, and the apparent 96 % vs 52 % gap is a DENOMINATOR.**
  The reference `continue`s before proposing whenever `SampleSubtree` returns fewer than two usable
  leaves — ✔ 46 % of iterations here — so it reports 96.2 % of 107 816 NON-SKIPPED proposals, while
  the production path counts every iteration and W5-53 reads 52.1 % of 100 000.  `0.521 / 0.54 ≈
  0.965`.  Same kernel, same rate, different base.
- **⛔⛔ THE BOUNDS ARE RE-DERIVED, NOT INHERITED, and the reason is the DRIVER.**  The reference is a
  HAND-ROLLED chain (`SampleSubtree` → `AlignSubtree` → an explicit `log(rng()) < logHR`), written to
  dodge `runMCMC`'s selectMove draw.  A Rust twin is not cheaply available AND would not be
  bit-identical anyway: **`align_subtree_move` draws its accept from the FORKED CHILD rng where the
  reference draws from the PARENT**, and hand-building its `MoveCtx` would be a second copy of a
  60-line selection assembly whose own comments document the `prop_q`-vs-`scorer_q` trap.  ⇒ the cell
  drives the PRODUCTION path and re-derives — the obligation W5-52 recorded in the row.
- **★★★ THE MEASUREMENT, tempering the accept to `π^k` at the reference's own seed:**
  ```text
    k=1.00  104057 accepts   ratio 0.0220   flux 0.0020   tv 0.0530   cells 24
    k=1.08  103859           ratio 0.0325   flux 0.0016   tv 0.0528   cells 24
    k=1.50  102934           ratio 0.0508 ✗ flux 0.0017   tv 0.0522   cells 24
    k=3.00  100956           ratio 0.0682 ✗ flux 0.0020   tv 0.0505   cells 24
  ```
  **(1) `tv` is blind AND MOVES THE WRONG WAY** — 0.0530 → 0.0505 as the defect grows.  Second
  independent confirmation of W5-53's finding, now at a different chain length.  ⚠ **And W5-56 later
  explained the 0.053 ITSELF:** it is the ~0.19 of posterior mass the realign family cannot reach, not
  a noise floor — which is also why no tempering moves it.
  **(2) The FLUX ratio is blind TO THIS DEFECT BY CONSTRUCTION, and that is CORRECT rather than a
  gap:** a chain tempered to `π^k` is still perfectly detailed-balanced — with respect to the TEMPERED
  law — so its accepted flux stays symmetric at 0.0016-0.0020 for every `k`.  ★ That is **W5-33's
  lemma observed from the other side**, and it is precisely why the oracle-comparing half of the cell
  has to exist.  What the flux half DOES see is an ASYMMETRIC kernel, which the ratio half would
  absorb into a shifted stationary law.  ⇒ the two halves are complementary, not redundant.
  **(3) ⇒ the TOP-CELL RATIO is the statistic with power**, and it responds MONOTONICALLY.
- **⚠ AND W5-53's SHARPEST PIN HAS NO POWER HERE.**  The CELL COUNT reads 24 at every `k`, because
  200 k iterations saturate the 24-cell support; at W5-53's 100 k it moved 21 → 22 → 23.  ⇒ asserted
  as a non-vacuity FLOOR, not an exact pin.  *The same statistic can be the discriminating one at one
  chain length and inert at another.*
- **★ THE BOUNDS, each read off a measurement.**  Baseline over FOUR seeds: ratio relErr
  `0.0036/0.0167/0.0178/0.0220`, flux `0.0010/0.0015/0.0020/0.0051`, tv `0.0524-0.0567`, cells 22-24.
  Ratio bound **0.05** — between the measured baseline max (0.0220) and the measured broken value
  (0.0508); it coincides with the reference's own 0.05, arrived at independently.  Flux bound
  **TIGHTENED 0.05 → 0.02** (4× the measured baseline max; the reference left ~10× slack).  TV stays
  0.10 and is declared blind.  ⚠ RESOLUTION FLOOR stated: `k = 1.5` breaches by only 1.6 % and
  `k = 1.08` passes outright — a GROSS target error, like W5-53.
- **⚠ A stale premise retired by measurement:** the reference's header warns that *"runMCMC gets stuck
  in cell B (5 of 24 cells)"* at this seed.  ✔ The production chain reaches **24 of 24** at 200 k and
  21 of 24 at 100 k.  That observation is from 2026-05 and predates the kernel work since.
- **★ The accepted flux comes from `state_key_trace`** (pushed on iteration 0 and after every accept),
  whose keys are `topology_key :: alignment_key`.  The topology prefix is stripped — and its
  CONSTANCY is asserted, which is itself a check that alignSubtree realigns without regrafting.
- **GATES:** cargo FAST **844/0** unchanged (the cell is `#[ignore]`d) · cargo STAT **62 passed / 0
  failed** (+1, 8.8 s) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1 **370/370
  suites, 3271/3271 tests** · all three clippy seam-gates 0 · typecheck 0 ·
  `stat-successor-register` 12/12 after `ported 71→72`, `fixtureTranscribed 18→19`,
  `thresholdDerived 37→38`, `portableAndOwed 6→5` · the tier census 4/4 after declaring the module
  (33 → 34).  ⛔ **TEST-ONLY** — one additive `#[cfg(test)]` module plus a behaviour-neutral extraction
  of W5-53's fixture helpers into `oracle_fixture_support` (its cell re-run unchanged);
  `engine/align/moves.rs` restored **byte-exact** after three perturbations.

### ★★★ W5-53 — `_stat_alignsubtree_mh_vs_exact`, and the measured fact that its AGGREGATE TV CANNOT FAIL (2026-12-09)
**W5 is 71 of 114.**  The alignSubtree chain against an EXACTLY ENUMERATED alignment posterior —
the register calls it *"the strongest single-fixture correctness check we have"*.
`rust/src/analysis/state_lumping.rs::mh_vs_exact_tests`, the first consumer of W5-52's token half.
- **★ WHY IT IS NOT ANOTHER FLUX CELL, and the measurement that says so is already in this file.**
  Every `_stat_db_*` gate compares the chain to ITSELF (forward flux vs reverse flux), so a chain
  that is detailed-balanced w.r.t. the WRONG law passes them all — ✔ W5-33 measured exactly that:
  tempering this very move's accept to `π^1.08` left **all sixteen** flux cells green.  Here the
  oracle shares no code with the engine: Machine Boss enumerated all 101 alignments of the 3-leaf
  `01v10v1` fixture offline and the answer is frozen on disk with its own `log_z`.
- **★★ THE REFERENCE WAS RUN FIRST and PASSES in 396 s** — `TV=0.0569, maxDev=0.0412, samples=9500,
  cells=21, accept=52.1%` — and the port reproduces **all four**: `tv 0.0570 · cells 21 · reliable 5
  · accept 0.521 (52 067/100 000)`, in **4.0 s**.  ⚠ `maxDev` is 0.0373 against the reference's
  0.0412: the two chains share the seed and the move sequence but their thinning GRIDS are offset by
  9 iterations (Rust records at `(iter+1)%thin==0`, TS filters `(iter−burn)%thin==0`), so they draw
  different 9 500-sample subsets of the same trajectory.  `tv` agreeing to **1e-4** is the tell that
  the underlying chain is the same one.
- **⛔⛔ THE FINDING: THE AGGREGATE TV BOUND CANNOT FAIL ON THIS FIXTURE.**  ✔ MEASURED by tempering
  the accept to `π^k` — a gross, demonstrably-applied defect (the accept count moves every time):
  ```text
    k=1.00  52067 accepts   tv 0.0570   maxDev 0.0373   cells 21   clean
    k=1.08  51957           tv 0.0570   maxDev 0.0393   cells 21   PASSES
    k=1.50  51540           tv 0.0575   maxDev 0.0463   cells 22   FAILS
    k=3.00  50600           tv 0.0561   maxDev 0.0510   cells 23   FAILS
  ```
  **`tv` never leaves 0.056-0.058 against a bound of 0.10** — at `k = 3` it is CLOSER to the
  reference's 0.0569 than the clean run is.  On a 21-cell posterior this flat, tempering
  redistributes mass inside the noise floor and the dominant cells stay dominant.  ⛔ So do NOT read
  a green `tv` as evidence, and do NOT "strengthen" the cell by tightening that bound — 0.0570 vs
  0.0561 is not a direction a threshold can separate.  ★ The statistics WITH power are the
  reference's own per-cell `maxDev` (which fires first at `k = 1.5`) and the CELL COUNT, pinned
  exactly at 21 — **the same shape as W5-50 one increment earlier: the aggregate statistic is the
  blind one, the count is what has teeth.**
- **⚠ And `π^1.08` — W5-33's defect — PASSES here.**  Stated rather than glossed: the per-cell floor
  is ~0.030, so this cell resolves a GROSS target error, not a sub-noise one, and raising `ITERS` is
  the wrong lever if it ever reads marginal.  ⛔⛔ **ATTRIBUTION CORRECTED 2026-12-10 by W5-56:** I
  called that floor *"ESS-limited (the reference measured 100k → 0.0303, 300k → 0.0300)"*, repeating
  the reference's own words.  ✔ The INVARIANCE is real and the CAUSE is not ESS — it is that the
  realign family never leaves the `(|P|,|R|) = (2,2)` internal-length slice, which carries only 0.81
  of the posterior.  ⇒ "raising ITERS is the wrong lever" is right for a different reason than I gave,
  and the floor is a STRUCTURAL bias rather than noise.  See the W5-56 landmark.  ⇒ it is strictly stronger than the flux family on a big defect and no
  stronger on a small one.
- **★ The THRESHOLD is legitimately INHERITED, and the condition is checked rather than asserted:**
  the fixture, params, tree, seed, chain length, burn-in, thinning, expansion probability and move
  set are all the reference's, and the port drives `run_mcmc_native`, which carries the same
  per-iteration selectMove draw `runMCMC` does — so the ground the bounds were measured on travels
  with them [[port-the-fixture-not-just-the-statistic]].  ⚠ A port that called `align_subtree_move`
  DIRECTLY would not inherit that draw and would owe a re-derivation; the register row says so.
- **★ The START HISTORY was DUMPED FROM THE LIVE TYPESCRIPT, not derived by hand** — `parseTreeAndMSA`
  over the padded `A=01 / B=10 / C=1-` rows with `'*'` internals gives `seqLen {A:2,B:2,C:1,P:2,R:2}`,
  `seqs {A:[0,1], B:[1,0], C:[1]}` and pairwise `A-P`/`B-P`/`P-R` identity with `C-R` the single pair
  `[0,0]`.  ⛔ Going through Rust's `parse_tree_and_msa` with a literal `'*'` instead would set
  `uses_extended` and drag the IUPAC obs table into a binary-alphabet chain, so P and R carry a
  LENGTH but no `seqs` entry — the W5-50 idiom.
- **⚠ PLAN CORRECTION: it CANNOT live in `rust/tests/`**, which is where the row routed it.  The
  lumping takes a `&History` and `History` is `pub(crate)`, so an integration test cannot build one.
  Inside `rust/src/`, next to its sibling.  ⚠ Also measured inert: the reference passes
  `logScaleBound: 0.5`, whose ONLY consumer is `TreeScaling` (weight 0 here) — so there is no Rust
  field to set and nothing is dropped by not setting one.
- **GATES:** cargo FAST **844/0** unchanged (the cell is `#[ignore]`d) · cargo STAT **61 passed / 0
  failed** (+1, 4.0 s) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1
  **370/370 suites, 3271/3271 tests** · all three clippy seam-gates 0 · typecheck 0 ·
  `stat-successor-register` 12/12 after `ported 70→71`, `fixtureTranscribed 17→18`,
  `thresholdInherited 11→12`, `portableAndOwed 7→6` · the tier census 4/4 after declaring the module
  (32 → 33).  ⛔ **TEST-ONLY** — one additive `#[cfg(test)]` module; `engine/align/moves.rs` restored
  **byte-exact** after three perturbations.

### W5-52 — the FIXTURE-TOKEN → key half of the lumping: one S port that FREED FOUR ROWS (2026-12-09)
**W5 is still 70 of 114 — this ports no suite. It ports the PRECONDITION five suites shared**, which is
why it was the cheapest thing on the board. `rust/src/analysis/state_lumping.rs`.
- **★★ W5-2 PORTED ONE DIRECTION OF A TWO-DIRECTION FUNCTION, and the gap was invisible from its own
  side.** `alignment_key` turns a `History` into the cell key; the frozen Machine-Boss fixtures carry
  their alignments as boss's **leaf-tape column TOKENS** (`{0:1}:0` — a top-level pair is
  `<left>:<right>`, a NESTED pair is `{…}`-wrapped, an absent leaf is the empty string), so a cell
  that buckets a fixture's `per_alignment` list needs the TOKEN → key direction too. Ported:
  `TreeShape` · `count_leaves` · `find_top_colon` · `parse_child` · `parse_top_pair` ·
  `parse_column_token` · `tokens_to_multi_leaf_partial_order` · `multi_leaf_match_key`
  (`experiments/oracle/boss-dp.ts:291-395`).
- **★ BOTH DIRECTIONS NOW RENDER THROUGH ONE FUNCTION, which is the point rather than tidiness.**
  `alignment_key`'s inline `format!("{d}@{}", …).join(",")` is replaced by a call to
  `multi_leaf_match_key` over a `Vec<MultiLeafMatch>`. ⛔ The dependent gates bucket the FIXTURE by
  token and the CHAIN's histories by key and compare the two distributions — so a divergence in the
  rendering would silently put the same alignment in two different cells, and no assertion on either
  side could see it. Sharing the renderer makes that unrepresentable instead of tested. ✔ Byte-neutral,
  proven by W5-2's own whole-string freeze (`the_lumping_reproduces_the_typescript_keys_exactly`).
- **★ THE REFERENCE WAS RUN FIRST and PASSES** (`oracle-constrained-dp-multileaf` 7/7, 3.7 s)
  [[run-the-typescript-original-first]]. Its `multi-leaf token parser` describe — **the ONLY unit
  coverage these functions have on either tier**, which is why the W12 census row insists it travel
  with the port — is transcribed verbatim (all 7 token shapes).
- **★★ AND THE BUCKETING ROUND-TRIP TRAVELLED STRONGER THAN THE REFERENCE'S.** The TS suite checks its
  buckets against `constrainedForwardMultiLeaf`, the DP half the census DROPS (zero consumers). The
  port instead checks the cell space whole: all **24 cells** of `marginal_3leaf_…_01v10v1.json` —
  every key, every alignment count, every cell mass to 1e-12 — **both set directions**.
  ⛔⛔ **REVISED 2026-12-10 — the cell SET and the per-cell COUNTS are now DERIVED, not frozen** (Ian:
  *"it is better to have goldens derived from principle or from trusted oracles rather than hard
  coded"*).  They were transcribed from the live TypeScript; ✔ MEASURED that **48 of those 72 numbers
  follow from the combinatorial definition alone** — every alignment of these leaves is a SEQUENCE OF
  COLUMNS, each a non-empty subset of the leaves that still have residues left, so the cell space and
  its multiplicities are enumerable.  ⇒ `enumerate_partial_order_cells` computes them and the
  transcript is GONE; only the 24 MASSES remain data, and they are the one thing no principle here can
  supply — Machine Boss's exact answer, i.e. the TRUSTED ORACLE.
- **★ THE ENUMERATION IS AN INDEPENDENT ROUTE, AND THAT IS WHAT MAKES IT WORTH MORE THAN THE FREEZE.**
  It builds leaf SUBSETS combinatorially and never calls `parse_column_token`, so the two sides share
  only `multi_leaf_match_key` — the RENDERING convention W5-52 deliberately unified — while the match-list
  CONTENT, which is the claim, is derived twice.  ✔ Proven by a THIRD perturbation the frozen table
  could not express: breaking the **ENUMERATOR's** own `len >= 2` fails the cell-set comparison (and the
  hand-countable `(1,1)` pin fires first), exactly as breaking the PRODUCTION one does.  ⇒ a
  disagreement is reported whichever side is wrong, instead of one side vouching for itself.
- **★ And it certifies the FIXTURE, which nothing did before:** ✔ 101 column sequences is the COMPLETE
  enumeration for lengths (2, 2, 1), so the fixture IS the whole space.  A future re-bake under a column
  budget now fails here by name, rather than silently shrinking the reference distribution every
  dependent statistical cell compares a chain against.
- **★ Plus a partition identity that needs NO TypeScript at all:** the 24 cells' masses log-sum-exp
  back to the fixture's own `log_z_exact` (−9.619516084976244, computed offline by Machine Boss) to
  4e-15, and the counts sum to 101. ⚠ Necessary, NOT sufficient — a WRONG parse still partitions —
  which is why the frozen keys are the discriminating half and this is the free backstop.
- **✔ PROVEN TO BITE TWICE, AT TWO DIFFERENT ASSERTIONS.** Making `find_top_colon` ignore brace depth
  (the nested-pair decode) fails 4 of 7 **at the parse**, naming `malformed pair text: "{0"`. Relaxing
  the lumping threshold `subset.len() >= 2` → `>= 1` — which leaves every token parsing correctly —
  fails exactly the two CELL-SPACE cells with *"cell key set differs from the reference"* while the
  parser table stays green. ⇒ the parser half and the lumping half are separately falsifiable.
- **⚠ ONE DECLARED DIVERGENCE, in the louder direction.** The reference indexes its cursor array by
  leaf index with no bound check, so a shape whose indices are not `0..N` reads `undefined`, increments
  to `NaN`, and renders a key containing `d@undefined` — a silent wrong answer. The port refuses by
  name, and a test pins it so it cannot quietly regress to the reference's behaviour.
- **★★ FOUR ROWS FREED, and each was CROSS-CHECKED against the field NEXT to its `blockers` before
  being declared free** (the 2026-12-04 bulk repair overshot on exactly that): `_stat_alignsubtree_mh_vs_exact`,
  `_stat_atomic_alignnodes_gibbs`, `_ultrastat_db_3leaf_Kinf`, `_ultrastat_chain_vs_oracle_3leaf`
  ⇒ `portableToday` **73 → 77**, `portableAndOwed` **3 → 7**. Every Rust prerequisite their successors
  name was verified present (`align_subtree_move` moves.rs:1233 · `align_nodes` kernels.rs:654 ·
  `delete_branch`/`add_branch`/`state_path_to_pair_align` surgery.rs:32/108/11 · `sample_subtree`
  triad.rs:412). The fifth, `_stat_alignsubtree_always_accept`, is NARROWED to its real second
  blocker — the operator-level propose seam — not freed.
- **⚠ TWO HAZARDS RECORDED IN THE FREED ROWS rather than left to be rediscovered.** (1) `align_nodes`
  and `align_subtree_move` are `pub(crate)`, so those cells must live INSIDE `rust/src/`, not in
  `rust/tests/` — one row's successor said `rust/tests/` and is corrected. (2) The inherited tolerances
  (`tv < 0.10`, `maxDev < 0.045`) were measured on a chain driven through `runMCMC`, whose selectMove
  draw shifts the rng trajectory; a port that calls the move DIRECTLY does not inherit that draw and
  must re-derive both bounds [[inherited-tolerance-cannot-fail]].
- **★ The fixtures these functions read SURVIVE the retirement.** `experiments/` is outside `ts/` and
  the plan's D1/D2 attic lists do not name it — unlike the `../ts/__tests__/__data__` files the sibling
  tests in this very module load, which is pre-existing debt rather than this increment's.
- **GATES:** cargo FAST **844/0** (+7, all in the fast lane at 0.00 s ⇒ no `test_tiers` declaration
  owed) · cargo STAT **60 passed / 0 failed** unchanged · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved** · tier-1 **370/370 suites, 3271/3271 tests** · all three clippy seam-gates 0 · typecheck 0
  · `stat-successor-register` 12/12 after `portableToday 73→77`, `portableAndOwed 3→7` ·
  `unit-census` 13/13 after `ported 139→140`. ⛔ **TEST-ONLY plus one byte-neutral refactor** inside
  `analysis/` — no engine source moved, so no wasm rebuild and no backstop owed; both perturbed states
  were restored **byte-exact** (`cmp` clean).

### W5-51 — `_stat_yule_sbc`, and a STALE-BLOCKER AUDIT that moved portable-today 2 → 4 (2026-12-09)
**W5 is 70 of 114.**  The Yule conjugate λ-Gibbs under SBC — the direct sibling of W5-46's crBD cell.
`rust/src/engine/timetree/densities.rs::yule_sbc_tests`.
- **★★ THE AUDIT IS THE LARGER HALF, and it is the THIRD recurrence of a class this file already
  documents.**  ✔ MEASURED over the 36 blocked rows: **24 cite W5-2** (shipped in Phase B increment 10
  and USED by W5-50), and several more cite the SBC harness or the simulator as having "NO Rust twin".
  All TEN named-missing functions exist (`topology_key`/`alignment_key`/`state_key` at
  `analysis/state_lumping.rs:55/118/151`; `draw_tree_prior_truth_snis`/`snis_resample`/
  `normalised_rank`/`histogram_ranks`/`chi_squared_uniformity`/`caterpillar_tree` in
  `stat_harness.rs`; `simulate_history` at `analysis/simulator.rs:294`).  ⇒ **`portableAndOwed` 2 → 4.**
  ⛔ Corrected ROW BY ROW, NOT by regex — the 2026-12-04 bulk repair of this same field overshot on
  four rows, and two of the four here turned out to have a real SECOND blocker behind the dead clause.
- **★ THE RANKED LIST OF WHAT IS ACTUALLY MISSING** (rows unblocked): **operator-level propose seams**
  — drive one move's proposal without its accept (arms 19-24, tipDateSlide, arm 57, an
  `align_subtree` split, `AlignSubtreeBreakdown`) — **5**, and it is ONE design, not five;
  **`parseColumnToken` + `tokensToMultiLeafPartialOrder`** (the fixture-TOKEN→key direction; W5-2
  ported HISTORY→key only) — **5**, and **S**; the TKF-DP cap-2 family — 3; the BMTR gaps
  (inherited-pendant arm, deferred-pendant, dated BMTR) — 3; forward simulators (`simulateMixDom`,
  `simulateMixFragCherry`) — 2; `tkfdpTopology` — 2; then singletons.
- **★★ THE CROSS-TIER FINGERPRINT IS EXACT, AND IT IS FREE.**  The reference was RUN FIRST and passes
  (135 s): `Yule-SBC λ: R=300 counts=[80,86,65,69] χ²=3.76 (min IS ess=33089/40000)`.  The port's
  minimum importance-sampling ESS is **33089 — identical** — same rng stream, same proposals, same
  weights, and it is now ASSERTED to within 1.0.  ⇒ second occurrence of this signal (W5-46's crBD gave
  `min=10 p05=928 median=4202 /50000` across tiers); **read it on every port.**
- **⛔ The envelope is SINGLE-component, and that is EXACT rather than a simplification:** under a
  pure-birth process the interval conditional IS `Exp(λk + rootRate)`, which is why the IS ESS is 83 %
  of K where crBD needs the 2-component `{d, d/(1−ε)}` mixture.
- **⚠ NO exchangeability obligation here, STRUCTURALLY.**  With the tree fixed, λ's conditional is the
  exact conjugate `Gamma(N−1, treeLen + rate)`, so every Gibbs draw is INDEPENDENT — τ = 1 by
  construction, not by measurement.  That is why this cell gates no chain ESS while W5-46/-47/-48 all
  do.
- **✔ NON-VACUITY, and it differs in KIND from the Metropolis siblings:** a Gibbs move is ALWAYS
  accepted, so the tell for a dead move is not a 100 % rate but a **FROZEN λ**.  The load-bearing
  assertion is the per-chain distinct-value floor (> M/2), alongside `accepted == proposed`.
- **✔ CLEAN:** χ² **2.61**, bins `[82, 82, 68, 68]`.  **✔ PROVEN TO BITE:** dropping `lambdaPriorRate`
  from the Erlang rate (arm 25) gives χ² **135.60** with a steep monotone slope `[158, 71, 44, 27]` —
  a λ drawn systematically too large, exactly what removing the prior's contribution to the rate does.
  ⚠ Runs in **4.9 s** against the reference's **135 s**.
- **GATES:** cargo FAST **837/0** unchanged (the cell is `#[ignore]`d) · cargo STAT **60 passed / 0
  failed** (+1, 5 s) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1 **370/370
  suites, 3271/3271 tests** · all three clippy seam-gates 0 · typecheck 0 ·
  `stat-successor-register` 12/12 after `ported 69→70`, `fixtureTranscribed 16→17`,
  `thresholdInherited 10→11`, `portableToday 71→73`, `portableAndOwed 4→3` · the tier census 4/4.
  ⛔ **TEST-ONLY** — one additive `#[cfg(test)]` module; `state.rs` restored **byte-exact**.

### W5-50 — `_stat_alignsubtree_envelope_consistency`: the reference's bound is a NOISE floor (2026-12-09)
**W5 is 69 of 114.**  Two alignSubtree-only chains on the reference's length-8 3-leaf binary fixture,
one at `band_width = 4` and one at `∞`, lumped by `alignment_key` and compared.
`rust/src/analysis/state_lumping.rs::envelope_consistency_tests`.
- **★ THE REFERENCE WAS RUN FIRST** ([[run-the-typescript-original-first]], applied the increment after
  it was written) — it PASSES in 760 s, and the port reproduces all three of its statistics:
  `tvConditional` 0.0876 vs **0.08827**, `tvFull` 0.1013 vs **0.10284**, `truncation` 0.0634 vs
  **0.06263**, `cellsInf` 786 vs **789**, `cellsK` 730 vs **738** — with the top cells' probabilities
  and their RANK ORDER matching (π_∞ 0.6715 vs 0.6711).  ⚠ Same law, different realisation; not
  bit-identical, and that is stated rather than claimed away.  ⇒ the cross-tier numbers ARE the port's
  faithfulness evidence, and they cost one command.
- **⛔⛔ THE THRESHOLD IS NOT INHERITED, and the reason is MEASURED: the reference's 0.15 is a bound on
  NOISE, not on distortion.**  With 9500 samples over ~730 lumped cells the expected TV from pure
  sampling error is ≈ 0.09, and the clean value is 0.0876 — **the statistic IS its own noise floor**.
  The reference's own test name says so: *"tvConditional is within MC noise after MH"*.  ⇒ this cell
  MEASURES the floor (a third chain, same band, different seed: **0.0551**) and asserts the RATIO —
  the W5-38 construction — plus a DENSE-support variant over cells with ≥ 30 counts in both chains
  (the flux family's `min_pairs` discipline).
- **⚠⚠ FOUR PERTURBATIONS MEASURED NOT TO BITE, each declared WITH ITS MECHANISM** (clean ratio
  1.591 full / 0.986 dense):
  | perturbation | full | dense | why it cannot bite |
  |---|---|---|---|
  | reverse density at band ∞ | 1.577 | — | the reverse path was just SAMPLED inside the band ⇒ the guard never fires |
  | reverse scored against the FORWARD's guide | — | 1.071 | same: the path is inside both guides' bands |
  | forward band 2× the reverse | 1.622 | 1.071 | a proposal the reverse cannot score is REJECTED, and **rejection preserves detailed balance** |
  | rewind Hastings biased 5 % | 1.846 | 1.144 | applies to BOTH chains ⇒ cancels in a band-vs-full comparison |
  ⇒ the ratio statistics are STABILITY checks, not power, and the module says so.  ⛔ Do NOT tighten
  them — *the bound is not what is blind*.  ★ The structural reason: this cell compares two chains that
  SHARE the kernel, so a kernel defect cancels; only a BAND-SPECIFIC defect can show, and the band's
  natural failure modes are DB-preserving.
- **★★ WHAT DOES HAVE POWER is the CROSS-TIER PIN, and the CELL COUNT is the member that sees a wrong
  band.**  ✔ Widening 4 → 6 moves `tvConditional` only 0.0876 → 0.0907 and `truncation` 0.0634 →
  0.0616 — both inside tolerance — while `cellsK` moves **730 → 769**.  ✔ PROVEN TO BITE: at band 6 the
  cell fails with *"cellsK = 769 but the TypeScript reference measured 738 (4.2 % off)"*.
- **✔ NON-VACUITY:** the band must BIND (truncation asserted > 0.01 — otherwise the cell is comparing
  two unrestricted chains), both chains must accept, and both must reach > 20 lumped states.
- ⚠ Runs in **20 s** against the reference's **760 s**.
- **GATES:** cargo FAST **837/0** unchanged (the cell is `#[ignore]`d) · cargo STAT **59 passed / 0
  failed** (+1, 21 s) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1 **370/370
  suites, 3271/3271 tests** · all three clippy seam-gates 0 · typecheck 0 ·
  `stat-successor-register` 12/12 after `ported 68→69`, `fixtureTranscribed 15→16`,
  `thresholdDerived 36→37`, `portableAndOwed 3→2` · the tier census 4/4.  ⛔ **TEST-ONLY** — one
  additive `#[cfg(test)]` module; `engine/align/moves.rs` restored **byte-exact** after four
  perturbations.

### ⛔⛔ W5-49 — `_stat_sbc` SETTLED: the cause is TIE HANDLING, and the cell has NO POWER (2026-12-09)
Ian: *"Settle this.  Stop papering over it."*  ⛔ **The rank-0 spike was `normalised_rank`'s strict-`<`
convention.**  NOT the kernel, NOT exchangeability, NOT the simulator — and the published
start-coupling explanation is **REFUTED by direct measurement**.
- **✔ THE FIXTURE IS AN ATOM:** 76 % of simulated histories are GAPLESS ⇒ **89 % of thinned samples
  equal the truth EXACTLY** ⇒ the histogram is decided by the tie rule alone.  Three conventions,
  the SAME 400 chains, 7 bins:
  ```text
    midrank            (the TS reference)   [0,0,19,1] of 20        χ²  52.40   one bin
    strict #{x < t}    (the first port)     [59,22,27,25,19,23,15]  χ²  47.04   spike at rank 0
    fair coin per tie  (the obvious fix)    [14,9,90,168,95,13,11]  χ² 403.53   central hump
    U₀ jitter          (CORRECT)            [57,55,63,56,48,59,62]  χ²   2.64   flat
  ```
  ★ The correct randomised rank gives the TRUTH one uniform `U₀` and each tied sample its own, so
  `extra ~ Binomial(ties, U₀)`.  ⛔ A **FAIR COIN** is `Binomial(ties, ½)`, concentrates at `ties/2`,
  and is a **WORSE** failure than the bug it fixes — and a central hump, so it does not even look
  like the same defect.
- **⛔ `BINS` MUST DIVIDE `n+1`.**  The rank lives on a grid of `n+1` points, so the reference's
  `K = 4` over 21 ranks is 5/5/5/6 and non-uniform BY CONSTRUCTION.  ✔ Measured in the harness guard:
  at 4 bins it read χ² 404.3 with the top bin high by 2121 against a predicted 2143 — the WHOLE
  discrepancy, with nothing left for the rank convention to explain.
- **✔ START-COUPLING REFUTED:** **τ = 2.74 iterations** (ESS 21 871 of 60 000) against a burn-in of
  500 (**182 τ**) and a thinning of 50 (**18 τ**).  The chain forgets `H⁰` many times over.
  ✔ Target mismatch (the W5-47 failure mode) excluded too: `|cur_ll − recomputed| = 0.000e0`, prior
  spread `0.000e0`.
- **⛔⛔ AND THE CELL IS NOT SHIPPED, because it CANNOT FAIL.**  Tempering the accept to `π^1.30` — a
  gross defect that demonstrably APPLIES (acceptance 363936 → 363452) — leaves χ² at **2.11**;
  scaling the rewind Hastings by 0.90 moves not one bin.  89 % of ranks are set by a tie-break that
  is uniform however the sampler behaves.  ⇒ a green rank cell here asserts NOTHING — the §H defect
  wearing a correctness fix as a disguise.  A powered alignSubtree SBC belongs on
  `_ultrastat_sbc_long.test.ts`'s larger fixture, a SEPARATE row.
- **★ WHAT SHIPS:** `stat_harness::normalised_rank_with_ties` + a guard proving the fair coin wrong
  and the bin rule necessary (randomised χ² 2.6 vs strict χ² 270 946 on the same draws), and
  `engine::align::moves::align_subtree_sbc_tests`, which gates τ and the target identity so neither
  refuted claim can return.  ⚠ The three shipped tree-prior SBC cells are UNAFFECTED and keep the
  cheap convention: their truth is a continuous SNIS draw and never ties with a sample.
- ★ **The process lesson, and it is the expensive one:** τ and the tie fraction are each a
  seconds-long measurement, and either would have ended this on day one.  I measured the simulator
  (4 M draws) and the occupancy (2 M iterations) instead — both correct, both answering a question
  that was not the problem.  **Measure the INSTRUMENT before the subject.**

### ⛔ CORRECTION (2026-12-09) — the `_stat_sbc` REFERENCE WAS NEVER RUN, AND IT IS RED
Ian: *"You are SUPPOSED TO BE PORTING THE TYPESCRIPT TEST SUITE TO RUST.  The code bases are SUPPOSED
TO BE IDENTICAL … It is not acceptable to spend this long trying … to accurately diagnose a Rust test
failure without running the TypeScript test you're porting it from, for comparison."*
- ✔ **MEASURED:** `_stat_sbc.test.ts` **FAILS** in 80 s — `chi2=52.40 bins=[0,0,19,1] (n=20)` against
  its own crit 11.34.  ⇒ the landmark below was written as *"TS passes, the Rust port spikes"*; **that
  comparison was never made** and the implied cross-tier disagreement DOES NOT EXIST.
- The reference's failure is a DIFFERENT artifact: a **MIDRANK TIE COLLAPSE** (~74 % of simulated
  histories are gapless ⇒ the alignment posterior is a point mass ⇒ every sample ties with the truth
  ⇒ midrank hands nearly every replicate the same middle rank).  The suite's own header anticipates
  it.  The port used a RANDOM tie-break, which removes the collapse and exposed the start-coupling
  artifact — that analysis stands, its framing did not.
- ★ **And running TS explains the W5-47 tilt in ONE LINE:** `_stat_fbd_sa_sbc` sets
  `logTarget = st => term.logProb(st)` and drives a hand-built proposer list, i.e. it scores the
  **TREE PRIOR ONLY**, while the port drives `run_mcmc_native`, which scores the **FULL target incl.
  the likelihood**.  Two chain-length sweeps and a start-decoupling experiment were spent reaching
  what the control would have shown immediately.
- ✔ **The other three references were then run and all PASS** (`_stat_bd_sbc` 278 s, `_stat_fbd_sa_sbc`
  131 s, `_stat_masco_sbc` 65 s), so W5-46/-47/-48's inherited thresholds were sound — but that was
  luck, not a check.  ★ `_stat_bd_sbc`'s importance-sampling ESS is **IDENTICAL across tiers**
  (`min=10 p05=928 median=4202 /50000`) ⇒ same rng stream, same proposals, same weights: the cheapest
  possible evidence that a truth-draw was transcribed faithfully.
- ⚠ **`_stat_` suites are EXCLUDED from the default jest config**, so `npx jest _stat_foo.test.ts`
  reports *"No tests found"* and exits 1 — which reads like a missing file, not a skipped tier.  Use
  `npx jest --testPathIgnorePatterns "/node_modules/" --runTestsByPath ts/__tests__/_stat_foo.test.ts`.
  [[run-the-typescript-original-first]]

### ✔ A rank-0 spike in `alignSubtree` SBC — RESOLVED as NOT a kernel defect; the W5 port BUILT and REVERTED (2026-12-08)
`doc/findings/sbc-alignsubtree-rank-zero-spike-2026-12-08.md`.  ⛔ **CLOSED — do NOT re-open it as a
kernel defect, and do not re-derive the measurements: they are in the finding.**
- **WHY IT WAS REVERTED rather than shipped:** the only configuration in which the cell PASSED was one
  whose replicate count had dropped low enough to lose the power to fail.  That is exactly the defect
  the 2026-12-06 port-faithfulness audit (§H) exists to stop, so shipping it would have been a cell
  tuned to pass.
- **✔ MEASURED** (truth from `simulate_history`, chain = `run_mcmc_native` with `w_align_subtree = 1`
  started AT the truth, scalar = `engine_log_indel + engine_log_sub`, ranks in 7 equal bins of 3):
  ```text
    n=1500  burn=500   thin=50,   band 12   190 reps  [59,22,27,25,19,23,15] exp 27.1  χ² 47.04 / 22.68
    n=1500  burn=500   thin=50,   FULL      190 reps  [57,23,27,28,17,23,15] exp 27.1  χ² 43.36 / 22.68
    n=30000 burn=10000 thin=1000, FULL       52 reps  [17, 8, 5, 9, 6, 3, 4] exp  7.4  χ² 18.00 / 22.68
  ```
  ★ The shape is a **SPIKE IN BIN 0** with a mild slope — NOT the U-shape correlated draws produce.
  A rank-0 spike means the truth's joint log-likelihood is systematically LOWER than the samples', i.e.
  the chain climbs away from the state it was started in.  ⚠ 20× the chain and 20× the thinning drops
  χ² to 18.00 but **the spike remains** (17 of 52 in bin 0 against 7.4) — a loss of power, not a
  resolution.
- **✔ EXCLUDED by measurement:** the banded envelope (band 12 vs full moves χ² only 47.04 → 43.36 —
  it WAS a real suspicion, since at the ×8 branch lengths the sequences diverge enough for band 12 to
  bind); a degenerate fixture (93 % of replicates visit more than one history); tie-handling; unequal
  bins.
- **★ TWO FIXTURE/HARNESS FACTS worth keeping even though the cell did not ship.**  (1) At the
  reference's OWN branch lengths **~74 % of simulated histories are GAPLESS**, so the alignment
  posterior is a POINT MASS and every sample ties with the truth — its own header anticipates this
  (*"Use `richScalars` instead on a larger fixture"*).  (2) The reference's **MIDRANK** convention
  (`#{<} + 0.5·#{ties}`, `sbc.ts:404`) collapses a heavily-tied histogram into ONE bin; a uniform
  random tie-break restores the exact uniform null for any amount of tying.  ⚠ And its `K = 4` over
  21 possible ranks gives bin sizes **5 / 5 / 5 / 6**, so its χ² is compared against a null that is
  not uniform over its own bins.
- **★★ THE SIMULATOR HYPOTHESIS IS EXCLUDED, measured the same day.**  The decisive experiment needs
  no normaliser and no truncation — compare the FREQUENCY RATIOS of the most-drawn states to their
  DENSITY RATIOS.  ✔ Over 4 000 000 draws: keyed on (lengths, alignments) against `engine_log_indel`,
  **576 549** distinct states, top 12 agree to **≤ 0.0068** in log; keyed additionally on LEAF
  RESIDUES against `engine_log_indel + engine_log_sub`, **1 559 835** states, top 12 to **≤ 0.0088**.
  ⇒ `simulate_history` draws EXACTLY from the chain's target, both halves.  ✔ And the harness's
  scalar IS the chain's own target, bitwise: recomputed from each `HistoryRecord` it matches
  `log_likelihood_untempered_thinned` at `diff = 0.000e0`.
- **★★★ THE RESOLUTION — occupancy on the SBC's OWN fixture.**  One `alignSubtree`-only chain,
  **2 000 000 iterations**, full envelope, on a simulated truth from that very fixture, comparing
  VISIT RATIOS to DENSITY RATIOS — no normaliser, no enumeration, no truncation.  ✔ **1 980 000
  samples over 2 631 distinct states; worst `|log(visit ratio / density ratio)|` over the top 15 =
  0.029.**  ⇒ **the chain samples the right measure** — the property SBC was being used to test,
  measured directly and without rank statistics, agreeing with W5-33's occupancy cell on a different
  fixture.
- **⇒ THE SPIKE IS AN ARTIFACT OF THE DRAWS, not of the kernel.**  SBC's uniformity needs
  `(H⁰, H_1, …, H_S)` to be EXCHANGEABLE; taking all S draws from ONE chain started at `H⁰` gives a
  stationary MARKOV sequence, which is reversible but not exchangeable — the samples stay coupled to
  the start.  ✔ Consistent with everything measured: the spike SHRINKS as the chain lengthens
  (59 → 52 at 20×) because longer runs approach independence, and it is ONE-SIDED rather than
  U-shaped because this posterior has a broad near-modal plateau (the top 12 states within a factor
  of 2) with a long tail — a truth from the tail is left behind and the S samples sit on the plateau.
- **⇒ THE ROW'S DISPOSITION:** `_stat_sbc` is **not economically portable as a single-chain rank
  test**, and neither is its own reference (R = 20 × 1500 iterations cannot give draws independent
  enough for the null to hold).  ⚠ 20× the chain removed only a fifth of the excess, so the required
  factor is large.  It stays unported with this finding as its blocker.
- **⚠⚠ SCOPE CORRECTION — this does NOT automatically block the three sibling SBC rows**, and an
  earlier version of this landmark said it did: an INFERENCE, not a measurement.  `_stat_bd_sbc` /
  `_stat_masco_sbc` / `_stat_fbd_sa_sbc` rank CONTINUOUS SCALAR parameters sampled by Metropolis
  slides (autocorrelation plausibly orders of magnitude shorter than an alignment kernel's on a
  combinatorial space), use **300** replicates rather than 20, and draw their truth by SNIS from the
  term's own joint rather than from a forward simulator.  The exchangeability premise is the SAME and
  must be CHECKED — thin against a MEASURED autocorrelation time, never an inherited one — but
  nothing measured here says it fails for them.
- **⚠ AND NOTHING HERE IS AN ARGUMENT AGAINST SBC.**  It is the only instrument in this estate that
  tests the whole composition — prior, likelihood AND sampler — against the GENERATIVE model; every
  other statistical gate compares the chain to a density computed with the SAME code it scores, so
  none can see a target that is self-consistently wrong.  What is disputed is ONE FLAVOUR: all `S`
  draws from a single chain started at the truth, thinned for cost rather than against a measured
  autocorrelation time, used as a pass/fail gate.  ★ **For a countable state space there is a
  strictly more informative decomposition**, and it is what closed this: SBC's claim factors into
  (1) the simulator draws from the target and (2) the chain's occupancy IS the target — each
  measurable by RATIOS, needing no normaliser and no independence assumption — with the third leg
  (the target IS the model) supplied by W5-45's Machine-Boss comparison.  **When the decomposition
  fails you know WHICH half failed.**  Where the state space is continuous and cannot be tallied,
  SBC's rank remains the natural statistic — which is exactly the sibling rows' regime.
- **THE SUPERSEDED HYPOTHESES, kept because the eliminations are the useful part.**  (1) ~~the simulator~~ — EXCLUDED.
  (2) **SLOW MIXING** from a truth start, violating SBC's independence premise — now the favoured
  reading, because **W5-33's occupancy cell drives the SAME move against `π` and PASSES** (19 rows,
  318 states, worst `|logErr|` 0.2285, zero violations).  ⚠ What it does not explain is the ONE-SIDED
  shape: autocorrelation usually gives a U, not a rank-0 spike.  (3) a residual bias too small for
  W5-33's fixture to resolve — not excluded.
- **THE NEXT EXPERIMENT, REVISED — and it abandons rank statistics.**  Take the W5-45 fixture, whose
  normalised posterior is ENUMERABLE (`boss_log_z_tests` already enumerates 445 916 histories and the
  target integrates to the Machine-Boss `log_z`), and compare the chain's EMPIRICAL occupancy to the
  exact normalised posterior — started once at a HIGH-probability state and once at a LOW one.
  Agreement from both starts, with the convergence rate visible, separates "wrong stationary law"
  from "slow mixing" with no reliance on the draws being independent.  ✔ **RUN — see the resolution
  above.**
- ⚠ **This blocks the other three SBC rows too** (`_stat_bd_sbc`, `_stat_masco_sbc`,
  `_stat_fbd_sa_sbc`), which would share the harness.  `portableToday` 72 → 71, `portableAndOwed`
  7 → 6.

### ★★★ W5-45 — `_stat_makeTKFLogLikelihood_vs_boss`: the target assembly against an EXACT, INDEPENDENT log-partition function (2026-12-08)
**W5 is 65 of 114.**  `rust/src/engine/indel.rs::boss_log_z_tests` — the engine's own
`engine_log_indel + engine_log_sub`, summed over the enumerated history space, against **Machine
Boss**.
- **★★ THIS IS THE ABSOLUTE-ORACLE SHAPE, applied to the TARGET ASSEMBLY rather than to a kernel.**
  Every differential gate here compares two tiers that share the engine, and a golden cell freezes
  whatever the engine said.  The right answer comes from a SEPARATE PROGRAM: the committed fixture
  `experiments/oracle/fixtures/cases/marginal_3leaf_…_01v10v1.json` carries
  `log_z_exact = -9.619516084976244` with `log_z_exact_oracle: "boss-codegen-rust"`.  ⇒ a defect
  SHARED by TypeScript and Rust — the class a differential gate is blind to BY CONSTRUCTION — is
  visible here.  ⚠⚠ **The reference computes the comparison and never makes it**: both oracle values
  are hardcoded, the Δs are printed, and its only `expect` is `expect(true).toBe(true)`.
- **✔ MEASURED, and the convergence is the result:**
  ```text
    max_cols   unique histories   log_z          gap to Boss
    3                      766   -9.623850950     4.335e-3
    4                    8 924   -9.619960954     4.449e-4   (÷9.74)
    5                   70 498   -9.619596393     8.031e-5   (÷5.54)
    6                  445 916   -9.619531057     1.497e-5   (÷5.36)
    Aitken Δ²                    -9.619516790     7.055e-7
  ```
- **⛔⛔ THE SUM IS NECESSARILY TRUNCATED, and that SETS the assertion's shape rather than weakening
  it.**  An internal node's sequence length is unbounded (an internal-only MSA column lengthens `P` or
  `R` without touching a leaf), so the history space is INFINITE.  ⇒ two of the three assertions carry
  **NO tolerance at all** — a partial sum of positive terms cannot exceed the total, and must grow —
  the third is the geometric-decay ratio, and the HEADLINE is **Aitken's Δ²**, which recovers the
  LIMIT of a geometrically-convergent sequence and therefore carries no truncation error.
- **⛔ The deduplication is the subtle part.**  A `History` does not record indel ORDER, so every MSA
  differing only in where an internal-only column sits is the SAME history; counting them separately
  over-counts `Z`.  Each column assignment is reduced to a canonical key (per-node lengths + sorted
  per-branch pair lists) and contributes once.
- **✔ PROVEN TO BITE TWICE, on two DIFFERENT assertions — which is why both exist.**  Writing `deg`
  for `(deg − 1)` in the per-node root-length correction puts the partial sum **4.50 nats ABOVE** the
  exact value and the no-tolerance upper bound fires first, naming the MEASURE.  Scaling that same
  correction by **0.999** — a 0.1 % model perturbation — is **NOT** caught by the upper bound: the
  sequence converges to a DIFFERENT limit, the gap stops shrinking (**1.54×** instead of 9.74×), and
  the geometric-decay assertion fires, localising it as *"the limit is wrong"* rather than *"the
  budget is too small"*.
- **⬜ NOT carried, declared:** the ν-singlet variant and its `log_z_proposal_oracle = −10.006333`.
  That root-length law is the PROPOSAL preset, not the target; the engine assembles the target, so
  asserting it here would pin a quantity no production path computes.
- **GATES:** cargo FAST **835/0** unchanged (the cell is `#[ignore]`d) · cargo STAT **54 passed / 0
  failed** (+1, 14.5 s) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1
  **370/370 suites, 3271/3271 tests** · all three clippy seam-gates 0 · typecheck 0 ·
  `stat-successor-register` 12/12 after `ported 64→65`, `fixtureTranscribed 11→12`,
  `thresholdDerived 35→36`, `portableAndOwed 8→7` · the tier census 4/4 after declaring the module.
  ⛔ **TEST-ONLY** — one additive `#[cfg(test)]` module, 0 deletions in engine source ⇒ no wasm
  rebuild and no backstop owed; both perturbed sources restored **byte-exact** before any gate ran.

### W5-44 — `_stat_kernel_q_density` ×2: the suite whose fixture CANNOT exercise its own measurement (2026-12-08)
**W5 is 64 of 114.**  Both suites are `ASSERT_NOTHING_TODAY` — five `expect(true).toBe(true)` and a
header saying *"this is a diagnostic … never fails"* — so the port DECIDES the assertion.
`rust/src/engine/align/kernels.rs::kernel_q_density_tests`.
- **⛔⛔ PLAN CORRECTION — the two files differ by ONE line, and that line feeds the measurement NOT
  ported.**  ✔ `diff` reports exactly line 147, the oracle fixture name, and it is **M1's** load.
  **M2a builds its own SYNTHETIC two-leaf history inline, identically in both files**, because the
  oracle cases cannot exercise it AT ALL: their starting alignment is the padded MSA, every branch of
  which is fully matched or gapped on ONE side only, so every path draw is forced.  ✔ MEASURED:
  `sample_paths` over the whole `01v10v1` tree yields **1 distinct tuple in 60 000 draws**.  ⇒ the
  "27× larger case" distinction belongs ENTIRELY to M1, and with M1 owed the two rows collapse to one
  cell.  ★ *A register row that names a fixture as the thing distinguishing two suites is naming the
  FILES, not necessarily the measurement you are porting.*
- **★★ WHAT IT ADDS, and the measurement CORRECTS the obvious claim.**  The pre-existing
  `sample_paths_returns_exactly_the_density_that_scores_it` pins the pointwise identity (bitwise) and
  the exact normalisation of a 10-point support; the new cell adds the GOODNESS-OF-FIT.  My first
  write-up said the old cell is blind to a sampler that draws wrong and reports right.  ✔ MEASURED,
  skewing `gap_traceback`'s categorical to `p^k` while leaving the independently-computed density
  true:
  ```text
    k      old cell (400 draws, 10-point support)     new cell (60 000 draws)
    2.0    RED — reached 5 of 10                      χ² 26799.46 vs crit  77.50  (346×)
    1.3    RED — reached 8 of 10                      χ²  6358.97 vs crit 133.57   (48×)
    1.05   GREEN — 10 of 10, visited mass 1.000000    χ²   311.86 vs crit 133.57  (2.3×)
  ```
  ⇒ the old cell is **not** blind to a gross skew — it catches one by COVERAGE STARVATION, not by
  comparing counts to `exp(logProb)` — and at `k = 1.05` it is green with its identity and its
  normalisation intact while the frequencies are plainly wrong.  **The two overlap in POWER on a large
  defect and differ in what they ASSERT**, which is the honest form of the claim.
- **✔ CLEAN: χ² 91.47 on 87 dof** against a critical value of 133.57 — i.e. about its own mean — over
  137 distinct paths carrying 0.9998 of the density's mass.
- **★ The FIXTURE's discriminating property is PINNED, not assumed:** ordering freedom needs unmatched
  residues on **BOTH** sides of a gap region, so the cell requires the `(r,a)` branch to be RICH (≥ 8
  paths) and the one-sided `(r,b)` branch to be FORCED (exactly 1 path, mass 1).  Without that the χ²
  would be green and vacuous — which is precisely what the oracle fixtures would have made it.
- **⬜ M2b is ALREADY DISCHARGED and M1 is OWED, both measured rather than asserted.**  M2b
  (`SampleMidpoint` goodness-of-fit) is W5-1's `triad.rs::sampler_distribution_tests`, so a copy here
  would add a second instance of a shipped assertion, not coverage.  **M1** (the empirical
  forward/reverse Q-ratio) needs a PROPOSAL-level readout the engine does not have: `run.rs` pushes
  `state_key_trace` only `if accepted`, and `EngineState::step` returns `(move_type, log_hr, accepted)`
  without the proposed history — so a REJECTED proposal leaves no record of what was proposed, and
  `Q` is a property of the proposal.  ⛔ Calling `align_subtree_move` directly is not a way round it
  (its `MoveCtx` has 18 fields assembled in `run_move`; a hand-built one is a second copy of that
  assembly).  ⇒ debt row **H-9**, sized: two additive opt-in channels, which makes it an
  ENGINE-source change and so not a rider on a test-only increment.  ⚠ What M1 is FOR is partly
  covered — W5-33's occupancy cell and the flux family — and its unique content is the proposal-level
  symmetry, which neither sees.
- **GATES:** cargo FAST **835 passed / 0 failed** (+2) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved** · tier-1 **370/370 suites, 3271/3271 tests** · all three clippy seam-gates 0 ·
  typecheck 0 · `stat-successor-register` 12/12 after `ported 62→64`, `fixtureTranscribed 9→11`,
  `thresholdDerived 33→35`, `portableAndOwed 9→8`.  ⛔ **TEST-ONLY** — 189 insertions, 0 deletions, one
  additive `#[cfg(test)]` module ⇒ no wasm rebuild and no backstop owed; the perturbed source was
  restored **byte-exact** before any gate ran.  ⚠ Both cells are in the FAST lane (0.6 s), so no
  `test_tiers` declaration is owed.

### W5-43 — `_stat_db_fbd_sa`: the cell the CLI refuses, and the one reference cell a chain CANNOT drive (2026-12-08)
**W5 is 62 of 114.**  The FBD sampled-ancestor reversible-jump toggle (op 56) against a CLOSED-FORM
two-mode integral, in `rust/src/engine/timetree/densities.rs::fbd_sa_fixture_tests`.
- **⛔ THE ONLY INSTRUMENT FOR THIS PATH, because the CLI refuses it.**  `--weight-fbd-sa > 0` is
  refused by name (`commands/mcmc.rs:283`, mirroring `fbdSampledAncestorUnsupportedReason`), so there
  is no CLI-spawn successor and no `native-cli-*` cell can reach op 56.  ⚠ That refusal is CORRECT and
  nothing here relaxes it — a real clocked, multi-residue run has no RJ proposal density for the clock
  rate and its alignment carry is not an involution.  On THIS fixture (rates pinned at 1, length-1
  sequences, one forced column) the toggle IS a deterministic Jacobian-1 involution.
- **⛔⛔ PLAN CORRECTION — the reference's FIRST cell cannot be driven by the production chain, and that
  is MEASURED.**  Cell 1 scores the tree-prior density ALONE; every `run_mcmc_native` chain scores
  `engine_likelihood`.  On cell 1's EMPTY-sequence fixture the substitution half is 0 but the **INDEL
  half is NOT constant** — TKF92 still scores the empty→empty alignment per branch, which depends on
  the branch length ⇒ on `t_p` and on which mode the chain is in.  ✔ A chain run against cell 1's
  reference reports **P(SA) 0.7043 against the density's own 0.6431** — a 0.061 gap that IS the omitted
  indel factor, not a sampler defect.
- **★ ⇒ THE ROW IS SPLIT, and both halves are stronger for it.**  Cell 1's DENSITY half is transcribed
  and pinned EXACTLY — a **0.07 s FAST-lane** cell asserting the quadrature reproduces the reference's
  own recorded **0.6431 / 0.5586 to 5e-4**, so a mis-transcribed `fbd_log_density_sa` call (three
  `&[f64]` age vectors in a row, every wrong ROLE still finite) is a RED test rather than a silently
  different oracle.  Cell 1's SAMPLER half is discharged by cell 2, which drives the same op 56 against
  a target that includes the tree prior **and** exercises the degree-2 observed-internal peel.
- **★★ THE TRANSCRIPTION IS PROVEN, DIGIT FOR DIGIT.**  An INDEPENDENT Rust quadrature over the Rust
  engine's own likelihood lands on the reference suite's recorded cell-2 numbers exactly — **P(SA)
  0.4338, E[t_p] 0.6258** — against a chain reading **0.4298 / 0.6248**.
- **✔ PROVEN TO BITE TWICE, IN TWO DIFFERENT PLACES, and neither assertion subsumes the other:**
  dropping the RJ proposal factor `∓ln(t_g−t_f)` ⇒ P(SA) **0.3460** (1.8× the bound) with `t_p`
  UNMOVED at 0.6264 — a pure mode-BALANCE defect; truncating the `sa→leaf` draw to
  `U(t_f, t_f+0.8w)` ⇒ `t_p` **0.5722** with P(SA) at 0.4182, **INSIDE the bound** — a proposal-SUPPORT
  defect the occupancy assertion cannot see.  ⇒ the two failures want different fixes, so they are
  reported apart.
- **⚠ A SHARED reference property, measured and RECORDED rather than fixed:** `non_root_internal_nodes`
  and its twin `nonRootInternalNodes` (`ts/timetree/moves.ts:55`) filter on `degree > 1` and do **NOT**
  exclude sampled ancestors — so in SA mode `nodeHeightSlide` would slide the SA's **fixed
  sampling-date age**.  Identical on both tiers ⇒ a faithful port of a shared property, not a
  divergence, and unreachable from either CLI.  ⇒ the cell runs `w_node_height: 0` and lets the
  toggle's own `sa→leaf` `U(t_f, t_g)` draw mix `t_p` — which IS the reference's resample.
- **⚠ `ucln: false` is load-bearing, not a default:** the STRICT clock term is ONE lognormal on the
  shared rate ⇒ the same constant in both modes ⇒ it cancels; the UCLN term is a SUM over branches and
  **leaf mode has one branch more than SA mode**, which would put a mode-dependent term in the chain's
  target that the reference does not carry.
- **⚠ The parent's node id is NOT stable**, and my first readout keyed on it and reported `P(SA) = 1.0`
  on a chain that was plainly flipping: the `sa→leaf` arm mints `p = max_node + 1`, so the id climbs
  over the run.  ⇒ SA status is read from the TOPOLOGY (3 edges vs 4) and `t_p` as the age of the one
  node outside the fixed four, with both cross-checked against each other.
- **GATES:** cargo FAST **833 passed / 0 failed** (+1) · cargo STAT **53 passed / 0 failed** (+1) ·
  `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1 **370/370 suites, 3271/3271
  tests** · all three clippy seam-gates 0 · typecheck 0 · `stat-successor-register` 12/12 after
  `ported 61→62`, `fixtureTranscribed 8→9`, `thresholdInherited 6→7`, `portableAndOwed 10→9` · the
  tier census 4/4 after declaring the INNER module (6.0 s) so its 0.07 s sibling stays in the FAST
  lane.  ⛔ **TEST-ONLY** — the diff is one additive `#[cfg(test)]` module (340 insertions, 0
  deletions) plus the census literals, so no wasm rebuild and no backstop are owed; both perturbed
  sources were restored **byte-exact** before any gate ran.

### W5-42 — `_stat_cluster_moves`: TWO movers, TWO kinds of reference, and a channel added so neither is hand-copied (2026-12-07)
**W5 is 61 of 114.**  TKF-DP's two auxiliary movers — `cluster.alphaZSlice` (op 111) and
`cluster.pottsSlide` (op 110) — in `rust/src/engine/submodels/tkfdp.rs::cluster_moves_stat_tests`.
- **★ TWO DIFFERENT REFERENCES, DELIBERATELY, and the reference suite is emphatic that the obvious
  choice is wrong for the second.**  α_z is ONE scalar with no ridge ⇒ an EXACT 1-D grid over `ln α`
  (70 points) is a deterministic quadrature of its conditional, with no Monte Carlo on the reference
  side at all.  ⛔ For Potts a grid is the UNRELIABLE side, and the suite's own words are kept verbatim
  in the cell: *"the cap-2 likelihood depends on H only through DIFFERENCES of entries … a uniform 3-D
  Riemann grid mis-integrates that ridge: its per-entry mean is resolution-unstable (−0.33 at G=31 vs
  ~0 at G=41) while two independent MCMC samplers agree to ~0.01."*  ⇒ the Potts reference is a SECOND
  MH sampler whose proposal differs in kind — production is COMPONENT-WISE (one entry per move), the
  reference perturbs ALL THREE jointly.  **Do not "improve" it into a grid.**
- **✔ MEASURED:** α_z `maxDev 0.0012` against the reference's 0.02 (114 000 samples, 114 000 distinct);
  Potts `binDev 0.0048` / `meanDev 0.0149` / `sdDev 0.0030` against 0.025 / 0.03 / 0.03, reference
  accept 0.603.
- **★★ BOTH ARMS DRIVE THE PRODUCTION CHAIN, which the reference cannot — and that is why an ENGINE
  CHANNEL was added rather than a target copied.**  The reference reaches into the term object and
  calls `operator.propose`; here both movers run inside `run_mcmc_native` and the values are read off
  `sampled_scalar_params` via NEW `tkfdp.alphaZ` / `tkfdp.potts{i}` entries (additive, gated on the
  existing `record_sampled` path, consuming no rng).  ⛔ Without them the only route was to RE-SPELL op
  111's slice density inside the test — the hand-copied-forward weakness W5-41 had just finished
  criticising one increment earlier.
- **✔ BOTH PROVEN TO BITE, by SOURCE perturbation.**  Dropping the log-α Jacobian (`+ t`) from op 111's
  slice density — the term that makes it target the density in `ln α` rather than in α — gives
  **0.0351** against the 0.02 bound.  Dropping the PRIOR delta from op 110's accept leaves the Potts
  entries with nothing pulling them back, so the chain random-walks away: **mean 659.0 / −52.2 / −51.5**
  against 0.28 / −0.58 / 0.30 and **sd 309 / 158 / 158** against ~0.9, `binDev 0.1347` (5.4× the bound).
  ⚠ The RUNTIME is the other tell — **708 s perturbed against 73 s clean**, because a wandering H makes
  every cap-2 peel expensive.
- **⚠ THE BOUNDS ARE INHERITED, and here that is legitimate** — the ground they were measured on is
  transcribed WITH them: both fixtures, both generators, the pair columns, the seeds, the chain lengths
  (120 k / 300 k), the bin grid and BOTH proposals.  α_z's 0.02 additionally bounds a chain against a
  DETERMINISTIC quadrature, so it carries no reference sampling error to re-derive.
- **⚠ TWO OF MY OWN ERRORS, each caught by a guard rather than by reading.**  (1) The TKF-DP move
  weights live in the **WIRE**, not `NativeRunConfig` — a mis-built wire runs a chain in which NEITHER
  mover is ever selected, and the gate would then be measuring the initial value; the non-vacuity floors
  are what catch it.  (2) My first perturbation script asserted on its SECOND pattern and aborted
  **before writing**, so the α_z perturbation never reached disk — and the bit-identical result was the
  tell I nearly misread, since my own `grep -c` returning 2 looked like confirmation.  ★ That line
  occurs **5 times** in `state.rs`; the `count == 1` assert is what forced the line-anchored edit.
  [[never-edit-by-string-index]], [[perturbation-must-be-verified-and-bounds-carry-statistics]].
- **GATES:** cargo FAST **832 passed / 0 failed** · cargo STAT **52 passed / 0 failed** (+2) ·
  `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1 **370/370 suites, 3271/3271
  tests** · all three clippy seam-gates 0 · typecheck 0 · `stat-successor-register` 12/12 after
  `ported 60→61`, `fixtureTranscribed 7→8`, `thresholdInherited 5→6`, `portableAndOwed 11→10` ·
  the tier census 4/4 after declaring the new module (80 s).  ⛔ **ENGINE SOURCE MOVED**, so unlike the
  two increments before it this one owes — and carries — a **wasm rebuild + `WASM-PROVENANCE.json`
  regenerated in the SAME commit**, with `npm run test:wasm-tier` **4 of 4 digest-bearing cells**
  verified against the frozen values: the strongest available proof the channel moved no bit.
  `state.rs` restored **byte-exact** after both perturbations (empty diff).

### W5-41 — `_stat_db_pga_mtm_wz`: the FIXTURE was the condition, and a perturbation that CANNOT bite (2026-12-07)
**W5 is 60 of 114.**  The row's own 2026-12-05 note said its FLUX half was already discharged "STRICTLY
STRONGER" by two production cells and that only the suite's NON-DEGENERACY condition was owed.  ✔ The
first half of that is CORRECTED here by measurement; the second is ported.
- **★★ THE REFERENCE'S CONDITION IS A STATEMENT ABOUT THE FIXTURE, so porting it meant porting the
  FIXTURE** ([[port-the-fixture-not-just-the-statistic]]).  `w_z` promotes the per-branch path-lifts
  `P(φ_b|a_b)` into the target, so on a fixture where every lift is 1 the whole distinction is vacuous.
  ✔ MEASURED on Rust's flux fixture `data()` (λ = 0.05 / μ = 0.06): only **0.638 %** of (state, branch)
  pairs carry an ambiguous gap region.  The reference uses a DIFFERENT fixture built for this —
  `((A:0.4,B:0.4)P:0.3,C:0.6)R` with `01010`/`10101`/`00110` at **λ = 0.25 / μ = 0.30 / r = 0.5** — where
  it is **7.112 %**, an **11×** richer fixture.  Both numbers, and the gap between them, are now pinned.
- **★★ AND THE PREDICATE IS PROVEN TO BE THE RIGHT ONE, which the reference never checks.**  The suite
  counts moves whose `(l,n)` branch shows an adjacent ins/del and calls that "the lifts are < 1".  ★ A
  pairwise alignment's state path is forced EXCEPT for how unmatched ancestor and descendant positions
  interleave inside one gap region, so the exact statement is `P(φ|a) < 1 ⟺ some inter-match gap region
  holds BOTH kinds` — the same ambiguity `log_gap_prob`'s ₂F₁ sums over.  ⇒ the cell asserts the
  **equivalence**, measuring the predicate against `sample_paths`' own returned lift on every pair:
  ✔ **0 disagreements over 400 000 (state, branch) pairs**, exactly, with no tolerance.
- **⛔⛔ THE PERTURBATION DOES NOT BITE — AND THAT IS CORRECT, NOT A GAP.**  ✔ MEASURED, two source
  perturbations of the lift terms, each against BOTH fixtures:
  ```text
    dest_lift_sum dropped   adjacent-ins/del maxDev 0.0870   flux fixture 0.1212   (bound 0.5)
    dest/src lift SWAPPED   adjacent-ins/del maxDev 0.0910   flux fixture 0.1119
  ```
  Neither cell notices, on either fixture.  ★ The reason is the reference suite's OWN thesis, reached
  from the other direction: `Σ_φ P(φ_b|a_b) = 1` per branch, so `π_aug = π·∏_b P(φ_b|a_b)` has the SAME
  H-marginal as `π`, and moving the lift terms swaps one valid augmentation for another — the lumped-H
  flux is invariant to them **by construction**.  That is the question the suite was written to settle
  (*"two different valid augmentations legitimately give different acceptance ratios; ≠ PGA is not
  violates DB"*), now demonstrated operationally.
- **⛔ SO THE ROW'S "STRICTLY STRONGER" CLAIM IS CORRECTED:** the two production flux cells discharge
  BALANCE, not the LIFT, and nothing in the flux family can discharge the latter.  The instrument that
  WOULD see a mis-specified augmentation is the OCCUPANCY kind (`visit_ratio_tests`) — the **W5-33
  lemma**, re-encountered in a new place.  ⚠ The new flux cell is kept and shipped with that as a
  DECLARED NON-ASSERTION in its own doc: what it adds over its sibling is that the term is EXERCISED
  (7.1 % vs 0.638 %), not that a wrong one would be caught.  *Do not "fix" it by tightening the bound;
  the bound is not what is blind.*
- **GATES:** cargo FAST **832 passed / 0 failed** · cargo STAT **50 passed / 0 failed** (+2) ·
  `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1 **370/370 suites, 3271/3271
  tests** · the new PGA flux cell `maxDev 0.1092` over 4108 states / 54 301 transitions · all three
  clippy seam-gates 0 · typecheck 0 · `stat-successor-register` 12/12 after `ported 59→60`,
  `fixtureTranscribed 6→7`, `thresholdDerived 32→33`, `portableAndOwed 12→11`.  ⛔ Both perturbed
  sources restored **byte-exact** (empty diffs) BEFORE any gate ran, and the post-restore numbers are
  bit-identical to the pre-perturbation ones.

### W5-40 — `_stat_alignsubtree_bias_quick_chain`: a bound that is MEASURED PER RUN, because no fixed one works (2026-12-07)
**W5 is 59 of 114.**  An `ASSERT_NOTHING_TODAY` row — the reference prints a target ratio, an empirical
ratio and a "bias" to stderr and ends with **no `expect` at all** — so there was no threshold to inherit
and one had to be decided.  `rust/src/analysis/trace_diag.rs::align_subtree_apportions_mass_between_a_named_bimodal_pair`.
- **★ THE TRANSCRIPTION IS PROVEN, not asserted.**  The two hand-written states S1/S3 are rebuilt as
  `HistoryData` and the cell FREEZES `log π(S3) − log π(S1) = 7.358498686918754` — ✔ reproduced exactly
  against the live `makeTKFLogLikelihood`, pair list for pair list.  Freezing the DIFFERENCE rather than
  the two absolutes is deliberate: it is what the gate uses, and it is what a mis-transcribed pair list
  would move.
- **⛔⛔ NO FIXED BOUND CAN WORK HERE, and that is MEASURED rather than argued.**  `π(S3)/π(S1) ≈ 1569`,
  so a correct chain spends ~1 visit in 1570 at S1 and `n₁` stays ~150 however long the run.  At 2 M
  iterations the baseline over five seeds is `−0.0145 / 0.2998 / 0.1826 / −0.1947 / 0.0356` (sd 0.196)
  while the accept tempered at the SOURCE (`accept_draw < log_hr * 1.08`) gives `0.2607 / 0.7391 /
  0.7873`.  **Those two sets OVERLAP** (baseline max 0.2998 vs perturbed min 0.2607) ⇒ no single-seed
  threshold separates them — exactly the condition **W5-27** recorded ("a single chain's error is the
  same order as the tolerance ⇒ pool seeds, and say so").
- **★★ ⇒ THREE POOLED CHAINS + AN INTERVAL ESTIMATED FROM THE DATA**: the lugsail batch-means SE of the
  statistic's own delta-method influence function (the same construction `visit_ratio_intervals` uses),
  so the cell carries NO chosen number at all.  ✔ **The estimator is CALIBRATED by two independent
  routes**: it returns `se = 0.1152` against the `0.196/√3 = 0.113` implied by the five-seed spread.
  ⚠ It also shows the chain is **~6× less informative than its visit count suggests** (the IID sd at
  `n₁ ≈ 150` is 0.082) — the inflation a hard-coded bound would have had to guess.
- **✔ PROVEN TO BITE, and the SE MOVED ON ITS OWN, which is the second argument for measuring it:**
  ```text
    clean        n1 = 440   err = 0.1470   se = 0.1152   z*se = 0.3457   → PASS
    accept×1.08  n1 = 291   err = 0.5656   se = 0.1391   z*se = 0.4172   → FAIL (1.36×)
  ```
  The perturbation STARVES `n₁`, so the interval widened by itself.  A fixed bound tuned on the clean
  run would not have widened — it would have been tighter than the data deserved on exactly the run
  where it mattered.
- **★ THE POWER REQUIREMENT IS DERIVED FROM THE DEFECT, not from taste:** `z·se` must sit below half of
  `ln 5` — the **5× over-visit** the reference suite exists for — so a run too short to resolve it FAILS
  rather than passing for an unrelated reason, and the message says explicitly not to raise the bound,
  since the bound is the thing reporting the problem.  ⚠ **Declared limit:** a tempering much gentler
  than 1.08 is below this fixture's noise floor and this cell will not see it.
- **⛔ IT IS NOT A DUPLICATE OF ITS NEIGHBOUR, and the reason is structural.**  W5-33's
  `visit_ratio_intervals` PILOT-SELECTS states with ≥30 visits in the first tenth; ✔ S1 would score ~17
  and is **structurally excluded**.  A pilot selects states the chain already visits often, so a basin
  the sampler under-reaches is exactly what it drops — which is why this cell names its two states in
  advance and STARTS INSIDE the low-π one.  (The two also differ in envelope: full here, banded there.)
- **⚠ THREE MEASURED NON-KNOBS, recorded so nobody repeats them.**  (1) **`beta_power` never reaches
  `align_subtree_move`** — a `beta_power = 1.08` run is **BIT-IDENTICAL** to baseline, seed for seed, so
  a config-level temper is not a perturbation of this move and "I set the field and it stayed green"
  would be indistinguishable from "the cell is blind".  (2) `per_iter_accepted` is populated only under
  `record_per_iter`, so an accept floor reading it was VACUOUS-AND-FAILING — it reported 0 on a chain
  that plainly moved through 1.68 M other states.  (3) A 50 000-iteration **burn-in is load-bearing**,
  unlike the reference which has none: the run STARTS at S1, so the opening visits inflate `n₁` in
  the direction of the defect under test.
- **GATES:** cargo FAST **832 passed / 0 failed** · cargo STAT **48 passed / 0 failed** (+2: the new
  cell, 273 s, declared in `test_tiers` — that module's budget moves 10.3 → 285.0 s) ·
  `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1 **370/370 suites, 3271/3271
  tests** · the three censuses **30/30** after `ported 58→59`, `fixtureTranscribed 5→6`,
  `thresholdDerived 31→32`, `portableAndOwed 13→12` · all three clippy seam-gates 0 · typecheck 0.  ⛔ The perturbed source was restored
  **byte-exact** (empty diff) before any gate was run.

### W6.B's "7 S rows": THREE ported, FOUR re-sized — and every re-size was a sizing that named the wrong component (2026-12-07)
Owner directive: *"Fix and re-baseline the --max-branch-length issue, then do the 7 S rows."*  The second
half.  Gate `ts/__tests__/native-cli-front-door-flags.test.ts` (**21 cells**, native→TS-CLI, both spawned).
- **★ THE HEADLINE IS THE RE-SIZING, not the three ports.  THREE of the four re-sized rows named a native
  component as "already there", and in all three the REFERENCE does not use the component the sizing
  assumed.**  ⇒ **size a port row by opening the reference's actual PRODUCER, not by matching names.**
- **⛔⛔ `--max-seconds`: THE ROW'S SIZING PRESCRIBED THE ONE IMPLEMENTATION THAT IS FORBIDDEN** — *"one
  clock read per iteration in the runner loop"*.  That is exactly what the KERNEL-CLOCK FIREWALL bans
  (`ts/run-controls.ts` states it; `kernel-firewall-guard.test.ts` enforces it): a clock inside the chain
  is a hidden host-dependent input, so the same seed stops at a different iteration on a different
  machine.  ⇒ wired at the **BOUNDARY** — the `[[bin]]` owns the `Instant`,
  `run_mcmc_native_with_stop(…, Some(&pred))` takes a predicate — exactly as `run-analysis.ts:1783`
  converts the budget into `shouldStop` via `wallClockShouldStop`.  ⚠ `max_wall_clock_seconds` on
  `NativeRunConfig` is the shape that must NOT be taken: the config crosses the wasm boundary, so a clock
  read behind it would run in the BROWSER tier too.  ✔ MEASURED: generous budget ⇒ byte-identical to the
  no-flag run on both tiers; 3 s against `-n 2000000` ⇒ 229 native / 22 TS trace rows (the stopped
  iteration count is wall-clock-dependent **on both tiers by design**, so the gate asserts the
  well-defined thing — far fewer than `-n` ran, exit 0, output usable).
- **⚠ `--ledger-tier` HAS EXACTLY ONE CONSUMER in the reference** (`ts/cli/evolmoves.ts:823`, a stderr note
  under `--gpu`) — it DECLARES a tier, it does not select one.  So the whole of the port is: accept the
  two-member enum, warn where the reference warns, verbatim.  The byte-identity cell is what proves it
  does not leak into the chain.
- **★ `--trait-kind`'s REFUSAL CLAIMED A MEASURED GAP; RE-MEASURED, THE FLAG IS INERT ON BOTH TIERS.**
  The register row said reference 0 / native 1 for `--trait-ctmc x,y --trait-data t.tsv --trait-kind
  trait.host`.  ✔ Measured 2026-12-07: both tiers exit 0, byte-identical to each other **with and without**
  the flag, and the flag changes neither tier's output.  Mechanism: the reference stores the trait under a
  leaf-annotation REGISTRY kind, while this binary reads `--trait-data` straight into the `(node, state)`
  wire — there is no registry on the native path for a key to select.  Its ONE load-bearing use, the MASCO
  collision rule, was ALREADY keyed on `trait_kind`.  ⇒ a narrowing with no measured content, deleted.
- **★★ `--subst-model` SPLITS, and the half that looks easiest is the one measured WRONG.**  Branch (a),
  the eight STRUCTURE FAMILIES, **is ported**: each resolves to EXACTLY its explicit flags natively (asserted
  even where the expansion lands on a pre-existing owner refusal — then the stderr must match VERBATIM, which
  is what proves the selector resolved rather than failing for a reason of its own), and `gtr`/`cat`/`cat-gtr`
  are byte-identical to the TS CLI and non-vacuous.  ⛔ Branch (b), a FIXED matrix name, is **refused**: the
  reference does NOT take the `-m` path — it calls `buildModellessParams(alphabetSpec, substModel)`, keeping
  the MODELLESS indel defaults and the user's alphabet — and ✔ shadowing `-m` with the name (the obvious
  implementation, and what this port first shipped) gives native ≠ TS on **wag, jc69 AND jtt**.  The gap is a
  by-name selector in `model.rs build_modelless_params`, which auto-picks by ALPHABET KIND — i.e. in the MODEL
  BUILDER, not the resolver.  ★ The refusal says so, and the gate asserts it does NOT say "resolver": a reader
  sent to the resolver would "fix" it by shadowing `-m`.
- **⛔⛔ `--diagnostics-json`: THE S SIZING RESTED ON A FALSE PREMISE.**  It said `trace_diag.rs` already
  carries every estimator the reference reports after W5-39.  ✔ MEASURED (`ts/cli/evolmoves.ts:2030`): the
  JSON contains **NONE** of them.  It is `{samples, iterations, finalLogLikelihood, stopReason, moves[]}`,
  and `moves[]` is a per-move **PROFILE** of eleven fields.  Four of five top-level and four of eleven
  per-move fields exist today; the rest need two new `MoveChainOut` channels — **(a)** a per-move-type
  wall-clock accumulator (⚠ and the engine measures NO wall clock at all today: `wall_clock_ms` is a vector
  of ZEROS, reproducing the reference's own `.map(()=>0)`, so there is nothing to subdivide.  ⚠ NOT
  firewall-barred either: the firewall bans a clock that *influences* the chain, and a readout accumulator
  influences nothing) and **(b)** the RF jump per ACCEPTED topology move, which
  **cannot be recovered post hoc** because only THINNED histories are kept.  `sumEsjd` IS derivable from
  `log_likelihoods` + `log_priors` + `per_iter_move_type`, except at iteration 0.  ⇒ emitting the
  deterministic subset would put a DIFFERENT SCHEMA behind the same flag name — a consumer reading
  `esjdPerSec` gets `undefined` with no error anywhere — so it stays refused with that reason.  ⚠ Also
  measured: the write sits INSIDE the acceptance-report block, so `--diagnostics-json -q` writes **no file
  at all** on the reference.
- **⛔ `--manifest` and `--nn-log-trajectories`, re-sized the same way.**  `--manifest`: the sizing said
  `manifest_builder.rs` "already emits a 310-key manifest … this wires the SAME builder"; ✔ `mcmc --manifest`
  never calls `buildRunManifest` — it is `writeManifest` (`:356`) over the RAW coerced opts bag, whose keys
  are the camelCase option-spec keys while `Cmd`'s are clap field names, so the port needs the
  `options_spec_table.rs` mapping plus the W1-5 `--no-provenance` discipline for `timestamp`/`gitSha`.
  `--nn-log-trajectories`: *"a pure sink"* — for data the engine does not produce; each row is a regraft's
  attachment-selection trajectory (`MoveOutcome.reattachTrace`), so it needs an observability channel out of
  `engine/topology/`.
- **★★ AND `native-cli-flag-surface` WENT RED, which is the designed signal.**  Four of its `REFUSED`
  pins named flags this batch ported or reworded.  ⇒ RE-BASELINED, not loosened: the two ported rows are
  DELETED (the complete-surface probe still covers them — it asserts every TS `mcmc` flag is DEFINED, the
  property that must not regress), `--diagnostics-json`'s needle follows its new message, and
  **`--subst-model`'s probe moved from `gtr` to `wag`** — ⛔ load-bearing, because a probe left on `gtr`
  would go GREEN again the day someone "completes" the flag by routing the fixed names through `-m`, i.e.
  by reintroducing the measured divergence.  ⚠ The two reworded refusals also gained the repo's
  `deferred-by-name` idiom, so the suite's blanket declared-ness assertion stays strong rather than being
  made per-row.
- **★ The refusal register fired on its own, twice, exactly as built:** the new `--ledger-tier` enum
  validation arrived UNDISPOSITIONED, and my first `--subst-model` edit deleted the unknown-name refusal,
  which the register reported as a STALE row.  `STATED_COUNTS` moved in a deliberate, visible edit — sites
  245→244, rows 221→220, `argument-validation` 56→58, **`port` 41→38** (the three closed rows).
- **GATES:** cargo **832 passed / 0 failed** · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** ·
  tier-1 **370/370 suites, 3271/3271 tests** (the new suite is in the `native-cli` tier) · the FULL
  `native-cli` tier **78/78 suites, 805/805 tests** (re-run after the flag-surface re-baseline; this is
  also the full re-measurement that retires that tier's inherited test count) · `refusal-register` 5/5 ·
  all three clippy seam-gates 0 · typecheck 0.  ⛔ `engine/run.rs` gained ONE nullable predicate test at the top of the loop, so a run
  without `--max-seconds` is byte-identical BY CONSTRUCTION; no wasm export changed.

### ★★ THE `--max-branch-length` REFERENCE DEFECT — FIXED AT THE SOURCE + re-baselined (2026-12-07)
Owner decision: *"Fix and re-baseline the --max-branch-length issue."*  The W6.B sizing pass had left
this row `UNSIZED` precisely because it was **not** an engineering question — the native was the CORRECT
tier and porting faithfully would have meant REPRODUCING a reference bug (debt row H, `UNSIZED_PORT_ROWS`).
- **THE DEFECT (`ts/mcmc-runner.ts`):** `treeScale`/`branchSlide` ADOPT their recomputed `{newLL,
  newPrior}` INLINE on accept, and the length cap is a POST-acceptance reversion that flipped
  `accepted` back to false **without rolling `currentLL`/`currentPrior` back** — so after a cap-reverted
  accept the chain went on scoring every LATER accept against a state it had DISCARDED.  A wrong
  stationary law, at exit 0, with a plausible output file.
- **⛔⛔ AND THE SAME FLAG WAS FLIPPED BY A SECOND PATH NOBODY HAD NAMED: the F5.5 extension-G
  `isValidHistory` hook**, four lines below, for the identical reason.  ⇒ the fix is ONE rollback with
  TWO triggers, so a third post-acceptance reversion cannot reintroduce the defect by forgetting it.
- **★ A Pattern-8 comment asserted the opposite, and is corrected IN PLACE rather than deleted:** the
  ESJD block's *"every type leaves them unchanged on reject"* was FALSE for exactly this case.  The gap
  between what it promised and what the code did is the thing worth reading.
- **✔ THE DISCRIMINATING EXPERIMENT, INVERTED.**  branchSlide-only, 3 iters, protein-4 seed 42.  At
  `--max-branch-length 0.3` every initial branch violates, so all 3 accepts revert.  BEFORE: TS reported
  `logL -157.6735765662146`, BIT-IDENTICAL to the cap-999 run where the move was genuinely ACCEPTED —
  the signature.  AFTER: `-158.2309320537461`, the reverted state's own likelihood.
- **✔ BYTE-NEUTRAL WHERE THE CAP DOES NOT BIND — 8 of 8 configs** (base, `--gtr`, `--gamma 4`,
  `--sample-indel`, `--sample-cat`, `--max-branch-length 100`, `--max-seq-length 40`,
  `--time-tree --yule`) byte-identical pre-vs-post on `-o` AND the full `--trace --thinning 1`, each
  reporting **`Length-cap rejections: none`** — which is WHY, not merely that.
- **✔ RE-BASELINED WHERE IT DOES BIND, and quantified:** 400/400 trace rows move at cap 0.3 and 316/400
  at cap 1.5, from row 1.  ⇒ a real re-baseline of the capped chain, confined to it.
- **★★ THE REFUSAL IS LIFTED and the cell it was blocking now exists:** native == TS **byte-for-byte**
  (trace AND `-o`) at caps 0.3 / 1.5 / 999 over 400 iterations, with **294 / 66** cap reversions — the
  rejection-count floor is asserted so the cell cannot go vacuous.
- **★ TWO GATES RE-BASELINED RATHER THAN DELETED, each by its own design.**  `native-cli-tranche0-guards`
  J2 was written to FAIL the day the reference was repaired — it failed, so its `toBe` became the
  `not.toBe` that now catches a regression.  And `native-cli-tuning-flags`' cell has now been all three
  things: a VACUOUS parity claim (*"the cap may not bind in 60 iters"* — which is why the defect lived
  there undetected), then a refusal, now a parity cell **with the non-vacuity the first version lacked**.
- **⚠ THE SCOPE DERIVATION HELD** and is why one predicate sufficed: the mis-carry needs a proposal that
  supplies `newLL` (only treeScale/branchSlide — the term-op arm refreshes inside `if (accepted)` and so
  was always safe) AND is then cap-reverted; those movers change branch LENGTHS not `seqLen`, so the
  seq caps cannot newly bind for them.  The fix sits at the REVERSION, shared by every trigger, so it
  closes the CLASS rather than the instance.
- **GATES:** TS tier-1 **370/370 suites, 3271/3271 tests, ZERO skips** · cargo **832 passed / 0 failed** ·
  `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · all three clippy seam-gates 0 · typecheck 0
  · `refusal-register` 5/5 after removing the now-deleted row (sites 246→245, rows 222→221, port 42→41).

### ⛔⛔ THE PORT-FAITHFULNESS AUDIT — fixtures and thresholds WERE being invented (2026-12-06)
Ian asked, after the W5-39 correction below: *"Have you been inventing fixtures and thresholds
throughout?  That is decidedly NOT in the spirit of porting the tests."*  ✔ **MEASURED across all 58
ported statistical cells + a 12-row sample of the unit ports: YES, substantially.**  Full detail +
the owed work: `doc/findings/port-debt-register.md` **§H**.
- **THE NUMBERS, now CHECKED LITERALS in `STAT_STATED_COUNTS`:** fixture **transcribed 5 · adapted
  27 · authored 26**; threshold **inherited 5 · derived 23 · chosen 29 · n/a 1**.  ⛔ And **57 of 58
  rows recorded NONE of it** before the audit — so a reader could not tell a faithful port from an
  invented one without opening both files.  That invisibility is the defect; the individual choices
  were often defensible.
- **★★ THE STRUCTURAL FIX: `fixture` / `threshold` / `provenanceWhy` are now REQUIRED, DECLARED
  fields on every ported row**, and **`inherited` on an `authored` fixture is REFUSED BY NAME.**  A
  bound is only inherited if the fixture it was measured on came with it; on a fixture of one's own
  it is a new number with borrowed authority, and *"widen the fixture until the inherited bar
  passes"* is the same act as lowering the bar.  ✔ The guard paid for itself immediately — filling
  the 58 rows, it refused **SIX** rows I had just classified as inherited, five of them because I had
  reasoned that a total variation is fixture-independent.  **It is not:** how large a TV a correct
  sampler shows depends on how peaked the posterior is, which is a property of the fixture.
- **★ THE FLUX FAMILY IS THE WORST CASE AND ALSO THE MOST DEFENSIBLE** — 15 of 16 cells authored
  their fixture and 13 inherited the `maxDev < 0.5` bound.  ⚠ But that bound is on a STANDARDISED
  statistic (`|ln(a/b)|`, sampling sd ≈ `2/√(a+b)`) with an ENFORCED 30-count floor, so it really is
  fixture-portable — classified `derived`, with the calibration recorded.  ⇒ *the same surface act
  can be a defect in one family and sound in another; the statistic decides, not the gesture.*
- **⛔ FOUR COVERAGE LOSSES, one fixed:** ✔ `_stat_bdsky_db` ran **L=1** where the reference runs
  **L=2** — the per-interval `R_e` vector, BDSKY's entire content, was never exercised (FIXED, bound
  re-derived).  ⬜ `_stat_db_partition_unlinked` **Part 2 dropped** on a reason that is measurably
  wrong (it says *"on a binary alphabet it is a no-op"*; the reference's Part 2 is explicitly **DNA**).
  ⬜ the growth coalescent runs **2 of 4** reference cases.  ⬜ W12 `substmodels-cmixture-ops` ports
  likelihood reductions instead of the suite's actual subject, the three block-Gibbs OPERATORS.
- **⛔ SEVEN BOUNDS MEASURED LOOSER THAN THE REFERENCE'S** with no derivation (table in §H-1); the
  worst is `_stat_mixdom_joint_db` at **5×**.  Each is OWED a re-derivation.
- **★ `ASSERT_NOTHING_TODAY` understated its population by more than a third** (9 against 14): its
  detector matched only `expect(true).toBe(true)`, and was blind to the commoner shape — a suite
  whose ONLY `expect` is a non-vacuity FLOOR on a collection size while the statistic is
  `console.log`ged.  Widened to classify by COMPARATOR (`expect(violations.length).toBe(0)` IS the
  statistic; a floor is not).  Three of the five missing members were already ported, two having
  shipped a bound with no declaration anywhere.
- **⚠ The unit tier is HEALTHIER and that is said rather than glossed:** 6 of 12 sampled assertions
  are STRENGTHENED over the reference, and three scope reductions are properly declared with a
  measurement showing the dropped code is dead or the condition unreachable.  The problem is
  concentrated in the statistical tier.
- **★ THE REUSABLE RULE:** *porting a statistical cell means porting its FIXTURE, its CONFIG and its
  SEEDS — then comparing the traces element-wise.*  Anything else leaves the reference's thresholds
  without the ground they were measured on.  [[port-the-fixture-not-just-the-statistic]]
- **★★ ALL OWED ITEMS CLOSED (2026-12-06, commits `6e8bfd7c`…`66014239`).**  **H-1** — all 7 bounds
  re-derived with a measured baseline AND a measured CHAIN-ONLY perturbation.  **H-2** — all 4
  coverage losses restored (BDSKY L=1→2 · partition-unlinked Part 2 · growth-coalescent 2→4 cases ·
  the cmixture OPERATOR contracts).  **H-3** — all 4 weakened unit assertions, three of them
  tightened PAST the reference.  Split now **derived 31 · chosen 21 · inherited 5 · n/a 1**.
- **⛔⛔ AND THE MEASUREMENTS OVERTURNED THE AUDIT'S OWN READING TWICE — which is why "restore the
  reference's number" is NOT the rule either.**  **(1)** `_stat_db_mutsel` was genuinely
  UNFALSIFIABLE, not merely undeclared: biasing its additive proposal by `0.05σ` (breaking the
  symmetry that makes `logHR = 0` correct) moves the mean only to **0.102·sd**, BELOW the old 0.15
  bound.  **(2)** `_stat_goldman_yang_branch_omega_db`'s loose `(0.18, 0.30)` was VINDICATED — its
  background class baseline is **0.103-0.111·sd** over two seeds, so the reference's 0.12 would sit
  BELOW a measured clean baseline and make the cell flaky.  ⇒ a bound is right or wrong against
  MEASUREMENT, never against provenance.
- **★ Three more things only the perturbations could show:** the `bdsir` and `felsenstein` tolerances
  were weaker than NECESSARY (residual exactly `0.000e0` — both now BITWISE); the obvious BDSKY
  perturbation moves BOTH arms because the IS reference shares the density, so it proves nothing; and
  the C-mixture had **no per-sample trace channel at all**, which is exactly why its three operators
  had no test — slot isolation is not expressible without reading the slots per sample.

### W5 increments 3-8 + two PRODUCTION fixes the statistical gates flushed out (2026-12-03)
**W5 is 13 of 114.**  The recovery family (`_stat_*_db`, `_stat_*_prior`) now has a shared harness,
three new trace channels, and the measured finding that the gates keep catching PRODUCTION defects.
- **★★ THE ZERO-RATE CLASS — measured THREE times in one session, twice in production.**  A rate or
  standard deviation whose value is `0` is NOT "off" but **DEGENERATE**: the prior's log-density is
  `−∞` at every state, so the chain takes **ZERO accepts** while the density itself is finite and the
  run **exits 0** with a plausible file.  (i) `--time-tree --clock-sd 0` — ONE distinct logL over 20
  iterations.  (ii) **`--bd-root-prior 0` (7 → 2 distinct logL), `--bd-diversification-prior 0`
  (→ 2), `--yule-lambda-prior 0` (11 → 3), `--yule-root-prior 0` (→ 3)** — all exit 0, stderr EMPTY,
  where the reference exits 1 naming the parameter.  (iii) my own W5-8 test wire, omitting
  `bdsir_r0_log_sd`.  ✔ Each found by a GATE'S NON-VACUITY FLOOR, never by reading.
- **⛔⛔ THE REFERENCE CARRIES 46 NAMED `must be positive finite` REFUSALS; THE NATIVE CARRIED THREE.**
  ⇒ a 25-flag guard in `commands/mcmc.rs`, wording taken VERBATIM from the reference (all 24 of its
  named rates enumerated from the TS source — which caught two parameter names I had INVENTED and one
  flag I had MISSED).  ⛔ **A blanket "every rate must be positive" rule would be WRONG**: ✔ MEASURED,
  `--bl-prior-rate 0` runs correctly and is UNCHANGED from the no-flag chain, because there `0` is the
  documented OFF sentinel.  That one row is why the guard is a TABLE with a drift census
  (`commands::mcmc::rate_guard_census`, derived from `args.rs`'s own fields AND the guard block's own
  source) rather than a loop.  ⚠ **SEVEN rows are a DECLARED native-only widening** — the reference
  names a root-age prior only for `yuleTerm`; elsewhere it still fails but with *"produced NaN
  logAccept"*, so the native is simply the tier that says WHICH flag is wrong.  ⛔ My first cross-tier
  cell asserted the native's wording against the reference and FAILED, correctly; the two sentences
  are pinned separately so the asymmetry cannot be "fixed" by weakening the native message.
- **★ THREE TRACE CHANNELS, each added because the specified work was IMPOSSIBLE without it.**
  `sampled_node_times`/`sampled_clock_rates` (⛔ up-down does `times *= s`, `rates /= s`, so every
  BRANCH LENGTH — and `thinned_tree_height`, computed from lengths — is EXACTLY INVARIANT under it: a
  gate reading ages off lengths is blind to the one mover it tests), `sampled_scalar_params` (a schema
  + a flat row, not a field per owner), and `sampled_tree_prior_params` (which flattens whichever of
  the TWELVE priors is active — ★ so BDSKY and BDSIR needed NO engine change at all).
- **⛔⛔ THE SHARED HARNESS'S OWN QUANTILE WAS WRONG BY HALF A CELL.**  Extracting
  `rust/src/stat_harness.rs` before a third copy existed exposed that the interpolated quantile
  shipped in two increments anchors at cell MIDPOINTS.  Under a MIDPOINT rule the running sum after
  `p[k]` is the CDF at the cell's RIGHT EDGE — so midpoint anchoring is shifted by `dx/2` and is
  **WORSE than the plain step form at every mesh size** (ratios 0.97 / 0.96 / 0.47 / 0.68 / 0.53).
  Edge-anchored: **54 / 227 / 179 / 1529 / 577**.  ★ DECISIVE: converting the two shipped users moved
  every reference quantile by EXACTLY `dx/2` — 0.005 on a 0.01 mesh, 0.002 on a 0.004 mesh —
  independently, in both files.  ⚠ The harness cell asserts a RATIO, not an absolute error: a test
  checking "interpolated is close to the truth" passes the broken version on a fine mesh, which is
  how it survived two increments.
- **⚠ `{nodeHeightSlide, upDown}` is a REDUCIBLE move set under a strict clock**, and it looked like a
  defect: recovered gap mean **0.786, sd 0.514** against `Exp(1)`'s mean = sd = 1.  ✔ NOT a Jacobian
  bug and NOT slow mixing — 5× the chain reproduces it (0.7862 → 0.7882) and ADDING up-down to a
  known-good set leaves the recovery correct.  Up-down conserves `ρ·Δt` EXACTLY and `nodeHeightSlide`
  moves only `t_P`, so **`ρ·t_R` is a conserved quantity of the whole move set**.  UCLN recovers
  because `clockRateSlide` breaks it.  ⚠ Not CLI-reachable (`derive_mode2_wire` hardcodes all four
  time-mover weights to 1.0).
- **⚠ On the equal-length diagonal the branch marginal is `Gamma(n, n·rate)`, NOT `Exp`** — the
  reference records only that the MEAN matches.  ⇒ the port pins the EXPONENT by a strict KS minimum
  over neighbouring shapes (0.067 / 0.032 / **0.008** / 0.024 / 0.045 at k = 4…8), which a mean test
  cannot do at all since `Gamma(k, k·rate)` has mean `1/rate` for EVERY k.
- **⚠ And the register's fixture reason is INCOMPLETE**: empty sequences kill the SUBSTITUTION
  likelihood, not the INDEL one (TKF92 still scores the empty→empty alignment, and that depends on
  `t`).  ✔ With it live the recovered law had the right SHAPE and a 9 % compressed SCALE, stable
  under 5× the length.  The cases run at `beta_power = 0`.
- **★ EVERY GATE REPRODUCES THE DEFECT IT EXISTS FOR**, which is what ties it to a bug rather than to
  a number someone would re-baseline: the historical κ↓ bug gives **0.7733 nat** against the
  reference's recorded ~0.75; a one-off times-scaling exponent biases `t_P` by **39 %**; dropping a
  multiplicative Jacobian moves ω 0.265 → 0.171, ν 1.464 → 0.978, crBD `d` 0.681 → 0.419 (and the ε
  logit the OTHER way, → 0.981); a base-A obs table moves the RASER grid by **167×**; a sampler
  drawing from squared step probabilities gives χ² **2355** and **13 804** against critical values of
  75 and 64 while every pointwise cell stays GREEN.
- **⚠ A NON-BITE WORTH COPYING:** reversing a categorical scan changes NOTHING — each state is still
  selected with probability `p[state]`, so it is a RELABELLING.  **Perturb the PROBABILITIES.**
- **⚠ Four more of my own errors, each caught by an assertion:** `bdsky_tree_stats` returns
  `(n_extant, SERIAL, INTERNAL)` and I destructured it backwards (the signature says nothing and the
  body declares `internal_ages` first); `ln_gamma`'s reflection is NaN for `x < 0` and my first test
  case was `ln Γ(−0.5)`; I described Gamma(3,2) quartiles as "from an independent evaluation" and had
  INVENTED two of three; and at the production σ the ω gate was FLAKY (1 of 5 seeds breached at
  0.164·sd, purely autocorrelation).
- **⛔ THREE `mode2_json` TRAPS, all with the same misleading symptom** — a selectMove *"total move
  weight must be positive"* panic three steps from the cause: `TreePriorKind` is
  `rename_all = "snake_case"` (so `birth_death`, not `birth-death`); a `//` comment written inside the
  RAW-STRING JSON becomes part of the payload; and the pooled weight is gated on
  `sample_bdsky`/`sample_bdsir`.  In each case `parse_mode2_json` returns `None` and the Mode-2 config
  is silently DROPPED.  ⇒ `wire_hyperparameter_contract` now pins which fields a hand-built wire owes,
  ★ and it corrected me TWICE while I wrote it: `derive_mode2_wire` sets NONE of the 34 (they come
  from `tree_prior_overlay`), and the overlay alone misses `clock_log_sd` (a deriver parameter) — the
  guarantee is the UNION, and pointing the census at either alone fails.
- **GATES, every increment:** cargo (804 → **820**) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved throughout** · `stat-successor-register` 9/9 · `refusal-register` 5/5 · clippy 0 ·
  typecheck 0 · wasm rebuilt + provenance regenerated on every engine-touching increment, with
  `test:wasm-tier` 4 of 4 · native configs byte-identical to the pre-change hashes.

### W5 burn-down begins — the SAMPLER'S DISTRIBUTION, not just its density (2026-12-02)
The statistical tier, entered because W12 hit its reachability wall (see the landmark at the top).
**3 of 114** at the time; see the increments-7-16 landmark below for where it stands now.
Plus the register repair that made the burn-down measurable at all.
- **W5-6b — the register had NO `ported` field.**  D-A says ALL 114 get a Rust home and **D12 is
  CHECKED AGAINST `ts/stat-successor-register.ts`** — but with no field there was nothing to check
  progress against: it could describe the work and never track it.  Added the field (114 rows),
  hand-written `STAT_STATED_COUNTS`, and three guards mirroring `unit-census.test.ts`'s.
  ★ **One guard W12 does not need:** a ported `ASSERT_NOTHING_TODAY` suite must DECLARE what
  assertion the port SUPPLIED.  Nine of the 114 compute a real statistic and then assert
  `expect(true).toBe(true)`, so porting one faithfully would port a NO-OP — "porting" it means
  DECIDING a threshold the reference never committed to.  The escape exists
  (`WROTE_THE_MISSING_ASSERTION`), is countable, and costs a line someone has to write (the golden
  tier's `declared_narrowing` precedent).  ⚠ **It fired on its own first real use** — my own W5-1
  commit — and was resolved by declaring, not by loosening.
- **★★ THE ASSERTION THE W12 CELLS STRUCTURALLY CANNOT MAKE, and it is MEASURED.**  W12-109's
  pointwise cells pin `q_sampler(φ) == q_scorer(φ)`: given a path, sampler and scorer agree on its
  density.  They say NOTHING about how often each path is drawn.  ⇒ W5-1/W5-2 add the
  goodness-of-fit — empirical frequencies vs `exp(logProb)` over 30 000 draws — for the TRIAD
  traceback (`sample_midpoint_core`) and the SMIDE one (`align_nodes`).
  ✔ **DECISIVE on both:** a sampler drawing from the SQUARED-and-renormalised step probabilities
  while still reporting the true density gives **χ² = 2355 vs crit 75** (triad) and **13 804 vs
  crit 64** (SMIDE), while **every pointwise cell stays GREEN**.
- **⚠ A NON-BITE WORTH COPYING:** my first perturbation REVERSED the categorical scan.  It changes
  nothing — each state is still selected with probability `p[state]`, so a reversed scan is a
  RELABELLING of which `u` maps to which state.  **When perturbing a sampler, perturb the
  PROBABILITIES**; permuting the search order of a correct categorical is an identity.
- **⚠ CALIBRATION MEASURED, because one committed seed looked borderline.**  `align_nodes` gives
  χ² = 121.4 on 94 dof — the ~3 % tail.  Across four seeds: **121.4 / 99.9 / 83.3 / 86.0** on 93-94
  dof, mean ≈ dof, i.e. exactly a correct fit; the committed run is the high draw of four.  Recorded
  in the test so nobody re-runs the same check.
- **The threshold is p = 0.001 (Wilson-Hilferty), not 0.05**, and the reason is the test estate
  rather than the statistics: these run on every `cargo test`, so a 5 % false-alarm rate would make
  them flaky and the first response to a flaky gate is to weaken it.  A WRONG sampler overshoots by
  31-216×, so the power that matters is untouched.
- ⚠ The register calls these `_stat_` only because N = 5000/30 000 was slow in TypeScript.  ✔ In Rust
  the modules are 0.5-1.0 s, so they run in the ORDINARY cargo lane, not behind `#[ignore]`.
- **GATES:** cargo (801 → **804**) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved ·
  `stat-successor-register` 9/9 · clippy 0 · typecheck 0.  Test-only.

### W5 burn-down, increments 7-39 — **58 of 114**: the recovery harness, the FLUX-BALANCE harness, a stale blocker hiding 26 rows, and a FIRST-ORDER quadrature (2026-12-03/04)
The statistical tier continues.  Every cell has the same shape — an INDEPENDENT reference (grid
quadrature, importance sampling, or a closed form), the PRODUCTION arm driven through
`run_mcmc_native`, a non-vacuity floor, and at least one perturbation proven to fail it.
- **★ THE SHARED HARNESS IS THE DELIVERABLE, not any one cell.**  `rust/src/stat_harness.rs` now
  carries `grid_reference` / `grid_reference_2d` / `importance_reference` / `class_pair_reference`
  plus their assertions.  ⛔ Its edge-anchored CDF interpolation is load-bearing and was got wrong
  twice: under a MIDPOINT Riemann rule the running sum after cell *k* is the CDF at the cell's RIGHT
  EDGE, so midpoint anchoring is shifted by `dx/2` and is WORSE than the plain step form at every
  mesh size (ratios 0.97 / 0.96 / 0.47 / 0.68 / 0.53 at n = 60 … 4000).
- **★★ NEW TRACE CHANNELS, because the specified work was impossible without them** — and each is
  additive, gated on the existing `record_sampled` path, consuming no rng: per-sample PARTITION
  params (`partition.q*`, per-category `freq*`/`exch*`), per-sample MutSel FREE fitnesses, and
  per-sample per-column CLASS ASSIGNMENTS (`sampled_site_classes`).  ⚠ The class channel flattens an
  `FxHashMap` by SORTED COORD KEY while the model indexes columns in build_msa order; those are two
  different orders, so each consuming cell COMPUTES the permutation rather than assuming identity.
- **⛔⛔ THREE OF MY OWN FIXTURES COULD NOT BITE, every one found by perturbing rather than reading.**
  **(a)** The per-site RASER class-pair cell PASSED a perturbation that made the weight Gibbs ignore
  its occupancy counts entirely — ✔ measured, at α = 1 the two columns' per-cell likelihood spreads
  were **1.30 / 1.08**, i.e. the posterior was essentially the prior.  ν is a SWITCHING rate between
  rate classes, so it is identified only when the classes differ (small α) and branches are long
  enough for a switch: at α = 0.1 with 4× branches the spreads are **5.16 / 1.80** and the same
  perturbation fails it.  Both class-pair cells now assert spread FLOORS taken from the measured
  values.  **(b)** My first MutSel fixture was six columns of mostly Lys/Asn codons, driving `F_K`'s
  posterior mean to **3.60** against a mesh ending at 4.0 — a TRUNCATED reference the chain simply
  sat outside.  ★ The fix is a milder fixture, NOT a wider mesh: widening spends resolution exactly
  where the density is.  **(c)** The unlinked-partition fixture at a pure 24:0 skew pressed each
  posterior against its simplex edge, where the harness's own top-1%-mass check fires — correctly.
- **⛔⛔ AND THE LOGISTIC GROWTH COALESCENT HAD TO BE COMPARED ON THE INVERSE SIZES.**  On the natural
  scale the importance reference's `K` sd came out at **1213** against the chain's **136**: with
  `1/K ~ Exp(1)`, K is heavy-tailed AND only weakly identified, so a handful of enormous draws own
  the weighted moments and the comparison measures the reference's tail sampling.  `1/K` is the
  scale the priors are specified on and `x ↦ 1/x` is monotone, so quantiles map exactly — a
  RE-EXPRESSION, not a weakened bound.  (The TypeScript suite reaches the same place via binned TV
  plus a weighted MEDIAN, with mean/sd deliberately unused.)
- **★ TWO PRODUCTION DEFECTS, both found by a non-vacuity floor rather than by a comparison:**
  `--clock-sd 0` ran a COMPLETELY FROZEN dated chain at exit 0 where the reference refuses, and
  **25 prior-rate flags were unguarded** (`--bd-root-prior 0` collapsed a chain from 7 distinct logL
  to 2).  ⚠ A blanket rate rule would be WRONG — `--bl-prior-rate 0` is the documented OFF sentinel
  and is measured unchanged — so the fix is a 25-row table plus a census, not a loop.
- **★ ROUTE (b) FOR MUTSEL, as both registers recommend:** the TypeScript suites make a 9×9 BILINEAR
  INTERPOLANT the MCMC target, which is exact at any mesh but tests the interpolant; here the
  reference is a quadrature of the EXACT posterior and the chain is the production arm.  Sound only
  because every other term is constant in the sampled coordinate — stated as the premise it is.
  ★ The CORRELATION is checked alongside the two marginals, because a chain moving the coordinates
  independently would match both marginals exactly (chain 0.2020 vs reference 0.1984).
- **★★ COST — AND THE CARGO ESTATE IS NOW TIERED, which it never was (Ian, 2026-12-04).**  The jest
  estate has had tiers for months with `test-tier-partition.test.ts` asserting they partition it
  exactly; cargo had ONE lane, and this burn-down poured heavy chains straight into it.  ✔ MEASURED
  per module: **26 of 842 tests carried 872 s of an 884 s total** — two populations, not a gradient.
  ⇒ `npm run test:rust` (FAST, **819 tests / 86.8 s**, per-PR) and `npm run test:rust-stat`
  (`-- --ignored`, **26 tests / 364 s**, nightly) — the jest `_stat_` posture.
  ⛔ **A bare `#[ignore]` is now REFUSED** by `rust/src/test_tiers.rs`: every ignore must declare
  `stat-tier:` or `perf-probe:`, and the declared stat modules are compared to the source as a SET
  both ways.  An ignored test with no tier is exactly how a gate stops running without anyone
  deciding — the silent-skip class that hit the GPU tier (8 of 13 scripts SKIPping at exit 0).
  ⚠ Two things tiering does NOT buy, measured rather than claimed: the fast lane is 86.8 s and not
  the 11.2 s the lib modules sum to (≈17 INTEGRATION binaries carry the rest), and the ~250 s
  RELEASE COMPILE is untouched.  ⚠ ALSO: the jest fast suite is unaffected by the whole W5
  burn-down — it adds no jest tests, only rows to two register data modules.
  The codon site-ω
  cell alone is ~155 s and the MutSel pair ~190 s of added wall.  None is `#[ignore]`d: an ignored
  gate is one that never runs, and these are the only instruments anywhere that check these kernels
  against an independent reference.
- **★★ W5-17/-18/-19 ADDED THE FLUX-BALANCE CLASS — the largest one left (29 of the 91 unported
  rows) and the one that survives RETIREMENT best, because detailed balance is a property of the
  chain and needs no reference at all.**  Seven cells: NNI · pruneGraft · pruneGraftAlign · mixed ·
  slideNode(+Align) · reattachMtm K=4 · a finite-envelope cell, all `maxDev ≤ 0.334` against a 0.5
  bound, in 208 s.  ★ W5-20 adds THREE MORE over the DATED topology movers — timeValidSlide,
  timeValidSlideMtm at K=4, and the same mover under a MONOPHYLY constraint — whose
  `candidateFilter` seam rests on the support-restriction lemma (the SAME filter must reach the
  forward and reverse candidate sets), which is exactly what flux balance tests.  ⛔ The monophyly
  cell asserts VIOLATIONS = 0 **and** runs the unconstrained control: ✔ **9723 of 34 036**
  unconstrained states break the constraint against **0 of 8493** constrained, so the zero is
  evidence rather than an artifact of a chain that never separates the clade anyway.
- **⛔⛔ AND A STALE BLOCKER WAS HIDING 26 ROWS OF READY WORK.**  W5-2 (the flux-state LUMPING)
  SHIPPED in Phase B increment 10, yet **44 of the 91 unported rows still named it**; measured row by
  row, **26 name it as their ONLY blocker**.  `portableToday` moves **53 → 77** — the ready queue had
  been understated by a third since that increment landed, and nothing noticed because a blocker is
  prose nobody re-measures.  ⇒ **re-derive it after ANY workstream completes.**
  ⛔⛔ **AND THE REPAIR ITSELF OVERSHOT — the opposite error, in the same field.**  The bulk rewrite
  declared all 26 free on a regex over the BLOCKERS text, but for FOUR of them the real precondition
  lived in the neighbouring `successor` prose: `_stat_db_cat_topology` and `_stat_db_tkfdp_topology`
  need the **tkfdpTopology MOVE** ported (a W6.B row, refused by name on both tiers), and
  `_stat_db_serial_coalescent` / `_stat_db_tip_date` need the dated PROPOSAL half extracted as a pure
  fn (a hot-path refactor owing a byte-neutrality proof).  `portableToday` 77 → **73**.
  ⇒ **when a field is found stale, cross-check the field NEXT to it before rewriting from itself** —
  a stale understatement and a confident overstatement are the same failure with opposite sign.
- **⛔⛔ I COPIED THE ESTATE'S `maxDev < 0.5` BOUND WITHOUT ITS STATISTIC** and nearly shipped four
  correct chains as a gross DB violation.  Mine was `|a−b|/√(a+b)`; the reference's is `|ln(a/b)|`.
  ✔ MEASURED: 1.34 / 1.64 / 1.89 under mine against 0.36 / 0.21 / 0.49 under the reference's.
  ⇒ **a bound copied without the statistic it bounds is not a bound.**  ⚠ And the bound is only
  meaningful at a given COUNT DENSITY — `|ln(a/b)|` has sd ≈ `2/√(a+b)`, so a correct chain with
  **231** qualifying pairs read 0.566 purely from the pair COUNT.  The harness assesses the DENSEST
  pairs (the reference's own rows say "top-16 states"), with the `min_pairs` floor as the
  counterweight to a one-sided selection.
- **★ TWO FIXTURE RULES, both measured.**  **NNI needs a TRIFURCATING root** — on a degree-2-rooted
  4-taxon tree `enumerate_nni_moves` yields ZERO interchanges, so the cell saw 0 states and would
  have reported `maxDev 0.0000`, a perfect score for a move that never ran (✔ only the pair FLOOR
  caught it).  **Every cell needs a BRANCH-LENGTH PRIOR** — without one TKF92 lengths drift upward
  and realigning moves grind to a halt (a 240 000-iteration run unfinished in 25 min; seconds with
  it).  ✔ It is INERT where lengths do not move: NNI/pruneGraft/pruneGraftAlign/mixed report
  BIT-IDENTICAL transition counts either way.
- **⚠⚠ WHAT FLUX BALANCE WAS MEASURED NOT TO SEE, declared in the module rather than left to be
  found.**  A deterministic `log_a > −3.0` accept does NOT fail it (96 500 transitions, maxDev
  0.1725) — correctly, since accepting nearly everything is a near-symmetric random walk, itself
  balanced w.r.t. a different law.  Nor does corrupting the ATTACH Hastings three ways: on a
  4-taxon tree the candidate sets are tiny and near-equal both ways, so the term is almost constant
  and cancels.  What DOES bite is a chain that stops moving — caught by the FLOOR, twice.
- **★ W5-17 `_stat_calibration_recovery` is TWO gates whose PAIRING is the point:** corrected
  1.1297/0.5992 against the lognormal's CLOSED FORM, naive 0.9418/0.4216 against a quadrature of the
  double-counted PRODUCT.  Either alone passes on a chain that ignores `--calibrate-correction`.
- **★ W5-21 adds FOUR more and a per-move BREAKDOWN.**  `_stat_db_isolation_no_brlen` (whose
  TypeScript ASSERTS NOTHING — its only `expect` is `samples.length > 100` and its closing comment
  says "report only", so a faithful transcription would be a cargo test that CANNOT FAIL; the port
  WRITES the missing assertion), the three-width BANDED envelope with K=2 measured BINDING (1817
  distinct states against the full envelope's 2087), the four-seed MULTICHAIN agreement (57 common
  states, worst CV 0.1312 < 0.25 — the gate that catches a chain which is balanced but not MIXING),
  and the PER-MOVE-TYPE breakdown: ✔ treeScale 0.0016 · branchSlide 0.0017 · alignSubtree 0.0516 ·
  pruneGraft 0.2534 · pruneGraftAlign 0.1372 — a 150× spread the pooled 0.2371 flattens into one
  number, which is the whole argument for splitting by mover.
  ⛔ **And a claim of mine the data refuted:** I wrote that with the continuous movers zeroed the
  chain has "NO self-loops".  ✔ MEASURED **30 526** of 77 003 accepted moves are self-loops — a
  realign can be ACCEPTED and still lump identically, because `alignment_key` drops size-1 columns.
- **★ W5-22 adds THREE more flux cells — sixteen now run in 220 s.**  `_stat_db_electric_monk_topology`
  (indel pinned constant ⇒ the alignment half of the lumped state is CONSTANT, asserted: 15 states,
  2823 transitions, ZERO self-loops), `_stat_db_realign_only_when_necessary` (the F2.10 downgrade,
  ON **and** OFF — ✔ the flag changes the reachable state space **15 → 466 states, a 31× contrast**,
  so the two cells test genuinely different samplers), and `_stat_db_engine_reattach` — the plan's
  own named instrument, whose ONLY TypeScript dependency was the LUMPING, so with W5-2 ported the
  spawn/parse/round-trip collapses into an in-process cargo test.
  ⛔ **TWO self-inflicted failures, both caught by the floors.**  (1) The degree-2-root structural
  zero bit AGAIN — nniAlign enumerates the same interchanges as NNI, so on the 4-taxon workhorse it
  yielded 0 states; **second occurrence in this module, and the pair FLOOR caught it both times.**
  (2) `gaps_as_missing` PANICS at the config boundary (*"observed symbol 1 is outside the
  observation table (covers 0..1)"*) — it builds its IUPAC table from an alphabet the raw
  `NativeRunConfig` does not carry, which the CLI supplies on the ingest path a direct test bypasses.
  ⇒ a measured CONFIG-BOUNDARY fact, recorded at the call site; nothing is lost here because
  gaps-as-missing governs FILE decoding and this fixture is built in memory.
- **★ W5-23 — the MULTI-TYPE (structured) birth-death, `_stat_bdmm_db` + `_stat_db_bdmm_skyline`.**
  Per-type `R_e`, an ASYMMETRIC migration matrix and (at L=2) per-interval δ/s/migration, against
  importance references over the same density.  All 6 and all 12 components match; ESS 4.6 % / 4.1 %.
  ⛔ Rust carries ONLY the skyline form, so the single-interval cell is its `L = 1` case — the two
  cells differ in ARGUMENTS, not in the code they exercise, and that is said rather than implied.
  ⛔⛔ **The skyline reference first missed the SUPPORT ENTIRELY:** `bdmm_log_density_skyline`
  requires `change_times.len() == L−1`, and with `&[]` at L=2 it returns `−∞` for every one of
  200 000 draws.  ✔ The harness REFUSED by name ("every importance weight is non-finite — the
  proposal misses the support") instead of reporting a comparison against a reference with no mass.
  ⚠⚠ **AND I CUT THE WRONG COST FIRST, measured:** shrinking the reference 200 k → 80 k draws AND
  halving the RK4 grid moved the pair from **1699 s to 1709 s** — unchanged.  Every chain proposal
  re-integrates the coupled E-system over the whole tree, so the CHAIN LENGTH is the only lever;
  240 k → 60 k gave **441 s**.  ⇒ the STAT lane is now 35 tests / **488 s**.
- **★ W5-24 — the PAML two-ratio BRANCH model, `_stat_goldman_yang_branch_omega_db`.**  Route (b)
  again: a 2-D quadrature of the EXACT posterior against the production arm.
  ⛔⛔ **MY FIRST FIXTURE FAILED ITS OWN DISCRIMINATOR** — both classes recovered ω ≈ 0.65/0.63, so
  the cell would have passed against an engine that ignored `fg_set` entirely, which is the one
  thing a two-ratio model must get right.  ⇒ the classes are separated by the TYPE of change, not
  its amount: background columns differ only SYNONYMOUSLY, foreground only NON-SYNONYMOUSLY.  dN/dS
  is a RATIO, so a fixture that does not control the two counts separately cannot move it in a
  known direction.  ✔ After: ln ω_bg **−2.64** vs ln ω_fg **+0.48**, a 3.1-log-unit separation.
  ⛔⛔ **AND THE GRID HAD TO MOVE TO LOG SPACE** — the two marginals differ 16× in scale (0.10 vs
  1.8), so a uniform mesh resolves one and TRUNCATES the other: the chain returned 1.7806 against a
  grid's 1.6322, a truncation signature.  ★ Widening would coarsen the background past usability, so
  the fix is the COORDINATE not the range — `ln ω` is monotone, is the scale the multiplicative
  slide already lives on, and costs only a `+ln ω` Jacobian.
  ⚠⚠ **A DECLARED NON-ASSERTION:** the correlation check I added has NO POWER here — ✔ reference
  0.0037, chain −0.0063.  The two classes' evidence is DISJOINT by construction, so it survives as a
  guard against a spurious coupling, not as a test of a real one.
- **★★ W5-25 — the DATA-INFORMED CAT profile move, `_stat_db_cat_informed_profile`: the DB-critical
  cell of the CAT family**, because the move proposes a class equilibrium FROM THE DATA and its
  correctness rests entirely on the REVERSE-E-STEP FIREWALL.  Reference = a deterministic simplex
  LATTICE quadrature (20 825 points, no Monte Carlo at all): chain `[0.4582, 0.0728, 0.3967,
  0.0723]` vs lattice `[0.4560, 0.0722, 0.3997, 0.0722]`, π[0] marginal TV **0.0159**.
  ⚠ Those reference figures are the CORRECTED ones — W5-27 found this lattice was first-order and
  fixed it; the numbers first recorded here were `[0.4535, 0.0745, 0.3975, 0.0745]` / TV 0.034.
  ⛔⛔ **A MEASURED MIXING DEFECT, now debt row E-7: the move CANNOT FIND THE MODE from a cold
  start.**  From a uniform profile the E-step occupancy is CORRECT (`[26.6, 2.2, 23.0, 2.2]` — it
  plainly sees the data), yet all **150 000** proposals have logHR median **−15.6** and **ZERO**
  accept.  Consistent, not defective: it is an INDEPENDENCE sampler, so the REVERSE density at the
  far-away current point is minuscule and `e^−15.6 × 150 000 ≈ 0.03` expected accepts.  ⚠ The
  shipped CLI pools `profileSlide` alongside, which rescues the cold start in practice — but
  nothing asserts that, so a weights file zeroing `profileSlide` would silently freeze the profiles.
  ⛔ **And a REFERENCE artifact worth copying:** binning a LATTICE into bins whose width is not a
  multiple of the lattice spacing produces a SAWTOOTH the continuous chain cannot match — at G = 48
  with 10 bins the means agreed to 0.0065 while the binned TV read **0.0539** against a 0.05 bound.
  ⇒ align the mesh to the histogram.  ⚠ The quantity that must divide is the rule's DENOMINATOR, and
  W5-27 corrected that too: under the midpoint rule it is `G + A/2`, so the cell now runs `G = 48`
  (denominator 50) and its own `assert_eq!((G + A/2) % BINS, 0)` fired on its own when the lattice
  changed — which is exactly what that guard exists for.
- **★★ W5-27 — `_stat_cat_db`, the CAT DP sampler against a CLOSED-FORM partition posterior; and
  the increment is really about the REFERENCE.**  With two columns the Ewens prefactor cancels, so
  `P(same) = E[f₀f₁] / (E[f₀f₁] + α·E[f₀]·E[f₁])` and the three base-measure integrals are taken by
  the same deterministic simplex lattice as W5-25 — ⛔ **not by Monte Carlo as the reference suite
  does**, since `Dir(1,…,1)` IS the uniform measure, so the reference carries NO sampling error and
  the port keeps the reference's 0.035 tolerance rather than loosening it.
- **⛔⛔ THE FINDING: THAT LATTICE WAS FIRST-ORDER, and only a convergence check could see it.**  My
  first cell read chain 0.1565 vs reference 0.1762 — a gap I nearly accepted as "passing, margin
  noted".  ✔ MEASURED instead: the interior lattice (`i_k ≥ 1`, points `i_k/G`) gives `0.200354 /
  0.193811 / 0.189470 / 0.186225 / 0.184067 / 0.182451` at `G = 28/40/56/80/112/160` — successive
  gaps falling like `1/G` with no sign of settling.  MECHANISM: dropping every point with a zero
  component omits a boundary shell of measure `O(1/G)`, and a CONSERVED column's likelihood is
  LARGEST exactly there.  ⇒ each cell contributes its centroid `(i_k + ½)/(G + A/2)`, every `i_k ≥ 0`
  admissible: second-order, converging to **0.17872**, which ✔ MATCHES the Richardson limit of the
  first-order ladder (≈0.1787) — two different rules agreeing on one integral.  **The gap was the
  REFERENCE, not the sampler**: pooled chain 0.1755 vs 0.1791, inside the seed spread.
- **★ AND IT PROPAGATED BACKWARDS: W5-25's committed lattice had the same defect.**  ✔ MEASURED on
  its own fixture — interior `G = 50` gives `[0.45353, 0.07449, 0.39749, 0.07449]` against the
  converged `[0.45526, 0.07285, 0.39904, 0.07285]`, a bias of ~0.0017 per component.  An order of
  magnitude inside its 0.02 tolerance, so it never failed; fixed anyway, because **a reference whose
  error is first-order and unmeasured cannot be relied on by the next cell that copies it** — which
  is precisely what W5-27 did.  ✔ Its π[0] TV improved 0.0341 → **0.0159**, i.e. a good share of
  what looked like sampler error was reference bias.
- **⚠ THREE SEEDS, not one, and the reason is stated rather than inherited:** a single chain's
  P(same) carries Monte-Carlo error of the same order as the tolerance (per-seed `0.1811 / 0.1713 /
  0.1741`, spread 0.0098), so a one-seed cell would be flaky in one direction and uninformative in
  the other.  The assertion is on the POOLED mean; the per-seed values are PRINTED so the next
  reader can see the spread instead of re-measuring it.
- **⚠ Two mistakes of mine the gates caught, both worth recording.**  (1) The new module shipped
  WITHOUT `#[cfg(test)]`, so it compiled into the production lib — caught by the **det-math seam
  clippy gate** flagging its bare `f64::exp`, a lint that exists for native⇔wasm bit-identity and
  incidentally proved the module was in the wrong build.  (2) Re-authoring the cell by `str.index`
  surgery landed in the WRONG module (the pattern occurs twice in this file) and destroyed ~90 lines
  of a COMMITTED cell; `git checkout` recovered it because it was committed.  ⇒ append, or use an
  anchored edit — never index into a file by a string that may repeat.
- **★★ W5-28 — the register could not say "this one is never coming", and seven rows paid for it.**
  The cap>2 dynfield family is omitted from the port by STANDING OWNER DIRECTIVE
  (`rust-endgame.md` §0 "Stays", the one exception to D-C), so its seven `_stat_dynfield_*` suites
  have no SUBJECT to port — yet they sat at `ported: 'no'`, indistinguishable from owed work, and
  inflated the owed figure by 11 %.  ⛔ This is NOT a local judgement and D-A still has no "drop it"
  option: the sentinel records a PRE-EXISTING directive, and every reason must name dynfield (a
  checked condition), so a drop decided here could not pass.  ⇒ `DROPPED_BY_DIRECTIVE` +
  `STAT_DROPS`, mirroring `ts/unit-census.ts`'s `D13_DROPS` — an asymmetry between the two
  registers that had been open since W12 began.
- **⚠ And it exposed a COUNT that was quietly answering a different question.**  `portableToday`
  counts every row whose `blockers` says `nothing` — INCLUDING rows already ported and the seven
  drops — so it answers *"is this row blocked?"* and never *"what is there to pick up?"*.  Read as
  a queue it overstates by both populations at once, which is how a register starts lying without
  any row being wrong.  ⇒ a second checked literal, `portableAndOwed` (**25** against 72).
- **Proven to BITE, all three directions** (and the drop-claims-a-port case fails TWO tests, the
  set equality and the count): an undeclared drop, a declared drop that someone later ports, and a
  placeholder reason.
- **★ W5-29 — `_stat_ergodicity`, the one cell in the estate with NO density oracle.**  It asserts
  REACHABILITY against an exactly enumerated space: four leaves have exactly three unrooted
  topologies, and each of 9 chains (3 move cocktails × 3 pinned starts) must reach all three in 300
  iterations.  ✔ All 9 reach 3/3 with 113-160 accepts, in **0.42 s** — the FAST lane, no `#[ignore]`
  needed.  ⚠ Its limit is quoted rather than quietly dropped: *"a coarse mixing check, not a
  stationarity check"* — a chain can reach every topology in badly wrong proportions and nothing
  here would notice.  Stationarity is the FLUX-BALANCE family's job; this answers the prior question
  that family cannot — **whether the move graph is connected at all**.
- **⚠ The fixture is FLAT on purpose** (all four leaves carry the same two residues): a peaked one
  would let a CORRECT sampler fail simply by preferring a topology, turning a reachability gate into
  a mixing-rate gate with an arbitrary threshold.
- **★ And the KEY's discrimination is asserted, not assumed.**  The Rust readout keys a topology by
  leaf ID where the reference keys by leaf NAME; equally discriminating here, but that is a claim, so
  the three pinned starts must produce three DISTINCT keys.  ✔ Proven to bite BOTH ways: collapsing
  `topo_key` to a constant fails the key test FIRST with its own message, and replacing the topology
  movers with a branch-length move reports *"reached only 1 of 3"* — the two failures want different
  fixes, so the cell reports them apart.
- **★★ W5-30 — the two Holmes-Rubin block-Gibbs moves, and a lesson about where a two-samplers-
  agree cell runs out of power.**  Both moves are DATA-INFORMED (they propose from an E-step over
  the current history), so correctness rests entirely on the REVERSE-E-STEP FIREWALL.  The
  reference is a SECOND MH chain with a completely different proposal — a blind multiplicative log
  random walk with no E-step anywhere in it.  ⛔ A quadrature is the wrong instrument here and this
  repo had already measured why (`_stat_cluster_moves`: a uniform Riemann grid mis-integrates a
  ridge, giving resolution-unstable means while two MCMC samplers agree to ~0.01).
- **⛔⛔ THE TOLERANCES ARE MEASURED ON BOTH SIDES, NOT COPIED — and copying would have shipped a
  cell that CANNOT FAIL.**  The reference's bound is 0.02 for both.  ✔ MEASURED: dropping each
  move's Hastings ENTIRELY moves exch `0.0099 → 0.0244` and freq `0.0018 → 0.0084` — so at 0.02 the
  FREQUENCY cell would have passed a completely broken move.  ⇒ bounds of **0.015** (exch) and
  **0.006** (freq), each sitting between a three-seed baseline (`0.0099/0.0096/0.0052` and
  `0.0010/0.0035/0.0027`) and the broken value.  ✔ Both now fail under that perturbation.
- **⚠⚠ AND A DECLARED NON-ASSERTION, because the perturbation that did NOT bite is the interesting
  one.**  Substituting the FORWARD stats for the reverse ones — deleting the firewall's actual
  correction while keeping a Hastings term — is **NOT** caught: exch reads `0.0071` against a
  baseline of `0.0099`, i.e. *better* than the unperturbed chain.  The reason is the fixture, not
  the gate: moving ONE exchangeability over 24 columns barely moves the E-step sufficient
  statistics, so `stats' ≈ stats` and the correction is itself near zero.  ⛔ The obvious fix fails
  too — ✔ quadrupling every branch length degrades the BASELINE faster than it sharpens the signal
  (baseline `0.0202`, perturbed `0.0143`; the comparison INVERTS).  ⇒ these cells gate the PRESENCE
  of a Hastings term and the gross correctness of the conditional; the firewall's fine structure is
  unasserted, and closing it needs a different fixture, not a tuning of this one.
- **⚠ The fixture is hand-written, not simulated, and its COMPOSITION is load-bearing.**  The
  reference generates its data with a 60-step forward-EULER expm, so its committed numbers are not
  reproducible from an exact eigensolve; the verdict is *two samplers agree*, a property of the
  target rather than of which target.  ✔ My first fixture had an even base composition, which drove
  the π posterior to near-uniform — the non-degeneracy floor caught it at a spread of 0.031 against
  a 0.03 bound, passing but only just.  Re-generated skewed (`[0.125, 0.302, 0.344, 0.229]`).
- **⚠ A new trace channel:** `gtr.exch{i}` / `gtr.freq{a}` — the only sampled substitution scalars
  with no channel at all, so a recovery gate could read their FINAL value and never their
  distribution.  Traced UN-NORMALISED, as the move samples them.  ✔ Every consumer of the scalar
  schema looks names up rather than using positions, so the addition is safe.
- **★★ W5-31 — the FULL composed dated target against an ANALYTIC prior mean, and a SECOND
  inherited tolerance that could not fail.**  Every other Mode-2 cell isolates one density or one
  mover; this runs the whole composition (TKF92 over DERIVED lengths `B_n = ρ_n·dur_n` + constant-Ne
  coalescent + UCLN clock + all four node-time movers + both clock-rate movers + `alignSubtree`) and
  checks `E[Σ B] = e^{σ²/2}·2·Ne·H_{N−1}`.  ✔ mean **4.2130** vs **4.1549** — 1.4 %.
- **⛔⛔ The reference's bound is 25 %; ✔ MEASURED, DOUBLING the effective `Ne` inside
  `coalescent_log_density` moves the chain only to 20.8 %, so at 25 % this cell would have passed a
  coalescent whose population size was wrong BY A FACTOR OF TWO.**  Baseline across three chain
  seeds is `1.40 / 1.09 / 0.95 %` ⇒ the bound is **0.08**, and the perturbation now fails it.
  ⚠ The perturbed chain lands at 5.02 rather than the doubled prior's 8.31 because the data are
  weakly — not un- — informative; the gate therefore reads the SHIFT, not the broken prior's mean.
  ★ **Second increment running to the same finding: an inherited tolerance is a number someone else
  measured on someone else's reference, and it is as likely to be unfalsifiable as tight.**
- **⚠ A PRIOR-mean reference is only legitimate on weakly-informative data**, which is a property of
  the FIXTURE — so the cell asserts it rather than assuming it, with a non-vacuity floor on the
  simulated residue count and on both movers proposing AND accepting (alignSubtree 2051/4240,
  termOperator 17665/25760).  ⚠ The floor is 40 residues, not the ~480 the model's MEAN implies: the
  TKF92 root length is ONE draw from a high-variance law and this one realises 98 across four
  leaves.  Fishing for a seed that hits the mean would be choosing the fixture to fit an arithmetic
  expectation.
- **★ And the TIER CENSUS overruled me, which is the guard working.**  I declared the cell
  `#[ignore]`d out of habit — every other W5 cell is — and `the_stat_tier_budget_is_stated_and_non_trivial`
  refused it: at **2.43 s** it is below the 3 s fast-lane budget, so it belongs where it runs
  per-PR.  Moved rather than weakening the guard to fit my own cell.
- **★★ W5-32 — `_stat_empirical_hr`: `align_nodes` against an EXHAUSTIVE analytic enumeration, and
  the enumeration is CHECKED COMPLETE.**  For two sequences the alignment set is finite, so the
  proposal density is ENUMERATED, not estimated: `Q(φ) = exp(logTrans(φ) + logEmit(φ) − logZ)`
  assembled in ABSOLUTE form (the port of `logPairAlignEmitProb`), which is a different assembly
  from the sampler's cell-by-cell probspace traceback.  ✔ `Σ Q = 1.000000000000` and the density
  `log_align_nodes_prob` reports agrees path-by-path to **1.8e-15 / 3.6e-15 / 7.1e-15**.
- **★ The completeness check is the load-bearing one:** the path count must equal the **Delannoy
  number** `D(m,n)`, re-derived in-cell by its own recurrence — ✔ **13 / 63 / 321** at 2×2 / 3×3 /
  4×4.  ⛔ Without it a reference that silently dropped a family of alignments would still sum to
  ≈1 after normalisation AND would agree with a sampler that dropped the same family — the failure
  an enumeration oracle is most exposed to.  ✔ Proven to bite: deleting the enumerator's INSERT
  branch reports *"produced 1 paths, not D(2,2)"*.
- **✔ Three perturbations, three DISTINCT messages:** a sampler drawing from SQUARED step
  probabilities while still reporting the true density ⇒ χ² **4.99 → 114.50** against a crit of
  24.5; dropping the absolute DELETE emission ⇒ `Σ Q = 1.0131 ≠ 1`; dropping the insert branch ⇒
  the Delannoy mismatch.
- **⚠ AND A MEASURED NON-ASSERTION found by a perturbation that did NOT bite: insert and delete are
  THE SAME TABLE.**  `build_smide_emission_tables` returns `(log_sub, log_pi.clone(), log_pi)`, so
  swapping `log_ins` for `log_del` is an IDENTITY and every assertion stays green — the
  "relabelling is not a perturbation" trap again.  It is a property of TKF92's emission structure,
  not a fixture hole, and it is written into the test so a green run is not misread.
- **⚠ PLAN CORRECTIONS:** the row routes this to `rust/tests/stat_align_nodes.rs`, which cannot
  work — `align_nodes` / `log_align_nodes_prob` / `log_history_root_pswm` are all `pub(crate)`, and
  widening them would grow a production surface for a test's convenience.  And the row says the
  engine's align path uses ODDS tables so an absolute `log_path_prob` must be written from
  scratch; ✔ `log_sub` is ALREADY absolute (`log π_i + log P_ij`) — what differs, and what supplies
  the independence, is the PATH ASSEMBLY, not the tables.
- **★ The χ² threshold helper was PROMOTED to `stat_harness` before a second copy existed** — one
  copy today, in `triad.rs`; adding mine would have been the hand-maintained-list class, so it
  moved rather than multiplied.
- **★★★ W5-33 — `_stat_alignsubtree_db_visit_ratio`, and the MEASUREMENT that the whole
  flux-balance family is BLIND to a mis-specified target.**  This is a stationary OCCUPANCY check,
  not a pairwise one: `n_s/n_ref` against `π_s/π_ref` for 20 pilot-selected states, scored on
  HELD-OUT data, each ratio carrying its OWN lugsail batch-means variance and a Bonferroni
  simultaneous `z = 3.0233`.  ✔ 19 rows over 318 distinct states, worst `|logErr| = 0.2285`, **0
  violations**.
- **⛔⛔ THE DECISIVE MEASUREMENT: tempering the `alignSubtree` accept to `π^1.08` leaves the chain
  PERFECTLY REVERSIBLE — detailed-balanced with respect to the WRONG law — so ✔ ALL SIXTEEN flux
  cells still PASS (225 s, 0 failures), while this cell reports 2 violations at worst `|logErr|
  0.527`.**  ⇒ a target wrong by a POWER is invisible to local balance and visible only to an
  occupancy-vs-`π` comparison.  Keep both; they are not redundant, and now that is measured rather
  than argued.
- **⚠ The key must be FINE, not W5-2's lumping** — `state_key` drops size-1 columns, so two
  histories differing by a singleton insertion lump together while carrying DIFFERENT densities,
  and this gate compares a count to a density.
- **⚠ And the FIXTURE had to be the reference's own**, read off the committed oracle JSON
  (`experiments/oracle/fixtures/cases/marginal_3leaf_lam008_…`, which lives outside `ts/` and so
  survives the attic move): λ 0.08 / μ 0.11 / r 0.37 and `((A:0.25,B:0.55)P:0.12,C:0.8)R`.  ⛔ My
  invented parameters — and a Q with off-diagonal 1.0 instead of `1/k`, a clock TWICE as fast —
  made the chain far more dispersed (318 → 172 distinct states, only **13** of the required 20
  pilot states clearing the threshold), so the gate would have been measuring the fixture.
- **★ Two guards fired on their own:** the det-math clippy seam caught a bare `f64::ln` in the new
  helper (it is production-visible, not test-only), and the tier census took the 10.3 s module.
- **★★★ W5-34 — `_stat_mixdom_train_db`, and THREE ways a recovery cell can be unfalsifiable,
  all hit in one increment.**  The five MixDom training arms against an independent sampler on the
  same target.  ✔ All eight summaries agree, worst `Δ/sd = 0.129`.
- **⛔⛔ (1) PLAN CORRECTION: prior importance sampling CANNOT reference this cell.**  The row routes
  it as `importance-sampling` and that is what I built.  ✔ MEASURED: on a structured 40-column
  fixture the harness refused BY NAME at **ESS 2 of 120 000 (0.002 %)**, and trimming to 24 and 16
  columns gave **9** either way — the STRUCTURE, not the length, sharpens the likelihood in the
  frequency directions and prior draws from `Dir(1)` never land there.  ⇒ the reference is a SECOND
  MH SAMPLER (the W5-30 pattern), which is indifferent to how informative the target is.
- **⛔⛔ (2) The fixture that DID give a usable ESS could not fail.**  On 10 unstructured columns,
  deleting the Dirichlet-RW Hastings from the frequency arm moved the worst summary `0.220 →
  **0.058**` — a chain with a BROKEN acceptance agreeing with the reference BETTER than the correct
  one.  Both perturbations plainly ran; a nearly-flat target simply makes almost any proposal's
  stationary law look right.  ⇒ the two requirements are in direct opposition for a prior-IS
  reference, which is why the design had to change rather than the tolerance.
- **⛔⛔ (3) LABEL SWITCHING produced a 14.5-sd "failure" that was no disagreement at all.**  The
  domains are EXCHANGEABLE, so the posterior is symmetric under relabelling: `freq0_0` read chain
  `0.5793` vs reference `0.0473` while `freq1_0` read `0.0509` vs `0.5741` — simply SWAPPED.  ⇒ both
  arms now read through a CANONICAL labelling (domains sorted by `freq[0]`), and the trace side
  sorts identically or the artifact returns.
- **⚠ AND THE POWER IS NARROWER THAN THE ROW CLAIMS, measured arm by arm** against a baseline of
  0.129: frequencies **0.575 ⇒ CAUGHT**, exchangeabilities 0.218, ν 0.148, κ_main 0.136 — all three
  NOT caught at the 0.35 bound.  The three are exercised and agree, but ν and κ_main are weakly
  identified at this size so their corrections are small against the posterior spread; tightening
  to reach 0.218 would leave ~1.4× over baseline and make the gate flaky.  Closing them needs more
  resolution, not a smaller number.
- **⚠ A new trace channel** `mixdom.{kappaMain,nu*,lambda*,mu*,freq*,exch*}` — per-domain rates are
  traced as (λ, μ), the coordinates the moves and the prior are written in, so a consumer forms κ
  rather than the channel baking in one summary's choice.
- **★★★ W5-35 — `_stat_mixdom_joint_db`: WHICH target is the chain sampling?  The sharpest
  discrimination in the estate.**  MixDom owns BOTH likelihood factors through `withIndelOrdering`,
  so `ℓ = mixdom_forward_logz_ordered` REPLACES the base substitution and indel terms rather than
  adding to them.  ⛔ That subtraction is invisible to any reversibility check — a chain that forgot
  it would be perfectly detailed-balanced w.r.t. the DOUBLE-COUNTED law (the same lesson W5-33
  measured).  ⇒ the cell scores TWO candidate steady states on the visited `(H, ψ)` support and asks
  which the empirical frequencies match.
- **✔ MEASURED, and the verdict FLIPS COMPLETELY under the defect:**
  ```text
    correct engine   185 states   tv_full 0.0191   tv_buggy 0.3605     (19× apart)
    subtraction off   39 states   tv_full 0.2689   tv_buggy 0.0060
  ```
  ⇒ the broken chain is not merely rejected — it is correctly IDENTIFIED as sampling the
  double-counted law, to within 0.006.
- **⚠ AND THE FIRST VERSION FAILED FOR THE WRONG REASON, which is why the perturbation was worth
  running past "it goes red".**  The non-vacuity assert was phrased `tv_buggy > 0.05` — *"the chain
  is far from the buggy law"* — so under the real defect it fired the INDISTINGUISHABLE-FIXTURE
  message about a fixture that distinguishes the two perfectly.  ⇒ non-vacuity is now a statement
  about the FIXTURE (`tv` between the two candidate DENSITIES, chain-independent), and the failure
  message prints BOTH numbers and names the missing subtraction.  **A gate that fails for the wrong
  reason sends the reader to the wrong place.**
- **⚠ A new trace channel `sampled_psi`**, parallel to `sampled_histories` and in canonical
  branch-key order: `(H, ψ)` is the JOINT state of a MixDom chain — ℓ is a function of both — so a
  gate binning by `H` alone would pool states with different densities.
- **★★ W5-36 — `_stat_db_mutsel_sites`: a CLOSED-FORM class-pair posterior, and a PLAN CORRECTION
  that makes Part 2 strictly stronger.**  Part 1 needs no Monte Carlo at all: with the K profiles
  fixed, `P(z₀=a, z₁=b) ∝ E_w[w_a w_b]·f₀(a)·f₁(b)` with `E_w[w_a w_b] = (δ + 1[a=b])δ/(Kδ(Kδ+1))`.
  ✔ TV **0.0067** against a 0.03 bound, `P(z₀=z₁)` chain 0.2504 vs reference 0.2478.
  ⛔ The `1[a=b]` term is the content: it is why a sampler drawing the weights INDEPENDENTLY per
  column would get the diagonal wrong while every marginal stayed right.  ✔ Proven to bite —
  dropping the mixture weights from the class conditional gives TV **0.1079** (16× over) and
  collapses `P(z₀=z₁)` to 0.1400, exactly that signature.
- **⚠ PLAN CORRECTION on Part 2: the row routes it as a re-run of the `_stat_db_mutsel` interpolant
  grid; that is the WEAKER test and is not needed.**  At K = 1 the sites factor is not merely close
  to the global MutSel factor — it is the SAME arithmetic — so the cell asserts an exact BITWISE
  equality over three profiles, with no threshold, no mesh and no sampling.  The recovery behaviour
  a grid would re-measure is already carried by W5-16.
- **★ And the TIER CENSUS corrected the module layout:** `no_stat_tier_module_is_only_half_ignored`
  refused a declared stat module holding a non-ignored test — correctly, since a cell added to such
  a module later would land in the FAST lane with nobody deciding.  The 0.02 s reduction and the
  253 s class-pair cell are now two modules rather than one loosened guard.
- **⚠ And a perturbation that never applied, caught by its own `count == 1` assert:** the line
  `let log_w0 = rs.weights…dln()` occurs FOUR times in `site_classes.rs` (one per per-column owner),
  so a whole-file replace was refused and the "perturbed" run was the baseline, bit-identical.
  Re-done line-anchored.  [[never-edit-by-string-index]], third occurrence this session.
- **★★★ W5-37 — `_stat_db_cat_moving_align`: the CAT repair under a MOVING alignment, against a
  PROFILE-MARGINALISED oracle — and the increment is mostly about the ORACLE and the cell's POWER.**
  The chain samples `(alignment, partition, profiles)`; the reference integrates the profiles out,
  `log π = log P_indel(H) + log CRP(sizes; α) + Σ_block log M_block`, with `M_block` a
  DEFENSIVE-MIXTURE importance sampler (`q = ½Dir(a_π) + ½Dir(a_π + κ·n)`) cached by block residue
  signature.  ✔ **TV 0.0224** against a 0.05 bound.
- **★ THE CELL CAUGHT MY OWN BUG AT 0.3334, which is the reason to keep it.**  Keying states on the
  DP's RAW class ids splits one partition across several keys — W5-27's own channel note says
  *"compare class EQUALITY, never read an id as a label"* and I keyed on the id anyway.  Canonical
  relabelling by first occurrence: **0.3334 → 0.0303**, and 4 000 → 16 000 IS draws: **→ 0.0224**.
  ⇒ the finding's rule held exactly — *suspect the oracle before the kernel*.
- **⚠⚠ AND FOUR PERTURBATIONS WERE MEASURED NOT TO SEPARATE, which is declared rather than hidden:**
  born-seat CRP weights made uniform `0.0185`; `(rev−fwd)` dropped `0.0285`; `repair_ratio` dropped
  `0.0241`; the defensive mixture replaced by a prior average `0.0267` — all inside the 0.05 bound.
  ⛔ The FIRST is CORRECT behaviour (a proposal inside an MH accept moves mixing, not the law — the
  W5-33 firewall lemma again).  The next two are REAL defects this cell cannot resolve: the oracle's
  own residual noise (~0.02) sits above their signal.  The LAST is a fixture property — the recorded
  TV ≈ 0.63 bias needs PEAKED blocks, which DNA at `a_π = 1` does not give — NOT a licence to drop
  the mixture.
- **★★ SO THE GAP WAS CLOSED WHERE IT COULD BE: `repair_hastings_consumed_tests`.**  ✔ The existing
  unit test asserts `cat_column_changing_repair` RETURNS non-zero Hastings terms — and NOTHING
  asserted the fold CONSUMES them, so a term could be computed, returned, documented and silently
  discarded.  A SOURCE guard (the `factor_source_guards` idiom) now pins all three terms AND the
  sign of `rev − fwd`, instantly and exactly; ✔ proven to bite on the perturbation the statistical
  cell could not see.  **When a statistical gate is measured blind to a defect, move the assertion
  rather than loosening the bound.**
- **★★★ W5-38 — `_stat_db_branch_site_omega_moving`, and a BOUND DERIVED FROM THE SAMPLE SIZE.**
  The branch-site mixture is FINITE (four fixed generators), so the weights are integrated out in
  CLOSED FORM by a Dirichlet-multinomial — no importance sampling at all, the stated contrast with
  the CAT sibling.  ✔ `log π = log P_indel + log DirMult(n(z); δ·1₄) + log P_sub(H|z)`.
- **★★ PLAN CORRECTION CONFIRMED BY MEASUREMENT: this drives the REAL alignment kernel.**  The
  reference uses a SYNTHETIC column toggle only because of a TS-side codon realign crash
  ([[codon-alignment-rewind-bug]]); the native path is wired with the real `alignBranch`.  ✔ The
  chain visits column counts **{3, 4}**, which only a working realign produces ⇒ the port is
  strictly STRONGER than its reference, and the non-vacuity assertion is what proves it.
- **⛔⛔ THE BOUND IS DERIVED, NOT CHOSEN — and the fixed one was nearly vacuous.**  A PERFECT
  sampler still shows a positive TV: with `n` draws over `K` cells, `E|p̂−p| ≈ √(2p(1−p)/πn)`, so
  the expected TV is half their sum.  ✔ MEASURED: TV **0.0382** against a noise floor of
  **0.0349** — **ratio 1.09**, i.e. the chain is within 9 % of what a correct sampler must show.
  The reference's fixed `0.05` sat barely above that floor: simultaneously unable to resolve a
  small defect AND flaky if the chain thinned.  ⇒ the assertion is `TV / TV_noise < 2`.
  ✔ Proven to bite: replacing the Dirichlet-multinomial with a FLAT class prior gives TV 0.1804,
  **ratio 4.89** — so the `w`-marginalisation, the gate's unique content, is load-bearing.
- **⚠ And the class channel silently traced NOTHING for this owner.**  `sampled_site_classes`'s
  owner fallback is a HAND-MAINTAINED chain and branch-site ω was absent from it; an empty channel
  is also what a run with no per-column owner legitimately produces, so there was no error — only
  a consumer asserting the channel is PARALLEL to `sampled_histories` caught it.  The hazard is now
  written at the site, and every consumer asserts that length match.
  [[hand-maintained-list-drift-class]]
- **★★ W5-39 — `_stat_m1_fixture_validation`: the convergence DIAGNOSTICS, and TWO estimator gaps
  closed.**  ⛔ `trace_diag.rs` had NO classical Gelman-Rubin `R̂` and NO scalar
  `effective_sample_size` — only the Vats-Knudson lugsail form and a distance-based ESS that cannot
  be pointed at a scalar series.  Both added; `geweke` widened from a private fn.
  ⚠ The two `R̂`s are asserted TOGETHER, not alternatively: the lugsail form replaces the
  between/within ratio with a batch-means asymptotic variance and so sees serial correlation the
  classical one is blind to, while the classical one reacts to BETWEEN-chain separation a single
  chain's batch means cannot express.  A gate checking one would be satisfied by the other's blind
  spot.
- **⛔⛔ RETRACTED AND CORRECTED (2026-12-06, after Ian asked *"shouldn't rust and typescript be
  bit identical?"* — they are, and that question found a real defect in THIS increment).**  The
  first version of this cell did **not port the reference's fixture at all**: it invented one, with
  movers the suite never uses (`alignBranch` + a K=4 `reattachMtm`), different indel rates, a
  different `thinning` and a different `scale_bound`.  On that fixture the reference's `0.05/0.2/8×`
  scales read `rHatVK = 1.405` against its `> 1.5`, and I widened the scales to `0.02/0.2/20×` and
  reported it as *"the scales were RE-TUNED and the THRESHOLD was not"*.  ⇒ **that framing was
  wrong twice over**: the 1.405 was never a Rust-vs-TypeScript measurement, and an inherited bound
  carries no authority on a fixture its author never ran — so "widen the fixture until the
  inherited bar passes" is the same move as lowering the bar, wearing a better name.
- **★★ PORTED FAITHFULLY, THE REFERENCE'S OWN THRESHOLDS PASS UNCHANGED, with NO tuning:**
  converged `rHatVK 1.077 / R̂ 1.063 / essLugsail 17.7` vs separated `1.785 / 4.387 / 1.4` on a
  9.48-nat spread (the suite reports ~11); transient `|z| 33.50 → 1.11` after a 40-of-100 burn-in.
  ⚠ The suite's `(×10, seed 22)` transient pair is HAND-PICKED and its header records re-tuning it
  once — it was the one input that could legitimately have needed re-picking, and did not.
- **★★ AND THE PORT DOUBLES AS A COMPOSED-CHAIN BIT-IDENTITY PROBE — the answer to the question.**
  Every mover here is inside the bit-identical surface, so the tiers should run the SAME chain.
  ✔ MEASURED by dumping both tiers' 100 thinned `logL` records per chain: **6 of 7 chains agree to
  `≤ 5.1e-13` at EVERY record**.  ⚠ The 7th (the ×10 start) agrees to `4.7e-13` for five records
  then separates by 4.47 nats at record 5 — an accept flip.  ⛔ The obvious culprit was REFUTED by
  measurement: the internal-length cap does not bind (`max_internal_seq_len_ratio = 1e9` is BITWISE
  identical to `2.0` on all seven), so this is NOT the known TS length-cap defect.  Recorded as
  debt row **E-9** and owed BEFORE the TS is attic'd, since the comparison needs both tiers.
- **★ THREE transcription traps, each silently producing a DIFFERENT chain, each found only by the
  element-wise dump — a grep or a reading would have missed all three:** node ids follow the Newick
  TOKEN STREAM (`((a,b)e,(c,d)f)g` is `a=0 b=1 e=2 c=3 d=4 f=5 g=6`, not letter order, and ids drive
  the canonical enumeration every rng-indexed branch pick reads); `runMCMC`'s CONFIG default for
  `reattachAttach` is **`'uniform'`**, not the CLI's `'likelihood'`; and `realignOnlyWhenNecessary`
  is default-ON at the TS `moveDescriptors` boundary while `NativeRunConfig`'s derive-Default is
  `false` (its `serde` default fires only on a DESERIALISE).  ⇒ **when porting a statistical cell,
  compare the TRACES element-wise before trusting any statistic computed from them.**
- **⚠ `logL` is NON-MONOTONE in divergence**, so scales clustered near 1-5× would put the chains at
  the SAME likelihood and a CORRECT diagnostic would report convergence — hence a measured
  non-vacuity floor on the logL spread, not just on the statistics.
- **★ FAST lane, 1.54 s:** these are 400-sample chains; the expensive thing in this estate is a
  long chain, not a diagnostic.  ✔ Proven to bite — a constant `r_hat` fails naming the statistic.
- **THE THIRTY:** W5-7…W5-10 (BDSKY · BDSIR · PhyDyn · FBD) · W5-11/-12 (partition rate · unlinked
  GTR) · W5-13 (EpiInf · growth-exp · growth-logistic) · W5-14/-15 (per-site RASER · codon site-ω
  class-pair) · W5-16 (MutSel amino-acid · codon) · W5-17 (calibration ×2) · W5-18/-19 (seven
  flux-balance cells) · W5-20 (three dated-topology flux cells) · W5-21 (four more, with the
  per-move breakdown) · W5-22 (three more: electric monk, the realign downgrade, the engine loop) · W5-23 (the BDMM pair) · W5-24 (the two-ratio branch model) · W5-25 (the CAT informed profile) · W5-27 (the CAT DP partition posterior, and the first-order quadrature it exposed) · W5-28 (the drop mechanism) · W5-29 (ergodicity) · W5-30 (the two Holmes-Rubin block-Gibbs moves, and two tolerances that could not fail) · W5-31 (the composed dated target, and a third) · W5-32 (align_nodes vs an exhaustive Delannoy-checked enumeration) · W5-33 (the visit-ratio occupancy gate, and the proof that flux balance cannot see a tempered target) · W5-34 (the MixDom training arms, and three ways a recovery cell can be unfalsifiable) · W5-35 (which target the MixDom chain samples — the verdict flips under the defect) · W5-36 (the MutSel-sites class-pair closed form, and a bitwise K=1 reduction) · W5-37 (the CAT moving-alignment oracle, and a source guard for what it cannot see) · W5-38 (the branch-site w-marginal, on the REAL kernel, against a sample-size-derived bound) · W5-39 (the convergence diagnostics, and two estimator gaps closed).
- **GATES, every increment:** cargo (804 → **874**: FAST 828 + STAT 46) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved throughout** · all three clippy seam-gates 0 · typecheck 0 · the four jest censuses 31/31
  · and, for the increments that touched engine source to add a trace channel, a wasm rebuild +
  `WASM-PROVENANCE.json` regenerated in the SAME commit + `npm run test:wasm-tier` 4/4 cells.

### W12 burn-down, increments 14-110 — ONE HUNDRED AND SEVEN unit suites ported; 17 of 17 "already covered" claims were FALSE (2026-11-30 / 2026-12-02)
Owner directive (2026-11-29): *"Hold off on web.  Start porting unit suites, then statistical suites.
Commit and push as you go."*  ⇒ **W9 is DEFERRED**, W12 runs first, W5 after.  **131 of 220 D13 rows
ported**; each increment is its own commit with its own perturbation proof.  ⛔ Every claim below was
MEASURED; the `ported` field in `ts/unit-census.ts` is CHECKED by `unit-census.test.ts` (the names must
resolve to `fn` DEFINITIONS in the Rust source, and the counts re-derive exactly).
- **★★ THE HEADLINE IS ABOUT THE CENSUS, NOT THE CODE: 17 of 17 rows claiming existing Rust coverage
  were OVER-STATED, and FOUR covered nothing at all.**  A row's routing prose — *"EXPLOIT THE OVERLAP —
  zero new test code"*, *"DISCHARGED by machinery Rust already has twice over"* — is a reading, not
  evidence.  ⇒ **every port starts from the SUBJECT**, and the first step is always `grep` for test
  callers of the counterpart function.  Five modules turned out to have **no `#[cfg(test)]` module at
  all**: `engine/timetree/densities.rs`, `engine/readouts.rs`, `engine/adapt.rs`,
  `engine/submodels/tkfdp.rs`, `analysis/consensus_alignment.rs`.
- **⛔ A LIVE FAITHFULNESS DEFECT FOUND AND FIXED (W12-15): a log-prior of `+∞`.**  `log_gamma_pdf` had
  no non-positive-support guard; at `shape < 1, x = 0` it returns **`+inf`** (and NaN at `shape == 1`)
  where the reference returns `-inf`.  **A log-prior of +∞ accepts any proposal with probability 1** —
  a wrong stationary law, not a crash.  ⛔ **And the fix is NOT "add the guard": the REFERENCE CARRIES
  TWO COPIES that disagree** — `block-gibbs.ts logGammaPdf` (unguarded) and `goldman-yang.ts
  logGammaDensity` (guarded) — with **nine** TS call sites on the guarded copy and eleven on the
  unguarded one.  Rust routed all twenty through the unguarded form.  Guarding in place would have
  fixed nine by breaking eleven.  ⇒ a SECOND spelling `log_gamma_density`, exactly nine sites
  re-pointed, both behaviours pinned separately so a future "unification" fails loudly.
  [[reference-may-have-two-disagreeing-copies]].  ⚠ Reachability stated honestly: all nine quantities
  are positive by construction; the reachable path is an underflow to exactly `0.0`, NOT demonstrated
  live.  Fixed because the reference guards it and the port did not.
- **★ Three recurring gap CLASSES, invariant across all twelve increments:** (1) **degenerate/extreme
  inputs** (the `x ≤ 0` branch above; the `(4,0)` arity probe); (2) **accepting branches** — a guard
  tested only on its rejecting side; (3) **dropped independent-reference checks** — the structural
  property kept, the comparison against an authoritative source lost.  Class (3) is the LG one below.
- **★★ LG08 HAD NO AUTHORITATIVE CHECK (W12-17), and the measurement is the argument.**  LG is the
  protein auto-pick DEFAULT, and the TS suite exists because a corrupted copy was found on another
  machine.  Rust's only check asserted rows-sum-zero, unit mean rate and π summing to 1 — ⛔ **every one
  of which a WRONG matrix satisfies**, since those are the properties a corruption preserves.  The 190
  exchangeabilities + 20 frequencies are now frozen from PAML `dat/lg.dat` and compared **BITWISE**
  (strictly stronger than the TS form, which compares the BUILT matrix at machine precision — a
  one-ULP table typo is invisible there).  ✔ The project copy IS bitwise authoritative.  **DECISIVE:
  transposing `build_q` to `S_ij·π_i` — a completely different generator, still reversible and
  row-sum-zero — leaves the pre-existing structural test GREEN while failing the new one by 1.074.**
- **⛔ SIX TESTS I WROTE WERE WRONG, each caught ONLY by perturbing, and each correction is the
  increment's real content.**  (a) The `felsenstein-order-invariance` port: permuting insertion order
  **cannot fail in Rust** — `Tree` is an `FxHashSet` whose iteration is largely insertion-INDEPENDENT
  (a 5-edge star iterates identically under all four permutations with BOTH canonicalisations removed);
  the TS defect is specific to JS `Set` being insertion-ordered.  ⇒ assert the INVARIANT (children
  ascending) instead; it bites only when BOTH sorts go, because they are **mutually redundant**.  (b)
  `detmath`: 7-point grids left a `dtanh` mis-route GREEN — ✔ std and the libm crate disagree on
  **175 of 4000** probes for tanh, 380 for exp, but a 7-point grid has ~27% chance of landing on one;
  densified to hundreds.  (c) `_anc_desc_heuristic_bias`: the block's own TITLE is wrong — all-D and
  all-I paths agree to 1 ULP; and the opposite (an I/D-SYMMETRIC matrix) is wrong too, by 0.693.  The
  truth is that `I→D` vs `D→I` differ **structurally** (TKF92 must not double-count the two orderings)
  while the fixture's agreement is an **exact cancellation specific to that path shape**.  (d) The
  electric-monk `L_off = L_full − logIndel` identity is NOT bitwise — `(a+b)−b ≠ a` — the Class-E
  pattern again; the exact identity available is `target_off == log_sub`.  (e) The `default_omega_grid`
  top cell is `0.1 + 0.9(G−2)/(G−1)` = **0.82** at G=6, never 1.0: *(0,1] is the range the cells are
  CONFINED to, not the range they ATTAIN*.  (f) The `ancestral` JC69 fixture is **structurally blind to
  a dropped prior** (uniform π ⇒ deleting `log_pi` subtracts a constant that cancels in the
  normalisation); only the added non-uniform F81 case sees it.
- **★ Three guards built earlier FIRED ON THEIR OWN, unplanned.**  The **W11-1 `neighbours_of`
  canonicalisation census** caught BOTH call sites in my new carried-CLV test (W12-24) — it does not
  exempt test code.  The **W12-0 census** refused my multi-file `ported` notation rather than skipping
  it (grammar extended to `;`-separated groups, proven to bite three ways).  The **W10-5 refusal
  register** fired in an earlier increment the same way.
- **⚠ Three MEASURED SCOPE LIMITS recorded rather than left to inference.**  (1) `consensus-stress`:
  setting `DEFAULT_BEAM_WIDTH` 1000 → **1** leaves every test green — at the TS suite's own 6×30 and
  12×30 sizes the candidate sets never approach the beam, so its SELECTION QUALITY is unasserted; that
  suite guards TERMINATION, VALIDITY and DETERMINISM only.  (2) `cbrt` agrees between std and libm on
  0 of 4000 probes, so a `dcbrt` mis-route is undetectable on this host at any density.  (3) The
  merged-timeline **tie convention** (`+1` before `−1`) is UNOBSERVABLE in the coalescent `S` — at a tie
  no interval is emitted, so the order only changes `k` across a zero-width interval.  No test can pin
  it; what IS asserted is the invariance.
- **⛔ TWO BLOCKS DECLARED NOT TO PORT, with the measurement that settles each.**  `felsenstein-paired`'s
  *"rejects mismatched present-node sets (DP-0 scope)"* pins a THROW in the NARROWER of two TS siblings;
  Rust's two-column entry is `pair_column_log_prob_partial`, a strict GENERALISATION, and the fused
  kernel takes ONE `column_nodes` so the mismatch is unrepresentable.  **Porting the throw would ADD a
  narrowing the port does not have — a capability loss under D-C.**  And `ancestral`'s *"observed leaves
  are sampled at their pinned residue"* is ported as the STRONGER property: Rust returns only the
  INTERNAL nodes, so a leaf cannot be perturbed at all.
- **⚠ ONE FIXTURE OF MINE WAS AN INVALID MSA and the production refusal was right:** `decode_mea` refused
  it by name (*"goal frontier unreachable (input samples are not valid MSAs over one residue set)"*).  A
  diffuse alignment posterior varies the GROUPING of a fixed residue set; it does not lose residues.
  Also measured there: **`column_reliabilities` is a probability ONLY under `tcs`** — under `sps` it is
  reweighted by `r(r−1)/2`, so a unanimous 5-sequence trace reports **10**, and exactly **0** for a
  singleton column.  Pinned, because a reader comparing two columns of a report needs to know the
  scales differ.
- **★ THE SECOND BATCH (W12-26…W12-35) went after FUNCTIONS WITH NO TEST AT ALL, and the pattern held:
  every one of the ten had ZERO test callers.**  `fsa_consensus_from_trace` · the four history-SURGERY
  primitives (`delete`/`add`/`split`/`merge` — every topology and realign move rebuilds its proposal
  through them, and `surgery.rs` had no test module) · the RASER compound PEEL (the generator was
  pinned, nothing reached the peel) · ten uncovered `mutsel` blocks · the TKF-DP Potts codec + prior ·
  the CAT informed-occupancy kernel · the 5×5 TKF92 JOINT matrix · the alignment ALGEBRA
  (`compose_pairwise` / `transpose_pairs` / `compose_smide_state_paths` /
  `transpose_smide_state_path`) · the MSA and tree accessors (`build_msa_columns` had three callers,
  all fixture SETUP — none asserting the MSA) · `LocalAlignmentEnvelope`, the one envelope with no test.
  **SEVEN modules had no `#[cfg(test)]` module at all.**
- **★★ THE BATCH'S OWN LESSON: FIVE MORE OF MY TESTS WERE WRONG, and three were wrong about the
  SCIENCE rather than the code.**  (a) The TKF92 joint `t→0` limit is **NOT** `S→M ≈ 1` — ✔ measured
  `S→M → λ/μ`, `S→E → 1−λ/μ`, `M→M → r + (1−r)λ/μ`, because the joint pair HMM carries the ROOT LENGTH
  geometric, not only the alignment.  The closed forms are far stronger than what I set out to assert.
  (b) My MutSel reference used TCAG indexing where `nuc_freqs` is **ACGT** — the UNIFORM-frequency case
  passed and only the non-uniform one failed, by 0.231: *a uniform fixture cannot see an index
  permutation*.  (c) My surgery fixture put a 3-residue leaf at position 3; the delete/add round trip
  PASSED on it (these primitives move pair lists without validating ranges) and only split/merge caught
  it.  (d) I asserted the two-cherry fixture "has no degree-2 node" — ✔ FALSE, **the standard rooted
  binary shape HAS a degree-2 root**, which is exactly why `insert_binary_root`/`suppress_degree2_nodes`
  exist.  (e) My diffuse consensus fixture was not a valid MSA and `decode_mea` refused it BY NAME; the
  refusal was right.
- **★ THREE PERTURBATIONS THAT DID NOT BITE, each closed by a BETTER assertion rather than ignored.**
  The CAT occupancy survived dropping its LEAF VOTES ⇒ added the MASS DECOMPOSITION (✔ measured exactly
  `n_leaves + 1` per column, which pins both additive terms at once).  The codon-level MutSel survived
  collapsing synonymous fitnesses ⇒ the π-differ check was insufficient (synonyms already differ through
  π^mut) and the GENERATOR comparison is the discriminating one.  My first `LocalAlignmentEnvelope`
  fixture had the band and the path AGREEING in-box ⇒ the dispatch was unobservable; widened, with the
  disagreement now a stated precondition.
- **⚠ And three more MEASURED NON-ASSERTIONS declared:** the consensus marginals' SCALE (normalising by
  the wrong denominator does not reorder a greedy merge); `potts_to_slot`'s upper-vs-lower triangle
  (unobservable on the SYMMETRIC matrices it is defined on); and `column_reliabilities` being a
  probability ONLY under `tcs` — under `sps` it is reweighted by `r(r−1)/2`, so a unanimous 5-sequence
  trace reports **10**, and **0** for a singleton column.
- **THE TWELVE (first batch):** W12-14 `felsenstein-order-invariance` · W12-15 `goldman-yang` + `codon-site-omega`
  (the `+∞` fix) · W12-16 `birth-death` + `coalescent-heterochronous` · W12-17 `lg-matrix-integrity` +
  `felsenstein-paired` · W12-18 `detmath` + `detmath-seam-guard` · W12-19 `_anc_desc_heuristic_bias` ·
  W12-20 `ancestral` · W12-21 `electric-monk-felsenstein` · W12-22 `consensus-stress` · W12-23
  `_envelope_reachability_pruning` · W12-24 `carried-clv-parity` · W12-25 `class-move-weights`.
- **THE TEN (second batch):** W12-26 `fsa-consensus` · W12-27 `history` (surgery) · W12-28 `raser` ·
  W12-29 `mutsel` · W12-30 `column-crp-moves` · W12-31 `cat-informed-profile` · W12-32 `tkf` (joint) ·
  W12-33 `pairalign` (algebra) · W12-34 `msa` + `tree` (accessors) · W12-35 `envelope` (local).
- **GATES, every increment:** cargo (376 → **513**) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved throughout** · all three clippy seam-gates 0 · typecheck 0 · `npx jest unit-census` 13/13.
  ⛔ Twenty-one of the twenty-two are TEST-ONLY (no wasm rebuild, no backstop owed); **W12-15 is the exception**
  — it touched engine source, so byte-neutrality was MEASURED: a pre-vs-post binary A/B over five
  configs (base, `--gamma 4`, `--sample-cat`, `--sample-raser`, `--sample-raser-persite`; 33-64 distinct
  logL each) byte-identical on `-o` AND the full `--trace --thinning 1`, plus a wasm rebuild and the
  7 owner suites 41/41.
- **★★ INCREMENTS 44-55 (thirty more suites) — the pattern that recurs is a test that CANNOT BITE,
  caught by perturbing rather than by reading.**
  **(44)** The Holmes-Rubin E-step had ZERO tests; its outputs are SUFFICIENT STATISTICS with no closed
  form on a general tree, so what is pinned is the CONSERVATION LAWS (root occupancy sums to the column
  count; dwell times to `n_cols × total tree length`; transition counts off-diagonal only — with a
  POSITIVE-mass floor, because "off-diagonal only" is satisfied perfectly by the all-zero matrix a
  broken E-step returns).
  **(45) ⛔⛔ PERTURBING FOUND A DUPLICATED DERIVATION:** `tkfdp_log_prior` does NOT call
  `tkfdp_block_sizes` — it carries its own verbatim copy of the same loop, so the prior scores sizes
  that function never produced.  My first perturbation hit the copy and left the real one green.  Now
  pinned as a checked fact (`Δprior == Δcrp_log_density`); merging the two is a behaviour-risk refactor
  and was NOT done.  ⚠ Process note: a `perl -0p s///` without `/g` replaces only the FIRST match, so a
  perturbation can silently land on a different call site than the one you are reading.
  **(47)** The TS `SamplePaths` suite is **VACUOUS as shipped** — its last lines are a comment saying no
  assertion is made.  The port WRITES the assertion, and the normalisation came out EXACT: the fixture's
  support is the `C(5,2) = 10` interleavings of one gap, all 10 are visited, and
  `Σ exp(logProb) = 1.000000`.  ⚠ The first fixture was DETERMINISTIC (1 distinct path in 400 draws) —
  a gap needs BOTH unmatched ancestor AND unmatched descendant positions.
  **(48)** Three fixtures could not bite: invariance under relabelling cannot distinguish "ordered by
  leaf NAME" from "by node id" where the two agree; a 3-leaf STAR has no sibling SUBTREES whose visit
  order is observable; and a ONE-ULP generator nudge leaves `log_exp_at` BIT-IDENTICAL (0 of 16 entries
  move at 1e-17 AND 1e-16, 14 of 16 at 1e-15), so a one-ULP cache-key fixture is satisfied by a TOLERANT
  key.
  **(49) ⚠ A DECLARED NON-ASSERTION that is a CORRECTNESS statement:** Hirschberg's CUT POSITION must
  NOT be pinned — the algorithm is optimal for ANY cut, so the split point is a PERFORMANCE choice and
  pinning it would pin an implementation detail as the algorithm.  What IS load-bearing is the
  crossing-STATE set `{M, D}`.
  **(51) ⚠ Neither of the FSA annealer's two guards is individually load-bearing** on any input I could
  construct — deleting the same-sequence check, the cycle check, or BOTH leaves every test green,
  because the greedy edge ordering declines the conflicting merge before either is consulted.  The
  OUTCOME (the alignment invariant) is asserted; the mechanism is not, and the test says so.
  **(52)** The ledger determinism gate needs the SEED varied AND the first divergence required to be
  EARLY — "they differ somewhere" is satisfied by a chain whose seed barely matters.
  **(53/54/55)** Degeneracy limits are the COMMON path, not edge cases: the growth coalescent's `g → 0`
  is a `0/0` that a mean-zero prior visits most (checked against midpoint quadrature, which shares no
  algebra with the `expm1` closed form); FBD is checked against its own ODE by central differences, with
  `E(0) = 1 − ρ` as a definition a `c2` sign error would move; and the #163 `1/(1−p_inv)` rescale must be
  asserted across `p_inv` AND `K`, because it and the `(1−p_inv)/K` weight are a pair that is
  individually right at exactly one `K`.
  ⚠ **Four more modules had no `#[cfg(test)]` module at all**: `kernels/holmes_rubin.rs`,
  `analysis/consensus.rs`, `engine/mixdom.rs`, and `engine/timetree/state.rs` (W12-40).
- **★★ INCREMENTS 56-79 (twenty-four more suites) — and the recurring finding has MOVED: it is no
  longer "the census over-states coverage" but "a function with an EXISTING test is still untested for
  the property that matters."**  The clearest case: `rust/src/numerics/math.rs`'s pre-existing
  `log_hypergeom_2f1_basic` reaches only `a = 0` (the series stops at `k = 0`) and `(−1,−1;1)` (it stops
  at `k = 1`), so it is satisfied by an implementation whose LOOP NEVER RUNS MORE THAN ONCE — i.e. it
  cannot see the Pochhammer recurrence, the `k!` divisor or the `zᵏ` power, which are the entire
  function.  ✔ MEASURED: capping `max_k` at 1 leaves that test **GREEN** while the new
  `2F1(−3,−2;1;z) = 1 + 6z + 3z²` pin fails.
- **⛔⛔ A WHOLE AXIS HAD ZERO COVERAGE: `grep temp_indel` across every `rust/src/**` test module
  returned ZERO.**  No cargo test anywhere exercised `temp_indel != 1.0`, so all THREE independent
  copies of the MC³ indel tempering (joint pair HMM, triad HMM, root-length law) were reachable only
  from a replica run and asserted by nothing.  ★ And the axis is deliberately NOT a power posterior —
  base TKF92 tempers PER TRANSITION, an `'indel-pairhmm'` OVERRIDE tempers RESULT-LEVEL, and the two
  coincide EXACTLY at `T = 1`, which is the only value anything tested.
- **★★ "T = 1 IS A NO-OP" HAS NO SECOND IMPLEMENTATION TO COMPARE AGAINST, so it must be expressed as a
  PROPERTY.**  My first version compared the function to ITSELF (determinism only — near-vacuous).  The
  separating property is STOCHASTICITY: at `T = 1` every reachable row exponentiates to exactly 1 and
  the root-length law sums to 1 over `l`, while dividing the logs by any `T ≠ 1` destroys that with the
  DIRECTION forced (hot ⇒ mass > 1, cold ⇒ mass < 1).  Reusable whenever a "no-op at the default"
  claim has no oracle.
- **⛔⛔ A MEASURED CORRECTION TO A CENSUS ROW'S ARITHMETIC: `branch_slide`'s two new lengths do NOT sum
  to the original "exactly".**  ✔ `u·T + (1−u)·T` fails bit-exact equality with `T` for **5.6 %** of
  draws (500 000 random `(T, u)` pairs; worst relative error **0.98 ULP**), because `1−u` rounds and the
  two products round again.  ⇒ the shipped assertion is ≤ 1 ULP, bracketed in BOTH directions so a
  change that made it exact (the formula moved) fails as loudly as one that degraded it.  ★ The symmetry
  that makes `logHR = 0` correct is a property of the proposal DENSITY, which rounding does not touch.
- **★ DRAW-COUNT PINS ARE THE LOAD-BEARING HALF OF A PROPOSAL TEST.**  A proposal's statistics survive
  an extra or reordered rng draw unnoticed; the STREAM does not, and this project's cross-tier contract
  is bit-identity of the TRAJECTORY, not of the marginal.  ✔ An extra `rng.random()` in `tree_scale`,
  and hoisting `branch_slide`'s `u` ahead of its neighbour picks, each fail ONLY the corresponding
  draw-count test while every value-level assertion stays green.
- **⚠⚠ A MEASURED NON-ASSERTION worth copying: at every FINITE `T` the `!= NEG_INF` guard in the
  tempering loops is a NO-OP.**  ✔ Deleting it leaves all five tempering tests green, because `(−∞)·x`
  is `−∞` for finite positive `x`.  My comment had claimed it defends an underflowed `1/T`; that is
  wrong at every reachable `T`.  ⇒ a dedicated `T = ∞` test makes the guard FALSIFIABLE at all, while
  stating plainly that `T = ∞` is not demonstrated reachable, so the guard reads as total-ness insurance
  rather than a live defence.  ★ The general rule: **if deleting a guard breaks nothing, either find the
  input where it bites or say out loud that it is unreachable** — do not leave a comment asserting a
  defence that was never measured.
- **★★ WHERE THE PRODUCTION `+1` LIVES IN TWO INLINED COPIES, WRITE THE PERTURBATION INTO THE SUITE.**
  The §X3 local envelope's box corners must be `seqpos + 1` (the spec's anchors are 1-based; a position
  IS its match cell), and Rust has NO `GetPairwiseEnvelopeCoordinates` — the `+1` is inlined in the STD
  and DEG frames separately.  ⇒ there is nothing a reviewer could mutate, so the suite BUILDS the same
  envelope with and without the `+1` and requires the buggy corners to admit an anchor-un-matching
  alignment while the correct ones admit none.  ⚠ It asserts the BUG's signature, so it must be
  re-derived (not deleted) if the two box conventions are ever unified.
- **★ THE REATTACH WEIGHT'S ASSEMBLY, pinned at a HOT rung.**  `history_weight_target` had no test
  caller.  `t_sub` tempers the substitution term result-level while the indel temperature is already
  applied per transition, so tempering the WHOLE sum would temper the indel half twice — and at
  `t_sub == 1` the correct and double-tempered assemblies are EXACTLY EQUAL.  The trait factor is pinned
  as an EXACT DIFFERENCE (adding a real D=3 trait model must move the weight by precisely
  `trait_log_likelihood`), and `IndelFactor::ConstantZero` bitwise, which is the `factor_source_guards`
  class — a weight that re-spelled `IndelFactor::Rates{..}` by hand was found at ELEVEN sites.
- **⚠ TWO MORE DESCRIBES RECORDED AS NOT PORTED rather than ported**, each with its measurement: the
  LINEAR `hypergeom2F1` has ZERO definitions under `rust/src/` (the engine uses the log form only, and
  its validation THROWS have no analogue by design) and `sampleUniformSimplex` has ZERO hits anywhere,
  its only live TS consumers being benchmarks ⇒ it routes with the benchmark-port decision.
- **⚠ And the `statistical.test.ts` row is mostly DISCHARGED and re-porting it would WEAKEN the claim:**
  its forward/reverse density agreements (`logAlignNodesProb` to 8 dp, `logSplitAndAlignProb` to 10 dp)
  are asserted BIT-EXACTLY (`0.00e+0`) by the existing `engine-logsub-parity` families.  Only the two
  closed-form proposal pins were owed.
- **THE TWENTY-FOUR (third batch), ending with:** W12-75 `pga-fast-logsub-parity` (the weight assembly) ·
  W12-76 `statistical` (the `tree_scale` Jacobian + `branch_slide` symmetry) · W12-77 `mathutil` ·
  W12-78 `temperature` (the MC³ indel axis) · W12-79 `local-envelope-pins`.
- **GATES, every increment:** cargo (513 → **665**) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved throughout** · all three clippy seam-gates 0 · typecheck 0 · `npx jest unit-census` 13/13.
  ⛔ ALL of increments 56-79 are TEST-ONLY — no wasm rebuild and no backstop owed, a consequence of the
  change surface rather than a skipped step.
- **★★ INCREMENTS 80-94 (fifteen more suites) — and the recurring lesson has moved AGAIN: it is now
  "the fixture cannot express the defect", caught by perturbing, not by reading.**  Across this batch
  **ELEVEN fixtures or assertions of mine could not bite**, every one found by running the
  perturbation rather than by review.  The classes, each measured:
  **(a) An UNGAPPED alignment cannot test an indel ORDERING** — ψ has exactly one ordering on a
  fully-matched branch, so both the forward and reverse densities are `log 1 = 0` and the reconcile
  returns `logHR = 0` with a branch genuinely destroyed and another genuinely drawn.  ⚠ And a gap on
  ONE side is not enough: ordering freedom needs unmatched residues on BOTH.
  **(b) Two branches with the SAME length and alignment share a path SPACE**, so a destroyed-vs-drawn
  pair CANCELS EXACTLY.  The created branch must differ in LENGTH for the two arms to be separable.
  **(c) "Finite and negative" is not an identity.**  Asserting only that an implied forward density
  was finite and negative left DROPPING the reverse term entirely GREEN, because `rev − (−fwd)` is
  still plausible.  ⇒ pin the EXACT composition, with both terms rebuilt independently.
  **(d) A pooled non-vacuity counter hides a per-object regression**: replacing one matrix's `−∞`
  entries with a finite `−745` (which exponentiates to a subnormal) left a `impossible > 0` check
  green on the OTHER matrix's entries.  Count PER OBJECT.
  **(e) Comparing two configurations that are BOTH wrong under the perturbation proves nothing**:
  `subsample = 1.0` vs `2.0` agreed whether or not the filter short-circuited.  ⇒ assert an exact
  DRAW COUNT.
  **(f) A well-conditioned f64 fixture cannot see a re-ordered fold** — and simply spanning many
  decades is NOT enough: durations from 1e-9 to 1e8 agree bitwise (the tiny terms fall below the
  running sum's ULP in both directions), and three 1e-16 terms before three 1.0 terms ALSO agree
  (the surviving 2.2e-16 is exactly half the ULP of 2.0 and round-to-even discards it at the next
  step).  A discriminating set had to be found by SEARCH.
- **⛔⛔ A DUPLICATED DERIVATION, found because a perturbation did not bite: `log_sub_history` carries
  its OWN INLINE COPY of `column_peel_inputs`.**  ✔ Perturbing the shared helper to drop observed
  INTERNAL nodes left the sampled-ancestor factorisation test GREEN, because the production loop
  re-spells the same five lines and never calls the helper.  ⇒ pinned as a CHECKED FACT (the two must
  agree column by column) rather than merged — collapsing them touches the hot per-column path of
  every peel.  ★ **Second instance of the rule: when a perturbation does not bite, suspect a SECOND
  COPY before you weaken the test.**
- **★★ AND TWO ASSERTIONS WERE MEASURED TO BE THE EXACT OPPOSITE OF WHAT I WROTE.**  (1) The TKF91
  CONDITIONAL rows do NOT sum to 1 and the JOINT rows do — the conditional is a weighted TRANSDUCER
  whose arc weights are conditional odds (joint rows 1.0, conditional rows ≈1.98).  (2) The
  real-space two-branch product does NOT underflow at `t = 1e-13` (it is **8.8e-29**); it reaches
  EXACTLY 0 at `t = 1e-200`, where the log product is an ordinary −925.8.  ⇒ both tests now sweep and
  assert the MEASURED behaviour in both regimes.
- **★ A STATED DEPENDENCY ON A DYING ORACLE, CLOSED.**  `felsenstein_probspace.rs`'s own doc comment
  said the outside pass is *"pinned against the validated TS sweep, NOT a textbook inside-outside
  identity"* — so after retirement it would have had NO oracle.  The root-invariance readout
  `logSumExp_s[logπ + childUp_v + restAtP_v] == ColumnLogProb` now pins it at every non-root node.
  ⛔ And the EXISTING fixture could not carry it: `balanced_params` uses random row-stochastic
  matrices with an unrelated random π, so detailed balance does not hold and the identity is
  satisfied at exactly the two nodes whose parent is the root.  A reversible fixture was needed, with
  its reversibility asserted entry by entry.
- **⚠ FOUR MEASURED NON-ASSERTIONS declared rather than implied**: the `!= NEG_INF` guard in the MC³
  tempering loops is a no-op at every FINITE temperature (pinned via a dedicated `T = ∞` case so it is
  falsifiable at all); the BDMM E-grid's multiple-of-L rounding is below the reduction's tolerance at
  both L=2 and L=3; `reconcile_ordering`'s canonical visit ORDER is unobservable on any fixture this
  family can express (so it is pinned at the SOURCE instead); and `common_clock_rate`'s positional
  pick is safe only while the strict-clock invariant holds — the test pins the INVARIANT, not the pick.
- **THE FIFTEEN:** W12-80 `resume-extra-partial-seeding` (stronger than the TS original: the rng must
  be UNMOVED, not just the value preserved) · W12-81 `felsenstein-marginals` · W12-82
  `tree-state-timetree` · W12-83 `branch-site-omega-column-cache` (ported as the defect CLASS's
  absence — there is no cache to test) · W12-84 `substitution-swap-target` · W12-85
  `priors-term-operators` · W12-86 `fbd-sa-likelihood` · W12-87 `ledger-repro-canonical-enumeration` ·
  W12-88 `cluster-likelihood-nary` · W12-89 `leaf-annotations-persistence` · W12-90
  `resume-safety-guard` · W12-91 `tkf-log-matrices` · W12-92 `bdmm-skyline` · W12-93 `indel-ordering` ·
  W12-94 `reassign-nary` (cap-2 half).
- **GATES, every increment:** cargo (665 → **707**) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved throughout** · all three clippy seam-gates 0 · typecheck 0 · `npx jest unit-census` 13/13.
  ⛔ ALL FIFTEEN are TEST-ONLY — no wasm rebuild and no backstop owed.
- **★★ INCREMENTS 95-102 (eight suites) — the first batch produced with a PARALLEL design fan-out, and
  the measured verdict on it is worth more than the code.**  Two waves of 4-5 READ-ONLY agents (one per
  census row, disjoint destination files), each followed by an adversarial critic.  **ALL NINE critiques
  returned `rework`** — compile errors, a vacuous reduction, two runtime panics, a test that FAILED
  against shipped code.  ⇒ the fan-out does NOT produce shippable code.  What it DOES produce, and what
  made it worth running: (a) the per-subject COVERAGE MEASUREMENTS (which functions have zero test
  callers), previously the long pole; (b) the CRITIQUES, which caught defects that would otherwise have
  shipped.  Integration stays serial.
- **⛔⛔ THE CRITIQUES' THREE BEST CATCHES, each verified before acting:**
  **(1) A MIXTURE MODULE BLIND TO THE MIXTURE.**  My eight MixFrag reduction tests could not
  distinguish a kernel that IGNORES `mix.weights` — ✔ substituting uniform weights passed ALL EIGHT.
  Structural, not accidental: F=1 is unaffected (`ln 1 = 0`), an F=2 mixture of IDENTICAL geometrics is
  that geometric for ANY weights, and stochasticity/normalisation are shape invariants.  ⇒ fixed with an
  INDEPENDENTLY ASSEMBLED linear-space reference (`P(L) = κ·wᵀS^{L−1}c`) plus a weight-REVERSAL
  discrimination.
  **(2) A TEST THAT PINNED A QUADRATURE RULE AS THE ALGORITHM.**  The SEIR draft asserted a convergence
  RATIO as evidence of a correct LEFT-POINT rule — which would FAIL on a legitimate accuracy fix
  (midpoint collapses the residual and the ratio goes to 1).  ⇒ replaced by CAUCHY-ness: successive 4×
  refinements must at least HALVE the gap, which every correct rule satisfies.
  **(3) A DB-CRITICAL HOLE THE DRAFT MISSED ENTIRELY.**  `log_ancestral_sequences_prob` has SIX call
  sites and ZERO tests, and FOUR of them are the `log_q_old`/`log_q_new` halves of an MH ratio.  A
  density that does not score the sampler's own draw is a WRONG STATIONARY LAW that no differential gate
  can see.
- **★★ AND THE LESSON FROM FIXING (3): AN INVERSE IDENTITY TESTS THE DENSITY, NOT THE SAMPLER.**  ✔
  MEASURED: making the ancestral sampler IGNORE THE LEAF EVIDENCE left both the sampler/density identity
  AND the 256-configuration normalisation check GREEN — the identity compares the density against the
  posterior mass OF THE DRAWN CONFIGURATION, so it holds for ANY draw, including a uniform one.  Only an
  EMPIRICAL-FREQUENCY check tests the sampler.  ⇒ both legs are now present.
- **⛔ TWO ARITY/ASYMMETRY FACTS MEASURED AND PINNED.**  `build_gtr_q` PANICS on too FEW exchangeabilities
  and SILENTLY TRUNCATES too many (a 190-entry protein vector handed to a 4-state π would quietly use the
  first 6 and give a well-formed generator for the wrong model).  And a ZERO equilibrium entry zeroes the
  INBOUND column while the OUTBOUND rates stay alive — absorbing-source, not isolated.
- **⚠ THREE MORE OF MY OWN ASSERTIONS WERE MEASURED WRONG.**  (a) I claimed flux-DISTINCTNESS lets the
  trait generator's invariants see a permuted exchangeability index — ✔ FALSE: reversibility, row sums
  and the unit rate are permutation-invariant BY CONSTRUCTION, so an ENTRYWISE closed-form pin was added
  and the flux floor re-purposed.  (b) My SEIR reduction reference used `C(k,2)·invNe` at the coalescence
  as well as in the integral — ✔ the event carries the PAIR-SPECIFIC rate, an error of exactly `ln 3`.
  (c) `engine_likelihood`'s two fold associations are BITWISE EQUAL on the natural fixture, so the
  order claim is exercised by SWEEPING 40 trait rates and requiring at least one to separate them.
- **★ ONE EQUALITY DELIBERATELY REFUSED:** `history_weight_target` takes NO `SubFactor`, so for nine of
  the ten owner arms the reattach weight's substitution term is the SPACE's generator, not the owner's
  factor.  Whether that is a defect or the intended decoupling is an OPEN QUESTION (debt row A-6); a
  test asserting equality would silently pick a side.  A parallel draft asserted it.
- **THE EIGHT:** W12-95 `mcmc-resume-invariance` (and the measurement that the TS suite's central
  hazard is STRUCTURALLY ABSENT in Rust) · W12-96 `substmodels-mixfrag` · W12-97 `trait-ctmc` ·
  W12-98 `cat` · W12-99 `seir-phydyn` · W12-100 `ancestral-sampling` · W12-101 `priors-sampled-params` ·
  W12-102 `pluggable-target`.
- **GATES, every increment:** cargo (707 → **750**) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved throughout** · all three clippy seam-gates 0 · typecheck 0 · `npx jest unit-census` 13/13.
  ⛔ ALL EIGHT are TEST-ONLY.
- **★★ INCREMENTS 103-108 (SIX more rows) — and the pattern has moved AGAIN: it is no longer "the
  census over-states coverage" nor "an existing test misses the property", but **the CENSUS ROW'S OWN
  DESTINATION is the wrong thing to build**.  Three of the six corrected their row.
  **(W12-103 `rng-fork`)** The per-move child-stream fork idiom was re-spelled at **THIRTEEN** sites in
  `engine/state.rs` — [[hand-maintained-list-drift-class]] applied to the one thing a chain cannot
  survive getting wrong, since a desynchronised rng stream is a DIFFERENT CHAIN, not a rounding
  difference.  Single-sourced as `MersenneTwister::fork()`.  ★ MEASURED: the seed expression is
  EXACTLY the parent's raw `next_u32` (`random()` is `k·2⁻³²`; scaling by a power of two is exact both
  ways, so the `floor` is the identity) — PINNED rather than exploited, since writing `next_u32()`
  would stop tracking the reference.  ⚠ The DRAW-COUNT test is the load-bearing one: a fork consuming
  two parent draws passes every value-level assertion while re-phasing the chain from the first
  proposal.  Byte-neutrality proven as a THEOREM (the inline form reproduced verbatim, same child AND
  same parent position) *and* as a 9-config binary A/B.
  **(W12-104 `timetree-runner-validation`)** ⛔ The row's destination — a calibration-mandate CHECK in
  `commands/mcmc.rs` — would add a refusal for a configuration that CANNOT OCCUR.  ✔ MEASURED: both
  clock terms declare `providesTimeCalibration` UNCONDITIONALLY, every Mode-2 run builds one, and the
  native folds its lognormal into the Mode-2 prior on every path ⇒ **source (3) always holds and
  `validateCalibrationMandate` can never throw from either CLI**.  So what is ported is the two facts
  the throw's absence RESTS ON.  ⚠ **200 iterations is load-bearing**: at n=40 two runs differing only
  in `--clock-sd` are BYTE-IDENTICAL, because the clock lognormal is a function of the RATES alone and
  CANCELS in a node-time or alignment move's accept ratio — a short dated chain is structurally blind
  to calibration source (3).
  **(W12-105 `sequence`)** `invertObservedSym` / `LatentAlphabetMapping` have NO Rust name, and that is
  correct: the port carries the inversion as DATA (`ObsTable`, a CSR) instead of as a closure to invert
  at use — the reference inverts a closure; the HARD RULE forbids storing one.  ★ The ROW ORDER is
  asserted, not just the set: a leaf light-up SUMS over the row.  ⚠ Two blocks DECLARED NOT PORTED on a
  measurement — `lookupSymIndex`/`symbolsToSequence` are **DEAD TypeScript** whose only mention outside
  their own file is the census row scheduling the port.
  **(W12-106 `priors-onHistoryProposed-wire`)** ⛔⛔ **A CAPABILITY-REACHABILITY DEFECT:** `ancestral_onhp`
  was read only from a raw `x5_json`, the CLI never set it, and `NativeRunConfig` did not carry it — so
  the ONLY driver that could reach §A2 INC-4 was a jest-built string **that dies with TypeScript**.
  Under D-C that is a loss waiting to happen; the field now exists at the config boundary.  ★ MEASURED,
  correcting my first test: the hook draws from the FORKED CHILD stream, so the chain's final MT state
  is IDENTICAL while the trajectory diverges — the divergence is the non-vacuity witness, the identical
  chain state is the correctness half (the chain rng's consumption must not depend on whether a term
  defines a hook).  ⚠ `accepted` is DELIBERATELY excluded from the additive-fold comparison: the hook
  legitimately shifts the accept draw, so including it would test which side of a threshold a re-phased
  uniform landed on.
  **(W12-107 `priors-extra-state`)** The back-compat re-seed cell is ALSO the non-vacuity proof for every
  "a resume restores X" cell: omitting the latent channel must not error, but must then give a DIFFERENT
  tail — without the second half, "the resumed leg matches" is satisfied by an engine that ignored the
  channel.
  **(W12-108 `cap2-crp`)** ⛔⛔ **THE REFERENCE'S OWN PARENTHETICAL IS FALSE.**  Its suite asserts
  `crpLogDensity == crpCap2LogDensity` *"(bit-identical)"* at 12 dp, on the standard argument that
  `logΓ(1) = logΓ(2) = 0`.  ✔ MEASURED: `log_gamma(2)` IS exactly 0 but **`log_gamma(1) =
  -8.881784197001252e-16 = exactly −2⁻⁵⁰`**, so the "vanishing" term is a per-SINGLETON residual the
  tolerance was absorbing.  ⇒ the port asserts the MECHANISM — the two differ by `S·logΓ(1)`, an EXACT
  prediction because −2⁻⁵⁰ is a power of two (5 singletons ⇒ exactly `5·2⁻⁵⁰`; zero singletons ⇒
  BITWISE equal).  ⚠ Not a live divergence (the engine uses `crp_log_density` only), but mixing the two
  on one quantity would inherit a non-cancelling ~1e-15 per singleton — the Class-E shape.
- **⚠ TWO MORE DECLARED NON-ASSERTIONS, each because I first claimed the opposite in a comment.**
  (a) The two CRP samplers' categorical comparisons (`u <= 0` vs `(u -= w) < 0`) are kept verbatim for
  transcription fidelity, NOT because a test defends them: ✔ flipping one leaves every test green, and
  the boundary case was never demonstrated reachable.  (b) `--clock-mean nan` with the SD left to its
  empirical default makes the REFERENCE blame `logSd` — a NaN mean contaminates its own sigma formula —
  so the native names the right flag and is the better tier; the mis-diagnosis is pinned separately
  rather than mirrored.
- **⛔ A PRODUCTION FIX RODE ALONG (`cf2e0ce8`, debt row E-6): `--time-tree --clock-sd 0` exited 0 and
  ran a COMPLETELY FROZEN chain** (20 iterations, ONE distinct logL, a plausible output file) where the
  reference refuses by name.  `lognormal_log_density` returns `−∞` for σ ≤ 0, so the clock prior was
  `−∞` at every state and every proposal rejected.  ★ That is *precisely* the condition W12-104's
  mandate exists to refuse — source (3) silently absent — so the two land together.
- **★ THREE GUARDS FIRED ON THEIR OWN, unplanned:** the **W10-5 refusal register** (the two new `die()`
  sites reported as UNDISPOSITIONED), **W2-1's `SERIALISED_FIELD_COUNT`** literal (107 → 108 on the new
  config field, exactly the ±1 it was built for), and the **W2-2 wasm-tier staleness gate** (the lib had
  moved; the rebuild + provenance regeneration now ride in the same commit, closing a window W12-103 had
  left open).
- **GATES, increments 103-108:** cargo (750 → **785**) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved throughout** · `npx jest unit-census` 13/13 · all clippy seam-gates 0 · typecheck 0 ·
  `npm run test:wasm-tier` **4 of 4 digest-bearing cells** against the frozen values (the strongest
  available cross-tier proof that neither the fork single-sourcing nor the config addition moved a bit).
  ⚠ FOUR of the six are TEST-ONLY; W12-103 touched engine source and W12-106 the config struct, and
  both carry their own measured byte-neutrality.
### Rust-endgame Phase B, increment 13 — W8-7 + W8-7b: a sidecar could name an INTERNAL node, and a registry that could not round-trip (2026-11-29)
Plan `doc/plans/rust-endgame.md` §3 W8-7 (track **B-4**).  The row asks for the FLIP ORDER in writing
plus a one-commit both-directions window.  Measuring that window found two things the row did not
anticipate, and the second is a live faithfulness defect.
- **⛔⛔ SEVEN call sites printed `"taxon {name} is not a leaf of the input tree"` while testing
  `node_names.iter().position(|n| n == name)` — which is `is not a NODE`.**  Pattern 8 in its purest
  form: the message asserted a property the predicate never tested.  An internal node's name therefore
  RESOLVED, the row was accepted, and it was dropped downstream with no diagnostic.
- **✔ MEASURED cross-tier** on a tree whose internal nodes are named `x`/`y`/`z`.  `--dates` naming `x`:
  **native exit 0**, output **BYTE-IDENTICAL** to the run without that row (so the date was dropped, not
  used); the reference REFUSES — *"Annotation 'sampling.date' references x which is not a leaf in the
  tree."*  Same shape for `--masco-deme-data`.  ⇒ **a mistyped tip name that happens to collide with an
  internal label silently loses that tip's date — and tip dates are what calibrate the clock.**
- **★ AN UNKNOWN NAME ALREADY REFUSED ON BOTH TIERS, WHICH IS WHY THIS SURVIVED.**  The ordinary typo is
  caught; only the one colliding with a real internal label is not.  A gate written against `NOSUCHTAXON`
  — the natural test to write — is green against this defect.
- **★ And TWO of the seven refused only INCIDENTALLY, so an exit-code check was green while the
  diagnosis was wrong.**  `--constraint a,x` blamed MONOPHYLY and told the user to *"supply a conforming
  starting tree"* — **impossible work**, since no tree makes an internal node a leaf.
  `--date-uncertainty x:…` refused with *"has no --dates entry"*; had the user ALSO listed `x` in
  `--dates` (which the native accepted!), it would have gone straight through.  ⇒ this repo's standing
  rule, demonstrated again: **pin a refusal on the MESSAGE — an exit code cannot say which guard fired.**
- **SHIPPED as ONE derivation:** `util.rs leaf_node_by_name(parsed, name, ctx)`, replacing all seven
  hand-written copies.  Leaf ⟺ **degree 1** ([[leaf-is-degree1-root-arbitrary]], root-independent),
  computed from `history.edges`.  The two failure modes stay SEPARABLE — *"is not in the input tree"* vs
  *"is an INTERNAL node … (degree N)"* — because the reference raises them from different functions
  (`loadLeafAnnotationsTSV` vs `validateLeafAnnotations`) and collapsing them would make the repaired
  guard unprovable.  ⛔ **MIRRORS the reference, so it is not a narrowing** — `validateLeafAnnotations`
  checks membership of `leafNodes`.  ⚠ If FBD sampled ancestors are ever un-refused (an SA is a
  legitimately DATED degree-2 observed-internal node) BOTH tiers need revisiting together.
- **★★ THE OTHER FINDING — the second dump artifact could not be flipped at all, and FIXING it (W8-7b)
  is the increment's larger half.**  W8-1 made `options_spec_data.json` round-trip LOSSLESSLY; ✔ measured,
  `PluginDescriptor` read **18 of 40** keys.  Flipping its authorship would have made the binary the
  source of truth for a registry whose type cannot HOLD more than half of it, truncating the EvolBrew
  surface (`parameters`, `operators`, `outputs`, `displayName`, `doc`, …) on the first regeneration.
- **⛔⛔ AND MY OWN FIRST CENSUS UNDERSTATED IT BY AN ORDER OF MAGNITUDE.**  It compared the key UNION of
  the two sides and reported *"22 dropped"*.  ✔ Measured PER ENTRY, the same build also **INVENTED 404
  keys** and dropped **394** — every `Option::None` serialized as `null` and every false `bool` as
  `false`, where the committed registry simply OMITS them.  **A union comparison cannot see either,
  because the key exists somewhere in the corpus.**  ⇒ ★ **compare registries ENTRY BY ENTRY, both
  directions** — the sibling gate in `options_spec.rs` had it right from the start, and this one was
  green over all **798** discrepancies.
- **SHIPPED (W8-7b): all 40 keys, `skip_serializing_if` throughout so ABSENT STAYS ABSENT**, and the
  registry is now whole-document deep-equal through the type.  ⚠ Six structured payloads are
  `serde_json::Value` deliberately: they have no native consumer, and `Value` is lossless BY
  CONSTRUCTION, where hand-modelling six nested shapes would reintroduce the very defect being repaired
  — a struct silently dropping a field nobody noticed.  ⇒ **W8-7 step (2) is UNBLOCKED**, which is the
  prerequisite for W8-4 emitting `web/public/registry.json` natively.
- **★★ A SECOND INSTRUMENT LESSON, and this one caught MY verification rather than the code: a Python
  cross-check said deep-equal where the Rust gate said 42 differ.**  `priority` is stored as an INTEGER
  and was typed `Option<f64>`, so it round-tripped `35` → `35.0` on every entry — but Python's
  `10 == 10.0` is `True` while `serde_json::Value`'s is `false`.  ⇒ **when two checks disagree, believe
  the one that distinguishes more.**  Now `Option<serde_json::Number>`, which preserves whichever form
  the dump emits.  ✔ The lossiness PRE-DATES this increment and no previous check could see it.
- **⚠ Carrying a key is NOT deriving behaviour from it**, and the census says so: four keys
  (`requiresLeafAnnotations`, `requiresBinaryTree`, `ingestGapsAsMissing`, `impliesTimeTreeMessage`)
  encode facts the native still reimplements by hand — each ✔ measured to agree cross-tier TODAY, each
  now a drift site.  Deriving them is W8-8's business, named rather than quietly absorbed.
- **✔ No dropped key is read from the descriptor anywhere under `rust/src/`** (measured by grepping each
  key's snake_case and JSON spellings; every non-zero hit was a generic English word matching an
  unrelated identifier).  Where the behaviour exists it is HAND-WRITTEN per flag — four rows, each
  verified: `requiresLeafAnnotations` (all three deme flags refuse on both tiers),
  `requiresBinaryTree` (`--masco` with a clean map is byte-identical cross-tier), `ingestGapsAsMissing`
  (one declarer, hardcoded), `impliesTimeTreeMessage` (native carries its own wording).  ⇒ **not a
  capability loss**, but [[hand-maintained-list-drift-class]] — the exact shape that produced W6.A-7's
  five default divergences in the sibling artifact one increment earlier.
- **⚠ PLAN CORRECTION: the row's both-directions JEST window is the wrong instrument.**
  `committed == serializableSpecs()` dies with TypeScript, so the durable half belongs in cargo — where
  it now is.  The ORDER is recorded in the row: options-spec first (ready, lossless), plugin-descriptors
  **only after the struct is widened**, `web/public/registry.json` last.
- **★ My own placeholder guard caught me:** the census requires every reason to be >8 chars, and my first
  pass used the bare class label `"ui-text"` for ten rows.  The fix was to write real reasons naming each
  field's CONSUMER — not to loosen the threshold, which is the move the guard exists to prevent.
- **GATES:** cargo **408**/0 (+7: 4 integration proven to bite — reverting the degree check fails exactly
  the one test while the non-vacuity and unknown-name cases correctly stay green — plus the 2-test census,
  which fails both ways) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · the 10
  sidecar-touching `native-cli` suites **286/286** · the 6 registry-consuming suites (manifest / launch /
  import / validate-composition / flag-surface / owner-caps) **84/84** · tier-1 **371/371 suites,
  3262/3262** · all three
  clippy seam-gates 0 · typecheck 0 · ★ **and the W10-5 refusal register fired on its own, as designed** —
  the 7 collapsed `die()` sites went STALE and the 2 new ones were UNDISPOSITIONED, so `STATED_COUNTS`
  moved 248→243 sites / 224→219 rows in a deliberate, visible edit.  ⛔ No engine source touched, so no
  wasm rebuild and no backstop.


### Rust-endgame Phase B, increment 12 — W8-1 + W8-1b: the spec had TEN keys and the struct read SIX (2026-11-29)
Plan §3 W8-1 / W8-1b, track **B-4**.
- **⛔ `OptionSpec` parsed SIX of the ten keys and silently DISCARDED four** — `manifestRole`, `group`,
  `mandatory`, `help`.  The discard is what mattered: **`manifestRole`** (binding 348 / non-binding 26 /
  tier-forcing 1) is the field deciding whether an option BINDS a run's identity — the checkpoint
  fingerprint, the manifest — and `group`/`help` are the entire user-facing surface.  A six-key struct
  could not be the source of truth W8-2 needs, because four tenths of the spec would not survive the trip.
  Now all ten, with a pinned order.
- **★ NEW PUBLIC SURFACE `evolmoves capabilities`.**  Before it there was NO way to ask the binary what it
  accepts: the only options/manifest entry points were `__parse-options` and `__build-manifest`, both
  `hide = true` harnesses that COERCE a supplied JSON rather than dump the spec.  ✔ Emits 375 `mcmc`
  entries with all ten keys, plus the 42-entry plugin registry (`PluginDescriptor` gained `Serialize`).
  ⚠ A `--command` matching nothing REFUSES naming the valid set — an empty array is indistinguishable
  from *"this subcommand takes no options"*, which a generator would consume silently.
- **⚠ A MEASURED CORRECTION TO THE GATE SHAPE: byte-identity is NOT available, and a byte gate could
  never pass.**  The committed JSON is generated from TypeScript object literals, so key order follows
  each literal — over 479 entries there are **7 distinct orders** (474 canonical; 3 put `default` before
  `group`, 2 move `choices`).  A fixed Rust struct cannot reproduce a per-entry order.  ⇒ the gate asserts
  SEMANTIC equality over all ten keys (what the row asks for), and the non-uniformity is itself pinned as
  a checked fact — with the instruction to ADD a byte gate rather than delete that test if it ever becomes
  uniform.  Proven to bite: dropping `group` on write fails naming the key per entry.
- **★★ W6.A-7 DISCHARGED — and WITHOUT the derivation W8-1b proposes.**  A cargo gate reads clap's OWN
  defaults through `CommandFactory` and compares them to `specs_for("mcmc")`, holding the two existing
  places in agreement by a CHECK rather than collapsing them into one.  That is the row's stated goal —
  *"structurally instead of adding a third place for the same fact"* — at a fraction of the cost.
- **⛔⛔ AND THE ROW'S COUNT IS WRONG: FIVE live divergences, not one.**  Besides `--snapshot-interval`
  (spec 1000, clap 0), FOUR phylodynamic priors defaulted to `std::f64::consts::LN_2` =
  **0.6931471805599453** in clap against the spec's string **`"0.693"`**: `--bdsir-r0-mean`,
  `--phydyn-r0-mean`, `--seir-phydyn-r0-mean`, `--epiinf-re-mean`.  ✔ TS reads the spec value at runtime
  (`tree-prior-registry.ts`: `r0PriorLogMean: num(opts.bdsirR0Mean)`), so **any `--bdsir`/`--phydyn` run
  that did not pass the flag scored a different prior on each tier** — both exit 0, both write plausible
  output, and no gate compared them.  All five fixed to match the reference.  Five further rows are
  REPRESENTATION only (`Infinity` vs `inf` for the same ±∞) and are DECLARED, not "fixed" by making one
  side lie about its spelling.
- **⚠ A hand-rolled `--help` scraper reported a SIXTH, `--partition-model`, which is a FALSE POSITIVE** —
  it picked up the NEXT flag's `[default: 1]`.  Clap's own API has no such failure mode.  ★ That is the
  argument for reading the API rather than the help TEXT, and it is why the shipped gate does.
- **⚠ W8-1b's DERIVATION is blocked on three keys clap cannot express, which splits the row.**
  ✔ Measured: `manifestRole`, `group` (11 UI headings; `args.rs` uses `help_heading` **zero** times) and
  the camelCase `key` have NO clap representation.  Deriving the JSON from clap means inventing
  attributes for them first — a larger task than the row's framing, and no longer needed for W6.A-7.
  ⇒ **W8-2 can proceed from the EXISTING JSON**; the authorship move is now an independent decision.
- **GATES:** cargo **401**/0 (+5) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved · the 11
  `native-cli-resume*` suites 43/43 (the `--snapshot-interval` default moved) · the full `native-cli`
  tier · 5 affected jest suites 44/44 · all three clippy seam-gates 0 · typecheck 0.

### Rust-endgame Phase B, increment 11 — W2-8: the GPU tier was REPORTING GREEN WITHOUT RUNNING (2026-11-28)
Plan §3 W2-8, track **B-7**.  ⛔⛔ **The row says the WGSL tier needs an ORACLE.  It understates the
problem: the tier was NOT RUNNING, and said PASS.**
- **✔ MEASURED: `npm run test:webgpu` invoked bare `node`, which has NO WebGPU adapter** — so **8 of its
  13 scripts printed `SKIP: no WebGPU adapter` and the `&&` chain still EXITED 0**, on a machine with
  two RTX 2080 Tis.  The silent-pass class, in the tier whose whole job is to catch GPU divergence.
- **SIX parity scripts ran in NEITHER working configuration** — present in `test:webgpu` (where they
  skipped) and absent from `scripts/test-gpu.sh` (the runner that supplies an adapter through the
  node-gpu/Dawn wrapper).  **And 2 of the 5 native `wgpu_*_parity` test files were listed NOWHERE.**
- **⛔⛔ ONE OF THE SIX WAS FAILING — a whole WGSL kernel non-functional on every adapter.**
  `run-dynfield-parity`: `max |abs diff| = 37.88` against its own `1e-3` tolerance, with
  `gpu=0.000000` on **all 120 trials**.  ★ ROOT CAUSE, and Dawn's diagnostic states the fix verbatim:
  the dynfield field-pruning pipeline binds **14 storage buffers**; `requestDevice` passed
  `requiredFeatures` but **no `requiredLimits`**; WebGPU's DEFAULT cap is **8**.  So
  `dynfield-mm-prune-pipeline` failed validation, every dispatch returned `0.0`, and the harness
  reported that silent zero as a numerical divergence.  ✔ FIXED — the host now requests
  `maxStorageBuffersPerShaderStage` **from `adapter.limits`, never a hardcoded value** (asking for more
  than advertised makes `requestDevice` REJECT, turning a working GPU into no GPU).  Now **3.7e-6**.
- **⚠ The native half had the same shape.**  A single `cargo test --test A --test B --test C` ABORTS at
  the first non-zero exit — and `wgpu_felsenstein_parity` / `wgpu_mixdom_parity` **PASS and then SIGSEGV
  in Dawn teardown**, which `test-gpu.sh`'s own header warns about for the Dawn scripts but not here.
  ⇒ the binaries after the first crasher never ran while the summary printed PASS: measured
  **`wgpu_*_parity (1 tests)`** where ten were intended.  Now ONE BINARY PER INVOCATION, judged by
  `test result: ok` rather than the exit code — the rule the file already applied to its other half.
- **TIER: 15 → 21 checks; wgpu 12 tests across 5 binaries; 0 failed, 0 skipped.**
- **★ `ts/webgpu` WAS IN NO GATE AT ALL** — excluded from typecheck, excluded from jest, absent from CI
  — and the typecheck exclusion's stated reason (*"validated separately via `npm run test:webgpu`"*)
  was the very command that skipped.  Now typechecked (and therefore in CI).  ⛔ It carried **4 real
  type errors, every one a `RandomNumberGenerator` passed where the BRANDED `ForkedRng` is required**:
  a shared master stream handed to an awaited consumer, which is *precisely* the interleaving hazard
  that brand exists to turn into a compile error.
- **⚠ Adding `ts/webgpu` pulled `ts/experiments` in through an IMPORT** (`exclude` governs ROOT
  discovery only), surfacing 2 more — one of them a now-unused `@ts-expect-error` that had never been
  evaluated because the file had never reached the typechecker.  Both fixed.
- **RECURRENCE GUARD:** `ts/__tests__/webgpu-runner-census.test.ts` (7 tier-1 tests) — every `run-*.ts`
  is wired or DECLARED not-a-check, every `wgpu_*.rs` is wired, the runner is per-binary, `test:webgpu`
  points at the real runner, and `ts/webgpu` is typechecked.  ⚠ It reads filenames and runner TEXT and
  imports nothing from `ts/webgpu` — the only way a CPU-only tier can hold a GPU-only tier accountable.
  ⚠ Its first run failed on its OWN comment (the regex forbidding `--test A --test B` matched the
  comment quoting that form) — the self-match that also bit the audit-order census; scoped to code lines.
- **★ And the W12-0 unit census caught the new test file the moment tier-1 ran** — a candidate suite
  with no row — then its `STATED_COUNTS` checked literals fired on the row addition (336 → 337,
  `tooling-or-io` 90 → 91).  Both guards working exactly as built, on an unplanned occasion.
- **⬜ STILL OPEN — the row's ACTUAL subject.**  18 of 21 scripts still take their oracle from the TS
  kernel, and the ~19 hardcoded `1e-3`/`1e-4` tolerances are still CHOSEN rather than
  `Bound::Derived`.  This increment made the tier RUN; re-pointing it at frozen Rust-side values is the
  remaining L.
- **GATES:** `npm run test:gpu` **21 PASS / 0 FAIL / 0 SKIP** (was 15 with 2 orphan binaries unrun) ·
  tier-1 **371/371 suites, 3262/3262** · typecheck 0 **now including `ts/webgpu`** · `golden verify`
  exit 0 `KNOWN DEFECT=3 OK=41` unmoved.

### Rust-endgame Phase B, increment 10 — W5-2: the flux state LUMPING, ported (2026-11-28)
Plan §3 W5-2, completing track **B-5**.  `rust/src/analysis/state_lumping.rs` — `topology_key` /
`alignment_key` / `state_key` + 3 gates.  ★ **W5-6's register names W5-2 in the blockers of 45 of the
114 stat suites** — nothing else in W5 is close — and ✔ **26 jest suites** import the key machinery
today.
- **WHAT LUMPING IS, since the name hides it:** a flux/DB gate cannot compare raw `History` objects —
  two histories differing only in internal-node NUMBERING, or in which equivalent branch carries a gap,
  are the SAME state for the stationary law.  The harness lumps each history to a canonical STRING and
  checks flux balance on the lumped chain.  `topology_key` is the unrooted leaf-BIPARTITION set (what
  makes it invariant to node numbering); `alignment_key` is the multi-leaf MATCH list, with
  **size-1 columns DROPPED** — that omission IS the lumping, since including them would make every
  insertion its own state and the flux counts would never accumulate.
- **★ THE PORT REPRODUCED THE TYPESCRIPT KEYS EXACTLY ON THE FIRST RUN**, whole-string, on `test.stk` —
  the cross-tier verification this row wanted, taken while TS still exists.  ⛔ Frozen as WHOLE KEYS
  rather than some weaker property, because after retirement these strings ARE the definition.
- **⛔ Chose the LIBRARY form over the row's "or expose it as a native subcommand/flag".**  The
  consumers are W5-5's Rust-side ports, so a CLI surface would be a hop in the wrong direction — the
  point is to REMOVE a TypeScript leg, not to give TypeScript a way to call Rust.
- **⚠ A FAITHFULNESS SUBTLETY THAT IS LOAD-BEARING ABOVE 9 NODES.**  The reference sorts STRINGIFIED
  node ids (JS default `Array.sort`), so the order is **LEXICOGRAPHIC**: `10` before `3`.  Sorting
  numerically "looks more correct" and would silently re-lump every state on any tree with ≥10 nodes.
  ⛔ **And the whole-key pin CANNOT see it** — ✔ MEASURED: switching to a numeric sort leaves that test
  GREEN, because `test.stk` has only single-digit ids where the two orders coincide.  Only the
  dedicated assertion catches it.  Same shape as O5's bit pins vs its symmetric `[0,0]` fixtures, and
  the reason both exist.
- **★★ AND THE WORK SURFACED A CORRECTION TO MY OWN W5-3 FIXTURE, shipped hours earlier.**  ✔ MEASURED:
  on the DEFAULT joint path, `parse_tree_and_msa` given a LEAVES-ONLY alignment **discards the input
  column structure entirely** — the 20 × 542 fixture becomes **10 447 one-node columns, with ZERO
  columns containing ≥2 leaves**.  The 528 distinct columns W5-3's gate asserts are a property of the
  FILE that the engine never sees.  ⛔ Column structure survives only when the INTERNAL-node rows are
  present (✔ `test.stk`: 9 columns, 7 with ≥2 leaves) — but those are written as `*`, which sets
  `extended_obs` and disqualifies GPU offload.  **The two requirements are in direct conflict**, and
  leaves-only is the side that keeps the fixture eligible.  ⇒ W5-3's gate now carries that scope
  correction AS A TEST rather than a comment, so the claim is checked prose: if ingest ever starts
  connecting leaf-only columns, it fails and the note must be rewritten rather than quietly go stale.
  ★ The fixture still delivers all four offload gates (10 447 ≥ 500 columns); what it does not deliver
  is a biologically structured 542-column alignment — the chain STARTS unaligned and realigns toward
  one, and a reader who inferred "the engine peels 528 distinct columns" would be wrong.
- **⚠ One more self-correction, caught by the gate I had just written:** a blanket `!file.contains('*')`
  assertion FAILED on the fixture, because the `#=GF NH` tree legitimately contains `*1`, `*2`, … —
  the NAMES `parse_newick` generates for unnamed internal nodes, not residues.  Scoped to SEQUENCE
  rows, which is what actually sets `extended_obs`.
- **GATES:** cargo **396**/0 (+4) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved · all three
  clippy seam-gates 0 · typecheck 0.  ⛔ No engine source touched — one new analysis module plus test
  edits ⇒ no wasm rebuild, no backstop.

### Rust-endgame Phase B, increment 9 — W5-3: the large fixture, and why the repo had none (2026-11-27)
Plan §3 W5-3, track **B-5**.  Three content-addressed files under `rust/tests/golden/inputs/` +
`rust/tests/large_fixture.rs` (3 tests).
- **⛔⛔ THE ROW SAID "PROMOTE + SANITISE, NOT AUTHOR" — and that rests on a sequence count that counts
  PLACEHOLDER ROWS.**  §4.4 promotes `syfa-0.before.fasta` as *"22 × 913 … at 22 rows it satisfies BOTH
  dimensions"*.  ✔ MEASURED: **10 of those 22 rows are internal-node rows whose residues are entirely
  `*`** (`A12`..`A21`, ZERO amino acids).  It has **12 sequences**.  And it is not an outlier — every
  `syfa-*` is 22 rows / 12 sequences, every `globins-*` is 18 rows / 10.  ⇒ it clears the GPU dimension
  (913 columns) but **cannot serve W6.A-16**, whose divergence appears only above `fullThreshold = 16`
  SEQUENCES.  **No fixture in the repo satisfied both dimensions**, so the promote-and-sanitise plan was
  not available.
- **⛔ AND A HISTORY WRITTEN BY THIS PROJECT'S OWN WRITER CANNOT BE A GPU FIXTURE.**  The offload gate
  requires an IDENTITY obs table; `history_to_stockholm` renders every internal node as the `*`
  placeholder; and `*` sets `extended_obs`.  ✔ MEASURED with **W2-1's `--dump-engine-config`** (an
  instrument that existed for exactly this kind of question): the full simulated history reports
  `extended_obs: true`, the same file with internal rows removed reports `false`.  ⇒ the fixture is
  **leaves-only**, and the engine builds the internal sequences itself.
- **★ RESOLUTION — GENERATED, not promoted, which is W5-1's second payoff.**  `evolmoves simulate` at
  seed 2026 over a 20-leaf balanced tree under LG08 with `insrate` 0.00996 / `delrate` 0.01 (chosen so
  the TKF92 equilibrium length is ~500: `(λ/(μ−λ))/(1−r)` = 498).  ★ Strictly better provenance than a
  promoted blob — the `#=GF sim.*` lines mean the fixture can be regenerated FROM ITSELF, which is the
  property W3.C's 33 committed fixtures lack.
- **MEASURED properties:** 20 sequences × 542 columns, **528 distinct** columns, 393 gaps, residue set
  `-acdefghiklmnpqrstvwy` — no `*`, no IUPAC.  All four offload gates (≥500 cols, single-class, identity
  obs table, ≥4 taxa) + both dimensions (≥500 cols AND ≥17 sequences) + not-tiled (≥400 distinct, ≥50
  gaps).
- **A COMPANION UNALIGNED FASTA** (same 20 taxa, gaps stripped) serves W6.A-16's TREELESS requirement,
  ⚠ with a gate asserting the two files carry the **SAME taxa** — otherwise the two dimensions drift
  apart into two unrelated fixtures and the "one fixture serves both" property is lost silently.
- **★ Each assertion is a PRECONDITION OF A GATE ELSEWHERE, which is why they are asserted directly
  rather than trusted.**  The not-tiled requirement is the sharpest: a tiled fixture clears the
  500-column gate while making every GPU lane identical, so a per-column indexing bug in the batched
  dispatch would be INVISIBLE — T-3's hazard reappearing inside the instrument built to escape it.
  ✔ Proven to bite: injecting one `*` fails the identity-obs assertion by name.
- **⚠ Cost MEASURED rather than feared:** the row budgets this for an `#[ignore]`d tranche ("no longer a
  0.1 s cell").  One iteration on the fixture is **0.077 s**.  ⚠ Worth knowing why: leaves-only input
  makes the engine build internal sequences, and the initial MSA balloons 542 → 10 447 columns — large,
  but cheap at this scale.  That ballooning is a property of leaves-only input, not of this fixture.
- **GATES:** cargo **392**/0 (+3) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved (the three new
  `inputs/` directories do not orphan) · all three clippy seam-gates 0 · typecheck 0.  ⛔ No engine
  source touched — three data files plus one integration test ⇒ no wasm rebuild, no backstop.

### Rust-endgame Phase B, increment 8 — W5-1: `evolmoves simulate`, and a panic behind a CLI flag (2026-11-27)
Plan §3 W5-1, the head of track **B-5**.  A deterministic seeded GENERATOR of TKF92 histories:
`commands/simulate.rs` + `rust/tests/simulate_cli.rs` (5 tests).  Pays three ways — it generates W5-3's
large-alignment fixture, it gives the library-only simulator a SURFACE, and it is the provenanced
generator **W3.C's 33 fixtures lack** (today they are committed files whose provenance is "someone made
this once").
- **⛔ IT IS A NATIVE-ONLY ADDITION, NOT A PORT, and that had to be established first.** The TS CLI has
  **no `simulate` subcommand** — only `calibrate-weights --simulate`, which simulates fixtures internally
  and never writes them out.  ⇒ there is no cross-tier oracle and **self-consistency IS the contract**.
  Said out loud in the module header because every sibling subcommand in this binary IS a port, so a
  reader will assume this one is too and go looking for a TS comparison that cannot exist.
- **The gate is the plan's**: same seed ⇒ byte-identical twice; different seeds ⇒ differ.  ⚠ Plus a
  NON-VACUITY floor on the row count — a generator emitting an empty or header-only Stockholm satisfies
  both halves of that gate perfectly.
- **★ Provenance travels WITH the fixture** (`#=GF sim.seed / sim.lambda / sim.mu / sim.r / sim.newick`),
  because a generated file whose seed lives only in somebody's shell history is exactly as unprovenanced
  as the committed blobs this subcommand exists to replace.
- **⚠⚠ TWO MEASURED BEHAVIOURS PINNED BECAUSE BOTH MISLEAD.**
  **(1) `--max-seq-length` is a REJECTION SAMPLER over the WHOLE history, not a truncation.**
  `simulate_history_capped` redraws every node until all fit, so a cap BELOW the model's equilibrium
  length does not give sequences "up to" the cap — it gives whatever extreme short-tail draw satisfies
  it.  ✔ MEASURED on the modelless protein defaults: uncapped leaves ~23 residues, **cap 12 ⇒ length 2**.
  A fixture generated on the natural reading would be silently degenerate.  Now in the help text, the
  module doc AND a gate that fails if the semantics ever become truncation.
  **(2) Exhausting the 1000-redraw budget PANICKED — exit 101 with a backtrace note.**  ✔ MEASURED
  reachable, which took constructing a high-indel model (λ=0.9, μ=0.95) on long branches at cap 1; the
  shipped defaults keep sequences short enough that three earlier attempts all exited 0.  A raw panic
  behind a CLI flag is the shape this binary's own discipline refuses — *an exit code cannot say WHICH
  guard fired*.  Now a named refusal (exit 1) naming the flag and explaining why a small cap fails.
- **★ `catch_unwind`, NOT a re-implemented loop** — the rejection logic stays single-sourced in the
  library and only its PRESENTATION changes.  ⚠ And the default **panic hook is silenced around it**:
  catching the unwind alone still leaves a `panicked at …` line on stderr, which a reader (or a grep)
  diagnoses as a crash.  ✔ Proven to bite — restoring the hook fails the gate by name.
- **⚠ A docs defect caught by reading the output:** inserting the clap variant immediately before
  `ScoreMsa {` put it AFTER `ScoreMsa`'s doc comment, so `score-msa`'s description silently became
  `simulate`'s and `score-msa` lost its own.  `--help` is the symptom; the lesson is that a doc comment
  binds to the NEXT item, so inserting "just before X" steals X's docs.
- **★★ AND IT FOUND A REAL GAP IN W10-5's REFUSAL REGISTER — recorded as plan row W10-5b, not fixed
  here.**  ✔ MEASURED: the register's population is the **`die()` idiom — 249 sites** — but there are
  **94 `eprintln!(...); exit(1)` refusals** in `bin/evolmoves/commands/` (`init` 18,
  `posterior-predictive` 12, `calibrate-weights` 12, `consensus-tree` 11, `simulate` 10,
  `consensus-alignment` 10, `model-finder` 9, `score-msa` 7) that it cannot see.  ⛔ Not cosmetic: that
  set contains at least one DECLARED CAPABILITY NARROWING — `init`'s *"codon/multi-char-alphabet init is
  DEFERRED-BY-NAME in the native port"* — which is exactly the class **D-C** and the register exist to
  track, and ✔ it is ABSENT (grep: 0 hits).  ⇒ *"no undispositioned refusal"* currently holds for ~73% of
  the refusal surface.  ⚠ NOT fixed as a rider: widening an extractor is a behaviour change for every
  existing row (T-15) and needs its own re-measurement.
- **GATES:** cargo **389**/0 (+5) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved ·
  `native-cli-flag-surface` 21/21 (a new subcommand must not disturb the `mcmc` surface probe) ·
  `refusal-register` 5/5 · all three clippy seam-gates 0 · typecheck 0.  ⛔ No engine source touched — a
  new `[[bin]]` subcommand plus one integration-test file ⇒ no wasm rebuild and no backstop owed.

### Rust-endgame Phase B, increment 7 — W11-1/O5: the Audit fold order, re-sized XL → S-M (2026-11-27)
Plan `doc/plans/rust-endgame.md` §3 W11-1, track **B-6b** — the re-baseline window.  ★ **It needed no
re-baseline.**  `rust/src/numerics/audit_order.rs` (module doc = the normative statement; 6 gates).
- **⛔⛔ THE ROW'S CENTRAL PREMISE IS FALSE ON THIS TREE, and that is the headline.**  It says O5
  *"changes-numerics BY DEFINITION (fixes the order) ⇒ re-baseline every audit/golden fixture"* and
  enumerates an ACCEPTED COST: cross-tier re-baseline, `build:wasm`, a 95-minute certifying backstop,
  re-minting 9 cells, re-verifying the kernel family.  ✔ MEASURED: **all four named properties already
  hold in Audit** and there is NO non-canonical order on the Audit likelihood path ⇒ **deleting TS moves
  no bit** ⇒ none of that cost is owed.  ⚠ The wording predates O2c/O3c: it was written when it was
  UNKNOWN whether the throughput reorderings would leak into Audit.  They did not — all 5
  `dot_fast_reassoc` sites are `if throughput`, and that function holds the crate's ONLY `mul_add`.
- **⚠ A CORRECTION TO THE ROW'S OWN WORDING: Audit is NOT "no reassociation".**  `matexp.rs` selects
  `detgemm` precisely WHEN `is_reproducible()` — i.e. **in Audit** — and that is a `wide::f64x4` lane
  kernel with a deliberately non-sequential (but FIXED) horizontal tree.  **The polarity is inverted from
  every other gate: Audit = SIMD, Throughput = nalgebra BLAS.**  The property is *a FIXED, explicitly
  written order*, and calling it "no reassociation" makes `detgemm` read as a violation of the tier it
  defines.
- **⚠ A SECOND CORRECTION, in the plan's FAVOUR:** the row says the native⇔wasm hash *"CANNOT see a
  source-level reassociation"* and concludes TS is the only instrument.  True of that hash — but the **7
  `mcmc` golden cells are cargo-side and DO detect a fold-order change** (measured discriminating 4/4 on
  the trajectory digest, 2/4 on `trace.tsv`), and `rebaseline-guard` fires above 2 moved cells.  A
  successor instrument already existed; it is narrower than the 1019 jest cases, not absent.
- **WHAT ACTUALLY DIES WITH TS IS THE DEFINITION, not a bit.**  The order is specified BY REFERENCE in
  **82 order comments** (*"Match `ts/mathutil.ts:41-45`"*, *"`ts/run-analysis.ts` pushes
  `exponentialBranchLength` at :1220"*), and what ENFORCED it was the jest tier being deleted with its
  subject.  ⇒ the deliverable is the order written down SELF-STANDINGLY (N1-N6) plus gates that hold it
  without TypeScript.
- **★★ THE BIT PINS, and the measurement that justifies them.**  `log_sum_exp`/`log_add_exp` frozen as
  IEEE-754 hex (8 + 6 cases) **transcribed from TS while TS still exists** — the one part of O5 genuinely
  blocked on the reference being present.  ⛔ The pre-existing `math.rs` tests were MEASURED unable to
  see a fold-order change: reversing the accumulation moves `ordered_spread` by **ONE ULP** (`…cb` vs
  `…cc`) and `log_sum_exp_basic` **stays green** — its fixtures are symmetric (`[0,0]`, `[1000,1000]`),
  where order cannot reach them, and its tolerance is ~45 bits of slack.  A seventh instance of *a
  fixture that cannot express the defect*.
- **★ Plus an ORDER-SENSITIVITY gate**: reversing the input MUST move a bit.  Without it a future tidy
  could sort the input "for numerical niceness", keep every pin green on the symmetric cases, and
  silently re-baseline every chain.
- **FMA-absence is now a CHECKED PRECONDITION** (`cfg!(target_feature = "fma")`), not a provenance
  field.  ⛔ Before this `fma_enabled` was read at exactly ONE place — inside `differing_fields` — and
  `golden_mcmc.rs` explicitly pins that a provenance mismatch must NOT change a verdict, so a
  `RUSTFLAGS=-Ctarget-feature=+fma` build was reported as a candidate cause and nothing more.
- **★ A `neighbours_of` CANONICALISATION CENSUS — 14 consumers, 8 sort, 6 DECLARED order-free** with a
  per-site reason (set-valued result / singleton-by-guard / unique-under-degree-3).  Prompted by the one
  site that was NEITHER (`CarriedClvScorer::new`), on the carried-CLV attach path that produces `log_hr`;
  sorted, and ✔ MEASURED byte-neutral over 8 configs with `golden verify` unmoved — so it bought
  consistency, not a behaviour change.
- **⚠⚠ THAT GATE TOOK TWO CORRECTIONS, BOTH FOUND BY PERTURBING IT — it was green against the exact
  defect it was written for.**  (1) Keyed on FILE, so declaring ONE site silently exempted every other
  site in the same file — and the row's own prose claimed the opposite.  (2) A 22-line sort window let an
  UNRELATED `tp_nodes.sort_unstable()` downstream vouch for an unsorted binding.  Now keyed on
  **(file, CALL-LINE NEEDLE)** and on the **BINDING NAME**, skips comment lines (prose must not satisfy a
  gate about code), and names the perturbed site exactly.  ★ *Write the perturbation before believing the
  gate.*
- **⚠ A MEASURED DIVERGENCE, DECLARED NOT FIXED:** TS `Math.max(...)` **propagates** NaN; the port's
  `if x > max` scan **skips** it (`NaN > −∞` is false), so an ALL-NaN input gives `−∞` natively and NaN in
  the reference.  The mixed case agrees.  Scope: a FAITHFULNESS question, not an ORDER one — but recorded
  because `−∞` is a silently-plausible log-probability where NaN is loud, i.e. the port is the worse tier.
- **⬜ TAILS, named:** the 82 TS-referential order comments still cite `ts/…` — the spec now exists for
  them to point AT, but repointing is a bulk edit belonging with the retirement (W10); and
  `fsa/amap.rs:99-101,162-170` (warm-start only, off the Audit target path) is the crate's last
  uncanonicalised float-over-hash-map sum.
- **GATES:** cargo **384**/0 (+6) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved · all three
  clippy seam-gates 0.  ⛔ No engine source touched beyond the two-element sort already measured: the
  increment is one `#[cfg(test)]` module + its registration, so **no wasm rebuild and no backstop are
  owed** — stated as a consequence of the change surface, not as a skipped step.

### Rust-endgame Phase B, increment 6 — W6.A-9 (T0.1/#101): the trait prior's POSITION in the fold (2026-11-27)
Plan `doc/plans/rust-endgame.md` §3 W6.A-9, track B-6 — the **second and last** float-mover RULE 1 pulled
into Phase B, and it CLOSES B-6.  The §A5 trait prior was folded in the WRONG PLACE in `log_prior_full`
and omitted entirely from 88 accept arms and from `apply_score_accept`.
- **★ The position is MEASURED off the reference, not inferred.**  `ts/run-analysis.ts` pushes
  `exponentialBranchLength` at **:1220** and `traitCTMC` at **:1240**, so TS's flat left-fold `sumPrior` is
  `(E + owner + bl) + T`, with the dated terms (:1388+) after both.  The engine folded `T` BEFORE `bl`.
- **⚠ WHY A CANCELLING TERM STILL MATTERS — the Class-E pattern, fourth instance.** `trait_prior` is
  history-INDEPENDENT, so it cancels ANALYTICALLY in `new − cur`.  It does not cancel in f64: a shared
  addend changes the fold SEED and `(a+T) − (b+T) ≠ a − b`.  `apply_score_accept` already RECEIVED
  `trait_ref` and used it ONLY for `engine_likelihood` — while the `owner_prior` comment just below argues that
  `owner_prior`, a term constant across the very same move, MUST be included for exactly this reason.
- **SHIPPED AS ONE DERIVATION, NOT 94 EDITS:** `full_prior_from_param` gained a `trait_c` parameter folded
  after `bl` and before the dated terms, and that is now the ONLY place the CLI fold order is written.
  ★ The **78 inline Mode-2 folds** that spelled its body by hand (`mode2_log_prior_onto(param_prior_const +
  log_bl_prior(…), …)`) are ROUTED THROUGH it — the same float ops in the same order ⇒ bit-neutral — which
  removes the second place the order had to be kept in step, and the place `trait_c` would have been added
  twice.  ⚠ **PLAN CORRECTION: the seed path is 78 sites across THREE files** — 72 in `state.rs` plus **6 the
  row never mentioned**, in DATED HELPERS (`timetree/densities.rs` 2, `topology/moves.rs` 4).  ⚠⚠ **And a
  CORRECTION TO MY OWN CORRECTION, caught by this increment's review: I first wrote 79/73.**  A bare
  `grep -c` over the parent returns 73 — but **one of those hits is inside a COMMENT**.  ✔ The code count
  is 72, cross-checked independently: non-comment `full_prior_from_param(` in `state.rs` goes **90 → 162,
  i.e. +72 exactly**.  ⛔ A count offered AS a measured correction has to be measured itself; `grep -c` on
  a pattern that also appears in prose is not a measurement.
- **⛔⛔ PLAN CORRECTION — the row's "DOUBLE-COUNT hazard in the 6 trait arms" UNDERSTATES it, and the
  mechanical fix is a NATS-LEVEL REGRESSION.**  In those arms `trait_prior(tm)` is **the moving quantity**:
  it is evaluated TWICE, straddling the mutation of `tm`, and that re-evaluation IS the trait prior delta.
  Substituting the loop-invariant `trait_c` — the edit the other 88 arms correctly take — **silently zeroes
  the delta**.  Caught by reading the arm before trusting the uniform rewrite; the arms keep
  `trait_prior(tm)`, moved into the `trait_c` SLOT so only its POSITION changes.
- **THE GATE CLOSES A DEFERRAL §A5'S OWN HEADER DECLARED.**  That gate runs base TKF92 with trait as the
  SOLE param-prior family — and with one family a fold has no ORDER to get wrong, so it was structurally
  unable to see this.  Its header said so (*"co-active-family prior-fold … DEFERRED-BY-NAME"*), which is
  this repo's standard tell for an untested property.  NEW **§A5e** (6 tests): trait × `bl-prior` and
  trait × `indel+bl`, 3 fixtures, all **0.00e+0**.
- **★★ PROVEN TO BITE, BOTH HALVES — AND THE TWO COMPOSITIONS ARE NOT REDUNDANT.**  OMISSION
  (`apply_score_accept` drops `trait_c`): **6 of 6 fail**.  ORDER (trait before bl): **only the 3 `indel+bl`
  cases fail**; all three `bl-prior` cases stay at 0.00e+0.  ⇒ **f64 `+` is COMMUTATIVE, so a two-term fold
  `(bl, T)` cannot distinguish ANY ordering — only ASSOCIATIVITY fails, so catching a mis-ORDERED term needs
  a THIRD term to change the GROUPING.**  A two-family gate can prove a term is PRESENT but never that it is
  in the right PLACE.  ✔ Both perturbations reproduce the Tranche-0 audit's independently measured
  **3.553e-15**, which is what ties the gate to the defect it was written for.
- **⚠ Non-vacuity is asserted, not assumed:** each case re-runs the identical chain with the second family
  switched OFF and requires the traces to DIFFER (90-119 of 120 rows do).  The defect lives in the fold
  SEED, so a dormant second family would degenerate §A5e into a copy of §A5 — green against the bug.
- **BYTE-NEUTRAL for every non-trait run, MEASURED:** `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
  **unmoved**; a pre-vs-post native A/B over **12 configs** (base / bl / indel / indel+bl / gtr / gamma4 /
  invariable / gtr+gamma+bl / cat / raser / time-tree / time-tree+yule) byte-identical on `-o` **AND** the
  full `--trace --thinning 1`.  ⛔ No trait model ⇒ `trait_c == 0.0` ⇒ `p + 0.0 == p` bit-exactly, so the
  neutrality is STRUCTURAL, not a property of the configs that happened to be sampled.
- ⚠ **Trait × `--time-tree` is CLI-REFUSED** (`commands/mcmc.rs:2006`), so the 6 dated-helper sites are
  correct-by-construction but UNREACHABLE from the CLI today — fixed anyway, and said out loud rather than
  presented as covered.
- **★★ THE ADVERSARIAL REVIEW FOUND A SECOND, INDEPENDENT SITE CLASS — and the record's reason for skipping
  it was the very claim this increment refutes.**  The reattach family folds a prior into each trial weight
  (`reattach_weight`: `w = (lh − af) + prior + lift − mid − q`).  The K>1 movers carry `trait_prior` there;
  the FOUR K=1 movers — **pruneGraft / nni / SPRA / slideNode** — did not, on the recorded grounds that
  *"the K=1 moves cancel it exactly, so only this K-try MTM needs it"*.  ⛔ **FALSE.** The non-cancellation
  is NOT a property of the K-trial `logSumExp`: the prior sits **MID-fold**, with three addends after it, so
  even a K=1 two-state ratio moves.  ✔ MEASURED, 200 000 randomised f64 trials in that exact six-term shape:
  **42.3% differ, worst |Δ| 9.1e-13.**  All four now fold it.  ★ The comment above each site already stated
  the principle *for `owner_prior`* — the same shape as `apply_score_accept`, where the argument for one
  constant term sat four lines from the omission of another.
- **NEW GATE §A5f** (6 tests, trait × pruneGraft/nni): the §A5e sibling for that site class — disjoint,
  since §A5e runs only treeScale+branchSlide and never reaches a reattach weight.  ⚠ **It needs NO second
  prior family**: with base TKF92 the weight prior's `engine_prior` term is exactly 0.0, so `prior = 0.0 + T`
  and T still fails to cancel because of its POSITION.
- **⚠ ITS DETECTION RATE IS STATED, NOT ASSUMED — 3 of 6, not 6 of 6.**  Reverting the fix turns 3 cells red
  (1.42e-14 / 2.84e-14); the other three read 0.00e+0 **with the bug present**, because the residual is
  value-dependent.  Raising the mover weight 1 → 6 (10 → **71** proposals/cell) moved detection 2/6 → 3/6.
  ⇒ read a green §A5f as *"no cell detected a difference"*, not *"every cell proved agreement"*.
- **★ And §A5f's own non-vacuity assertion caught a vacuous cell on its first run:** `nni × 4-taxon DNA`
  reported `71/0` — zero accepts, because that fixture has a DEGREE-2 ROOT ⇒ `2(n−3) = 0` interchanges ⇒
  every proposal takes the empty-set reject path.  Its `0.00e+0` carried no information about the weight
  prior.  **DECLARED as a structural zero** (asserting `accepted == 0`, and that the reject path stays in rng
  LOCKSTEP) rather than kept as fake evidence or silently skipped.
- **⛔ THE REVIEW ALSO FOUND THAT MY OWN BYTE-NEUTRALITY JUSTIFICATION WAS FALSE AS WRITTEN.**  I wrote
  *"`p + 0.0 == p` bit-exactly for every finite `p`"* — ✔ MEASURED FALSE: **`-0.0` is finite and is the one
  finite counterexample** (`(-0.0) + (+0.0) == +0.0`, different bits).  The claim HOLDS, but for a reason
  that lives in a DIFFERENT FILE and was recorded nowhere: the addend immediately left of `trait_c` is always
  `log_bl_prior(...)`, whose `None` path returns a literal `+0.0` and whose accumulator is `+0.0`-seeded, so
  it can never return `-0.0` — and a sum is `-0.0` only when BOTH addends are.  ⇒ now PINNED by
  `log_bl_prior_never_returns_negative_zero` (proven to bite: seeding that accumulator `-0.0` fails it by
  name).  ⛔ Not pedantry: `log_prior_full` escapes into `logPriors[]` and Rust prints `-0.0` as `-0`, so a
  sign-of-zero flip is an observable byte difference.
- **⚠ AND A CORRECTION TO MY OWN PLAN CORRECTION: the seed path is 78 sites, not 79** (72 in `state.rs`, not
  73).  A bare `grep -c` returns 73 — **one hit is inside a COMMENT**.  Cross-checked: non-comment
  `full_prior_from_param(` in `state.rs` goes **90 → 162 = +72 exactly**.  ⛔ A count offered AS a measured
  correction has to be measured itself.
- **⚠ Three further prose defects the review caught and this increment fixed:** the plan row's line numbers
  were ALL stale (`state.rs:2751`/`:2773` were bare `}`; the trait arms were at 5218+, not 5135; the
  `log_prior_full` fold at 1522, not 1513) ⇒ replaced by NAMES per the increment-9 rule; a *"four lines
  below"* locator that was three; and the headline tier figure, which I had bumped to **1025/1025 while the
  backstop had not run** — reverted to *"1019 MEASURED + 6 PENDING"*, because `X/Y` in this file means
  passed/total MEASURED, not arithmetic.
- **★★ AND THE COMPLETENESS CRITIC FOUND THE CLASS THE FIX ITSELF CREATES — re-measuring AFTER the
  remediation, which is the one thing the lenses structurally could not do.**  §A5f is a **ONE-family**
  gate, so it reproduces exactly the blindness §A5 had and W6.A-9 exists to fix: with no owner and no
  bl-prior the weight prior is `0.0 + (T + 0.0)` — one non-zero term, **no grouping to get wrong** — and
  the header SOLD that as an advantage (*"needs NO second prior family"*).  True for the omission half;
  blind to the POSITION half.  ⚠ The four sites fold `E(bl folded IN) + (T + O)` where the canonical
  accept-path order is `E(no bl) + O + bl + T`: ✔ MEASURED **8.5%** of randomised f64 trials differ, worst
  **4.55e-13**.  ⛔ NOT a regression — the ordering is PRE-EXISTING and `reattach_mtm_move` already carried
  a DEFERRED-BY-NAME note for it; the four K=1 sites are now shape-IDENTICAL to their two K>1 siblings.
  ⇒ the note is PROPAGATED to all four (re-ordering would re-baseline all six at once — its own decision,
  not a side effect of adding a term), and the gate that would see it is opened as plan row **W6.A-9b /
  §A5g**.
- **⛔ The critic also caught a DECLARED EXEMPTION resting on FALSE arithmetic — which I had introduced.**
  §A5f's structural-zero note said *"a DEGREE-2 ROOT, so `enumerateNNIMoves` yields 2(n−3) = 0
  interchanges"*.  **`2(n−3)` is 2 at n=4, not 0**, and it matches NONE of the three fixtures.  ✔ The
  measured counts are **0 / 4 / 8**; the real rule is the both-endpoints-degree-≥3 filter, and
  `gappedDna` is `((A,B)P,(C,D)Q)R` whose degree-2 root disqualifies both of its internal edges.  The
  CONCLUSION survives, the DERIVATION did not — and a declared exemption resting on a wrong reason is
  worse than no exemption.  Replaced by the mechanism + the measured counts (no formula: the count is a
  property of each fixture's SHAPE, not of n), and the predicate is now an explicit per-case SET rather
  than `name.includes('DNA')`, which would have granted the exemption to any future DNA fixture.
- **⚠ Two further scope corrections from the critic:** the `-0.0` argument covers only the TWO sites where
  `trait_c` is the RIGHT addend — at the four weight priors it is the LEFT one, and `owner_prior_const`
  CAN be `-0.0` in principle (`log_dirichlet_density` seeds `-log_b`, `-0.0` for a uniform Dirichlet);
  traced, it does not bite, and the doc is now SCOPED instead of universal.  And §A5f reaches **two of the
  four** functions it fixed (SPRA and slideNode are not run) — now DECLARED in its header rather than left
  for a reader to infer from the title.
- **GATES:** cargo · `golden verify` exit 0 unmoved · §A5e + §A5f at 0.00e+0 · all three clippy
  seam-gates 0 · typecheck 0 · **tier-1 370/370 suites, 3255/3255 tests** (identical to the
  pre-increment baseline) · **the full `native-cli` tier 73/73 suites, 759/759 tests** — ⚠ named by the
  critic as the one tier that matters here: **no golden cell and no cargo test enters ANY of the four
  weight-prior functions**, because all six K=1 move weights default to `0.0`, so `native-cli` is their
  ENTIRE gate surface and the first GATES list omitted it · **wasm REBUILT (both targets)** — the engine moved and TS reaches it over
  wasm, so the §A5e/§A5f evidence is only obtainable with a current build ([[wasm-rebuild-target-nodejs]],
  a three-incident class here) · ★ **the FULL `engine-logsub-parity` backstop re-run as the CERTIFYING
  measurement — 1031/1031, every `maxHRΔ` exactly `0.00e+0`** (1019 + 6 §A5e + 6 §A5f).  ⇒ the two tiers
  moved together, which is the property a shared-form change has to prove: had only Rust been edited,
  those 1019 pre-existing cases are exactly what would have gone red.

### Rust-endgame Phase B, increment 5 — W6.A-13 (#198): the κ-slide HR in logit space (2026-11-27)
Plan §3 W6.A-13, track **B-6** — the first of the two float-movers, which by RULE 1 must land BEFORE the
tranches they would re-baseline.
- **⚠ PLAN/TASK CORRECTION — the mechanism is NOT cancellation.**  Both the row and task #198 frame this
  as *"`log(1−κ)` via `log1p(−κ)` is a cancelling form"*.  ⛔ `1 − κ` is **EXACT** for `κ ≥ ½` by
  **Sterbenz's lemma**, so no `log1p(−κ)` is called for.  The real defect is **REPRESENTABILITY IN κ
  ITSELF**: the f64 spacing just below 1 is `2⁻⁵³ ≈ 1.1e-16`, so a κ near 1 carries only as many
  significant digits of `1 − κ` as that spacing allows — and NONE once `1 − κ < 1.1e-16`.  ⇒ the cure is
  not a stabler subtraction but **never materialising `1 − κ` at all**.
- **★ SHIPPED: the HR in LOGIT space.**  With `t = logit(κ)`, `log κ = −softplus(−t)` and
  `log(1−κ) = −softplus(t)`, so `log[κ'(1−κ')/(κ(1−κ))]` telescopes to
  `(softplus(t)+softplus(−t)) − (softplus(t′)+softplus(−t′))` — exact, branch-free in κ, **no threshold
  and no fitted constant**: the `\secref{logspace}` #193/#196 shape, where the cure is algebraic rather
  than a tolerance.  Single-sourced per tier (`numerics::math::kappa_logit_slide_log_hr` /
  `mathutil.kappaLogitSlideLogHR`) and applied at **all FOUR matched sites** — 2 Rust
  (`engine/target.rs` base, `engine/state.rs` mixdom) and 2 TS (`indel-rates.ts`, `mixdom-train.ts`).
- **✔ MEASURED against 60-digit mpmath at the production σ = 0.3** (shipped → new, relative):
  κ = 0.909 (the model default λ/μ) 6.5e-15 → 1.1e-16 · 0.999 **2.4e-13** → 7.5e-16 · 1−1e-6 1.5e-10 →
  1.4e-15 · 1−1e-9 4.3e-07 → 6.8e-15 · 1−1e-12 **2.8e-04** → 2.5e-14 — and at κ = 1−1e-15 the shipped
  form fails OUTRIGHT (non-finite).  The support is all of (0,1): the clap default is
  `--indel-kappa-max 1.0`, so κ → 1⁻ needs no special configuration.
- **★★ AND THE BLAST RADIUS IS ZERO, MEASURED rather than hoped.**  4 configs × 200 iterations **with
  the κ move firing and accepting** (5/7 accepted, 65–74 distinct logL) are byte-identical pre-vs-post,
  because a ~2e-7 HR shift flips an accept only with probability ~2e-7 per proposal.  ⇒ it stays a
  float-mover in PRINCIPLE (its pre-freeze sequencing stands) while re-baselining **nothing** today.
- **⚠ THE FIRST HIGH-κ CELL WAS VACUOUS, AND THE ACCEPTANCE TABLE CAUGHT IT — the THIRD instance this
  session.**  `indelKappaSlide` had **no row at all**: `--weight-indel-rate`/`-r` dominate the selection,
  so a nonzero κ weight was never actually selected.  Forcing
  `--weight-indel-kappa 1 --weight-indel-rate 0 --weight-indel-r 0` is what made the cell real.
  ★ **A weight that is nonzero is not a move that ran**, and the tell is an ABSENT row, not a `0 / 0`
  one — recorded in agent memory as [[check-the-move-actually-fired]].
- **GATES:** cargo **376** (+3 — a BIT-IDENTITY pin against 9 TS-dumped values at 17 significant figures,
  since a drift here is a different chain for every `--sample-indel` run and not a rounding detail; an
  exact-zero identity-proposal pin; and a comparison against the shipped EXPRESSION, so the test states
  the DEFECT rather than a number somebody would re-baseline) · `golden verify` exit 0 `KNOWN DEFECT=3
  OK=41` unmoved · tier-1 **370/370, 3255/3255** · the 13 indel-touching `native-cli` suites **129/129** ·
  clippy 0 · typecheck 0 · wasm rebuilt (both tiers moved together) · ★ **and the FULL
  `engine-logsub-parity` backstop re-run as the certifying measurement — 1019/1019 in 93.6 min, every
  `maxHRΔ` exactly `0.00e+0`.**  ⇒ the two tiers moved together, which is the property a shared-form
  reformulation has to prove: had only Rust been edited, these 1019 cases are exactly what would have
  gone red.

### Rust-endgame Phase B, increment 4 — W2-6: the export census, and what W2-2 does NOT cover (2026-11-27)
Plan §3 W2-6, completing track **B-1**.  `rust/tests/wasm_export_census.rs` — 134 rows + 3 tests.
- **✔ ALL FIVE of the row's measured figures VERIFY exactly** (181 `pub fn` any / **134** `^pub fn` /
  159 `#[wasm_bindgen` / 79 `^pub fn engine_`, and the `.d.ts`'s 134 — which is why 134 and the
  unreproducible "167" were conflated).  The census asserts over the **134 top-level `pub fn`**: exactly
  the set that becomes a `.d.ts` export.
- **★ THE FINDING, derived rather than guessed: W2-2's four digest-bearing cells exercise base TKF92,
  +Γ4, GTR and GY94-codon — so 29 owner-specific numeric exports are NOT covered today.**  They are not
  un-oracle-able; they need a CELL that turns that owner on.  ⇒ a concrete W3.A work-list, not a gap.
  Classes: `chain` **64** / `needs-cell` **29** / `needs-probe` **26** / `io` **10** / `none-needed` **5**.
- **⚠ The `needs-probe` bucket is structure, not residue.**  The chain runs the FULL envelope, so the
  **banded / local / linear-space** `smide_*` variants are never on its path — alongside the FSA
  warm-start aligner (`init`, not a chain), the stepping-stone marginal likelihood, and the post-run
  readouts.  Those are precisely what W5 and W2-3 are for.
- **⛔ TWO LIMITS STATED IN THE FILE, because a census that overclaims is worse than none.**  **(1)** It
  asserts every export has a **DECLARED** oracle, not that the oracle is **PROVEN** to cover it —
  `chain` is a reading of the call path, not a measured per-export assertion.  **(2) Chain coverage
  covers the COMPUTATION, not the WRAPPER:** a `#[wasm_bindgen]` export is a thin shim over a Rust fn the
  chain also calls, so a bug in the SHIM (argument order, a units or layout conversion) moves no
  trajectory digest and is invisible here.  ⇒ `chain` must NOT be read as *"this export is tested"*.
- **★ Which is why W2-3 is NOT made redundant by W2-2, and the census says so rather than letting a
  reader infer it:** a chain digest proves **AGREEMENT**; a probe **LOCALISES** a disagreement.  Five of
  W2-3's seven named probes sit in the `chain` class here and should still be built.
- **The class IS the disposition** for four of the five, the same design as the refusal register's
  self-disposing classes: a per-row paraphrase of *"the chain exercises this"* sixty-four times is the
  placeholder text that makes a register worse than absent.
- **GATES:** cargo **373** (+3) · both acceptance directions proven to bite (a fake export ⇒ *"1 wasm
  export(s) have NO declared oracle"* naming it; a stale row ⇒ fails) · `golden verify` exit 0 `KNOWN
  DEFECT=3 OK=41` unmoved · `npm run test:wasm-tier` 4/4 · clippy 0 · typecheck 0.  ⛔ No engine source
  touched — one new test file, so no wasm rebuild and no backstop.

### Rust-endgame Phase B, increment 3 — W2-2: the wasm tier keeps an oracle (2026-11-27)
Plan §3 W2-2, completing track **B-1**'s spine.  `scripts/wasm-tier/verify.mjs` +
`scripts/wasm-tier/write-provenance.mjs`, `npm run test:wasm-tier`, and a `wasm-tier` CI job.
- **THE PROBLEM:** 14 jest suites compare a TS library path against the WASM build, and every one dies
  with the TS kernel — after retirement both legs reach the same Rust engine, so they would compare a
  thing to itself.  The wasm tier is one the project SHIPS (the browser runs it; the ledger's audit tier
  rests on native⇔wasm bit-identity), so it cannot be left without an oracle.
- **THE REPLACEMENT, in one number per cell:** run the native binary at a golden cell's own argv with
  `--reproducible --dump-engine-config`, feed **those exact bytes** to
  `engine_run_mcmc_native_trajectory_hash`, assert the digest equals the cell's FROZEN
  `trajectory-digest`.  ✔ **4 of 7 mcmc cells verified** (`base-dna 3596ac42a66ac461`, `gtr`, `gamma4`,
  `gy94-codon`); the other three are REFUSAL cells with no trajectory to digest and are skipped by name.
  ★ One comparison covers the WHOLE engine — every move, every kernel, the entire accept stream — against
  a value the golden tier has already provenanced.
- **★★ THE STALENESS GATE NEEDED A COMMITTED ARTIFACT, AND THERE WAS NONE.**  T-4 (a native-only rebuild
  leaving the wasm leg on old code) has bitten this repo **three times**, and a stale wasm does not fail
  loudly — it produces a NUMBER.  `npm run provenance` already computes digests but writes
  `ts/ledger/kernel-provenance.generated.ts`, which `.gitignore:38` EXCLUDES, while `rust/.gitignore`
  excludes `/pkg` and `/pkg-web` — so **nothing about the built wasm survived in git**.  ⇒ NEW
  `rust/tests/golden/WASM-PROVENANCE.json`, the first committed record, and a mismatch **REFUSES with
  exit 2** rather than warning.  ⚠ Its regeneration must land in the SAME commit as the engine edit that
  moved it, or there is a window in which the tier verifies against the wrong engine while the commit
  looks clean.
- **⛔ EXIT 2 (cannot run) IS DELIBERATELY DISTINCT FROM EXIT 0.**  *"The harness could not run"* must
  never read as *"the engine agrees"* — a CI job that silently passes when `rust/pkg` is absent is the
  exact failure mode this tier exists to prevent.  Measured: clean 0, `--perturb` 0, no-cells 2, stale
  wasm 2, missing provenance 2.
- **★ A FOURTH NON-VACUITY CONDITION THE ROW DID NOT NAME — and it was a real hole in my first version.**
  It reported *"7 cells, 0 failures"* while COMPARING only 4, because refusal cells are skipped.  So
  `compared` is now counted separately and zero is exit 2: a family that drifted to all-refusal cells
  would otherwise iterate seven and assert nothing.  ⚠ The same shape as the row's own condition (c) (an
  empty `--only` filter), one level in.
- **★ `--perturb` INVERTS THE VERDICT, on purpose:** under it a PASS is the failure, because it would mean
  the dumped config is not reaching the engine and every green verify is vacuous.  It is a CI step.
- **The header's claim that it imports no `ts/` kernel module is a CHECKED FACT**, not a comment —
  `the_wasm_tier_harness_imports_no_typescript_kernel` (proven to bite by adding a real import).  ⚠ Scoped
  to import/require STATEMENTS, so the header may still DISCUSS a `ts/` path in prose, which it must:
  it explains why the gitignored TS provenance file cannot serve as the staleness record.
- **GATES:** cargo **370** (+1) · `npm run test:wasm-tier` 4/4 cells · `--perturb` detected 4/4 · tier-1
  **370/370 suites, 3255/3255** · typecheck 0.  ⛔ No engine source touched, so no backstop.

### Rust-endgame Phase B, increment 2 — W2-1: `--dump-engine-config`, and a dump broken for every real run (2026-11-27)
Plan §3 W2-1, the head of track **B-1** (the wasm tier's oracle).  Writes the RESOLVED engine question —
the exact four arguments `engine_run_mcmc_native(history_json, q_row_major, pi, config_json)` takes — so a
Node harness can feed the native binary's own question to the WASM engine and compare digests.  ⛔ Until
this exists, deleting TS removes the wasm tier's only oracle.
- **★ THE COMPILER WAS THE CENSUS, not a grep.**  `Serialize` was added to `NativeRunConfig`, then the
  E0277s read and the loop repeated until clean: **13 types in round 1, 2 nested in round 2 = 15**.
  ⚠ **PLAN CORRECTION: that is 15 TYPES, not the row's "21 `*Wire` sub-structs"**, and two of them are not
  named `*Wire` at all (`MixFragSampleCfg`, `MixDomDomainWire`) — which is exactly why a name-shaped grep
  would have under-counted.  ⚠ **Second correction: FOUR embedded JSON-string channels, not five** —
  `adapt_json`, `tkfdp_json`, `trait_json`, `mode2_json`.  The row's fifth, `x5_json`, is `format!`-
  assembled at a CALL SITE and is not a field of `NativeRunConfig`, so it never reaches the dump.
- **⛔ The dump is written from the SAME `cfg`/`q`/`pi`/`history` the very next line passes to
  `run_mcmc_native`** — and `cfg` is MOVED into that call, so the dump must precede it.  Dumping from a
  re-derived config would be the Pattern-8 shape: an artifact asserting a fact about a run it did not
  observe.  It is a DUMP, not a dry run: the chain still executes.
- **★★ AND THE DUMP WAS BROKEN FOR EVERY REAL RUN, WHILE ITS OWN ROUND-TRIP TEST WAS GREEN.**
  `serde_json` writes a non-finite `f64` as **`null`**, and `null` is not a valid `f64` on the way back —
  so a config carrying `band_width: ∞` (the PRODUCTION default; this repo's standing rule is the FULL
  envelope) dumped to something the WASM engine REFUSED: *"invalid type: null, expected f64"*.
  ⛔ **The test missed it because `NativeRunConfig` uses *derive*-Default (`band_width: 0.0`) while every
  real run carries `∞` — the fixture exercised the ONE value of that field that serialises cleanly.**
  ★ The reusable tell: *a fixture built from `Default::default()` tests the default, not the production
  value, and those differ here BY DESIGN* (`run.rs:507` says so in as many words: "derive-Default gives
  the wrong type-zeros").
- **THE FIX IS THE EXISTING WIRE CONTRACT, not a workaround.**  `skip_serializing_if` the `+∞` fields, so
  the dump OMITS them exactly as every TS caller already does — `ts/experiments/engine-vs-ts-bench.ts:118`
  states it outright: *"band_width / max_seq_length / max_branch_length are OMITTED so serde supplies
  +Infinity (JSON can't encode it)"*.  `--dump-engine-config` was simply the one producer not following
  it.  ⛔ **Only `+∞` is skipped, and that is a correctness condition:** absent and `+∞` mean the same
  thing ONLY because the field's `#[serde(default)]` says so, whereas `-∞`/`NaN` have no absent-form and
  still fail LOUDLY rather than being silently turned into `+∞`.
- **✔ END-TO-END PROVEN, which is the point of the whole row:** the dump fed to
  `engine_run_mcmc_native_trajectory_hash` reproduces the native's digest `361558d6e5968af3` **exactly** —
  the comparison W2-2 is built on, now measured rather than assumed.  ⇒ **W2-2 is unblocked with its core
  already demonstrated.**
- **★ AND THE W10-5 REGISTER CAUGHT THIS INCREMENT'S OWN NEW REFUSALS, two increments after it was
  built.**  The dump adds two `die()` sites (`--dump-engine-config serialize` / `write`), and tier-1 went
  red at `refusal-register.test.ts` naming both BY THEIR MESSAGE: *"2 refusal(s) in the native binary
  have NO disposition"*.  That is the register's load-bearing property working on the first unplanned
  occasion — an undispositioned refusal is how a capability loss enters without anyone deciding to accept
  one — and the fix was two `error-propagation` rows plus moving `STATED_COUNTS` 246→248 sites / 222→224
  rows, i.e. a deliberate, visible edit rather than a silent widening.
- **GATES:** cargo **369** (+3, all proven to bite — reverting the skip fails two of the three; the
  field-count literal fails on a ±1) · tier-1 **370/370 suites, 3255/3255** · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved · both clippy
  seam-gates 0 · typecheck 0 · **byte-NEUTRAL measured**: six configs (base, `--gtr`, `--gamma 4`,
  `--sample-indel`, `--summed-out-msa`, `--electric-monk`) sha-identical to the PRE-change binary · wasm
  rebuilt (the lib changed).

### Rust-endgame PHASE B begins — W2-5: `ordered_edges` is a RULE, not a language artifact (2026-11-27)
Plan `doc/plans/rust-endgame.md` §6 Phase B track **B-3** — taken first because it is the one item the
plan flags *"MUST be done BEFORE TS is deleted or the contract is unrecoverable; do it early so it cannot
be forgotten"*, and it is decision-free and S.  `rust/src/io/newick.rs::ordered_edges_contract`.
- **⛔ THE ROW'S PREMISE WAS WRONG, and that changed the deliverable.**  W2-5 calls the oracle *"a
  JavaScript `Set` insertion order — a language artifact, not an algorithm"* and concludes *"after TS
  deletion there is nothing to compare against"*.  ✔ MEASURED, both halves false: `ts/tree.ts parseNewick`
  ends with `for (const node of nodes) { … tree.add(makeBranchKey(node.id, node.parent)) }` — **a loop
  over an ARRAY INDEXED BY NODE ID**.  The `Set` merely preserves an order that is already sorted.  ⇒ the
  right deliverable is the RULE, which survives deletion, not only a frozen list.
- **★ THE RULE, in two halves, and only one of them is worth freezing.**  **(1) The EDGE LIST is fully
  determined by the numbering:** every non-root node appears exactly once, ascending by id, paired with
  its parent — and because an internal node is numbered at its CLOSING paren, after all its children, a
  parent always outranks them, so `make_branch_key` packs `(lo,hi) = (child,parent)` and **the i-th
  entry's child IS `i`**.  The root is the max id and is absent.  ⇒ `ordered_edges` carries NO information
  beyond the parent map.  **(2) The NUMBERING is first-appearance order in the token stream** (a leaf at
  its name token, an internal at its `)`), which is NOT derivable from the tree shape — so `node_names` is
  the half that actually pins anything, and ⚠ freezing only the edge lists would have been near-vacuous.
- **SHIPPED: 11 fixtures + THREE cargo tests.**  The fixtures carry `node_names` AND `ordered_edges`
  transcribed from the TS oracle **while it still exists** (and verified native == TS on the same run,
  all 11).  The tests are the frozen answer; the STRUCTURAL rule (which holds for every well-formed
  Newick, not just the eleven — this is what survives TS deletion); and the numbering invariant that makes
  half (1) a theorem rather than a coincidence.  Shapes: balanced, caterpillar, unbalanced, unnamed
  internals, polytomy, trifurcating root, cherry, ladder, no-lengths, numeric-looking names.
- **★★ AND IT FOUND A REFERENCE DEFECT — tracked as GitHub issue #67.**  `((A,B)X,(C,D)X)R;` — two
  internal nodes sharing a name — parses to **6** nodes, not 7, with all four leaves hanging off ONE `X`:
  the two clades silently MERGE, exit 0, no warning, because `getNodeId` is keyed on the NAME and
  memoises `nameToId`.  ✔ **The native reproduces it exactly** over all 11 shapes ⇒ a FAITHFUL port of a
  reference defect, NOT a divergence.  ⛔ PINNED rather than fixed (as the one `well_formed: false`
  fixture, which is why the structural assertion is scoped to the well-formed ones): fixing it changes
  what every duplicate-named Newick in the wild parses to, so it is a two-tier behaviour change needing a
  back-compat decision — and the frozen fixture must be re-baselined in the SAME commit or the fix will
  read as a regression.
- **★ TRACKING, which this increment also repaired.**  Three measured TS-side defects had been CLAUDE.md
  PROSE ONLY for a month ("pinned not fixed") — pinned by gates so they cannot REGRESS, but with no
  durable record to ACT on, and the plan's own `TS defect (MEASURED)` table is archived when the endgame
  ends.  ⇒ filed as **#68** (codon `--resume` decodes against the nucleotide alphabet), **#69**
  (`--summed-out-msa --checkpoint` writes an UNRESUMABLE checkpoint), **#70** (`-m lg-c10.json --gtr` dies
  with a raw wasm `RuntimeError: unreachable` instead of refusing).  ⚠ **And a namespace hazard recorded
  at the top of this file:** GitHub issues run **#1–#70** while *"task #100–#198"* is a SEPARATE internal
  numbering (`gh issue view 190` does not resolve), and this file cites both styles interchangeably.
- **GATES:** cargo **366** (+3, each proven to bite — perturbing the push to `insert(0, …)` fails two of
  the three and leaves the numbering invariant correctly green, since that one constrains ids not order) ·
  `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved · `native-cli-ordered-edges` + `rust-newick-parity`
  **20/20** · clippy 0 · typecheck 0.  ⛔ No engine source touched, so no wasm rebuild and no backstop:
  the only change is a `#[cfg(test)]` module plus doc comments.

### Rust-endgame Phase A, increment 14 — W6.A-2: the byte-31 divergence was TWO defects (2026-11-27)
Plan `doc/plans/rust-endgame.md` §3 W6.A-2 — **the last Phase-A item**, and the plan's one UNSIZED funded
increment (its sizing step WAS the bisection).  Owner decision **D-L** (2026-11-22, *"Yes, (ii) is
correct."*): ⛔ do NOT flip the `summed-out` `ownsSubstitution` declaration — that makes BOTH tiers refuse,
a capability loss **D-C** forbids — **fix the SCORING** so `--summed-out-msa --gtr` agrees and stays
available.  ✔ **It does: byte-identical, and the refusal is LIFTED.**
- **★★ TWO INDEPENDENT NATIVE-SIDE DEFECTS, each proven to bite ALONE.**  Neither is sufficient; the
  bisection found them one at a time, and the first fix made the symptom *worse* before the second landed.
- **(1) THE TERM-OP PUSH ORDER — the THIRD instance of that class** (after Tranche 0's TKF-DP one).  The
  §A7 ancestral op (108) was pooled **LAST**; the reference registers it **FIRST** —
  `ts/run-analysis.ts:632` pushes `summedOutAncestralTerm` into `priorTerms` before the GTR term at
  `:650`.  **The pool order IS the `selectMove` order**, so the same RNG draw chose a DIFFERENT op.
  ⛔ **Its comment is the lesson: *"the gate runs it as the SOLE term family ⇒ its pool position is
  exact"*.  The hedge WAS the hole** — a one-element pool is order-free, so that claim was
  **unfalsifiable by its own gate**, and the position had therefore never been tested against a
  co-active term.  (The same comment also asserted a "standalone term" ordering; there is no standalone
  ancestral term reachable from the CLI — `commands/mcmc.rs` sets `w_resample_ancestral` to 1.0 iff
  `--summed-out-msa`.)
- **(2) `summed_out_ell` EVALUATED THE P_seq HALF AT THE LIVE q/pi.**  ★ The reference splits the two
  halves: `ts/ancestral-target.ts:147` is `opts.seqLogLik(full) + logServiceA(full, p, …)` where
  `seqLogLik` closes over a pair HMM built **ONCE** from the base equilibrium
  (`fixedPairHMMAncestralTarget(params, params.sub.getEqmProbs())` → `makeFixedPairHMM(pi)`) and only
  `logServiceA` takes the LIVE params.  ⇒ **only the AUXILIARY half may track a sampled frequency**; the
  native tracked both, so a GTR move moved the native's P_seq and not the reference's.  ⚠ The native's
  own doc already said *"model 0 = fixed-pairhmm (`pi` = base eqm)"* while the call site passed the live
  one — the intent was written down and the code did something else.
- **★ And the same bug's OTHER FACE, in the GTR arms:** `new_ll` came from `engine_likelihood` while
  `cur_ll` was `summed_out_ell`, so `new_ll − cur_ll` differenced **two different targets** — the
  #86/#90D wrong-factor class, and the exact shape the `--summed-out-msa × --sample-indel` refusal in the
  same block describes BY NAME.  ✔ MEASURED: it **froze the chain** (every GTR move rejected) where the
  reference moves — which is why it stayed invisible, since a frozen chain still exits 0 and still writes
  a plausible history.
- **SHIPPED as a shape, not a patch:** `SummedOutResident` carries `seq_q`/`seq_pi` frozen at
  construction, and `summed_out_ell` takes the **RESIDENT** rather than loose `(anc, model)` — so the
  frozen pair travels with it and a call site **cannot pass the live pair by accident** (the
  `ProposalSpace`/`TargetSpace` idiom).  `summed_out_ell_history_split` makes the two halves' parameters
  separate arguments; the value-gate entry passes one pair twice, byte-neutrally.
- **✔ MEASURED byte-identical native == TS on 10 DEFAULT-weight configs** (5 seeds × {60,150} iters,
  **13–68 distinct logL** each) plus the freq-only, exch-on and weight-1000 isolations.
  **✔ byte-NEUTRAL on 12 non-summed-out configs** (`-o` AND trace, pre- vs post-fix binary) — including
  `--summed-out-msa` ALONE, which confirms the pool move is inert when it is the only term op.
- **⛔ THE OLD REFUSAL'S REASON WAS WRONG TWICE OVER** — *"NEITHER tier is provably right … the ancestral
  density reads the FOLDED `params.sub`"*.  The reference was right throughout, and **reading
  `params.sub` is exactly what makes a folded generator COMPOSE** (CLAUDE.md's own Batch-G analysis,
  which the owner upheld).  A refusal whose stated reason is a guess is worse than one that says so.
- **★ THE BISECTION'S OWN LESSON, worth more than either fix: I twice "confirmed" a hypothesis that was
  wrong, and the CONTROL is what caught it.**  The target-mixing fix alone moved the native FURTHER from
  the reference; the order fix alone closed `DEFAULT` and `exch-only` and left `freq-only` open — and the
  `exch-only` pass was **VACUOUS** (TS's acceptance table had no `exchBlockGibbs` row at all: the move
  never fired).  What settled it was dumping `blk`/`alpha_fwd`/`pi_new` from BOTH tiers and finding the
  **proposals bit-identical** — which falsified "the proposal differs" and left only the accept.
- **GATES:** cargo **363** (+2 source-text guards: the pool position, and the owner-target dispatch —
  both proven to bite) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1 **370/370
  suites, 3255/3255** · `native-cli-summed-out` **7/7** (two new W6.A-2 cells; ⚠ the distinct-logL floor
  is LOAD-BEARING — pre-fix the native froze at **4/60** distinct values, and a frozen chain compared
  against a frozen chain is the easiest possible way to be green and wrong) · `native-cli-combination-matrix`
  **95/95** · the FULL `native-cli-*` tier **73/73 suites, 759/759 tests** with the `--gtr` row RE-BASELINED from a refusal pin to a positive runs-and-agrees pin
  (★ its breaking is the DESIGNED signal: a refusal pin should fail the day its refusal is deliberately
  retired, and the fix is to move the row, never to loosen the assertion) · clippy 0 · typecheck 0 ·
  `npm run build:wasm` re-run (the engine moved, so TS reaches it over wasm) · ★ **and the FULL
  `engine-logsub-parity` backstop re-run as the CERTIFYING measurement for an engine change —
  **1019/1019 in 93.0 min, every `maxHRΔ` exactly `0.00e+0`**.  ⚠ Two non-zero figures in that log are
  NOT residuals and should not be misread as ones: `factNull=1.42e-14` is a TKF-DP factorisation-null
  diagnostic (its `subΔ`/`priorΔ`/`singletonΔ`/`H0Δ` are all `0.00e+0`), and `logσΔ=(1.06e-1,…)` is an
  adaptation-WIDTH comparison on a line whose `maxHRΔ`/`maxParamΔ`/`maxBLΔ` are all `0.00e+0`.

### Rust-endgame Phase A, increment 13 — W10-5's refusal register, and 662 truncated fields (2026-11-26)
Plan `doc/plans/rust-endgame.md` §3 W10-5 (first draft) + the W12-0 review's dominant finding.
`ts/refusal-register.ts` (222 rows) + `ts/__tests__/refusal-register.test.ts` (5) +
`ts/__tests__/__test_helpers__/native-refusals.ts` (the `die()`-site extractor).
- **★ THE POPULATION IS DERIVED FROM THE RUST SOURCE.**  This is the **D11** artifact and D11 is **D-C**
  (*"No capability losses"*), so the load-bearing property is not that each row is well described but
  that **no refusal is ABSENT** — an undispositioned refusal is how a capability loss enters without
  anybody deciding to accept one.  `util.rs` defines the single `die(msg) -> !`, so the population is
  well-defined; the extractor is brace- and string-aware, and the KEY is `file + message`, never a line
  number.
- **⛔ UNFILTERED, for a MEASURED reason.**  A first pass filtered the messages by keyword and found 72 —
  and **MISSED the `--sample-dynfield` refusal** at `commands/mcmc.rs:210`, the single most consequential
  one in the file (the one standing owner-approved omission, plan §0's "Stays").  Its wording contains
  none of the words a filter reaches for.  Classifying all **246 sites / 222 distinct messages** is more
  work than filtering to 72 and is the only version that cannot miss one.
- **NINE classes; five are disposed of by their CLASS alone** (`precondition` 31, `argument-validation`
  61, `error-propagation` 43, `native-only-tooling` 20, `internal-invariant` 2 — a per-row paraphrase of
  *"this wraps an IO error"* 43 times is the placeholder text that makes a register worse than absent),
  and **four owe a per-row `why` + `w6b`** (`port` 45, `mirrored-refusal` 10, `composition-guard` 7,
  `dropped-because` 3).  ⛔ **There is no `permanent-narrowing` member on the union type** — D-C leaves
  that column empty by directive, so a proposed entry is a visible edit to a type in a reviewed diff
  rather than a row somebody slipped into a data file.
- **★ THE FINDING: 24 PORT refusals are ABSENT from W6.B's sized table.**  W6.B carries 16 sized rows and
  then names *"~28 items absent with no disposition yet — the register must cover them all"*; these rows
  are that coverage, each marked `ABSENT` so the set is greppable.  **ELEVEN were MEASURED against the
  reference** (fixture `test.stk`, `-n 3`) rather than inferred from the refusal's own wording; **NINE
  RUN on the TS CLI** (exit 0, output written) ⇒ real gaps: `--max-seconds`, `--ledger-tier`,
  `--manifest`, `--diagnostics-json`, `--leaf-annotations`, `--tabulate-time-grid`, `--trait-kind`,
  `--reattach-attach nn`, finite `--max-branch-length`.
- **⛔⛔ AND ONE CORRECTION TO THE PLAN'S OWN LIST.**  W6.B names `fbd-sampled-ancestor-move` as an absent
  PORT item.  ✔ MEASURED: the TS CLI **REFUSES** `--weight-fbd-sa 1` with the **identical message, word
  for word** (the native copied it verbatim).  MIRRORED, not a gap — the move is unsupported on BOTH
  tiers and lifting it needs a `\secref{fbdsa}` amendment, i.e. a SPEC item.  ⇒ one item comes OFF the
  funded list.  ★ That is the register earning its keep in the direction nobody looks: its job is as much
  to stop work that is not needed as to find work that is.
- **★ The measurement also RECLASSIFIED a row the keyword cut had wrong.**  `--max-branch-length`'s
  message MENTIONS the reference (*"the TypeScript reference MIS-CARRIES the likelihood…"*), which read
  as *mirrored* — but the reference RUNNING it with a defect is the OPPOSITE of mirroring it.  ✔ TS runs
  it ⇒ a PORT (lift the refusal, retire the pin).  **A refusal that talks ABOUT the other tier is not one
  the other tier SHARES, and only a measurement separates them.**
- **⚠ Three rows record a QUESTION rather than an answer** — `--calibrate-correction` × a non-coalescent
  prior, `--sample-tkfdp × --gamma/--invariable`, `--checkpoint × --adapt-weights` — all with a plausible
  MIRRORED reading, none measured today, each `why` saying so in those words.  ⛔ A register that guessed
  would be worse than one that asks: a wrongly-funded PORT row costs an increment, a wrongly-dismissed
  one costs a capability.
- **Proven to BITE:** a new undispositioned refusal in the binary (reported BY ITS MESSAGE), a reworded
  refusal (drift on purpose — the wording is how a reader knows which capability a row is about), and a
  fourth `dropped-because` slipped into the data.

### ⛔ The W12-0 review's dominant finding — 662 of 1008 census fields were TRUNCATED (2026-11-26)
Found by the W12-0 adversarial review (6 lenses, 290 agents) and reported by **~10 INDEPENDENT lens
agents** — which is what a defect looks like when it is in the **SHAPE of the artifact** rather than in
any one row: no single row reads as wrong, and every reader of any batch hits it.
- **MECHANISM: an emit step applied a per-field CHARACTER CAP** (~340 for `destination`), severing **662
  of `ts/unit-census.ts`'s 1008 prose fields** and **343 of 456** in `ts/stat-successor-register.ts`
  mid-sentence, each terminated with a literal `…`.  ⛔ `destination` is the routing instruction a porter
  follows and `blockers` is what tells them whether they can start — so the cap cut away exactly the
  content the registers exist to carry, **while leaving every row looking complete**.
- **✔ RECOVERABLE, and RECOVERED: 765 of 1005 fields RESTORED** from the authoring agents' own journals,
  which record their returns verbatim and untruncated (median `destination` **869 chars** against the 340
  the cap left).  `stat-successor-register.ts` is **fully restored, 343 of 343**.
- **⛔ 240 fields across 117 rows have NO SURVIVING SOURCE** — that batch's journal is not on disk, so the
  full text never outlived the emit.  Not recoverable by reading harder; only by RE-SURVEYING those 117
  suites.  Declared in `TRUNCATED_PROSE_UNRECOVERABLE` as a **DEBT**, guarded BOTH directions (a newly
  truncated field fails ⇒ the defect cannot grow; a listed row that now reads in full fails as STALE ⇒
  the debt cannot outlive its repair).  Both proven to bite.
- **⚠ Every truncated row is still correctly CLASSIFIED.**  `population`, `rustCounterpart`, `size` and
  `assertKinds` are structured fields the cap never touched, so every count in `STATED_COUNTS` and every
  routing decision stands.  What is missing is the REASONING ⇒ read such a row as **"classified, not yet
  briefed"**.
- **★ THE REUSABLE LESSON: never emit a register's prose through a character budget.**  The structured
  fields survived because they are short by nature; the prose did not, and prose is the payload.  If rows
  must be generated, the authoring agent's journal is the recovery path — which is how 765 fields came
  back, and is only available because the returns were recorded.
- **Also from the review, verified independently before acting:** `_rng_replay.test.ts`'s drop claimed
  *"no production consumer"*, ✔ FALSE for two of the three components its own `subject` names —
  `withCallCount` has TWO unconditional production call sites (`mcmc-runner.ts:3868` wraps the MAIN chain
  RNG; `replica-mcmc.ts:660`) and its counter is persisted into the **shipped checkpoint format**
  (`rngCallCount`, written `:4471`, read back as `resumeRngCallCount`).  Only `fastForwardRNG` is dead.
  ★ The drop **STANDS** on the ground that actually holds (`grep` for a Rust counterpart = **0 hits**);
  the false second ground was inherited from `ts/rng.ts:95-101`'s own doc comment (*"Used for per-proposal
  debug replay"*) rather than measured from the call sites — Pattern 8, propagated from the subject's
  under-stated docs INTO a register row.
- **⚠ THE REVIEW IS INCOMPLETE AND THAT IS RECORDED, NOT GLOSSED:** 41 verifier agents and **the
  COMPLETENESS CRITIC** were cut off by a weekly usage limit.  So the LENSES ran to completion (88 raw
  candidates, 224 verdicts) but **the class the FIXES create was never re-measured** — which this repo
  has recorded twice as the critic's unique contribution.  ⇒ the remaining high/medium candidates are
  UNTRIAGED, and the next session should re-run the critic before treating W12-0 as reviewed.
  ★ Named candidates worth starting from: the census predicate scans only `ts/__tests__/`, so **9 live
  tier-1 suites under `ts/wasm/__test__/` are in NEITHER register**; the `_diag_` exclusion is annotated
  *"W2's second population"* but W2 may claim only 5 of the 11 on disk; the drop detector is scoped to
  `kernel-plugin-unit`, so a `DROPPED-BECAUSE` on any non-D13 row is unguarded; and `d13UnblockedRows` (renamed 2026-12-03 from `d13PortableToday`) is
  derived by a PREFIX regex over free prose (`/^nothing\b/i`), so a row that starts *"nothing for half…"*
  counts as portable.  ⛔ None of these is verified — they are the review's output, not findings.

### Rust-endgame Phase A, increment 12 — W12-0: the unit census, and a 79-suite correction to its own basis (2026-11-26)
Plan `doc/plans/rust-endgame.md` §3 W12-0.  W12 is the **largest single item in the programme** and its
acceptance condition is owner decision **D-B** — *"Again: all of them. I realize it's a mammoth task…"*
— so, like W5-6, the deliverable is a **BURN-DOWN a reader can check**, and **D13 is checked against
it**.  `ts/unit-census.ts` (335 rows) + `ts/__tests__/unit-census.test.ts` (5 tier-1 census tests).
- **⛔⛔ THE HEADLINE IS A CORRECTION TO THIS WORKSTREAM'S OWN BASIS: the D13 population is 220, not
  299.**  Derived by READING all **335** candidate suites and classifying each with a written reason.
  The other 115 are `tooling-or-io` **89**, `wasm-parity` **15** (the W2 population),
  `golden-or-fixture` **7**, `other` **3**, `web-or-app` **1**.  ⚠ Stated as a MEASUREMENT, not a
  negotiation: the 299 is not reproducible from any classification derivable here, and the discrepancy
  MATTERS because D13 is checked against this file — a register counting 220 against an acceptance
  condition quoting 299 reads as **79 missing rows**.
- **⛔ AND IT IS NOT SIMPLY GOOD NEWS — the 89 `tooling-or-io` suites are classified OUT of D13, NOT
  written off.**  Many of their subjects already HAVE Rust counterparts (`io/`, `cli/`, `analysis/`), so
  their assertions still have to be re-established; they are just not the population D-B's sentence was
  about.  Reading *"220"* as *"114 suites we get to skip"* is the single misreading the register's docs
  exist to prevent, and it is called out in the module header as well as here.
- **★ THE ROUTING PAYS OFF EXACTLY WHERE THE PLAN SAID IT WOULD, and the numbers are the argument.**
  `assertKinds` is an ARRAY, and over all 335 the estate is dominated by **`invariant` 268** and
  **`reduction-identity` 126** against **`golden-byte-pin` 28** — i.e. the MEASURED confirmation of
  §3's claim that a FREEZE cannot replace W12.  Freezing what the engine currently says is the opposite
  of checking it against the spec (T-2), and four fifths of this estate is the second thing.
- **★ Within the 220, the field that separates the two kinds of work is `rustCounterpart`:** exists
  **109** / partial **70** / absent **41** — *re-express the assertion* vs *port the subject first* —
  and **142 of the 220 are portable TODAY** (`blockers: 'nothing'`), so the burn-down has somewhere to
  start without waiting on any other row.
- **⚠ NINE rows inside the 220 carry a `DROPPED-BECAUSE`, all nine check out, but SEVEN of them are ONE
  standing exception rather than seven decisions** — the cap>2 dynfield family (plan §0 "Stays", a
  directive, not a judgement made here).  The other two are `geometric-gap-target` (a reference plugin
  for the TS closure-term architecture the **no-closures HARD RULE forbids in Rust**; library-only, no
  CLI flag, no `doc/tex/` section) and `warm-init` (**dead TypeScript** — both exported functions have
  zero production call sites).  A TENTH needs an owner exception, and the census test refuses one added
  quietly **in both directions** (an undeclared drop fails; a declared drop that someone later ports
  fails as STALE, so the excuse list cannot outlive its reason).
- **★ The census includes ITSELF, and that was not a tidiness choice.**  Its first run reported
  `unit-census.test.ts` MISSING — the register guard is a candidate under its own predicate.  The fix
  was an honest ROW (*"stays in jest until W12 completes, then DROPPED-BECAUSE the population it guards
  no longer exists; ⛔ must NOT travel to the attic with the kernel — it is the artifact D13 is CHECKED
  AGAINST"*), not an exclusion: a register that excludes itself has a hole exactly where no reader
  looks for one.  The precedent was already in the data — the 28-batch census had classified its
  sibling `stat-successor-register.test.ts` that way without being told to.
- **The population PREDICATE lives in the TEST, not the data** (`isCensusCandidate`): the complement of
  the other workstreams' populations, with **each exclusion annotated by the workstream that owns it**
  (`_stat_` → W5, `native-cli-` → W3/§4.2, `engine-logsub` → the backstop, `_diag_` → W2, `cli-*` +
  `cli.test.ts` → deleted as a unit by W10-2).  An UN-annotated exclusion is how a suite falls between
  two registers and is never ported by either.
- **Each guard is proven to BITE, both directions:** an undeclared drop fails naming the suite and
  citing D-B; a declared drop that is no longer dropped fails as `D13_DROPS is STALE`; an empty
  `assertKinds` fails (the list is empty exactly when the row was never actually read).  Plus a
  non-vacuity floor on the population itself (`≥300`), because a predicate that excluded everything
  would make both set comparisons pass with two empty lists — this file's own worst failure mode.
- **★★ AND THE FIRST EDIT TO THE FILE PROVED THE PROSE WAS UNGUARDED — so the counts are now CHECKED
  LITERALS.**  Adding the self-row moved `tooling-or-io` **88 → 89** and the candidate total **334 →
  335** — and both figures had ALREADY been written into three documents (this file, the plan, the module
  header).  That is T-6 drift inside the register built to prevent it, and the numbers are the one part of
  a census a reader takes on trust (Pattern 8).  ⇒ `STATED_COUNTS` is a hand-written literal block and a
  fifth test re-derives **every** entry from the rows, EXACTLY (population table both directions, the D13
  `rustCounterpart` split, portable-today, and `D13_DROPS.length`).  ⛔ Deliberately NOT computed from
  `UNIT_CENSUS` at load: a derived constant always agrees with itself, so a row reclassified out of the
  D13 population would move the number with no diff and no failure.  ✔ Proven to bite on exactly that
  defect — reclassifying ONE `kernel-plugin-unit` row as `tooling-or-io` fails with the ±1; a population
  that stops occurring fails; and an `n/a-not-kernel` row filed INSIDE D13 fails (a contradiction in
  terms, since that value means "not this population").
- **GATES:** `npx jest unit-census` **5/5** · tier-1 **369/369 suites, 3243/3243 tests** · typecheck 0.
  ⛔ No Rust source, no engine source, no `rust/` change at all: this increment is one data module plus
  one test, so the heavy tiers are unaffected BY CONSTRUCTION rather than by measurement.

### Rust-endgame Phase A, increment 11 — W5-6: the 114-suite successor REGISTER, and nine gates that assert nothing (2026-11-25)
Plan `doc/plans/rust-endgame.md` §3 W5-6.  Owner decision **D-A** is that ALL 114
`_stat_`/`_ultrastat_` suites are ported — no "drop it" option — so the register is a **BURN-DOWN, not
a triage**, and it is what **D12 is checked against**.  `ts/stat-successor-register.ts` (114 rows) +
`ts/__tests__/stat-successor-register.test.ts` (4 tier-1 census tests).
- **★ The field that does the work is `referenceTier`, not `size`.**  A statistical suite is portable
  only if its REFERENCE is, and that is exactly what differs between suites that otherwise look like
  siblings: `mathematics` (closed form / exact enumeration / quadrature — Rust can compute it) **40**,
  `rust-already` (a quantity the engine already produces) **27**, `both` **11**, and `ts-only` (⛔ the
  reference ITSELF is TypeScript that must be ported first — an independent importance sampler, a
  TS-side grid, the flux LUMPING, the forward simulator) **36**.
- **★★ HEADLINE 1: `W5-2` — porting the flux-state LUMPING — is the single highest-leverage item in all
  of W5, named in the blockers of 45 of the 114.**  Nothing else is close (`W5-1`, the forward simulator
  for the SBC family, unblocks 9), and **53 suites are portable TODAY with no blocker at all** — which
  is where a burn-down should start.  That is a scheduling fact the plan could not previously state.
- **★★ HEADLINE 2: ⛔ NINE of the 114 "statistical gates" ASSERT NOTHING** — only
  `expect(true).toBe(true)`, and `_stat_alignsubtree_bias_quick_chain` has no `expect` at all.  They
  compute a real statistic and `console.log` it.  ⇒ **they cannot fail, so porting them faithfully would
  port a NO-OP**, and "port" there means DECIDING a threshold the TypeScript never committed to — new
  work, not translation.  Named in `ASSERT_NOTHING_TODAY` so the next reader does not discover them one
  at a time.
- **⚠ The count was SEVEN until the census test ran, and that is the most useful thing here.**  Ten
  survey agents reading the suites flagged seven; the census test found two more
  (`_stat_samplemidpoint_unbalanced`, `_ultrastat_db_3leaf_Kinf`) on its FIRST execution, by COUNTING
  `expect(` per file rather than reading for the pattern.  ✔ Both verified by hand before being added.
  T-6 paying for itself immediately — against this register's OWN provenance.
- **The census fails in four ways, each proven to bite independently:** a MISSING row (a `_stat_` file
  with no entry — how a new gate gets written and silently never ported), a STALE row (an entry naming a
  deleted file — how a register keeps claiming credit), a PLACEHOLDER field (`TODO`/`?`/empty — the one
  thing that makes a register worse than absent), and a drifted `ASSERT_NOTHING_TODAY`.  ⚠ Asserted over
  SETS, not counts: a count check passes when one suite is added and another deleted in the same change,
  which is precisely the event worth noticing.  ⚠ A pure-STALE case needs a row ADDED for a
  non-existent file — a RENAME trips the missing check first, since it is both.
- **GATES:** the 4 census tests green · typecheck 0 · tier-1 unaffected (`test-tier-partition` still
  partitions the estate with the new suite in it).

### Rust-endgame Phase A, increment 10 — W6.A-5: `init`'s tolerant decode, and three defects found beside it (2026-11-25)
Plan `doc/plans/rust-endgame.md` §3 W6.A-5, the last row of the W6.A Phase-A trio.  The native `init`
indexed the BASE alphabet directly and died `Error: Symbol 'X' not in alphabet …` on any degenerate or
unknown residue, while the reference RUNS the same input and writes the code through — so the native was
STRICTER than the reference's DEFAULT, a capability narrowing, and adding `--strict-input` alone would
have made the flag a no-op (the shape W6.A-3 had just repaired).
- **★ The row's M sizing was right and its scope was still too NARROW: the narrowing has FOUR reachable
  members, not one.**  Beyond degenerate/unknown codes: **`~`** (the third central gap char —
  `encode_with_gaps` hardcodes only `-`/`.`) and **`*`**, this project's OWN internal-node Stockholm
  placeholder, which means the native `init` **could not re-read its own writer's output**.  ✔ And the
  reference preserves **all six** protein codes (`BZJUOX` → `bzjuox`) and all twelve DNA ones, not just
  the wildcard the brief named.
- **SHIPPED as `encode_with_gaps_tolerant` + `InitDecode{Collapsed,Observed}` — a TAG, not the
  reference's `decodeChar` CALLBACK**, per the no-closures rule.  ⛔ **A NEW function, not a tolerant
  `encode_with_gaps`, and that is load-bearing:** its other caller (`model.rs`, the tree-less `mcmc`
  warm start) sits where the REFERENCE ALSO REFUSES — measured, and `alignedInputToMSA` takes no
  tolerance argument at all — so making it tolerant in place would have silently widened that path.
- **✔ MEASURED BYTE-IDENTICAL to the reference on 11 protein cases × 3 aligners** (all six codes,
  `?`/`@`/`1` → the wildcard, all three gap chars, `*`, mixed case, pre-aligned, uppercase model), and
  `--strict-input` agrees exit-for-exit.
- **★ THREE non-obvious rules, each measured and each gated:** **(1)** the collapse target is
  `expansion[idx][0]` in IUPAC-TABLE order, **NOT** the lowest base index — `B: [D,N]` → `d` (index 3),
  not `n` (2) — and it is **load-bearing for the TREE**, so the gate asserts a `B` input's `#=GF NH`
  equals a `D` input's and DIFFERS from an `N` input's.  *A gate checking only residue letters would
  pass a wrong collapse map.*  **(2)** `*` is skipped BEFORE the tolerance check, so `--strict-input`
  does not reject it.  **(3)** the codes are stored UPPERCASE and lowercased at render time iff the base
  alphabet is all-lowercase — hence `arnb` from `lg.json` while the strict message names `…wyvBZJUOX`;
  an uppercase model writes `ARNB`, and both branches are gated.
- **⚠ `--strict-input` does NOT reject a degenerate code** — `X`/`B`/`N` ARE in the extended alphabet, so
  `decode_residue` returns before consulting the mode.  *Strict* means *known*, not *canonical*; a flag
  that rejected `X` would be a different flag wearing the same name.
- **⚠ DECLARED, not matched:** the reference's strict refusal is an UNCAUGHT NODE THROW (19 stderr lines,
  stack trace, `Node.js vNN` footer); the native prints one clean `Error:` line.  The MESSAGE is
  verbatim-equal, the STREAM is not, and the native is the better tier — so the gate pins the sentence
  and records why it cannot pin the stream.
- **NO REGRESSION, structurally:** the restore is GATED on an observed code being present (the
  reference's own condition), so clean input leaves both the history and the alphabet argument
  untouched.  ⚠ The restore and the alphabet are a MATCHED PAIR: the writer's out-of-range fallback is a
  silent `*`, so restoring the indices while forgetting to swap the alphabet gives plausible-and-wrong
  output at exit 0 — which is why they are gated on one condition.
- **★★ AND THE SURVEY FOUND THREE DEFECTS BESIDE IT, each now a plan row.  One ROOT CAUSE for the worst
  two:** `ParsedTreeMsa::uses_extended` is read by **ONE of its FIVE** consumers — only
  `commands/mcmc.rs:2497` — though the field was introduced by the 2026-10-28 ingest fix for exactly
  this class.  ⇒ **`marginal-likelihood` prints `log p(D) = -inf ± NaN` at EXIT 0** where the reference
  gives `-28.6887` (control: on a clean history both tiers are FINITE), and **`consensus-alignment`
  PANICS exit 101**.  ⛔ The latter is a SHARED defect with two failure modes — the reference writes the
  literal string `undefined` into the consensus FASTA at exit 0 — so *"match the reference"* is not an
  available fix and it needs an owner disposition (**W6.A-19**).  ★ Reachable from the native
  toolchain's OWN output now that `init` writes degenerate codes, i.e. self-inconsistent with no
  third-party file.  Plus **W6.A-20** (`mcmc` cannot read an aligned FASTA at all) and **W6.A-21**
  (`mcmc --strict-input` refuses `*`, which the reference short-circuits by name).
- **Two stale claims retired:** `profile-nj` was called DEFERRED-BY-NAME in three places while being
  fully implemented and exiting 0; and `model.rs` carried a committed Pattern-8 claim that a degenerate
  code *"is collapsed to a representative base for the BioNJ guide"* — no such collapse existed, that
  path `die`s, and faithfully so.
- **⚠ A PRE-EXISTING, SEPARATE divergence surfaced and is NOT this row's:** non-protein `init`
  (DNA/binary/RNA) diverges native-vs-TS in the TREE on an ILL-CONDITIONED fixture **even with no
  degenerate character** — the ≤1-ULP joint-distance residual `native-cli-init.test.ts`'s own header
  already documents, flipping a BioNJ near-tie.  Protein is byte-identical even on the maximally-tied
  fixture, which is why the new gate is protein.
- **GATES:** cargo **361** / 0 · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` unmoved · `native-cli-init`
  **12/12** (6 new, each proven to bite: drop the restore ⇒ 4 red; `min` instead of first-expansion-base
  ⇒ 4 red incl. the dedicated collapse-map test; drop the `*` skip ⇒ exactly 1 red) · tier-1
  **367/367 suites, 3235/3235** · all three clippy seam-gates 0 · typecheck 0.
  ⚠ **An earlier version of this line cited `native-cli-flag-surface` 21/21 as a gate for this
  increment.  That was misleading and the review was right to flag it:** that suite's COMPLETE-SURFACE
  test probes only `command: 'mcmc'` flags, so it has **zero `init` coverage** and could not have
  noticed `init --strict-input` missing.  ⇒ the whole W6.A-5 defect CLASS — a spec flag absent from the
  native clap — is unguarded for every non-`mcmc` subcommand, which is exactly what **W6.A-8**
  (widening that test to every subcommand) exists for, and this increment is the second row to be
  blocked by its absence.

### Rust-endgame Phase A, increment 9 — W6.D-3 + W6.A-17: two format/identity fields refused BY NAME (2026-11-25)
Plan `doc/plans/rust-endgame.md` §3 W6.D-3 (the owner's groundwork when relegating O4b) plus a NEW
unplanned row, **W6.A-17**, found through it.  One class: *a format or identity field that must be
refused by name, before anything else is examined.*
- **★ W6.D-3 — the `Snapshot` FORMAT version.  ⛔ The row's LITERAL reading would have caused a
  CAPABILITY LOSS, and that is the reusable part.**  `#[serde(default)]` makes an absent `version`
  read as **0**, so "refuse a mismatch" — the obvious implementation — **breaks every checkpoint
  already on disk**, whose CONTENT is unchanged because adding the field is the only change and it is
  additive.  ⇒ `normalise_snapshot_version` maps 0 → **the literal 1** (a pre-versioning file IS
  format 1), then compares exactly.  Today 0 and 1 both pass ⇒ zero regression; when W9-6 bumps to 2
  a v0/v1 file is refused by name.  ⛔ It must grandfather to the LITERAL 1, **never** to
  `SNAPSHOT_VERSION`, or an un-versioned file silently claims to be format 2 the day the constant
  moves — the silent acceptance the field exists to prevent, reintroduced through its own
  back-compat path.
- **★ The DELIVERABLE IS THE ORDER, not the check**, and it is gated on the REAL control flow
  (`rust/tests/resume_snapshot_version.rs`, 5 tests spawning the binary — a unit test over the
  predicate would pass with the call site in the wrong place or absent).  A stale checkpoint
  generally fails the version check AND the `fingerprint`, and whichever runs first owns the
  diagnosis ⇒ a version check placed after it is dead code for exactly the population it was written
  for.  ✔ Proven to bite: moving the check after the fingerprint fails
  `the_version_check_runs_before_the_fingerprint_check` and nothing else.  The three messages it
  replaces each send the reader elsewhere — serde's *"corrupt snapshot"* (blames the file), the
  fingerprint's *"written for a different model/seed/weights"* (**false** for a pure format change),
  and *"MTState hex has N words"* (blames the RNG).
- **⚠ PLAN CORRECTION: the row's line numbers were stale by 11 AND named the WRONG CHECK** — `:2633`
  is the `is_resumable` composition refusal, which runs BEFORE the file is opened, so a version check
  inserted there could not see the snapshot at all (the relative ORDER the row states is right).  ⚠ **And the replacement line numbers I wrote are
  themselves stale in the commit that states them** — this increment inserted the check, moving the
  fingerprint from `:2644` to `:2656`.  ⇒ cite the CHECK by name, not by line; a line number in a plan
  row about a file the same commit edits is stale on arrival.
- **★ The name, value and comparison come from live precedent — and the census is MEASURED, having
  been wrong in my first telling (*"THREE disagreeing refusal shapes"*): there are exactly **TWO** live
  version REFUSALS and **at least THREE** stamped-but-never-compared version fields, so the repo's
  dominant pattern is stamp-and-never-check and W6.D-3 is the first checkpoint field that is actually
  compared.** `ts/ledger/epoch.ts:291` `SerializedCheckpoint { version: 1 }` — the direct
  counterpart (*"the checkpoint IS the manifest's resumable tail"*) — supplies the field name and the
  starting value, ⚠ but is **stamped at `:312` and NEVER VALIDATED** (two grep hits total) — as are
  `ts/io/potts-model.ts:113` `schemaVersion` (whose own doc says *"bump on shape changes"*) and
  `ts/nn-trajectory-logger.ts:34` `featureSchema`, neither ever compared on read — so the native is now
  stricter by ADDITION; `ts/cli/evolmoves.ts:400` `manifestVersion !== 1` supplies the
  message shape; and `web/src/registry.ts:33` `schemaVersion > SUPPORTED` accepts an older file
  silently — ⛔ deliberately NOT followed, since a registry is a capability LIST where older means
  less, while a checkpoint is a demand for bit-identical continuation.
- **★★ W6.A-17 — the native `launch` had NONE of the reference's SIX `readManifest` validations**
  (`launch.rs` parsed the manifest as free-form `Value`).  ✔ MEASURED, **five shapes the reference
  refuses by name RAN natively, exit 0**: `manifestVersion: 999`; `manifestVersion` absent;
  `command: "consensus-tree"`; `command` absent; and `options: []` (an ARRAY ⇒ **every option
  silently ignored**, run proceeds on defaults).  Plus an **unregistered option key** — ✔ a manifest
  carrying `sampleIndell` ran with the sampler silently dropped, **precisely what TS issue #159 was
  filed to stop**.  Three more exited 1 with a MISLEADING message (*"manifest has no input"* for a
  top-level JSON **array**).
- **★★ And the `command` row is worse than a missing check:** `launch` re-dispatches through the mcmc
  handler and `manifest_option_flags` does **not** exclude `checkpoint`/`resume` (both `command:
  "mcmc"` spec entries) ⇒ ✔ a `command: "consensus-tree"` manifest carrying `options.checkpoint` ran
  an **MCMC** and wrote a **15.6 kB resumable snapshot**, exit 0, stderr empty.  An unvalidated
  `command` reaches the snapshot path.
- **⛔ The no-narrowing question was SETTLED BY MEASUREMENT, not assumed.**
  `inputs.inputAbsPath` is a REQUIRED string in the reference while the native's `resolve_path`
  accepts an inline `inputData` blob instead, so a literal port could have refused the self-contained
  manifests EvolBrew builds.  ✔ It cannot: the single shared builder ALWAYS emits the key
  (`manifest_builder.rs:474`, mirroring `manifest-builder.ts:442-459`), so an inline manifest carries
  `inputAbsPath: ""` — exactly what the reference's own type doc calls the intended placeholder — and
  that manifest launches natively and writes its output.  ✔ A **REAL 253-key reference-written
  manifest still launches** (all 253 keys resolve against `specs_for("mcmc")`).
- **★ It re-pointed a jest test that was PINNING THE GAP.** `native-cli-launch`'s *"a manifest option
  that is NOT an mcmc option is **skipped** and the replay still runs"* asserted the native-only
  permissiveness; ✔ measured, the reference refuses that EXACT manifest, and both tiers now refuse it
  **on the same needle** — ⚠ not the identical STRING, which an adversarial review was right to flag:
  the native prefixes `launch: ` and lowercases *"invalid manifest"*, so a whole-string cross-tier pin
  is impossible and the gates assert a shared substring instead.  ⚠ **T-15 bit TWICE** — two test FIXTURES had to become valid
  manifests before they could still be about their own subject.
- **FOUR snapshot facts measured and left UNFIXED, each recorded in the plan with its reason:**
  `num_iterations`/`alphabet`/`model` are written but **never read** (0 greps each; the struct's own
  doc called two of them *"for a self-contained reload"* — corrected in place); ⛔ **one of those four "facts" was FALSE and I
  propagated it unverified from a survey agent** — *"`CatResumeState.rho` lacks `#[serde(default)]` so
  a missing key is a generic corrupt-snapshot error"*.  ✔ MEASURED: deleting `cat.rho` **resumes fine,
  exit 0** — serde_derive special-cases `Option<T>`, so `#[serde(default)]` is REDUNDANT on all
  thirteen `Option` fields and load-bearing ONLY on the new `version: u32`.  ★ A REAL rule falls out
  instead, now in the constant's doc: **every future field must be an `Option` or `#[serde(default)]`,
  and no field's TYPE may change**, or serde pre-empts the version check (a TYPE error IS the generic
  *"corrupt snapshot"*: `cat.rho: "not-a-list"` ⇒ `invalid type: string`); the format is **split
  across two crates** (`Snapshot` is `pub(crate)` to the `[[bin]]`, FIVE of its SIX nested types are `pub` in
  the lib) ⇒ a direct input to W9-7's cross-ENGINE resume; and all 22 keys are always written, 12-13 as
  explicit `null`.
- **★★ THE ADVERSARIAL REVIEW FOUND THREE REAL DEFECTS IN THIS INCREMENT'S OWN FIX — two of them
  capability DIVERGENCES I introduced while the commit message claimed the opposite.**  6 lenses → 57
  candidates → 3 refute-by-default verifiers each → a completeness critic; 145 agents.
  **(1) `manifestVersion: 1.0` / `1e0` was REFUSED natively and RUN by the reference** — JS has ONE
  number type so `1.0 !== 1` is FALSE, while `serde_json`'s `as_u64()` on a float is `None` ⇒
  `as_f64() == Some(1.0)`.  ⚠ The comment asserted the predicate *"reproduces all four"* and enumerated
  the float **1.5**, omitting **1.0** — the only float where the two disagree — and the test was shaped
  around the same gap, so the suite was green with the defect in it.
  **(2) an ABSENT nullable path field was ACCEPTED natively and REFUSED by the reference** (its
  predicate is `typeof v !== 'string' && !(nullable && v === null)`, and `undefined === null` is false)
  — measured, a manifest omitting `outputs.traceAbsPath` RAN natively.
  **(3) the globals allow-list was WIDER than the reference's:** measured key by key, the reference
  accepts only `version` and REFUSES `help`/`fast`/`reproducible`/`ledger`, each of which
  `manifest_option_flags` then silently DROPS — the issue-#159 defect reintroduced through the very
  allow-list written to prevent it.  ⇒ ONE entry.
  ★ **Plus a message-fidelity fix the needles rest on:** serde's `to_string()` disagreed with JS's
  `String(v)` on **four of five shapes** (`"1"`→`"1"` vs `1`; `[1]`→`[1]` vs `1`; `{a:1}`→`{"a":1}` vs
  `[object Object]`; explicit `null`→`undefined` vs `null`) ⇒ a `js_display` helper measured against the
  live reference, so one needle really does pin both tiers.
  ⚠ **T-15 bit FOUR times in this increment's own fixtures** — each broadening made a fixture stop
  being a valid manifest; `with_inputs` is now DERIVED from `envelope()` so it cannot recur.
- **★ AND THE CRITIC FOUND WHAT NO LENS COULD, including the gate-shaped hole: `launch`'s replay cannot
  see the native's top-level GLOBAL flags.** ⇒ **`--reproducible launch <m>` silently runs in
  THROUGHPUT** — measured byte-identical to a plain fast `mcmc` and DIFFERENT from `--reproducible
  mcmc` at iteration 27 — so the **audit/ledger tier is unreachable through the replay path**, and
  `options.gpu` in a manifest is refused *"not yet supported by the native binary"* though W6.A-3
  ported it two commits earlier.  ⛔ Invisible because `native-cli-launch`'s parity test compares
  **`out.sto` only** — the layer this repo has twice measured as BLIND to ULP-level ExecMode
  differences (T4.2: digest 4/4, trace 2/4, `out.sto` **0/4**).  Third recorded instance.
- **★ W6.A-18 THEN SHIPPED (same day), and the fix is a SINGLE AUTHORITY rather than a second source of
  truth.**  The global preamble is extracted as `apply_globals(cli, prior_reproducible, prior_gpu)`,
  called by `dispatch` (from `false`/`Neither`) and by a new `dispatch_replay` (from the LIVE state,
  read via `detgemm::is_reproducible()` / `exec_mode::gpu_policy()` — the authorities that already hold
  it), so the replay MERGES rather than resets and a manifest that says nothing cannot UNDO a
  command-line `--reproducible`; `native_flags` now CHAINS the top-level command's arguments, a
  derivation rather than a list.  ✔ MEASURED both directions plus the control: `--reproducible launch`
  trace == `--reproducible mcmc` trace, plain `launch` == plain `mcmc`, and **the two DIFFER** — the
  control that makes those two distinguishable assertions rather than one.  ★ **GATED ON THE TRACE**,
  proven to bite by reverting both halves — and the decisive observation is that the **four
  PRE-EXISTING cases in the same file stayed GREEN**, i.e. the blindness measured rather than argued.
  ⚠ ONE residual NAMED: `gpu: "both"` (the native's 3-valued spelling) is still dropped, because the
  spec types `gpu` as a BOOLEAN and both tiers' `coerceOption` map a string through `v === 'true'`
  identically — the difference is that the reference's `launch` passes options to the mcmc action
  DIRECTLY while the native reconstructs an argv from overrides-vs-defaults.  `gpu: true`, the only
  spelling either WRITER emits, works.
- **⛔ AND THE CRITIC CAUGHT ME CORRECTING THE FALSE `rho` CLAIM IN ONE OF ITS THREE COPIES** — the
  plan row even REASONED FROM the false premise.  All three now agree.  That is this file's own
  update-together rule, violated inside a single commit's deliverables.
- **GATES:** cargo **359** / 0 (+11: 5 integration, 3 snapshot, 3 launch) · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · tier-1 **367/367 suites, 3235/3235** · the 12
  `native-cli-resume*`/`launch` suites **47/47** · all three clippy seam-gates 0 · typecheck 0 · the
  real 253-key reference-written manifest and both COMMITTED manifest fixtures (310 and 309 keys) still
  pass, and the frozen golden artifact still hits its PRE-EXISTING W1-5 refusal.
  ⚠ One of my own assertions went red on its first full run and the reason is worth keeping: the new
  message deliberately says *"not a corrupt file"*, so `!msg.contains("corrupt")` fails on the very
  sentence it blesses — a negative needle must be the OTHER message's distinctive form, not a bare
  word.

### Rust-endgame Phase A, increment 8 — W6.A-3 + W6.A-6: two silent capability gaps (2026-11-25)
Plan `doc/plans/rust-endgame.md` §3 W6.A rows 3 and 6.  Both are faithfulness defects where the native
tier ACCEPTED a flag and then did not honour it — the shape this project's no-silent-fallback rule
exists for.
- **★ W6.A-3 — `--gpu` was a complete no-op, and the plan flagged the key claim as an INFERENCE, so I
  measured it first.**  ✔ MEASURED: `--gpu felsenstein` and `--gpu both` give `-o` output
  **BYTE-IDENTICAL** to a run with no flag, exit 0, **stderr 0 bytes** — every device kernel is
  `#[cfg(feature = "gpu")]` and compiles out of the canonical `--features cli` build.  (And
  `both ≡ felsenstein` byte-for-byte, independently confirming `gpu_smide()` has no call sites.)  ⛔ The
  consequence is worse than a slow run: **a GPU measurement taken with the canonical binary is a
  guaranteed FALSE NULL that looks like a successful run.**  FIX: `exec_mode::gpu_compiled_in()` as the
  single source (the `[[bin]]` and the lib are one package and would otherwise each carry their own
  `cfg!`, i.e. two answers that agree only by habit) + a WARN-and-continue.  ⚠ **Warn, not refuse:** the
  reference's own `--gpu` help says it *"falls back to CPU/WASM per-op if none is available"*, so
  refusing would narrow a capability D-C protects.  The run now also lands in ordinary Throughput rather
  than a `GpuF32` mode nothing reads — on that branch `set_reproducible` was never called at all.
- **★★ AND THE OWNER'S NUDGE — *"A GPU should be available on this machine"* — FOUND THE OTHER HALF,
  which the first fix missed.**  ✔ It is: 2× RTX 2080 Ti, and `wgpu_host_can_run_an_identity_kernel`
  passes.  So I built `--features 'cli gpu'` and MEASURED the branch I had not tested: on a build that
  CAN offload, `--gpu` **still declined SILENTLY** — output byte-identical to a plain run at 10 columns
  AND at 600, exit 0, stderr 0 bytes.  FOUR preconditions can decline (non-identity obs table /
  mixture / below the 500-column crossover / no device) and the user was told about none.  ⇒ the engine
  RECORDS the gate's first outcome (one relaxed atomic, first-writer-wins, off the hot loop) and the
  CLI REPORTS it once.  ★ **The report then corrected MY OWN wrong conclusion**: I had recorded *"no
  offload even above the crossover"* from a byte-identical `-o` — this repo's own `out.sto`-is-blind
  trap, which it has recorded twice and I walked into anyway.  The TRACE differs from **iteration 1**,
  worst `|ΔlogL| = 4.26e-04`, exactly the ~1e-3 f32 perturbation the tier advertises.  **The GPU path
  WORKS**; what was broken was that nothing said so.  ⚠ `set_gpu_fels_min_cols` still has no caller and
  no flag, so the crossover cannot be lowered — named, unfixed.
- **⛔⛔ RETRACTED SAME DAY — "the Audit tier is NOT cargo-feature-independent" WAS FALSE, and the
  defect was MINE.**  I wrote here that under `--features "cli gpu"` `mcmc/base-dna`'s digest read
  `…461` against a frozen `…460`, "ONE ULP at `exec_mode: Audit`", and filed it as its own bisection.
  ✔ **MEASURED two independent ways: the Audit tier IS feature-independent.**  The two binaries differ
  only in the recorded `cargo_features`; on that cell they produce the SAME digest `…461` — which is
  also the FROZEN value — plus byte-identical `out.sto`/`trace.tsv`/`move-stats.tsv`, and `golden
  verify` reads `KNOWN DEFECT=3 OK=41` exit 0 under BOTH.  Corroborated by disassembly:
  `ReversibleExp::exp_at` is **1525 instructions identical on both sides** bar five constant-pool
  addresses (`vfmadd 0`, `ymm 0`, `mulsd 9`, `addsd 15` each).
  ★ **The real defect:** `golden_mcmc.rs:444` asserted `detail.contains("toolchain provenance:
  IDENTICAL")` — **the ONE place a provenance field decided pass/fail**, which `rust/build.rs`'s own
  docs forbid.  Now branch-aware against an INDEPENDENT whole-struct comparison (not
  `differing_fields` — that would be self-referential), with the other branch pinned by a new
  constructed-difference test so it cannot go dead on a canonical build.  ⚠ `exec_mode` is in that
  block too and is a process GLOBAL, so the old form was equally sensitive to an `ExecModeGuard` leak.
  ★★ **HOW I GOT IT WRONG, the reusable part: `…460` was the control test's OWN synthetic
  perturbation** (`golden_mcmc.rs:428` flips the last nibble so the harness has something to notice).
  I read the digest line out of the panic message of a **different assertion**.  ⇒ **a panic prints
  the whole report, not the failing predicate — identify WHICH assertion failed before attributing the
  numbers it displays.**  A second tell I had and did not use: a real engine divergence would have
  failed `golden verify`, and it never did.
- **THREE REAL FINDINGS SURVIVED that retraction.**  ✔ **A clippy coverage hole, FIXED:**
  `src/wgpu_host.rs` + all of `src/wgpu/` are our source behind `cfg(feature="gpu")`, so **no clippy
  invocation had ever compiled them** — and MEASURED, a `gpu` build **links `libm.so.6`** and imports
  ~12 double-precision symbols via naga/glow/ash where the `cli` build imports **ZERO**, so a bare
  `f64::exp` escaping the lint would bind the SYSTEM libm on exactly the build the lint could not see.
  CI now runs a **third** clippy at `--features "cli gpu"`; it passes, i.e. the hole was real and is
  empty.  ✔ **A Pattern-8 claim inside the correctness seam, FIXED:** `detm.rs` + `clippy.toml` both
  said `powi` is *"IEEE-754 correctly-rounded"* — it is not an IEEE-754 operation at all (`llvm.powi`
  expands to a multiplication chain whose association is an optimisation decision), and that false
  claim is what kept it **unbanned** while its sibling `powf` was banned all along, so `x.powi(3)`
  would have sailed past.  Now banned (proven to bite); the single call site, a `0.5·2^i` grid, is
  repeated doubling, which IS exact.  ⚠ **RECORDED not fixed:** minting from a `gpu` (or `wasm`) build
  would freeze `cargo_features: ["cli","gpu"]` into a cell and make the provenance differ for everyone
  else permanently.  ⛔ **DECLINED:** hoisting the cfg block out of `engine/likelihood.rs:1334` — it
  does grow `log_sub_history` **568 → 1509 instructions**, but the float-bearing callees are
  byte-size-identical, the `vfmadd/ymm/mulpd/addpd` census is 0 on both, and `fma_enabled: false` +
  SSE2-only leaves LLVM no legal reassociation; a hot-path edit + full backstop re-run to make
  structural a property already measured to hold.
  ⚠ **Operational foot-gun, measured:** `cargo test --features "cli gpu"` writes to the SAME
  `rust/target/release/evolmoves` the 73 `native-cli-*` suites spawn, so running the gpu tier silently
  swaps the binary under every one of them.  Both `--gpu` gates are feature-AWARE and say which build
  they need.
- **W6.A-6 — `calibrate-weights --alphabet` was clap exit 2**, so a command line copied from the
  reference (whose `-m` help says *"If omitted, a built-in model is used for the --alphabet (protein
  defaults to LG)"*) died as a parse error.  IMPLEMENTED rather than refused by name: `-m` is optional
  and the modelless path goes through the SAME `build_modelless_params` the `mcmc` A3 path uses, so
  there is one authority for *"what model do you get with no `-m`"*.
- **★ AND IT SURFACED A THIRD CROSS-TIER DIVERGENCE CLASS, measured: FLOAT FORMATTING AT AN EXACT TIE.**
  Rust's `{:.3}` rounds **half-to-EVEN**, JS's `toFixed(3)` rounds **half-AWAY-from-zero**, so the same
  number prints differently on a `.0005` boundary — ✔ `4.0625` → Rust `4.062`, JS `4.063`, while
  `4.0615`/`0.4375` agree.  ✔ Observed live: modelless `calibrate-weights` at seed 42 prints `esjd`
  4.062 vs 4.063 while **`topoESS`, `accept%` and `frozen%` are identical at that seed and every
  statistic is identical at seeds 7 and 11** — the chain agrees, only the rendering differs.  **30**
  `{:.N}` sites make it a CLASS, and it is invisible today (no cell freezes a rendered table) but
  becomes a **false ENGINE CHANGED** the moment one does — which W3.A's subcommand tranche will.
  Recorded in the plan's W6.B register with the choice named, to be made BEFORE a cell freezes a table.
- **⛔ W6.A-5 RE-SCOPED, XS → M, and the defect is NOT the missing flag.**  ✔ MEASURED on a DNA FASTA
  with `N` and `?`: the reference RUNS it (tidying `?` → `N`) and `--strict-input` makes it REJECT; the
  **native rejects BY DEFAULT** (`Symbol 'N' not in alphabet ACGT`).  So the native `init` is already
  stricter than the reference's default — a capability NARROWING — and adding the flag alone would make
  it a silent no-op, the very shape W6.A-3 just repaired.  The real work is TS's two-part decode, and
  part (2) is why it is M: the observed extended index must be RESTORED before the warm start is
  written (TS does this for issue #41), or the native silently prints the collapsed representative and
  changes the user's data, which is worse than refusing.
- **GATES:** cargo **347** / 0 · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` · `native-cli-flag-surface`
  **21/21** (three new, each asserting the DEFAULT stays silent so the warning cannot become noise, and
  that the `--gpu` run's chain is byte-identical to the plain one) · clippy 0 · typecheck 0.
  ⚠ The `--gpu` gate deliberately does NOT use the suite's `runNative` helper: that prepends
  `--reproducible`, and `--gpu × --reproducible` is a DIFFERENT pre-existing refusal — using it would
  have made the test green against the wrong code path.

### Rust-endgame Phase A, increment 7 — W4-1/-2/-3: the absolute oracle's one-sided edges (2026-11-25)
Plan `doc/plans/rust-endgame.md` §3 W4 rows 1/2/3.  The mpmath tier is the ONLY instrument that can see
a kernel defect TS and Rust SHARE — and after retirement it is the only independent oracle at all — but
its coverage had **one-sided edges**: nothing below `t = 1e-9`, nothing above `t = 1`, and the probe that
BISECTS the expm pipeline existed only for the three hardest generators and neither simple one.
**24 cells → 30.**
- **★ W4-1 (`expm-lg08-t1e-17`) LANDED ON A KNOWN, DELIBERATELY-UNFIXED DEFECT, from outside.**  #190
  measured the pre-fix eigensolve **2.1e+05** relative wrong here, and the shipped identity-explicit
  `expm1` form was written for exactly this regime — which had no cell.  ✔ MEASURED: the true `P` is
  `I` to 60 digits, and the engine's worst entry is **exactly 2⁻⁵³ at `P[9][9]`** — state 9 being one
  of the **three LG08 states the `+I` zero-generator finding names** as having a lossy `√π`
  multiply-divide round-trip.  So an instrument sharing no code with either tier independently
  reproduces that signature, at a branch length no cell reached.  ★ That round-trip is NAMED-NOT-FIXED
  in this file (removing it would shift `exp(Q·t)` by up to 1 ULP for every model on BOTH tiers at
  once) — this cell is now what makes that change VISIBLE the day someone takes it.  It passes at 0.050
  of bound, so it is an observation, not a declared defect.
- **★ W4-2 (`t = 10`, `t = 100`, plus GTR-DNA4 at 10) MEASURES THE `t`-INDEPENDENCE CLAIM AT THE END
  WHERE IT WAS NEVER CHECKED.**  Every one of the 13 pre-existing expm/log-expm cells was `t ≤ 1`, yet
  a chain under no branch-length prior reaches long branches — #196 was found because one sampled
  **100281**.  ✔ MEASURED on LG08: the engine's ABSOLUTE error is essentially CONSTANT — 2.665e-15 at
  t=1, 2.588e-15 at t=10, 2.668e-15 at t=100, **the same entry `P[12][12]` each time** — while the
  derived bound grows LINEARLY in `t`, so the fraction falls 0.184 → 0.021 → 0.002.  That is the
  stage-1 identity-explicit form's advertised property (*"the error becomes t-INDEPENDENT"*) confirmed
  two decades of `t` away from where it was first measured.
- **W4-3 gives the BISECTING probe its two simplest generators.**  `rate-matrix-zero` is the family's
  only `rate-matrix` cell with an `Exact` bound — **420 entries, `allowed 0.000e0`, worst 0.000** — so
  it is a true base case: if it fails, the defect is in the construction PLUMBING (the diagonal fill,
  the unit-rate guard, the π pass-through), not in arithmetic.  `rate-matrix-gtr-dna4` (0.185 of bound)
  is the generator the five `expm-gtr-dna4-*` cells exponentiate, so a DNA failure can now be localised
  to the generator or the exponential — the one thing this probe is for.
- **⛔ THE GENERATOR-SHA GUARD FIRED, and that is why this increment is 30 re-mints rather than 6.**
  Adding cells means editing `kernel_oracles.py`, and its sha256 is recomputed in Rust at load — so the
  moment the file changed, `golden verify` read **`GOLDEN UNTRUSTED=24`**.  Working as designed; the
  cost (one ~75-min mpmath regeneration, dominated by the two A=61 ECM cells) is the price of the
  guard and is worth stating so the next W4 batch budgets for it.
- **✔ T-15, measured not argued: the re-mint moved NOTHING.**  Zero of the 24 existing cells' frozen
  bits changed, and `engine_at_mint` is byte-identical cell by cell — only `derivation.generator_sha256`
  and the mint date moved.  ⇒ the W1-7 guard correctly reports *"no frozen answer moved"* with 38
  byte-identical cells, which is the first real exercise of the kernel-schema repair it had just had.
- **★ AND IT CAUGHT A STALE FIGURE IN THIS FILE.**  The live separation is **worst green 0.467**
  (`gamma-rates-k4-a0.1`), closest declared defect 425× ⇒ a gap of **9.1e2×**.  The 2026-11-21 entry
  claiming *"worst green 0.250"* was WRONG WHEN WRITTEN — that cell's `at_mint` is 0.4666 in the copy
  committed the same day — not merely aged.  Corrected in the T4.ABS landmark.
- **GATES:** cargo **347** / 0 · `golden verify` exit 0 **`KNOWN DEFECT=3 OK=41`** · the kernel count
  floor re-measured 20 → **30** (a floor that lags the family is one a deletion can slip under) ·
  tier-1 367/367 · typecheck 0.  ⛔ No Rust engine source touched — the only non-test change is the
  python generator, which runs offline.

### Rust-endgame Phase A, increment 6 — W1-7: the RE-BASELINE guardrail (2026-11-24)
Plan `doc/plans/rust-endgame.md` §3 W1-7, the last W1 row — "old R-B's named-but-unimplemented
control".  ⛔ Golden VERIFICATION is already gated transitively (CI's `cargo test --features cli` runs
the three golden tiers), so an ENGINE CHANGE cannot merge unnoticed.  What was unguarded is the
opposite move: making a failing tier green by re-minting or `golden regen`-ing the cells until they
agree — which converts a regression into a certification, **in a diff that reads as data**.
- **`scripts/golden/rebaseline-guard.ts`** (the pure decision, imports NOTHING so a jest test can
  import it) + **`rebaseline-guard-cli.ts`** (the git shell; `import.meta.url` lives only there,
  because the repo is `"type": "module"` and jest transforms to CJS) + a `rebaseline-guard` CI job.
  More than **`MAX_SILENT_MOVED_CELLS` = 2** frozen answers moving in one range needs a
  `GOLDEN-REBASELINE: <reason>` line in a commit message.  ⚠ The ceiling is deliberately NOT zero: one
  answer moving is the ordinary consequence of a reviewed accuracy fix (the γ batch was right to move
  four), and a routine attestation is not an attestation.  Every moved cell is REPORTED either way.
- **★ THE SIGNAL IS THE FROZEN SHA, and that choice is MEASURED rather than obvious.** The tempting
  signal is `minted.oracle == "rust-regen"` or a grown `history[]` — but those track a `golden regen`
  ONLY: measured on this tree, `cli/import-sidecars` has `history: 0` after being minted TWICE while
  `mcmc/base-dna` carries `history: 2`.  A RE-MINT that moves the frozen bytes is invisible to a
  history-based check, and a re-mint is what an author reaches for first.  Comparing
  `artifacts[].sha256` (and the inline `value` of `trajectory-digest`/`exit-code`) sees every shape.
- **★ WHICH FILES ARE CELLS is read from `INDEX.json` on BOTH sides of the range, never inferred from
  the filename** — ⛔ measured: `cli/import-manifest`'s ARTIFACT is `import-manifest.manifest.json`,
  which any `endsWith('.json')` rule classifies as a cell.  Taking the union of the two revisions'
  `file` fields also keeps a cell RENAMED or DELETED in the range recognisable.
- **✔ VALIDATED AGAINST REAL HISTORY, which is stronger than the plan's acceptance condition.** The
  plan asks for "the check fires on a synthetic 10-cell regen" (pinned, and it does).  Run against the
  **γ batch** (`42468cda`), a genuine 4-cell re-baseline, it FIRES with exit 1, names each cell layer
  by layer — and the layers it names are `trace.tsv` + `trajectory-digest` with `out.sto` UNMOVED,
  independently reproducing this repo's own measurement that `out.sto` is the blind layer — while
  correctly filing the 8 same-commit `cli`/`kernel` edits as PROVENANCE-ONLY.
- **★★ ITS OWN ADVERSARIAL REVIEW FOUND TWO HOLES, BOTH MEASURED ON REAL HISTORY, BOTH NOW CLOSED.**
  **(1) The guard was STRUCTURALLY BLIND to the `kernel` family — 24 of 38 cells.** A `KernelCell`
  carries no `artifacts` array (its frozen answer is `oracle.values_hex`), so `frozenIdentities`
  returned an EMPTY map and every kernel cell was filed under *"provenance-only edits (every frozen
  sha identical)"* — a label that is not merely wrong but unmeaning, since a kernel cell contains no
  sha256 at all.  ✔ I hit it myself the same hour, re-minting all 24 for W4.  ⇒ both schemas are read,
  and **`known_defect` is an identity too**: a kernel cell cannot be `golden regen`-ed, so the only
  two ways to make a failing one green are a re-mint (moves the bits) or WIDENING the excuse — which
  nothing else can see (`kernel_question_digest` hashes probe‖params‖method‖dps‖bound;
  `derivation.generator_sha256` hashes the python script).  ⚠ Deliberately ASYMMETRIC: REMOVING a
  declaration is strictly stronger and is not reported — measured, because without that the γ batch
  reads as 7 moved cells rather than 4.
  **(2) A `git mv` LAUNDERED a re-baseline.** Keying on the repo PATH put a renamed cell in the
  never-counted `added` bucket, and `git diff --name-only` reports only the DESTINATION of a detected
  rename, so the source never entered the comparison.  ✔ Two reviewers measured the same A/B on the γ
  batch: unrenamed `exit 1, 4 cells`; `git mv`-ed `exit 0, "no frozen answer moved"`.  ⇒ the guard is
  **ID-KEYED** and no longer consults the diff at all — it walks both `INDEX.json` revisions, so git's
  rename heuristics are out of the trust path.  ✔ RE-MEASURED after the fix: both ranges now report
  the same 4 moved cells.
- **Also from that review:** the ceiling could be swept **2 → 9 with the whole suite green** (the only
  test reading it did so SYMBOLICALLY on both sides) while the job judges a PR using the PR's OWN
  constant ⇒ the literal is pinned, so a raise is a visible edit to a test that says why the number is
  what it is; the `removed` bucket named the wrong backstop (`check_index_sync` catches an ORPHANED
  artifact, but a clean deletion that drops the INDEX entry is index-synced — what refuses THAT is the
  per-family floors, measured to have zero slack in `cli` and `kernel`); the `frozenIdentities` comment
  claimed *"a hand-edited inline value moves the literal"*, false for all 7 inline artifacts since they
  carry a `sha256` too; and the `rust/tests/golden/**` CI paths entry was a strict NO-OP (`rust/**`
  already matches) whose justification was false — removed rather than left as decoration.
- **A provenance edit must not fire and a first mint must not fire**, both pinned; an UNPARSEABLE cell
  FAILS rather than being skipped, and a missing base commit exits 2 with an explanation rather than 0
  (T-17 — a guard that quietly passes on the one event shape nobody checked).  The CI `paths:` filter
  gained `rust/tests/golden/**`, because a PR that ONLY re-mints cells would otherwise match no filter
  and skip CI entirely — the exact change shape this guard exists for.

### Rust-endgame Phase A, increment 5 — W1-5: `import`'s manifest is deterministic AT SOURCE (2026-11-24)
Plan `doc/plans/rust-endgame.md` §3 W1-5; it also LIFTS §4.5's `import × manifest.json` refusal.  The
manifest is `import`'s primary output and the golden tier could not freeze it: a wall-clock
`timestamp` plus the absolute out-dir.  ⛔ Its only gate today
(`native-cli-import-manifest.test.ts`) compares the bytes through a FOUR-ENTRY REDACTION normaliser —
the `volatile_fields` shape §4.5 refuses BY NAME — and that gate **dies with TypeScript**.
- **★ THE ROW'S OWN SCOPE WAS WRONG IN THREE MEASURED WAYS, and that is the reusable part.**
  **(1) THREE volatile fields, not one** — `timestamp`, `gitSha` AND `evolmovesVersion`.
  **(2) The out-dir occurs 2-3 times, not 2** (3 on the cell's own fixture: `options.input`,
  `options.dates`, `inputs.inputAbsPath`), and the set is NOT fixed — `import.rs` loops over three trait-sidecar OPTION KEYS
  (`mascoDemeData`/`traitData`/`bdmmDemeData`) pointing at the single `trait.tsv` it writes, so a
  fixture activating one carries a fourth occurrence.  **(3) `gitSha` is the worse field:**
  `read_git_sha` runs `git rev-parse HEAD` in the INHERITED cwd, so a frozen value equals HEAD-at-mint
  and goes red on the NEXT COMMIT — and is `null` for anyone verifying from outside a repository.
- **THE FIX — `--no-provenance`, on BOTH tiers, same spelling.** It skips the three stamps so each
  falls through to the builder's own default (`"0.0.0"` / `null` / `""`).  ⛔ **NOT a redaction list:**
  `manifest_builder.rs` needed NO change at all (it already takes all three via its config — the
  `__build-manifest` shape, a hidden subcommand that reads no clock and whose own gate is green
  byte-for-byte); only the two CALL SITES stamped.  The generator simply stops fabricating provenance
  it was not given.  ★ **Why BOTH tiers rather than a native-only switch:** a golden cell is minted by
  byte-equality against the reference, and both tiers stamp a wall clock — the same behaviour, never
  the same value — so determinism had to be reachable **from the CELL'S OWN ARGV, on both legs**.
  `--reproducible` could not carry it (`run_cell` prepends it to the native leg only, and MEASURED it
  is a no-op for the manifest).  Nothing reads those fields back — verified by grep across
  `ts/`, `rust/`, `web/src/`, `scripts/` and `ts/ledger/`: the three are written and type-declared, never
  read.  ⚠ The MECHANISM is not "both readers are equally narrow": TS's `readManifest` also validates
  `manifestVersion !== 1` and `command !== 'mcmc'` before touching those objects, which the Rust
  `build_mcmc_argv` reads at all — a separate asymmetry, recorded rather than smoothed over.
- **MEASURED:** two native runs byte-identical in token form; native == reference byte-for-byte (327
  lines, 0 differing); the three fields reading the defaults; **0 residual absolute paths**.
- **★ A PLAN CORRECTION, and it reverses a rule the previous increment wrote: §4.5's claim that the
  out-dir half *"has no normalisation answer"* is MEASURABLY FALSE.**  W1-3's token-reverse
  substitution covers it completely, and it is NOT the redaction shape that section forbids, on three
  CHECKABLE counts: **(a)** it rewrites ONLY strings the HARNESS supplied — every pair comes from the
  render map, so a value the tool computed independently cannot match; **(b)** it is LOSSLESS, where a
  `volatile_fields` list is definitionally lossy (`{{in:lg}}` / `{{in:lgc10}}` stay distinct where
  `<path>` would collapse them); **(c)** the properties worth asserting SURVIVE — MEASURED, the
  reference writes its file list RELATIVE while the native writes ABSOLUTE, and that difference does
  not match the map, so normalisation cannot hide it.  ⇒ `NORMALIZABLE_LAYERS` (a 2-name
  allow-list) is GONE, replaced by `PROCESS_TEXT_LAYERS` (the layers residual-scanned
  UNCONDITIONALLY) plus **the property of the BYTES the list was actually protecting**: a normalised
  layer must be valid UTF-8, since `PathNormalizer::apply` round-trips through a lossy decode and
  would otherwise freeze U+FFFD corruption AS THE ANSWER.  Gated, non-vacuous, and hoisted to a
  PRE-PASS so the refusal names the cause (sitting in the artifact loop it surfaced as an unexplained
  native-vs-reference size mismatch) and so it also covers a NATIVE-ONLY layer, where no certification
  fires at all.  One lib test was RE-BASELINED rather than deleted — its own wording (*"widening this
  list is a design decision, not a tweak"*) was the warning it deserved.
- **NEW CELL `cli/import-manifest`** (11 instruments, incl. `"timestamp": ""` and `"gitSha": null` as
  the W1-5 regen guards, and `{{outdir}}/input.sto` at **≥2** because both repoint sites must survive)
  + **import-B4**, a jest describe that RENDERS THE CELL'S OWN ARGV.  On ITS fixture it is strictly
  stronger than the 13 pre-existing per-XML rows — they are blind to a divergence in any field they
  rewrite — but it is WEAKER in fixture coverage (1 XML vs 13), so it does not subsume them and they
  stay.  ⚠ "Strictly stronger" alone was a subsumption word used for a one-dimensional improvement; an
  adversarial review caught it in three places, including a committed provenance field.  ★ MEASURED,
  they hide a real one — `evolmovesVersion` **1.0.0 native vs 0.0.0 reference**.  ⚠ `-q` IS in the
  cell's argv: the conversion WARNs are the SIBLING cell's question, so the two cells divide the
  subcommand's answer rather than both carrying the same stream.
- **★ A CAPABILITY GAP FOUND THROUGH THIS INCREMENT'S OWN HELP TEXT, and DEFERRED-BY-NAME.** `import`
  advertised *"a runnable run-manifest"*; MEASURED, the native `launch` REFUSES every imported manifest
  (*"manifest has no outputs.outputAbsPath"*) while the reference RUNS it — `import` writes
  `outputAbsPath: null` because it converts an analysis rather than choosing where a later run writes,
  and `ts/cli/evolmoves.ts:2199` treats null as *"no `-o`"*.  ⛔ **Omitting `-o` in `launch` does NOT
  fix it:** the native `mcmc` declares `--output` REQUIRED, so the argv then fails clap with a usage
  dump (exit 2) — measured by building it both ways, and strictly worse than a named refusal.  The real
  item is **`mcmc --output`'s ARITY** (three sinks need the reference measured: the history,
  `--samples`, `--rate4site`'s prefix) ⇒ a W6.B PORT row.  Shipped here: the refusal NAMES which tier
  is narrower, gated by `a_null_output_sink_is_refused_naming_the_mcmc_arity_gap`, and the help text
  drops the over-promise.
- **TWO CROSS-TIER DIVERGENCES RECORDED, NOT FIXED** (now in the plan's W6.B register, each with its
  OWN attribution rather than a shared one): `readEvolmovesVersion()` resolves `package.json`
  through **`__dirname`**, which does not exist under ESM, so EVERY `npx tsx` manifest silently claims
  `0.0.0` (under jest it returns 1.0.0 — jest transforms to CJS — which is why `cli.test.ts` only
  asserts `typeof === 'string'`);.  ⚠ **The second one is NOT a TS defect and that attribution is
  CORRECTED here:** TS `import -q` prints the "Wrote N file(s)" footer while the NATIVE suppresses it
  (native stderr 0 bytes, TS 7 lines) — i.e. the native suppresses strictly MORE, and each tier matches
  its OWN help (TS: *"Suppress the warnings / unsupported-construct report on stderr"*, the narrow
  scope; native: *"Suppress the stderr notes"*, the broad one).  Under "TypeScript is the executable
  spec until retirement" the NATIVE is the tier that narrowed, so this is an open faithfulness
  divergence with the direction undecided, not a reference bug — an adversarial review caught the
  mis-attribution.
- **★ THE ADVERSARIAL REVIEW'S STRONGEST FINDING: the cell's instruments could not tell this conversion
  from THREE SIBLING FIXTURES.**  4 lenses → 33 candidates → 85 refute-by-default verdicts.  MEASURED
  with the production predicate: all 8 original instruments PASS on `b-exponential-growth-coalescent`,
  `c-bdsky-serial-epi` and `g-dated-tip-coalescent` — conversions that differ in the CLOCK and the TREE
  PRIOR, the two things this fixture exists to pin.  `"timeTree": true` holds for 13/13 corpus fixtures
  and `"gtr": true` for 10/13, so neither carried fixture-specific information, and the fixture's own
  `.expected` file states its discriminator as a NEGATIVE (*"NOT --strict-clock"*) which nothing read.
  ⇒ THREE model-semantics instruments added, and — because measuring a discrimination ONCE in a `why`
  is exactly what let eight instruments look like coverage — a cargo gate
  (`the_import_manifest_cell_rejects_its_sibling_conversions`) that runs the REAL predicate over each
  sibling's REAL conversion and requires every one REJECTED (b by 2 checks, c by 2, g by 1).  ✔ Proven
  to bite: with the three removed it fails naming the sibling. ⇒: `"strictClock": false` positively (MEASURED: the three
  siblings all say `true`), plus `"bdsky": true` and `"growthCoalescentExp": true` required ABSENT —
  the only way to assert "the DEFAULT constant coalescent", which sets no flag.  ✔ **All three siblings
  are now REJECTED** (b fails 2 checks, c fails 2, g fails 1), and the frozen bytes did not move
  (sha `523e8a59…` before and after), so the cell's answer is unchanged and only its instruments grew.
  ⚠ `layer-min-lines` was ALSO exposed as near-vacuous — `manifest_builder` emits all 310 option keys
  unconditionally, so the count is a function of the option SPEC (326-327 across all 13 XMLs) — and its
  `why` now says so instead of claiming to guard the conversion.
- **Also from the review, each measured:** the jest renderer had become a FOURTH replica of the
  sink-token map (and the two jest copies silently passed an unknown token through as a literal, where
  the Rust one refuses) ⇒ one shared `__test_helpers__/golden-cell-argv.ts` with a LOUD refusal, plus a
  TIER-1 drift guard (`golden-cell-argv.test.ts`, 6) that reads `SINK_TOKENS`, `SINK_TOKEN_PREFIXES`
  AND the `render_sink_token` match arms OUT OF THE RUST SOURCE — ✔ proven to bite by re-introducing the
  exact W1-4 drift (`{{hash}}` → `h`), which it reports as *"Expected /w/trajectory.hash, Received
  /w/h"*;
  `mint.ts` did the same lossy UTF-8 decode one step UPSTREAM of the new Rust guard, so it could have
  reported two different byte streams EQUAL and handed the writer a U+FFFD-corrupted file ⇒ the same
  check, at the point of damage; the `"gitSha": null` instrument cannot refuse the regen its `why`
  claimed (a `git`-less environment yields the same `null`) ⇒ scope corrected, with `timestamp` named
  as the member that does refuse; and `ci.yml`'s timeout-justifying measurements were stale by 9 cargo
  tests.
- **★★ AND THE COMPLETENESS CRITIC FOUND THAT TWO COMMITTED PROVENANCE FIELDS WERE ASSERTING A
  REFUSAL THAT DID NOT EXIST — measured, not inferred.**  `write_cell` evaluated content instruments
  only for a REFUSAL cell and only on `stderr.txt`, so **`golden regen` — the one write path with no
  reference certification at all, and the one the cells' own `why` fields name — froze whatever the
  engine said and exited 0.**  ✔ REPRODUCED: dropping `--no-provenance` from `cli/import-manifest`'s
  argv and regenerating wrote a live wall-clock `timestamp` and reported success.  (The next `verify`
  caught it, so the guard was DEFERRED, not absent — but *"this predicate is what refuses a regen"*
  was a Pattern-8 claim inside the one field a reader cannot check.)  ⇒ `check_content_instruments`
  now runs for **every layer of every write mode**, over the bytes that get FROZEN (so a normalised
  layer's token-form needles still apply).  ✔ The same reproduction is now refused AT THE REGEN,
  printing the instrument's own `why`.  **T-15 measured row by row before shipping: all 14 `mcmc`+`cli`
  cells still regen cleanly and `golden verify` is unmoved.**  The third copy of the false claim — the
  `NonVacuity::content` doc, which had promised this since R1e — is corrected in place rather than
  deleted, because the gap between what a doc promised and what the code did is the thing worth
  reading.
- **Two more the critic measured, both now gated.**  **(a)** The residual-scan widening to EVERY layer
  — the increment's own stated safety property — was asserted by NOTHING: reverting it left all 17
  test binaries byte-identical in pass/fail, because no test minted an UNDECLARED sink-file layer
  carrying a rendered path.  **(b)** `residual()` substring-matched with no path boundary, so a
  PRISTINE regen against a golden tree at the relative root `gt` was REFUSED — `gt` occurs inside
  `"gtr": true` — and the refusal then stated confidently that *"the render map does not know the path
  that survived — it is one the binary made itself"*, prescribing work on a defect that does not
  exist.  ⚠ W1-5 raised that reachability sharply: before it only process STREAMS could be normalised,
  now a JSON manifest full of ordinary English words can be.  ⇒ `contains_at_path_boundary` (a match
  counts only where the next character cannot continue the path component), and one gate pins both:
  the undeclared-sink refusal, `gt`-inside-`gtr` NOT refused, and `gt/` still refused.  Both proven to
  bite by reverting them.
- **GATES:** cargo **347** / 0 · `golden verify` exit 0 `KNOWN DEFECT=3 OK=35` · `native-cli-import*`
  **31/31** · tier-1 365/365 suites 3208/3208 · clippy (lib + cli) 0 · typecheck 0.  ⛔ No backstop run, and the
  reason is MEASURED rather than argued: **two full `wasm-pack` builds — HEAD and this working tree —
  produce a BYTE-IDENTICAL `evolmoves_bg.wasm`** (sha256 `28249a54850e2072b7…` both), which is the
  strongest available proof that the TS leg cannot have moved and makes the 93-minute backstop a
  formality.  ⚠ It was worth measuring rather than asserting: an earlier version of this line said
  *"the only Rust source touched outside the `[[bin]]` is `cli/golden.rs`, which is
  `#[cfg(not(target_arch = "wasm32"))]`"* — FALSE once `launch.rs` moved, since `cli/launch.rs` IS
  compiled into the cdylib (it carries no `#[wasm_bindgen]` export and its only caller is the native
  `[[bin]]`, so it is dead code there, but the blanket claim was stale).  Caught by checking it, not
  by a gate.

### Rust-endgame Phase A, increment 4 — W1-4: the `{{outdir}}` DIRECTORY sink (2026-11-23)
Plan `doc/plans/rust-endgame.md` §3 W1-4 (sized XS; the refactor it forced was not).  `import -o` is the
one sink shape the harness could not express: `{{out}}` is one FILE and `{{outprefix}}` is a stem its
siblings EXTEND (`<prefix>.clades.tsv`), whereas `import` creates a DIRECTORY and writes up to four
files INSIDE it — so no `import` cell could be frozen at all.
- **`{{outdir}}` + an `outdir:<name>` layer tag** whose path derives from that argv token, exactly like
  `outprefix:`/`file:`, so there is no second list to keep in step with `argv` and a cell declaring a
  layer whose sink it forgot is told WHICH token is missing.  ⚠ Rendered as a path that does NOT yet
  exist: `import` calls `create_dir_all` itself, and pre-creating it would hide a subcommand that
  stopped doing so.
- **NEW CELL `cli/import-sidecars`** — ✔ MEASURED: both deterministic sidecars (`input.sto`,
  `dates.tsv`) are byte-identical native == reference.  ⚠ `manifest.json` is not frozen by THIS cell —
  it has its own, `cli/import-manifest`, shipped the next day by **W1-5** (see the increment-5 landmark
  above).  ⛔ The forward-looking half of this bullet was STALE within a day and an adversarial review
  caught it: it said the manifest *"stays refused per §4.5 … normalising a sink FILE would be the
  redaction shape that section forbids, which is why `NORMALIZABLE_LAYERS` excludes sink files"* — W1-5
  REVERSED that rule with three measured counts and the named constant no longer exists.
- **★ Its `stdout.txt` is `certified_by: "ts-cli"` IN TOKEN FORM, and that is the increment's real
  payoff.** `import`'s entire stdout is a path, so the two legs — which render into DIFFERENT
  directories — have RAW stdout that differs BY CONSTRUCTION while the token forms are EQUAL (measured
  both ways).  ⇒ this cell is the END-TO-END gate on the normalised-layer certification that W1-3's own
  completeness critic proved had none.  The frozen bytes are 25: `{{outdir}}/manifest.json`.
- **★ The driver's "unexpected stderr" refusal was WRONG for `import`, and the fix is a rule not an
  allowance.** Its WARN lines ARE the answer — including the one telling a BEAST user to add
  `--electric-monk` to reproduce BEAST's FIXED-alignment semantics.  That is the most consequential
  thing the subcommand says, and losing it would change what every converted run MEANS while every
  sidecar byte stayed identical, so no other layer can see it.  ⇒ stderr is frozen too (`recorded` +
  normalised, with that flag as a needle), and the rule became *"unexpected stderr is noise UNLESS the
  cell FREEZES it"* — declared per cell from the index rather than via an allowance TABLE, which would
  be a hand-maintained list (T-6).
- **⛔ ONE REAL FAILURE, and it surfaced the right way.** `golden_cli.rs` carries its own small mirror of
  the layer resolver, and it **PANICKED BY NAME** the moment the first `outdir:` cell appeared — rather
  than silently comparing empty bytes and reporting the ExecMode premise as satisfied.  Fixing it
  exposed the deeper problem: that test deliberately BYPASSES `run_cell` (it must not pass
  `--reproducible`) yet compares against FROZEN bytes, which are TOKEN form for a normalised layer — so
  it reported the new cell as ExecMode-**SENSITIVE**, a false positive produced by normalisation, in the
  one test whose job is to say whether that premise still holds.
- **★ So the render + pair-recording was EXTRACTED to `render_argv_with_paths(spec, root, work)` — ONE
  derivation, two consumers, instead of a second replica.** (The residual-root replica had already
  drifted once, which is why a replica was not an option.)  ⚠ It touches the path EVERY cell runs
  through, so byte-neutrality was MEASURED not argued: the 33 pre-`expect_exit` cells' `golden verify`
  lines are byte-identical AFTER the refactor, and the `cli` ExecMode premise re-measured at **13 frozen
  layers across 6 cells**, of which **12 are COMPARED** (see the review bullet) and all 12 byte-identical
  with and without `--reproducible`.
- **★ THE ADVERSARIAL REVIEW FOUND A GATE-SHAPED HOLE IN THIS INCREMENT'S OWN CONTROL, plus two VACUOUS
  instruments.**  **3 lenses → 13 candidates → 39 refute-by-default verdicts (25 non-refuted) → a completeness critic**, 43 agents.  TEN candidates were remediated, TWO were REFUSED a fix with the reason recorded in the code (below), and one — a report that this cell DRIFTS on verify — turned out to be a measurement of the verifier's own deliberately EDITED copy of the golden tree (live: `ok cli/import-sidecars`, no drift line, exit 0).  **(a)** The ExecMode premise
  test **byte-compared the `recorded` stderr layer**: `cli/import-sidecars` is the FIRST NON-REFUSAL
  cell with a recorded layer, which DECOUPLED `is_refusal()` from *"has a recorded layer"* — the proxy
  the sibling `mcmc` control scopes on — so a WARN copy-edit, the one event `recorded` exists to
  tolerate, would have FAILED the test reporting *"ExecMode-SENSITIVE"*: a false cause with the wrong
  remedy attached, in the test whose only job is to say whether that premise still holds.  It now skips
  recorded layers and **COUNTS the skips** (T-17).  **(b)** `dates.tsv`'s `layer-min-occurrences
  "2016"` was satisfied by the TAXON NAME `v2016` ⇒ MEASURED: a names-only file with **NO DATES AT ALL**
  passes BOTH of that layer's instruments, so the regen guard (a content check's whole purpose — on a
  plain verify the byte freeze implies it) was VACUOUS.  Replaced by
  `layer-distinct-numeric-column-values-at-least` on column 1: **4** distinct dates on the real file,
  **0** on the degenerate one.  **(c)** `input.sto`'s `why` described a file that does not exist (*"3
  taxon rows, the `#=GF NH` tree"*; the real file has **4** rows and **ZERO** `#=GF` lines) — a Pattern-8
  lie inside a provenance field.  Also: the `cli` content-instrument floor had been left at 13 while its
  SIBLING layer floor was re-measured, so the new cell's **7** instruments were unasserted (floor re-measured 13 → **20**); and the
  ExecMode test asserted `status.success()`, which would have failed the first `cli` REFUSAL cell with
  the wrong diagnosis instead of comparing it (now the cell's own `expect_exit`).
- **TWO findings were REFUSED a fix, with the reason recorded IN THE CODE rather than in a review file.**
  The missing `panicked at` needle on `mint.ts`'s new stderr branch is PRINCIPLED, not dropped: for a
  cell with no `expect_exit` the guard of record is the EXIT-CODE equality check that runs BEFORE every
  stderr branch, and this crate is `panic = "unwind"` ⇒ a panic exits **101 ≠ 0** and dies there; the
  explicit needle exists on the REFUSAL branch only because a DECLARED non-zero exit makes exit-code
  equality unable to separate a declared exit 1 from a crash.  And **`cli/import-sidecars` is NOT
  drifting on verify**: one verdict reported `recorded-differs` with equal 686-byte lengths, but that
  was its own reproduction — it copied the golden tree to `/tmp`, EDITED the stderr artifact and
  resynced the sha to get past the tamper guard, which is a correct way to demonstrate the finding and
  not a reading of this tree.  Live: `golden verify` reads `ok cli/import-sidecars`, no drift line, exit
  0, and a second verifier measured the Throughput bytes byte-EQUAL to the frozen ones (sha
  `ff7da0cd…` both sides).  ⚠ Worth remembering as a reading hazard: a verdict's measurement may be of
  a CONSTRUCTED tree, so check which tree before treating it as a live fact.
- **★ AND THEN THE COMPLETENESS CRITIC FOUND THE REAL ONE: the cell's `gate_at_mint` WAS A LIE, and
  that is this tier's dominant risk arriving through the provenance field itself.**  The named gate
  (`native-cli-import-sidecars.test.ts`) runs `import … -q` — MEASURED: **stderr 1086 B → 0 B** — and it
  never reads stdout at all, while the cell's argv has no `-q` and freezes BOTH streams.  So `stdout.txt`
  — the layer this cell exists to be the end-to-end gate FOR — had **no pre-existing differential
  evidence whatsoever**, and the committed cross-check string *"the gate's argv IS the cell's argv
  (asserted, not assumed)"* was FALSE (the driver's check is one-directional: it looks for native-only
  sinks in the CELL, never for a flag the GATE adds).  ⇒ NEW describe **import-A2**, which **RENDERS THE
  CELL'S OWN ARGV out of `INDEX.json`** rather than retyping it, so *"the gate asks the cell's question"*
  is true BY CONSTRUCTION; it asserts the two tiers' stdout equal IN TOKEN FORM (and RAW-different, so
  the certification cannot go vacuous) and re-checks every recorded needle against BOTH tiers' stderr.
  Both new tests proven non-vacuous by perturbation (a bogus needle; a `-q` added to the cell argv).
- **★ The `ts_stderr_needles` REQUIREMENT was gated on `is_refusal()`, so the first non-refusal cell to
  freeze stderr shipped with ZERO cross-tier evidence — while the reference emitted the same sentences
  word for word.**  The evidence EXISTED and no mechanism asked for it.  The rule is now keyed on
  **FREEZING STDERR** in BOTH tiers (`golden.rs` load + mint, `mint.ts`), with a DECLARED NARROWING the
  only exemption, and the needle re-check is ONE function with two callers instead of a second copy.
  MEASURED and declared: the reference emits the UCLN clock WARN, the `--electric-monk` advice and the
  `Wrote 3 file(s) to ` summary verbatim (native stderr 1116 B vs reference 1148 B — the file list
  differs, native absolute vs TS `path.relative`, which is WHY the layer is native-only rather than
  byte-certified).  ⚠ T-15, measured: the broadening binds exactly ONE existing row — and it turned that
  row red at `golden verify` (`GOLDEN UNTRUSTED`, exit 4) until it was re-minted, which is the guard
  working.  One lib test was RE-BASELINED rather than deleted (it pinned *"needles on a parity cell are
  refused"*, with the now-false ground *"on a parity cell it asserts nothing"*) and gained the four new
  shapes.
- **The sink-token VOCABULARY is DATA now** (`SINK_TOKENS` / `SINK_TOKEN_PREFIXES` + a derived
  `sink_token_list()`): W1-4 added a seventh token and BOTH prose enumerations of it went stale the same
  day — the `CellSpec::argv` doc (what a cell author reads) and the empty-layer refusal message (what
  they are told when a sink is missing).  The message is now BUILT from the constant, the doc POINTS at
  it, and `render_sink_token` REFUSES anything not declared, so the list is load-bearing rather than
  documentation.  ⛔ The critic's own instruction is the reason it was done this way: *fix the
  DERIVATION, not the word* — "unchanged" is exactly how a hand-maintained list goes stale.
- **A THIRD renderer replica existed, and it had already DRIFTED.** `render_argv_with_paths`'s *"one
  derivation, two consumers"* claim was false: `golden_mcmc.rs::run_without_reproducible` carried its own
  `match` over the sink tokens, rendering `{{hash}}`/`{{stats}}` to `h`/`s` instead of
  `trajectory.hash`/`move-stats.tsv`.  Self-consistent (it read back the same names), hence unreachable
  today — routed through the shared derivation anyway, which makes the drift UNREPRESENTABLE rather than
  tested.  ⛔ The one remaining replica is DELIBERATE and cross-tier (`mint.ts`'s `renderWithPaths`), and
  its drift cannot bless anything: the Rust writer re-checks the bytes it freezes.  The `mcmc` ExecMode
  control now also PINS its own premise — that no chain cell declares normalisation — since it compares
  RAW bytes against frozen ones and a normalised cell would read as a false sensitivity there too.

### Rust-endgame Phase A, increment 3 — W1-3: a frozen text layer stops being location-dependent (2026-11-23)
Plan `doc/plans/rust-endgame.md` §3 W1-3. A CLI echoes its arguments, so a refusal message routinely
embeds an absolute path — ✔ MEASURED: the C-mixture mixture-deferral message embeds the `-m` file's,
which is why **the cell §6 named as the FIRST to freeze could not be frozen by increments 1+2**. A
byte-frozen stderr would have verified only in the checkout that minted it, and failed SILENTLY anywhere
else.
- **★ REVERSE SUBSTITUTION, not redaction.** `PathNormalizer` records `(rendered, token)` pairs INSIDE
  `run_cell`'s render loop and replaces each path with the ARGV TOKEN that produced it, so the frozen
  text reads `-m '{{in:lgc10}}'` — location-independent AND *more* readable than the raw path, because
  the token says what the file IS. ⛔ A redaction list was the tempting fix and §4.5 refuses that shape
  BY NAME (*"make the GENERATOR deterministic at source, not a hand-written `volatile_fields` list
  redacting the output of the thing under test"*); it is also lossy — `…/lg-c10.json` and `…/lg.json`
  would both become `<path>`, so a cell would stop being able to tell which model the refusal named.
- **Two traps, both real.** Only PATH-BEARING tokens are recorded (`spec.argv` also holds `"42"` and
  `"mcmc"`; substituting those would rewrite every unrelated digit), and the LONGEST rendered string
  substitutes first (`{{outprefix}}` renders to a path its own siblings extend). ⛔ And the pairs are
  recorded in the loop rather than zipped from `argv_rendered` afterwards, because that pairing is
  **off by one** — `run_cell` PREPENDS `--reproducible`, so `argv_rendered[i]` is the render of
  `spec.argv[i−1]`; a naive zip maps every token to its PREDECESSOR's path, with the only symptom a
  frozen cell whose substitutions silently do nothing.
- **Declared per layer, and (as shipped) ALLOW-LISTED** to the two process TEXT streams, on the grounds
  that a sink FILE may legitimately contain a path — `import`'s manifest does, deliberately, since that
  is what lets `launch` replay from elsewhere — so normalising one would be redacting the subject.
  ⛔ **That rule was REVERSED the next day by W1-5** with three measured counts, and the constant
  (`NORMALIZABLE_LAYERS`) no longer exists: see the increment-5 landmark.  Left here as written because
  the reasoning is the thing worth reading next to the reversal, not because it still holds.
- **★ Declaring it cannot LAUNDER anything**, which is what makes the declaration safe rather than an
  escape: `write_cell` REFUSES on paths that survive normalisation, with a different message depending
  on whether the layer declared `paths`. The backstop is five DERIVED prefixes (work dir, golden root,
  system temp dir, cwd, `$HOME`) and `residual()`'s docs state what it still CANNOT see — a path the
  BINARY itself transformed (canonicalised, made relative) and run-specific text that is not a path (a
  pid, a hostname, a timestamp). ⚠ That last is **W1-5's** shape, which is why W1-3 does NOT claim to
  have made `import --manifest` freezable.
- **★ The mint now certifies the bytes it FREEZES.** The certification loop compared RAW native bytes
  while the artifact loop froze NORMALISED ones — and `mint.ts` renders the native and reference legs
  into SEPARATE directories, so any echoed path differs between them BY CONSTRUCTION. A normalised
  `stdout.txt` cell could therefore never have minted, which is precisely what this increment claims to
  unblock (✔ `import`'s entire stdout IS a path, measured). `mint.ts` gained
  `renderWithPaths`/`normalizePaths` so each leg normalises with its OWN map and the equality is
  meaningful again.
- **THE CELL, finally frozen:** `mcmc/narrow-profile-mixture-no-owner` — refusal + DECLARED NARROWING
  (✔ measured: the reference RUNS it and exits 0, loading the file as a 200-state BlockyRateMatrix) +
  `normalize: ["paths"]`, so it exercises all three W1 mechanisms at once. ★ The strongest evidence that
  it is location-independent is free and already running: `golden verify` renders the input path
  **RELATIVE** (its default `--index` is relative) while the cargo test renders it **ABSOLUTE**
  (`CARGO_MANIFEST_DIR`) — two different rendered forms, ONE set of frozen bytes, both green.
- **⛔ THE REVIEW PROTOCOL FINDING, and it is the most reusable thing here: VERIFY AGENTS MUTATED
  TRACKED FILES TWICE** — `path_roots` → `Vec::new()`, then three validator branches → `if false &&` —
  in both cases reproducing a finding and not restoring. Caught only because the diff was captured
  BEFORE launching and compared after; both restored byte-exact, then the tree was SNAPSHOTTED so the
  remaining agents could not cost anything. ⇒ **capture a baseline diff before any review fan-out, and
  read a verdict's evidence against the baseline, not the live tree** — a verdict quoting "`run_cell`
  supplies an empty `path_roots`" was describing an agent's own edit.
- **The review found 20 candidates / 7 distinct defects in the first cut, all fixed**, and three deserve
  recording because each is a shape rather than a typo: (i) `residual()` had silently LOST the pre-W1-3
  `std::env::temp_dir()` needle — a narrowing of the guard it replaced (T-15) inside the mechanism meant
  to prevent that class; (ii) the gate that "proved" the un-launderable-path refusal **hand-fed its own
  answer** via `path_roots`, so it proved only that the function reports what it is given — now derived
  the way `run_cell` derives it, so the case ALSO fails if the roots stop being populated; (iii)
  `record`'s empty-string guard was INVERTED, and `"abc".replace("", "X")` is `"XaXbXcX"`, so one empty
  pair would turn a text layer into noise (unreachable today — which is exactly why it is worth a guard
  rather than a comment).
- **★★ THE COMPLETENESS CRITIC FOUND THAT THE FIX SHIPPED MID-REVIEW HAD **NO GATE AT ALL**, and it
  measured that rather than inferring it:** it reverted the certification to compare RAW native bytes
  and **every test in the repo stayed green**. No test anywhere supplied reference bytes for a layer
  declaring `normalize`, because the one normalised cell's `stderr.txt` is native-only AND `recorded`
  ⇒ never byte-certified. So the mechanism that makes the `import`-stdout family mintable could have
  been deleted with no red. ⛔ **And the reason it shipped ungated is a process fact worth keeping:
  the panel filed that finding REFUTED** — correct for the `stderr.txt` case, WRONG for `stdout.txt`,
  which is byte-certified *and* normalisable, i.e. the reachable half. A refuted finding
  that is then fixed anyway is a gate-shaped hole by construction. Now gated by
  `the_mint_certifies_a_normalised_layer_in_token_form`, proven to bite against the critic's own
  mutation.
- **★ It also caught my OWN fix overreaching.** The remediated case (c) claimed it "ALSO fails if
  `std::env::temp_dir()` is dropped from the list again" — ✔ MEASURED FALSE: dropping it left the test
  green, because that case necessarily uses a hand-written REPLICA of the production root list (a lib
  unit test cannot drive `run_cell`), and the replica had already drifted by two entries. ⇒ the claim is
  deleted from the comment and the REAL list is pinned where a production run exists
  (`path_normalizer_pairs_are_not_a_naive_zip` now asserts the work dir, golden root, system temp dir
  and cwd BY NAME) — which also closes the hole that let a review agent silently empty `path_roots`.
  ⚠ `$HOME` is read from the environment, so its absence is legitimate but a silently narrower guard is
  not (T-17): the residual refusal now PRINTS the roots it checked.
- **✔ And the byte-neutrality claim it flagged as unmeasured is now measured:** adding `cwd` + `$HOME`
  broadens a MINT predicate for every row (T-15), so all three refusal cells were re-minted — **only
  `minted.git_sha` moved** (HEAD had moved), both stderr artifacts byte-identical.
- **★ And the mechanism-level fix for a class that bit TWICE in one increment:**
  `every_test_a_cell_names_in_its_provenance_actually_exists`. A `cli::golden` doc comment cited
  `path_normalizer_pairs_are_not_a_naive_zip` before it existed, and a frozen cell's `cross_checks`
  cited its re-proving gate with the WRONG CASE. Both read as coverage; neither was. The guard EXTRACTS
  the names from the cells (so a new cell needs no edit) and fails on a dangling jest suite or an
  identifier that resolves only under a different case. ⚠ Its own first version required
  `is_ascii_lowercase()`, so it was **blind to the very wrong-case defect it was written for** — caught
  by perturbing it, and both directions are now proven to bite. *Provenance is precisely what a reader
  cannot verify by reading, so a name that does not resolve there is worse than no name at all.*

### Rust-endgame Phase A, increment 2 — W10-3: CI can PASS, and the three tiers are DERIVED (2026-11-23)
Plan `doc/plans/rust-endgame.md` §3 W10-3 + §6's Phase-A table ("do this EARLY, not at the end").
⛔ **CI could not pass, so none of this repo's guards gated a merge** — the stated reason `ci.yml`
exists. Its final step was a bare `npm test` under `timeout-minutes: 60`, and `npm test` is a bare
`jest`: it collected the WHOLE estate including the ~37-min `native-cli-*` tier and the ~93-min
`engine-logsub-parity` backstop, **both of which this repo records as timing out under full jest
parallelism anyway**.
- **FOUR jobs now**, each sized from a measured runtime: `rust` (cargo + both clippy seam-gates +
  `golden verify`), `tier1` (90 min), `native-cli` (`--runInBand`, 240 min), and `backstop` —
  `schedule`/`workflow_dispatch` ONLY, since a 93-minute file cannot gate a merge. A nightly cron runs
  all four.
- **★ The tiers are DERIVED, not retyped, and that is the point rather than a convenience.** Passing
  `--testPathIgnorePatterns` on the CLI **REPLACES** the config array, so the prose recipe had to restate
  all twelve base patterns — a hand-maintained list whose easily-missed entry (`ledger-dynamodb-store`)
  is the one whose omission silently breaks the zero-skip property. NEW `jest.config.tier1.mjs`
  **SPREADS** `base.testPathIgnorePatterns` and appends exactly `engine-logsub-parity` + `native-cli-`;
  `package.json` exposes `test:tier1` / `test:native-cli` / `test:backstop` so CI and a human run the
  identical command.
- **NEW GATE `ts/__tests__/test-tier-partition.test.ts` (4)** — ✔ MEASURED: the three tiers EXACTLY
  PARTITION the base set, **364 + 73 + 1 = 438, empty diff, no overlap and no gap**. ★ A GAP is the worse
  of the two failures and the reason this is asserted over SETS rather than counts: it drops suites from
  every tier at once and *looks like a faster green run*. The 4th test is a SOURCE-TEXT check that the
  derived config **RESTATES none of the base patterns** — the stronger form, because it forbids the copy
  rather than merely requiring that today's copy happens to agree. ⚠ Its first version `await
  import()`ed the config and failed (`Unexpected token 'export'`): jest's transform covers `.ts`/`.js`,
  not `.mjs`.
- **★ The cargo profile is PINNED to `--release --features cli`, matching the golden mint provenance.**
  ⛔ CI ran a DEBUG `cargo test`, so `golden_{mcmc,cli,kernel}.rs` spawned a DEBUG
  `CARGO_BIN_EXE_evolmoves` against cells minted from a RELEASE binary — for months. Two measured
  consequences: `BuildInfo` records `debug_assertions`, which this repo records as LOAD-BEARING (Batch
  C ⑨ converted two release-only `debug_assert!`s to `assert!` precisely because the builds are not
  equivalent), and the provenance block is deliberately excluded from pass/fail, so any future profile
  sensitivity would be **silent by design**; and the two profiles do not even run the same test SET
  (`engine/topology/carried_clv.rs` has a `#[cfg(all(test, debug_assertions))]` case).
- **R-D as a NAMED DIAGNOSTIC, never a verdict** — `the_golden_cells_were_minted_under_this_profile`
  prints whether the verifying binary shares the minting profile (now: *"all 11 artifact cell(s) … 
  (release, debug_assertions false)"*) and PASSES either way. ⛔ Folding it into pass/fail would turn the
  frozen tier red on every rustc bump, and the natural response to a red frozen tier is a mass regen —
  the rubber stamp the freeze exists to prevent. What it buys is that a divergence is in the log instead
  of being a fact nobody can see.
- Also: `actions/cache@v4` (first-party only) on `~/.cargo` + `rust/target`, because the release profile
  is `lto = true` / `codegen-units = 1` and a cold compile dominates the job; and the `native-cli` job
  BUILDS the binary with `--features cli` first — ⚠ those 73 suites SKIP THEMSELVES when it is absent,
  so without that step the whole tier would be green and vacuous.

### Rust-endgame Phase A, increment 1 — W1-1 + W1-2: the harness can now express a REFUSAL (2026-11-23)
Plan `doc/plans/rust-endgame.md` §3 W1 + §6's "The FIRST increment". **The programme's largest blocked
population, unblocked:** ✔ **51 of the 73 `native-cli-*` suites assert a non-zero exit** (109 matching
assertion lines) and **not one was expressible**, because `golden.rs run_cell` returned `Err` on ANY
non-zero exit ⇒ the verdict was `EngineChanged { layer: "spawn" }` before a single layer was collected.
The exit code is now DATA. `cargo test --release --features cli` **315 → 327**, exit 0; both det-math
clippy gates exit 0; `npm run typecheck` clean; lib compiler warnings **27 before and 27 after** (measured
by stashing the diff, not argued).
- **`CellSpec.expect_exit: Option<i32>` enters `input_digest` ONLY when `Some`** — and that is the
  load-bearing compatibility property, not a nicety: `input_digest` governs all 33 committed cells, and
  appending unconditionally would turn every one FIXTURE STALE at the moment re-minting an `mcmc` cell
  still requires the TypeScript being retired. `input_digest_is_byte_unmoved_when_expect_exit_is_absent`
  re-implements the PRE-change byte stream inline and asserts equality, so the pin is a real pin rather
  than a self-reference. ✔ MEASURED end to end: `golden verify`'s 33 pre-existing cell lines are
  **byte-identical line-for-line**, its stderr is **identical**, and only the count line moved
  (`OK=30` → `OK=32`). ★ Side effect, correct and kept: absent and `Some(0)` are DIFFERENT questions, so
  making success explicit DOES report FIXTURE STALE.
- **Two new layer tags** (`exit-code`, frozen INLINE as decimal text — `"signal"` for a signal death, so
  it can never be silently EQUAL to a declared code; and `stderr.txt`) plus **`CellSpec.layer_policy`**
  with a `recorded` mode: stored and sha-guarded but **NOT byte-compared**, a difference being a counted
  informational line rather than a verdict. ⛔ `load_cell` REFUSES a `recorded` layer carrying no
  `ContentCheck` — it would assert nothing at all. `verify_cell` now returns `(Verdict, String)`, matching
  `verify_kernel_cell`, so the report prints on a PASS too.
- **★ The refusal SHAPE is STRUCTURAL, not conventional** — `check_spec_policy`, called from BOTH
  `load_cell` and `write_cell` (so a mint cannot write a cell the verifier would refuse to load, and a
  cell cannot be WEAKENED afterwards by editing `INDEX.json`, which no sha256 covers and which
  `input_digest` deliberately excludes). Mandatory: the `REFUSAL_LAYER_ORDER` prefix; `stderr.txt`
  `recorded`; `exit-code` frozen; a `layer-absent "panicked at"` guard; and **≥1 POSITIVE needle** —
  because the panic guard alone is satisfied by ANY clean `die()`, including one firing for the wrong
  reason, and *"an exit code cannot say WHICH guard fired"* is this repo's own rule.
- **★ PLAN CORRECTION, MEASURED: W1-1(c)'s "`exit-code` is TS-certified by equality of the CODE" is true
  only for the subset where the reference ALSO refuses.** ✔ `--sample-tkfdp --gamma 4` ⇒ both tiers exit 1
  with the identical sentence; ✔ but `--replica --rungs 2 --sample-raser-persite` ⇒ **native 1, reference
  0**, and so does `--replica --time-tree`. Those are DECLARED NARROWINGS, so the plan's named demo cell
  could not have been minted under the stated rule. ⇒ `minted.declared_narrowing` (the reference's MEASURED
  code + a written justification), **stamping `certified_by: "native-self"`** for that layer. ⛔ Not an
  escape hatch, and that is enforced three ways: the reference's code must be SUPPLIED, it must actually
  DIFFER (a narrowing where the tiers agree is refused as a false statement about the cell's own oracle),
  and the justification must be substantive. Under the no-capability-losses directive every such cell is
  **temporary by construction** — when the capability is ported the exit code moves to 0 and the cell fails
  at its `exit-code` layer. ★ That failure is the point, and it is what `declared_narrowings_are_a_countable_list_with_an_honest_provenance` keeps countable.
- **`stderr.txt` joins `NATIVE_ONLY_LAYERS`** (now 3), for a SECOND reason the constant now names
  explicitly: the digest and the counters have no TS counterpart AT ALL, whereas stderr HAS one whose
  wording differs BY DESIGN ⇒ byte equality is impossible, not merely unmeasured (✔ the repo's live
  practice: **195** `stderr…toContain` vs **5** `toBe(`). Its cross-tier evidence is
  `minted.ts_stderr_needles`: needles `scripts/golden/mint.ts` asserts against the live REFERENCE run,
  recorded separately and COUNTED, never presented as a certification.
- **W1-1(b): the TS driver was blocked too**, which the old sizing missed — `mint.ts` died on a non-zero
  exit on BOTH legs. It now takes the declared code, refuses a native PANIC or an EMPTY-stderr refusal,
  MEASURES whether the reference refuses, and cross-checks that against the declaration in both
  directions.
- **TWO demo cells, one per provenance shape**, both PATH-FREE: `mcmc/refuse-tkfdp-gamma` (shared refusal,
  `exit-code` `ts-cli`) and `mcmc/narrow-replica-raser-persite` (declared narrowing, `exit-code`
  `native-self`). ⚠ **Deliberately NOT the plan's named mixture-deferral cell**, for two MEASURED reasons:
  its message embeds the model file's ABSOLUTE PATH (⇒ it needs **W1-3**), and the reference exits 0 for it.
  Both demo cells come from the suites §4.2 names, so the tranche is unaffected.
- **Proven to BITE, all four of §6's acceptance proofs:** a changed exit code FAILS at the `exit-code`
  layer (tested at both 0 and 101); a deleted needle FAILS at `non-vacuity` naming the needle; a
  message copy-edit does **NOT** fail but IS reported as `recorded-differs`; and the 33-cell output is
  byte-identical. Plus: the tamper gate still fires on a `recorded` layer, and weakening a COMMITTED cell
  via `INDEX.json` is refused at load.
- **Two family-wide gates SCOPED, with the scope itself pinned** (a refusal runs no chain, so it has no
  trajectory digest and no `out.sto`): the `MCMC_LAYER_ORDER` pin now asserts `REFUSAL_LAYER_ORDER` for
  refusal cells in the same loop and requires ≥2 of them, and the ExecMode control asserts it still covers
  ≥4 chain cells so it cannot empty out — this family's own stated risk.
- **★ THE ADVERSARIAL REVIEW EARNED ITS KEEP, and the lesson is about WHEN it ran, not what it found.**
  6 lenses × 3 refute-by-default verifiers + a completeness critic (70 agents): **6 CONFIRMED / 15
  refuted**, every one fixed. The four distinct defects were all in the NEW code and all reachable:
  (i) ★ `golden regen` of a declared-narrowing cell wrote a fixture `load_cell` then refused FOREVER
  (the Mint arm stamped `native-self`, the Regen arm `rust-regen`, and the loader demanded `native-self`
  unconditionally) — reproduced end to end, and invisible to every test because a regen is a
  post-retirement operation nobody exercises until they need it; the rule is now stated as the thing that
  must never be true (*not* reference-certified), which both a mint and a regen satisfy; (ii) `recorded`
  was unconstrained, so any chain layer could be un-frozen out of byte comparison by one `layer_policy`
  line plus a weak content check, with no FIXTURE STALE to catch it ⇒ `RECORDABLE_LAYERS` is an
  ALLOW-LIST of exactly `["stderr.txt"]`; (iii) the writer never checked the run ANSWERED the declared
  exit code; (iv) `check_spec_policy` lacked a rule `verify_cell` enforced, so a mint could write a cell
  that only failed at load.
  ★ **And the COMPLETENESS CRITIC found the one defect no lens could — because it re-measured the tree
  AFTER the remediation instead of before it.** Fixing a REAL false-orphan report (`check_index_sync`
  swallowed load failures) by tightening that error path **broke all 24 `kernel` cells at once and turned
  the whole tier INDEX DESYNC**: a kernel cell's file is a `KernelCell` (`probe`/`oracle`/`derivation`),
  not a `GoldenCell` (`argv`/`artifacts`), so the `mcmc` loader can NEVER parse one — the blanket
  `if let Ok(cell)` skip was LOAD-BEARING and nothing had written that down. ⇒ dispatched on
  `probe.is_some()` (the discriminant `verify`/`mint`/`regen` already use, so it cannot drift from a
  family-name list) + a control that asserts index-sync is clean *with the kernel family present*.
  **The reusable point: a review that stops at "here are the findings" misses the class the FIXES create.
  T-15 — broadening a guard's predicate is a behaviour change for EVERY row — and the critic also caught
  this landmark's own test count stale by 6, which is why the figure above was re-measured, not inherited.**

### The γ batch (#193/#194/#196) — two accuracy fixes the ABSOLUTE tier found, and the overflow the first fix INTRODUCED (2026-11-20)
Commit `42468cda`; finding `doc/findings/tkf91-gamma-reformulation-2026-11-20.md`. A **deliberate
re-baseline** (both are accuracy fixes to the TARGET, so the sampler moves), driven by the two
candidate defects T4.ABS declared red-on-arrival. Tasks #193/#194 closed, #196 closed, #197 opened.
- **#193 — TKF91 `log γ` was 96× over its derived bound at `t=0.35` and 30× at `t=1.0`, AT THE
  PRODUCTION DEFAULT indel rates** (λ=0.01, μ=0.011 — `lg.json`, `ecm-rest.json` AND the modelless
  path). `γ = 1 − μβ/(λ(1−α))` cancels **twice** — once inside `β`'s numerator
  `λ(e^{−λt} − e^{−μt})`, again in the final `1 − (1−γ)` — so the relative error is `~2u/(λt)²`, NOT
  the `~u/((μ−λ)t)` the spec's error model claims. ★ That is why the old `ε' = 1e-6` threshold sat
  where it did and why the error **PEAKED at the crossover** instead of being bounded by it: the
  threshold was derived from a single-cancellation model and underpredicts by **6.0e+04×**. Replaced
  by an `expm1` form with no accuracy threshold and no fitted constant, retiring both `ε'` and the
  magic `(5μ+2λ)/6` Taylor coefficient. Worst relative error over `λt ∈ [1e-6, 10]`: **1.328e-05 →
  4.207e-15**. ⚠ The governing parameter is **`λt`, not `(μ−λ)t`** as the spec's closing note asserts
  (error peak scale-invariant at `λt = 1e-5` for every λ) — and at production λ the peak sits at
  `t = 1e-3`, which is EXACTLY the BioNJ warm-start branch-length floor.
- **#194 — `yang_gamma_rates` used an ABSOLUTE bisection stop**, returning `3.37e-13` at α=0.05 where
  the truth is `4.81e-17`. Now RELATIVE with a geometric bracket. ★ The ~7000× RELATIVE headline is
  the WRONG metric — against the bisection's own declared absolute tolerance the breach is **1.686×**;
  reachable, since α is sampled by `alphaSlide` and settable via `--gamma-alpha`.
- **★ #196 — THE #193 FIX INTRODUCED A SILENT WRONG ANSWER AT THE OTHER END OF THE DOMAIN, in BOTH
  tiers, and this is the lesson of the batch.** `S = d·φ(λt) + λ·φ(−dt)` contains `e^{λt}` and
  **overflows at `λt > 709.78`**, while `α = e^{−μt}` underflows at `μt > 745.13`. Which comes first
  depends on **μ/λ** (dividing line **1.0498**) and the two fail DIFFERENTLY: above it `0·∞ = NaN`
  (loud); below it `finite·∞ = +∞`, which `clamp01` turns into **γ = 1 where the truth is 9.65e-4**
  and `log(+∞)` turns into **`log γ = +∞` — a log-probability above zero, the limit's sign INVERTED**,
  flowing straight into `drow_i = p.log_gamma` (`tkf92.rs:157`, `:253`). **Reached in practice:** a
  chain under no branch-length prior sampled branch length **100281** (`λt = 3008`), which is what
  made `_diag_pswm_isolation` fail. ⛔ That also **falsifies** the in-batch finding's own §6 claim that
  `λt ≪ 1` at production rates (retracted there) — nothing stops a length runaway without a prior.
  FIX = the exact bounded identity `α·S = d·(e^{−dt} − α(1+λt)) + λ·α·φ(−dt)`, single-sourced per tier
  as `tkf_gamma_alpha_s` / `tkfGammaAlphaS`, selected on **REPRESENTABILITY** (`is_finite`) not on any
  tolerance; bit-identical to the direct product wherever both are representable (**744/744** cells vs
  80-digit mpmath), but the second arm reintroduces the cancellation below `λt ≈ 1`, so **neither form
  covers the range alone**. ⛔ MEASURED: an `α === 0` guard is NOT sufficient and is wrong in **BOTH**
  directions (returns 1 at `t=7.1e4`; returns 0 where the truth is still 5.81e-4). ★ And the pre-#193
  code DID return 0 here — via `β`'s own `denominator == 0` guard — but **exactly 0 where the truth is
  representable** (5.81e-4 in the μ=1.001λ regime), so *"restore the old behaviour" was the wrong
  target*; the gates assert the mathematical truth instead.
- **⛔ WHY EVERY TIER WAS BLIND TO #196 — three mechanisms, all measured, the reusable part.**
  **(1) DIFFERENTIAL**: TS and Rust share the expression, so `engine-logsub-parity` 1019/1019 at
  exactly `0.00e+0` was **comparing `+∞` to `+∞`** — agreement on a wrong answer, the T4.ABS thesis
  demonstrated against the very batch that built it. **(2) ABSOLUTE**: the kernel oracle's
  `tkf91-joint-log` cells are frozen at `t = 0.35` and `1.0`, so **a cell at an ordinary parameter
  value says nothing about a domain edge** (⇒ #197, domain-edge cells). **(3) GATE SHAPE**: the only
  firing assertion checked the LINEAR γ's *finiteness*, so the log path — the silent, worse failure —
  was covered by NOTHING. Both tiers now assert **`log γ ≤ 0`** across a 19-point `t` spectrum in 4
  μ/λ regimes; that assertion's absence is what let the `+∞` ship.
- **GATES: 5 new (2 TS, 3 cargo), each proven non-vacuous by reverting** — 4 TS failures incl.
  `γ … got 1, mpmath 0.000965` and `logGamma = Infinity > 0`; the Rust pin reports
  `log_gamma = inf > 0 at lambda=0.01 mu=0.011 t=7.1e4`. Bit-identity to the direct product pinned in
  Rust over 344 cells via `to_bits()`.
- **GOLDEN RE-BASELINE, field by field over all 70 records:** `moveType` **0/70** changed, `accepted`
  **0/70**, `branches` **0/70**, `logHR_bits` 6/30 (bl) + 8/40 (attach), worst `|Δ logHR|` **4.62e-14 /
  5.68e-14** — **no accept flipped**. ★ Attribution PROVED not assumed: the regenerated `bl` iter-5 hex
  is exactly the value the pre-#196 build produced, and these fixtures' longest branch is 2.01/2.31,
  far below the overflow onset ⇒ the goldens moved from **#193 alone**. The four `mcmc` cells went
  `regen` (prior digests into the append-only `history[]`) then `mint` (oracle back to `ts-cli`).
  `golden verify` stayed **KNOWN DEFECT=3 OK=30** — predicted, since the repair engages only above
  `λt = 709.78` and the kernel cells are at `t = 0.35/1.0`.
- **REPORTED, NOT FIXED:** `log(1−γ)`'s four-log form rounds microscopically **POSITIVE** where the
  truth is `0⁻` — worst **+2.27e-13** (λ=1e-4, t=1e-300), but **≤1.4e-87** for any reachable
  `t ∈ [1e-9, 1e3]`. Pre-existing to #193, a different class from the `+∞`; the gates bound it by a
  **DERIVED** `64·ε·max(1,|log α|,|log(1−α)|)` rather than asserting `≤ 0` (false) or clamping.
  **DECLINED:** a single-form `ψ` alternative (uniformly valid, branch-free) is equally accurate but
  moves **300 of 744** cells by a ULP — a re-baseline of everything already validated, for a shape
  preference.
- **The `\secref{logspace}` LaTeX amendment is APPROVED + APPLIED (Ian, 2026-11-21)** — proposal archived
  at `doc/archive/proposals/tkf-gamma-expm1-latex-amendment.md`; build clean (zero undefined
  references/citations/multiply-defined). FOUR regions: the new macro `\expmmx`; the intro paragraph
  (`\eps`-threshold sentence → `\expmmx`/`e_1` + "no identity subtracts nearly-equal quantities, none
  selects on a rate or branch length"); **both displayed identities**, whose `\begin{cases}` splits on
  `(\delrate−\insrate)\ell ≥ \eps'` collapse to single expressions (+ an `S` display + exact-zero
  boundaries); and the prose → three paragraphs (error model / symbolic cancellation / the
  `\insrate\ell > 709.78` representability caveat). ★ The proposal quoted only the PROSE, so the applied
  scope was LARGER — recorded there as a scope correction. No macro was removed (`\eps` is still used at
  18 FSA posterior-threshold sites). Spec-first was **INVERTED** here (both fixes shipped as measured
  accuracy work; the spec implication surfaced after) — a process point, not smoothed over.
  ⚠ **STILL OPEN: `webgpu/kernels/wgsl/triad_transfer_build.wgsl` carries the whole retired scheme
  verbatim** ⇒ contradicts the now-definitive spec; worst `|Δ log γ| = 2.39e-02`, ~24× over its own
  declared `atol 1e-3`. Harness-only (one importer) ⇒ no shipped run affected. Detail + the two
  PRESCRIPTIVE port-spec copies that would propagate it: the finding's "What still carries the retired
  scheme".
- ⚠ **OPERATIONAL, costly to rediscover:** `engine-logsub-parity` was killed twice at *exactly* 258912
  log bytes — a **background-task wall-clock limit (~65 min) terminating the process group**, not a
  crash and not the `native-cli-tkfdp` timeout. Launching it `setsid`-detached survived and completed
  in 93.5 min.

### The reversible-`exp(Q·t)` conditioning batch — a REFUTED reformulation, one re-baseline, and a NEW live codon defect (2026-11-19)
Findings `doc/findings/symmetrised-peel-refuted-pade-is-the-answer-2026-11-19.md` (the derivation, both
refutations, the Padé cost measurement, and the stage-1 outcome) +
`doc/findings/throughput-vs-audit-accept-divergence-2026-11-05.md` (updated: its open question is
RESOLVED as conditioning). Tasks #186/#187/#188/#189 closed, #190 stages 1-2 shipped, #191/#192 opened.
- **⛔ DO NOT RE-PROPOSE A `√π` SYMMETRISED-BASIS PEEL.** I proposed one to kill #187 (tiny `t`) and
  #189 (tiny `π`) at once; it is REFUTED twice, measured against 80-digit mpmath and re-verified
  independently. **(1) Algebraically wrong on any tree:** one child message is
  `(1/√π_i)·(P_sym L̃_c)[i]`, so `k` children give `L̃_node[i] = π_i^((1−k)/2)·Π_c (P_sym L̃_c)[i]`.
  Measured likelihood ratio to truth **1.000000 (k=1), 0.318740 (k=2), 0.100077 (k=3)**. The
  compensator is a NEGATIVE power of π — a division by the small quantity at EVERY internal node,
  strictly worse than the status quo. ★ **General obstruction: a per-state rescaling `f` commutes
  with a k-fold product only if `f = f^k`, i.e. only `f ≡ 1`** — so no per-state CLV reweighting can
  work, and the three-message combines at `carried_clv.rs:850,977` / `ts/carried-clv.ts:225,270`
  would need `π^-1`. **(2) Pointless for route π anyway:** at `π_min = 2.7e-62` the RELATIVE error of
  `P_sym` and of `P` are **IDENTICAL (1.657e+17 both)** — de-symmetrisation amplifies only the
  ABSOLUTE error, and the peel consumes RELATIVE. The damage is already in `P_sym`, because the
  F81/Poisson generator's symmetrised `S` has only **2 distinct eigenvalues of 20** (19-fold
  degenerate): `symmetric_eigen` returns an arbitrary basis of that eigenspace and the tiny entries
  come from cancellation WITHIN it, where `expm1` cannot reach. **(3) `logPi` is not redefinable in
  place** — non-peel readers include the root-length sequence prior (`ts/mcmc.ts:1489`, which would
  silently HALVE), `invariable_column_logl`, and the pair-HMM match-emission table (`ts/tkf.ts:1120`).
- **★ STAGE 1 SHIPPED (a re-baseline): the identity-explicit form.** Two lines in `matexp.rs` —
  `.dexp()` → `.dexp_m1()` on the eigenvector-column scale, plus `+= 1.0` on the diagonal once after
  the matmul so both the detgemm and nalgebra arms get it. `exp(S·t) = I + U·diag(expm1(λt))·Uᵀ`,
  exact because `U Uᵀ = I` and a rate matrix's zero eigenvalue gives `expm1(0) = 0` EXACTLY. ⚠ Uses
  the det-math seam `.dexp_m1()` (`numerics/detm.rs:37/91`) — bare `f64::exp_m1` is banned at
  `rust/clippy.toml:16` and CI-gated. ★ **PLAN CORRECTION:** the error becomes **t-INDEPENDENT** (the
  property that matters), NOT "~1.4e-15 everywhere" — that figure came from a 4-state toy. The floor
  is the generator's own DYNAMIC RANGE, `~eps·‖S‖/|Q_ij|`: 3.3e-15 (GTR DNA), 1.3e-12 (LG08),
  2.1e-12 (ECM codon) — against an eigensolve 2.1e+01 wrong at `t=1e-13` and **2.1e+05 at 1e-17** on
  LG08. ⛔ **AND IT BUYS NOTHING ON STRUCTURALLY-ZERO OFF-DIAGONALS** (`Q_ij` exactly 0, whose true
  value is O(t²)): **3134 of ECM codon's 3660**. No additive reconstruction can fix those.
- **The `max(v, 0)` clamp in `log_exp_at` STAYS, measured not assumed.** Entries `≤ 0` after the fix:
  **0 at every `t` down to 1e-17 on DENSE generators** (LG08 was 126 at 1e-17; lg-c10 class 0 0), but
  ECM codon still has 28 at `t=1e-4` rising to **1556 at 1e-17** — and ★ every single one is on a
  `Q_ij == 0` structurally-unreachable codon pair. It is also independently needed at tiny π. So #187
  is CLOSED for dense generators at well-conditioned π, with the sparse-generator residual NAMED.
- **★ STAGE 2: the 7 de-symmetrisations are SINGLE-SOURCED, closing a LIVE unguarded #189 instance.**
  `PI_COND_FLOOR` guarded **1 of 7** independent `√π` de-symmetrisations; two unguarded copies in
  `kernels/holmes_rubin.rs` plus `ts/submat.ts:ensureEig` were reachable via the CAT-GTR / cmixture /
  mixdom E-step paths — the same silent-wrong-answer class as #189, still shipping. NEW
  `rust/src/numerics/desym.rs` + `ts/desym.ts` are the one place the basis change is written per tier
  (plain functions over readable params; no closures), with `PI_COND_FLOOR` + its predicate there, so
  the guard reaches every transition-matrix site BY CONSTRUCTION. 6 of 7 unified; the 7th
  (`ts/cluster/dynfield-hr.ts`) is DECLARED and allow-listed BY NAME — cap>2 dynfield is omitted from
  the port by directive and `--sample-dynfield` is natively refused, so it is outside the ported
  surface. ★ **Found by grepping the ARITHMETIC** (`sqrt(pi[b]/pi[ai])`, `dInvHalf`, `/ sq[i]`), not
  any name: none of those sites contains `CLV`, `peel` or `felsenstein`. Byte-neutral **18 of 18**
  configs (`-o` AND `--trace --thinning 1`, pre/post binary) — re-measured against the FINAL binary
  after a doc-comment changed its sha, rather than argued from "only a comment".
- **DRIFT GUARDS, one per tier, each proven non-vacuous by re-introducing the bug.** ★ The pinned
  class is **ANY DIVISION BY a `√π`-indexed quantity**, not "a de-symmetrisation": an attempt to
  exempt the safe forward direction STRUCTURALLY fails because `sq[i] * q / sq[j]` and
  `q * sq[i] / sq[j]` are the same operation with only the second adjacent. The distinction is
  SEMANTIC, so every division is flagged and each exemption is a written `ALLOWED` entry (file +
  optional per-expression needle + a mandatory reason), with a test that fails on a STALE allowance.
  Plus `spellings_differ_so_do_not_merge_them`, pinning that the two IEEE spellings are NOT
  interchangeable so a future tidy cannot silently unify them and re-baseline one family.
- **⛔ PADÉ-ON-Q MEASURED AND REJECTED as the blanket formulation** (Ian's call was "measure, then
  decide"). It IS uniformly ~1e-15 accurate at every `π_min` AND every `t` — one expression, no
  threshold — but: end-to-end **1.25× (A=4) / 2.62× (A=20, same-binary controlled A/B) / 6.15×
  (A=61)**; **40-87× per call in the CLI's DEFAULT Throughput tier** (only the eigensolve arm gets
  BLAS); and **21.6× at n=400**, which would make `--sample-tkfdp` unusable. ★ **PLAN CORRECTION —
  amortisation is NOT the deciding parameter:** break-even is `K* = 0.05-0.25` distinct branch
  lengths, all **< 1**, so Padé loses even at ZERO amortisation, because one `symmetric_eigen` is
  4.5-6.5× CHEAPER than one Padé evaluation. The "1.18×" first indication compared Padé against
  eigensolve+exp_at, i.e. the UN-amortised cost. Also measured: **96.7-100% of all `exp_at` calls are
  `s=0`** (no squarings), so Padé's cost is effectively t-INDEPENDENT and the range is set by
  ALPHABET SIZE, not the branch-length distribution.
- **A minor A=61 accuracy gap, found incidentally — #191, and ★ DOWNGRADED by re-measurement the same
  day.** The production nalgebra `symmetric_eigen` at **A=61** gives **9.93e-07** worst RELATIVE error
  on the real ECM codon generator at `t=0.3` (independently reproduced by me through the wasm kernel:
  9.926e-07), at ORDINARY π (4.8e-3) and ORDINARY `t`, vs ~4e-10 for LAPACK on the same algebra.
  ⛔ **BUT my first framing of this — "~1 part in 1e6 wrong in entries a peel leans on" — WAS WRONG,
  and the error metric is the trap.** Measured: the worst relative error sits on a `Q_ij == 0`
  (≥2-nucleotide-step) codon pair whose TRUE value is only 1.2e-05, so the worst ABSOLUTE error is
  **1.198e-11** and the error reaching one peel step (`P·v`) is **1.79e-15 vs Padé's 2.46e-16** —
  about **7× the ULP floor**, not nine orders of magnitude. `rel_reachable` is 1.638e-10.
  ★ The reusable lesson: `rel_big`'s threshold is `1e-6 × max|P|`, so an entry at 1.2e-05 counts as
  "big" while contributing nothing to a weighted sum — **a relative-error metric with a
  relative-to-max threshold is NOT a proxy for impact on `Σ_j P_ij L_j`.** Use the ABSOLUTE error, or
  the error in `P·v`. (Same relative-vs-absolute distinction as the π route, applied the other way.)
  Also corrected: ECM's spectrum is **NOT degenerate** (61 distinct of 61), so the degenerate-eigenspace
  mechanism does not apply here — this is plain implementation quality at n=61.
  ⛔ **LAPACK is not an available fix**: it cannot run in wasm, and the Audit tier's premise is
  native⇔wasm bit-identity (why `detgemm`/#133 exists), so a LAPACK eigensolve natively + nalgebra on
  wasm reintroduces exactly that divergence. Any fix must be pure Rust. **Ian's call (2026-11-19):
  easy win only — "I'm not THAT fussed about a 1e-6 error in codon probabilities"** (and the real
  figure is milder still). It is also invisible to every gate by construction, since all are
  differential and both tiers share the eigensolve — it needs an ABSOLUTE reference.
- **#192 — an `exp_at` result memo: MEASURED, then DECLINED (Ian, 2026-11-19). ⛔ Do not re-open on
  the old premise.** Finding `doc/findings/exp-at-result-memo-declined-2026-11-19.md`. The reuse was
  real (89-90% at A=4/A=20 on true `(Q,t)` pairs, so the prior 7.7-9.7x figure was not inflated by
  its `(n,t)` key) — but the CEILING is `share x hit`, and ★ **the `exp_at` SHARE figure in
  circulation was wrong by 3-10x**: quoted ~3-4% / ~10% / ~33% at A=4/20/61, **measured 0.34% / 3.2%
  / 17.6%** (AUDIT) and **0.28% / 2.6% / 9.6%** (the production FAST default), two independent routes
  agreeing within 15%. So "7.7-9.7x reuse" describes CALLS, not TIME. Achievable: 1.003x (DNA),
  **1.029x (A=20, the main workload)**, 1.063x (CAT), 1.156x/1.078x (codon), 1.000x (n=400). Six of
  eight cells under 1.03x, and A=20 sits in the exact band where this repo has already measured THREE
  allocation-shaped refactors as neutral and reverted them.
  ★ **THREE FINDINGS KEPT REGARDLESS.** (a) A NEW SILENT-WRONG-ANSWER HAZARD any future cache here
  must handle: `exp_at_inner` branches on `detgemm::is_reproducible()` (detgemm vs nalgebra BLAS =
  DIFFERENT BYTES) and `ExecModeGuard` mutates that mode MID-PROCESS at 6 sites, so **any memo of a
  value downstream of `is_reproducible()` needs an EXEC-MODE TAG in its key** or it hands Audit bytes
  to a Throughput caller. (b) CAT is the SECOND-BEST case, not the loss predicted: its 0.379 hit
  ceiling is structural (unchanged from C=64 to C=16384) but its share is the highest at A=20 (15.7%,
  since it rebuilds a per-class F81 generator per DP class — 231 calls/iter vs 102) — **hit rate is
  the seductive number, share is the binding one**. (c) The n=400 TKF-DP pair peel is where the
  runtime actually is (**>=68.5% of its chain**, 31 ms/call) and is cache-hostile in BOTH layers: hit
  rate EXACTLY 0 below C=512 = 655 MB, and `felsenstein_paired.rs:222` calls `ReversibleExp::new`
  directly with ~100 distinct generators over ~100 calls, so a decomposition cache would miss too.
  It needs a different algorithmic idea, not a cache.
- **Also in this batch:** **#188** — a non-positive or non-finite move-weight total now fails BY NAME
  at the one site computing it. ★ The logged symptom (an `Option::unwrap` panic at zero) was 1 of 3:
  `--weight-scale nan --sample-indel` **exits 0** running the LAST term-op 40/40 iterations, and
  `--weight-scale=-100` **exits 0** running alignSubtree 40/40 — plausible files from the wrong
  sampler. Caught a REFERENCE ASYMMETRY: TS refuses a non-finite MOVE weight but silently normalises
  a non-finite CLASS share to 1, so `commands/mcmc.rs` mirrors that. Two anti-over-refusal controls
  are load-bearing: zero BUILTIN mass with a positive TERM-OP pool is LEGAL (it is what the four
  `native-cli-parity` dated cells do), and `+Infinity` is NOT refused because TS runs it.
  **#186** — the warm-start appendix documented the FSA annealing decoder as the only stage-(A) path
  while the shipped default is `--aligner viterbi-sl`; added `\secref{warmstart-viterbi-sl}`,
  `\secref{warmstart-profile-nj}` and `\secref{warmstart-decoderchoice}`, plus the previously
  UNDOCUMENTED `ε = 1e-3` branch-length floor (NJ clips negative branches to zero; one indel across a
  zero-length branch makes the initial likelihood `−∞` and the chain cannot start).
- **Incidental, worth fixing:** the committed `p2-pre` criterion baseline quoted in the bench header
  and in this file (dna4 54 ms / protein8 840 ms) is **STALE BY ~2×** — measured 40.25 / 416.80 ms.

### Tranche 0 — the 277-guard audit FIXED: 6 silent mis-scores + 5 silent narrowings + 2 reference defects, each killed as a MECHANISM (2026-11-01)
- Finding `doc/findings/tranche-0-guard-audit-2026-11-01.md` (audit + a per-finding disposition table + the
  three plan corrections the fix phase had to make to it); plan `doc/plans/rust-port-ts-retirement.md`
  Tranche 0. **18 of the 20 dangerous findings resolved, 2 DEFERRED-BY-NAME with their root cause proven.**
  Every parity claim is native `--reproducible` vs `npx tsx ts/cli/evolmoves.ts`, DEFAULT move weights,
  400 iterations, `--trace --thinning 1` **AND** `-o`, non-vacuity read off the TS stderr.
  Gate `ts/__tests__/native-cli-tranche0-guards.test.ts` (**53**, mechanisms A-J) + 3 cargo tests in
  `commands/mcmc.rs` (the FIRST tests in the native-binary crate). FULL VALIDATION: tier-1 fast suite
  **363/365 suites, 3191/3198 tests** (identical to the pre-batch baseline — no regression); tier-3
  `native-cli-*` **72 suites / 732 tests, 0 failures**; **249 cargo tests**; both det-math clippy gates
  (lib + cli) exit 0; `npm run typecheck` clean. The `engine-logsub-parity` backstop was run for the two
  owner families whose live scoring path the cache restructure touches — `-t SiteNu` (7) and
  `-t CodonSite` (20) — **every maxHRΔ = 0.00e+0**; the rest of that tier is a formality here (the only
  lib-path edits are a `debug_assert` predicate, compiled out of release, and a `validate()` message +
  visibility with no lib caller — and the TS leg was re-measured BYTE-STABLE across the wasm rebuild).
- **★ `--gamma 1` is IMPLEMENTED, not refused — and that is a PLAN CORRECTION over the first fix attempt.**
  `has_gamma = gamma >= 2` SILENTLY DROPPED the flag (measured `-o` DIFFERENT, 400 of 401 trace rows
  differing, first divergence trace iteration 1). The orphaned WIP refused it on the premise that "the native
  rate-mixture wire only builds a mixture at K >= 2"; that premise is FALSE. **BOTH tiers collapse K=1 to the
  single-class peel by their own explicit short-circuits:** TS `ts/tkf.ts:511` `isPureGammaK1` returns the
  BASE DENSE Q untouched — it does NOT build a 1-block blocky, which would be `Scaled(1.0)`, and ⛔ `Base` is
  NOT `Scaled(1.0)` — and Rust `MixtureCfg{gamma_k:1,p_inv:0}.is_trivial()` ⇒ `peel_blocks() == 1` over that
  same base Q, with `yang_gamma_rates(1, α) == [1.0]` for every α on both tiers. The ONLY blocker was an
  engine-side `debug_assert!(gamma_k >= 2)` (now `>= 1`). Now byte-identical, non-vacuous
  (`gammaIidRateMixture.alphaSlide 14/16`). Refusing would have traded a silent mis-score for a declared
  narrowing of a configuration the reference supports.
- **The SIX mechanisms** (each replaces the conflation, not the instance): **(1) flag PRESENCE vs flag
  VALUE** — `gamma`/`sample_mutsel_sites` are `Option<usize>`; presence feeds the composition CENSUS, the
  VALUE is guarded separately. With the effective bit in the census, ONE wrong value bypassed FOUR
  independent guards at once (every `conflictsWith` owner row + the `--sample-tkfdp` / `--summed-out-msa` /
  `--final-target` mixture refusals), so `--sample-cat --gamma 1` RAN a CAT chain where TS refuses. `--gamma 0`
  / `--sample-mutsel-sites 0` now refuse with the reference's own messages; `marginal-likelihood` carried a
  second copy of the `gamma >= 2` literal and got the same split. **(2) A VALIDATOR WITH ZERO CALLERS IS A
  DEAD GUARD** — `MixFragMixture::validate()` was a faithful, complete port of TS `validateMixFragMixture`
  carrying `#[allow(dead_code)]` and called from NOWHERE, while the `--mixfrag <file>` reader checked only
  that `exts`/`weights` were numeric arrays; all four rejection conditions now refuse with messages matching
  TS DIGIT FOR DIGIT (the length-mismatch case previously PANICKED, exit 101). **(3) ONE BOOL FOR TWO
  DIFFERENT REFERENCE MOVE SETS** — `ELECTRIC_MONK_DISABLED_MOVES` is deliberately NARROWER than
  `FIXED_ALIGNMENT_DISABLED_MOVES` (it holds `timeValidSlideMtm` but NOT `timeValidSlide`: "a BEAST-style run
  searches topology"), so `--time-tree --electric-monk --weight-timevalid-slide` was SILENTLY INERT while TS
  proposed the move 271 times. **(4) A CROSS-CLASS SCALAR AT 3 OF ~87 TERM-OP WIRES** — TS
  `termOpClassWeight` scales EVERY term operator by `classWeights[op.effectClass[0]]`; the native applied
  C_param at the three indel slides and C_branchLength at three builtins that `--time-tree` forces to zero, so
  both levers were partial no-ops (`--gtr --class-weight-param 2` diverged at row 1, `--gamma 4` at row 5,
  `--time-tree --class-weight-branch-length 2` at row 3). The four scalars are now bound BEFORE the first
  owner wire — which is also the structural reason the omission existed — and applied per an explicit CLASS
  MAP censused off the TS declarations (73 'param', 7 'branchLength', 6 'partition' UNSCALED since there is no
  lever, 1 'topology'); `--class-weight-param × --mixdom` is refused by name (the d3f1 wire hardcodes its four
  'param' operators). Byte-neutral at the defaults BY CONSTRUCTION (`1.0 * w` is bit-identical in IEEE).
  **(5) A MISSING ARITY CHECK, MADE STRUCTURAL** — a single-taxon `--calibrate` scored the density at the
  "MRCA" of a ONE-element set and FROZE the chain (4 distinct logL over 400 iterations vs 92 without it); the
  ≥2-taxon check now lives INSIDE `resolve`, so a taxon set cannot reach `monophyly_clades`/`calibration_specs`
  without one. **(6) A HAND-MAINTAINED ALLOW-LIST WHERE A DENY LIST WAS NEEDED** — see the next bullet.
- **★ The `--checkpoint`/`--resume` run-identity fingerprint is now DERIVED from the clap field set.** It was
  a `format!` string naming **121 of the `Cmd::Mcmc` variant's 382 fields**, so a resume silently continued a
  DIFFERENT chain whenever a chain-defining flag the string had never been taught about changed — the
  [[hand-maintained-list-drift-class]] applied to a SAFETY INTERLOCK whose whole purpose is to notice a
  changed option. Now `serde_json::to_value(&cmd)` minus `FINGERPRINT_DENY` (19 keys = TS's own 17 from
  `ts/cli/evolmoves.ts:1381` minus `version`, + the three native-only output sinks), so a NEW flag is covered
  BY DEFAULT and `Serialize` on `Cmd` is load-bearing. THREE measured holes closed: adding
  `--branch-site-omega-moving` on the resume (which RE-ENABLES alignBranch/alignNode ⇒ a different move
  surface, and the check PASSED); every Mode-2 hyperparameter / sidecar / constraint / dated move weight (the
  native Mode-2 resume is a deliberate SUPERSET of TS, which refuses `--checkpoint × --time-tree` outright, so
  the fingerprint was the ONLY protection there); and the general tail incl. **the input alignment itself** (a
  resume against a completely different alignment exited 0). Legitimate resume is still byte-identical
  (200 straight == 100 + 100); 11 pre-existing `native-cli-resume*` suites green. Also added TS's missing
  sibling refusal `--checkpoint/--resume × --target-ess`.
- **Two REFERENCE defects, handled in opposite directions on purpose.** **(a) FIXED IN TS:** the Rate4Site
  crash is an ALIGNMENT-BLIND CACHE KEY and the SECOND instance of issue #43. `Rate4SiteLLCache`'s signature
  covers the rate grid, the branch lengths and (via `${branchKey}:${len}` pairs) the TOPOLOGY, but NOT the
  ALIGNMENT — an accepted alignment move changes the COLUMN SET at a matching signature, so a born column's
  `table.get(key)` was `undefined`. Fixed with the lazy-fill shape already written in `branch-site-omega.ts`,
  at all THREE unguarded instances (`rate4site.ts` LIVE, `codon-site-omega.ts` + `raser-persite.ts` LATENT and
  guarded pre-emptively). A DB-neutral READOUT, so not a sampler re-baseline: native output byte-UNCHANGED, TS
  went from exit 1 to exit 0, post-fix TS == native byte-for-byte on all three TSVs at `--thinning` 1 AND 5,
  and the default `--thinning 10` output is byte-UNCHANGED. ★ PLAN CORRECTION: it is NOT thinning-1-specific
  (crashes at 1, 2, 3 AND 5), the audit's "thinning 10 fails differently" was a `-o /dev/null` harness
  artefact, and `--rate4site` is NOT fixed-alignment contra its own module header. **(b) REFUSED + PINNED:**
  `ts/mcmc-runner.ts` adopts the proposal's `newLL` at :4679 but applies the length-cap reversion at :4715,
  which flips `accepted` WITHOUT rolling `currentLL`/`currentPrior` back — so after a cap-reverted
  treeScale/branchSlide TS scores every later accept against a state it DISCARDED. Reproduced: at
  `--max-branch-length 0.3` TS row 1 reports the UNREVERTED initial `tree_height 2.2` together with a logL
  BIT-IDENTICAL to the one it reports at cap 999 where the move was genuinely ACCEPTED; the native reports the
  initial logL, matching the reverted state. Fixing TS would re-baseline the sampler, so a finite
  `--max-branch-length` is refused by name and the gate PINS that equality. ★ SCOPE DERIVED (narrower than the
  audit's reading): only `treeScale`/`branchSlide` + the term-op arm supply `newLL`, and they change branch
  LENGTHS not `seqLen`, so the always-on `--max-internal-seq-len-ratio 2` and a finite `--max-seq-length`
  cannot newly bind for them — ONE predicate closes Mode-1 and Mode-2 alike, and the sibling caps stay live.
- **The Mode-2 unset-slot TS-throw class, THIRD instance** — trait × `--time-tree` ran 400 dated iterations
  (exit 0, a 401-row trace) where TS exits 1 on an uncaught `TypeError` in `readRate`. Now refused by name
  alongside its two documented siblings, with the TS throw PINNED so the gate fails when TS is fixed. It
  survived two sweeps because its symptom is a bare `TypeError`, not a thrown "the '<slot>' slot is unset"
  message; `doc/findings/owner-composition-sweep-2026-10-28.md` carried it under a heading asserting "the
  native side is handled", now corrected. ⛔ LIFTING IT NEEDS TWO FIXES, named in the refusal: the TS seed
  repair AND moving the engine's trait term-op push (104-107) ahead of the Mode-2 block (TS registers
  `traitCTMC` BEFORE the tree prior). Also ported the MASCO × trait-CTMC leaf-annotation collision refusal,
  in TS's own guard order — closing an INVERSION where the native refused the branch TS runs
  (`--trait-kind trait.host`) and ran the branch TS refuses (the default kind).
- **Two DECLARED narrowings replacing silent drops:** `--adapt-weights` with a nonzero weight on any move
  outside the native 9-code adapt table (TS renormalises within each class over NINETEEN moves, so the
  per-class denominators diverge at the first adapt interval — measured first differing row 101-127 across
  four moves; the refusal list is DERIVED from the same `tracked` table so the two cannot drift), and
  `--replica` × `--samples`/`--sample-histories`/`--move-stats`/`--trajectory-hash`/`--auto-burn-in` (the
  replica branch returns before every readout writer; TS DOES honour `--samples` there).
- **⛔ GATE BLINDNESS REPAIRED, not worked around.** All 20 findings were invisible to a passing gate, in four
  distinct modes, each now a cell: a COUNT FLAG only ever exercised at a typical value (13 suites pass
  `--gamma`; `grep "'--gamma', *'[01]'"` over all of them returned NOTHING); a FILE-VALUED flag only ever
  exercised at its bundled, hardcoded-valid default; a CLASS-WEIGHT lever pinned to its neutral value BY
  CONSTRUCTION inside a TWO-HOP gate (`native-cli-move-weights.test.ts` passes all four `--class-weight-* 1`
  explicitly); and a missing CROSS-PRODUCT cell (`native-cli-timevalid-slide.test.ts` is a true native-vs-TS
  gate but never crossed `--electric-monk`). Plus one outright REPAIR: `native-cli-tuning-flags.test.ts`
  carried a `max-branch-length 1.5` PARITY cell whose own comment admitted "the cap may not bind in 60 iters
  (non-vacuity not asserted)" — a parity claim whose feature never fires asserts nothing — now a refusal cell
  plus a `--max-seq-length` parity cell for the sibling the scope analysis clears. And
  `native-cli-resume-mode2.test.ts`'s fingerprint cell only ever flipped a tree-prior BOOLEAN, which the
  allow-list DID carry, so it passed while every parameter-level mismatch sailed through; the replacement
  cargo guard enumerates over the LIVE field set instead of a chosen example.
- **DEFERRED-BY-NAME (2), both root-caused, neither CLI-observable.** **T0.1's machine-precision fold canary**
  (`maxHRΔ = 3.553e-15`; `-o` and all 1200 trace rows byte-identical at the CLI): `engine/target.rs
  apply_score_accept` receives `trait_ref` and uses it ONLY for `engine_likelihood`, never adding
  `trait_prior` after `log_bl_prior` — although the comment directly above states that exact failure mode for
  `owner_prior` — plus the 6 trait term-op arms and `log_prior_full` folding trait BEFORE bl where TS's flat
  left-fold is `(E+bl)+T`. Turn-key scope (9 sites, or the drift-proof `trait_c` through
  `full_prior_from_param`'s 88 call sites) is in the plan. **T0.2's Dirichlet unification**, where the probe
  SETTLED the DB question by proof: **no silent DB break exists anywhere** — the guard fires on a predicate
  over the UNORDERED pair {x, x'} (non-finiteness is invariant under negation) ⇒ a symmetric support
  restriction ⇒ DB-preserving; and the ONE unguarded site (TS `trait.exchMove`/`freqMove`) yields `NaN` which
  the runner turns into a HARD THROW, i.e. a reachable ABORT, not a wrong answer — the opposite of what the
  issue title suggests. What remains is a faithfulness divergence (TS aborts where Rust cleanly rejects) plus
  the shared-helper + symmetric-clamp cleanup; details in the plan.

### R1e batch 1 — the `cli` golden family: 5 non-`mcmc` subcommand cells, 9 frozen layers (2026-11-20)
Plan `doc/plans/rust-port-ts-retirement.md` → R1e (which now carries the full batch record + the
refusal list + the next three batches in order). **The FIRST golden cells that are not a chain.**
`cli/{score-msa, consensus-tree, consensus-alignment, model-finder, init}`, gated by
`rust/tests/golden_cli.rs` (7) + 3 `cli::golden` unit tests + 1 `golden_mcmc.rs` layer-order pin.
**ADDITIVE, MEASURED:** cargo **289 → 303**, the 28 committed cells BYTE-UNTOUCHED
(`golden verify: KNOWN DEFECT=6 OK=27`, exit 0, every kernel cell's `at_mint` fraction unmoved), both
wasm artifacts **BYTE-IDENTICAL after a full `npm run build:wasm`** (sha256 `694eb02bd212de42…` before
and after — so the TS leg cannot have moved), and all five live differential jest gates still green
(41 tests).
- **H1/H2 — layers are DATA, and the layer NAME carries the sink token.** `RunOutput`'s four fixed
  fields + `LAYER_ORDER: [&str;4]` + the `layer()` match became a `BTreeMap<String, Vec<u8>>` filled
  from the cell's own declared list, checked in the cell's own order.  New sink tokens `{{outprefix}}`
  (three subcommands take `-o <prefix>` and write `<prefix>.<ext>`) and `{{file:<tag>}}`
  (`--emit-model`), with the layer spelled `outprefix:.clades.tsv` / `file:emit-model.json` so the
  layer RESOLVES to the path its own argv token produced — ★ no second list to keep in step with
  `argv`, and a cell that declares a layer whose sink it forgot is told which token is missing.
  The measured `mcmc` order survives as `MCMC_LAYER_ORDER` and is now PINNED against every `mcmc`
  cell, so the rationale recorded in `cli::golden`'s module docs cannot drift from the cells it was
  measured on.  **Digest-neutral by construction:** `input_digest` covers `argv ‖ exec_mode ‖ inputs`,
  NOT `layers`.
- **★ The mint gate got STRONGER, not just generalised.** Every frozen layer must now be either
  TS-certified (reference bytes supplied AND byte-equal) or one of `NATIVE_ONLY_LAYERS`; reference
  bytes FOR a native-only layer, or for a layer the cell does not freeze, are refused too.  The former
  `_ => "rust-regen"` fall-through could stamp an UNCERTIFIED provenance onto a mint — a cell asserting
  a false fact about its own oracle, i.e. this tier's dominant risk re-entering through the writer.
  `--ts-output`/`--ts-trace` are now shorthands for the repeatable `--ts-layer <layer>=<file>`.
- **H6 — non-vacuity had to become CONTENT-based, and that is mandatory not conventional.** `require`
  is move-stats-only and a SUBCOMMAND produces no move-stats, so a `cli` cell's `require` would be `{}`
  and the cell would pass forever (the failure this repo has been bitten by twice).
  `NonVacuity.content` is a list of tagged `ContentCheck` DATA dispatched to a registry of five pure
  fns (`layer-min-occurrences`, `layer-absent`, `layer-min-lines`,
  `layer-distinct-numeric-column-values-at-least`, `layer-numeric-column-rows-below`); each REFUSES a
  vacuous parameterisation (a zero count, a missing needle, `at_least 1` on the distinct-values
  predicate) and an UNKNOWN tag is a HARD failure, never a skip.  A mint is refused outright when a
  cell declares no instrument at all.  ★ **And the honest statement of what a content check buys when
  the same layer is frozen byte-for-byte: on a plain verify it is IMPLIED — its value is that it
  SURVIVES A REGEN**, so a `golden regen --reason` that lands on a DEGENERATE answer (a perfect score,
  a single-clade consensus, a gapless warm start) fails instead of being blessed.
- **Every instrument is a number read off a real run, and every one is proven to BITE.** score-msa TCS
  `0.3750` (with the perfect line required ABSENT); consensus-tree `clades.tsv` support `0.6000` ×2;
  ★ consensus-alignment `reliabilities.tsv` 3 of 10 columns at `0.950000` — **the load-bearing one**,
  because the decoded FASTA has ZERO gaps on this trace so the suite's own `stdout.length > 0` is
  VACUOUS and a byte-freeze alone could not tell a real column-DAG decode from the identity answer;
  model-finder 6 distinct BIC values `325.367…344.957`; init 4 `anc_` + exactly 2 gaps.  Proven by
  **15 perturbations** (5 cells × {byte, content-threshold, argv}) plus **all 9 layers** individually
  (ENGINE CHANGED at the right layer, exit 1), and a cargo test that re-runs every declared predicate
  against its own frozen bytes AND against a per-predicate degenerate substitute.
- **⛔ H9 — the ExecMode control is NOT inherited, as a CHECKED premise rather than an omission.**
  MEASURED: every frozen layer of all five cells is byte-identical with and without `--reproducible`,
  so the `mcmc` family's control (which moves the trajectory digest on 4/4) would be VACUOUS here — and
  that control's own assertion is that going vacuous is the real risk.
  `the_execmode_control_is_absent_because_this_family_is_execmode_insensitive` pins the premise and
  FAILS the day a `cli` cell becomes ExecMode-sensitive, which is when the control becomes available.
- **H7 + a drift guard the batch's own absence motivated.** `golden_mcmc.rs` filters `family == "mcmc"`
  in every load gate, so a `cli` cell would have had NO cargo-side assertion at all;
  `every_golden_family_has_a_cargo_gate_file` now asserts a two-directional set equality between the
  families in `INDEX.json` and the `golden_<family>.rs` files on disk, so a NEW family fails until it
  gets a gate and a STALE mapping entry fails too.  TS-INDEPENDENCE re-verified on the BUILT binaries
  under `env -i PATH=<empty dir>`: `golden_cli` **7/7**, `golden_mcmc` **14/14**, `golden_kernel`
  **17/17**, all exit 0 (control: not even `sh` resolves).
- **★ THREE MEASURED SCOPE CORRECTIONS to the survey, recorded in the cells rather than smoothed over.**
  (1) `-o <prefix>` **SUPPRESSES stdout entirely** on `consensus-tree` and `consensus-alignment`
  (0 bytes), so one invocation cannot freeze both stdout and the sidecars as the scope assumed — but
  the stdout-only form is BYTE-IDENTICAL to the frozen `.nwk` / `.fasta` layer (104 / 56 bytes,
  cmp-equal), so freezing the `-o` form loses no answer.  (2) `init` is **ONE** cell, not three:
  `--aligner {viterbi-sl,fsa,profile-nj}` give the SAME sha256 (`158051ce9e03802f`) on the suite's own
  fixture, so three cells would buy nothing AND make an `--aligner`-ignored regression invisible; the
  flag IS wired (they diverge on a divergent fixture).  (3) For all five cells the gate's argv IS the
  cell's argv token-for-token (no native-only sink to strip), so `mint.ts` SAYS SO and checks the
  declaration is consistent, instead of re-running the identical comparison and reporting two checks.
- **Refused BY NAME:** `import × manifest.json` (MEASURED non-deterministic — a wall-clock `timestamp`
  plus the absolute out-dir twice; ⛔ the fix is to make the GENERATOR deterministic at source, not a
  hand-written `volatile_fields` list redacting the output of the thing under test);
  `resume-cross-tier` as resume cells (a two-invocation question `run_cell` cannot express) and its
  `--summed-out-msa` family (pins a KNOWN TS defect by design); `launch` (NATIVE oracle ⇒ R5);
  `validate-composition` + the error halves of 7 suites (~27 tests, blocked on the **stderr/exit-code
  layer**, deliberately deferred so it is designed ONCE with R1a's `flag-surface` +
  `latent-state-refusals` — a refusal pinned on its stderr MESSAGE is what the repo's own rule
  requires); `init --aligner {fsa,profile-nj}` as separate cells.

### T4.ABS — the ABSOLUTE oracle: 24 frozen HIGH-PRECISION kernel references, and TWO new candidate defects (2026-11-20)
★ **BOTH candidate defects CLOSED 2026-11-20 by the γ batch (#193/#194) — see the γ-batch landmark above;
this section is retained as the diagnosis trail, so read its "Remedy:" clauses as what was then proposed
and has since shipped.**
Plan `doc/plans/rust-port-ts-retirement.md` → `T4.ABS (T4.2 increment 2)`. **The instrument the repo did
not have.** Every CLI-level correctness gate here is DIFFERENTIAL, and TS reaches the engine over wasm,
so a KERNEL defect is SHARED by both legs and the comparison is blind to it BY CONSTRUCTION — three
shipped under a green suite (#189's `exp(Q·t)` entries at `8.4e13` ⇒ `logL = +4817` at exit 0; #191's
A=61 eigensolve; the `+I` zero-generator's `−1.11e-16` log diagonal). ⛔ **And a T4.2 `mcmc` golden
cannot see them either** — it freezes whatever the engine said, so a wrong-but-stable engine mints a
wrong-but-stable golden (that tier's own stated limitation). The answer is a reference computed by an
implementation sharing NO code with the engine, to precision far beyond f64.
- **SHIPPED:** `rust/src/cli/golden_probes.rs` (probes · bounds · invariants · load/verify/mint),
  `scripts/golden/reference/kernel_oracles.py` (the mpmath generator — **GENERATION-TIME ONLY**, the
  `experiments/oracle/` + `scripts/mixdom-oracle-dump.py` precedent, put INSIDE the T4.2 trust
  machinery), `evolmoves golden mint-kernel`, exit codes **5** ENGINE INACCURATE / **6** KNOWN DEFECT
  RESOLVED, `rust/tests/golden_kernel.rs` (16) + 7 lib unit tests, **24 cells** (1.2 MB).
  **ADDITIVE + BYTE-NEUTRAL, measured:** the four `mcmc` cells are byte-untouched, `cargo test
  --features cli` **266 → 289** (+23, nothing moved), and both wasm artifacts are **BYTE-IDENTICAL
  after a full `npm run build:wasm`** (sha256 `694eb02bd212de42…` before and after) — so the TS leg
  cannot have moved.
- **Five probes, each a shipped defect:** `reversible-expm` · `reversible-log-expm` · `rate-matrix`
  (which BISECTS the expm pipeline) · `gamma-rates` · `tkf91-joint-log`. Generators are tagged pure data
  (`model-file`/`gtr`/`cat-poisson`/`zero`), so the #189 profile (`π_min = 3.3e-61`) is a cell verbatim.
- **★ TOLERANCE DISCIPLINE, as a CHECKED property.** `Bound` is a two-variant closed enum:
  `Exact { why }` carries **NO NUMBER** (bit equality, used wherever the truth is representable —
  `exp(0·t) = I`, `yang_gamma_rates(1, α) = [1.0]`), or `Derived { formula }`, a TAG into
  `bound_allowed`, so **the fixture holds only the oracle-supplied INPUTS** and every coefficient lives
  in Rust source next to the test, with the argument in words in `derivation.bound_argument`.
  `kernel_fixtures_contain_no_chosen_tolerance` enforces it, including a per-formula allow-list so an
  UNREAD numeric input (a tolerance by the back door) is refused. EVERY entry is compared — no
  threshold, no subsetting, no relative-to-row-max (the `rel_big` trap, as a design rule) — and every
  verify prints `worst <frac> of bound` **on a pass too**.
- **MEASURED at mint.** GREEN: `expm-gtr-dna4` 0.250/0.250/0.145/0.140 at t ∈ {1e-9,1e-5,0.3,1.0};
  `expm-lg08` 0.100/0.050/0.245/0.184; `expm-cat189` (the #189 profile) 0.097/0.033 — confirming the
  shipped `PI_COND_FLOOR` Padé arm from OUTSIDE the suite that installed it; `rate-matrix`
  lg08/ecm61/cat189 0.040/0.014/0.047; `gamma-rates` k=4 α∈{0.1,0.5,1,2} 0.358/0.401/0.207/0.383, k=1
  EXACT. The at-mint gap was **worst green 0.401 vs closest declared 1.686× ⇒ 4.2×**, the α=0.05 cell
  being the closest call. ★ **SUPERSEDED TWICE.  A live `golden verify` (2026-11-25, 30 cells) reads worst green **0.467**
  (`gamma-rates-k4-a0.1`), closest declared 425× ⇒ a gap of **9.1e2×**.  ⚠ The figure recorded here on
  2026-11-21 — *"worst green 0.250 … α=0.05 to 0.002"* — was WRONG when written, not merely aged:
  `gamma-rates-k4-a0.1`'s `at_mint` is 0.4666 in the cell committed that day, and α=0.05's is 0.135,
  neither of which matches.  ✔ Measured by comparing `engine_at_mint` at `HEAD` against a full re-mint:
  byte-identical, so nothing drifted and the prose was simply mis-transcribed.  This is exactly why the
  line below says to re-emit from `golden verify`. Re-emit from `golden verify`, never from these frozen `at_mint`
  numbers — `rust/tests/golden_kernel.rs`'s module doc carries the live table and the separation test
  now reads the green side live for exactly that reason.
- **SIX DECLARED, SCOPED failures across FOUR tracked items — ★ now THREE across TWO** (#193/#194 closed
  the γ ones and their declarations are deleted). `expm-ecm61` t=0.3 **425×** over bound (#191,
  `|Δ| = 1.198e-11` at `P[15][36]` — independently reproducing the finding's figure to 4 digits);
  `expm`/`log-expm` zero-generator EXACT-bound mismatch at **`P[9][9]`, `P[10][10]`, `P[16][16]`** (the
  three states the `+I` finding names, confirmed byte-for-byte). CLOSED: `tkf91-joint-log` **96× / 30×**;
  `gamma-rates` α=0.05 **1.686× / 1.305×**.
- **★ THE RED-ON-ARRIVAL DECISION, resolved by SYNTHESISING two scope docs that CONFLICTED.** One
  recommended a `KnownDefect` verdict; the other said a known-failing reference must never be "a
  silently red fixture, because red-by-design is how a fixture gets regenerated away". Both are right,
  so the mechanism satisfies both: a declaration is **SCOPED** (named labels, or an explicit
  `whole_value: true` — an empty scope is REFUSED as an omission), **printed and COUNTED every run**
  (never silently green; exit 0 so never red forever), **never excuses an UNDECLARED entry** (anything
  outside the scope over bound is a hard `ENGINE INACCURATE`), and **fails loudly the day the defect is
  fixed** (`KNOWN DEFECT RESOLVED`, exit 6). So the zero-generator cells say *"exactly these three
  states are wrong and the other 397 are EXACT"* — far stronger than "known to fail". ⛔ Weakening the
  bound until ECM passes is REJECTED BY NAME in the fixture: `1.2e-11` is not a bound anyone derived, it
  is the number the defect produces.
- **★ `EngineInaccurate` is a SEPARATE verdict from `EngineChanged` because the correct responses are
  OPPOSITE.** CHANGED = "the answer moved; the golden cannot tell a fix from a bug" ⇒ investigate, then
  revert or `regen --reason`. INACCURATE = "the answer is WRONG against arithmetic that is not the
  engine's" ⇒ **never regen**; fix the engine, or widen the bound WITH A NEW DERIVATION (itself a
  question change ⇒ `FIXTURE STALE` next run). Reusing `EngineChanged` would put a wrong answer one
  `--reason` away from being blessed. `WriteMode::Regen` is refused outright for this family.
- **★ TWO NEW CANDIDATE DEFECTS, first MEASURED here (both FIXED 2026-11-20 — #193 / #194; the two
  "Remedy:" clauses below are what shipped, not open work)** — both shared by TS and Rust, so every
  differential gate is blind to them (the tier's thesis, demonstrated). **(1) TKF91 `log γ`:**
  `compute_tkf_indel_logs` takes `ln(γ)` with `γ = 1 − μβ/(λ(1−α))`, exposing the cancellation — unlike
  `log_beta`, computed from the well-conditioned `log λ + log e1 − log denom_mix`. At the PRODUCTION
  defaults (λ=0.01, μ=0.011) the breach is **96× at t=0.35, 30× at t=1.0** (`|Δ| = 4.9e-11 / 5.4e-12`).
  Remedy per the anti-clamp rule: write γ in `expm1` form with **no branch**, retiring the magic
  `(5μ+2λ)/6` constant and the `(μ−λ)t < 1e-6` cliff. ⚠ The claim is about the QUANTITY; the effect on
  `logL` is a separate measurement, deliberately NOT asserted. **(2) `yang_gamma_rates` at small α — AND
  IT CORRECTS THE SURVEY'S FRAMING.** The headline was a RELATIVE ~7000× at α=0.05 (engine
  `3.37259332353645776e-13` vs truth `4.812394300520985766624634e-17`, reproduced to every digit);
  against the bisection's OWN declared absolute tolerance the breach is only **1.686×**. Neither "7000×
  wrong" nor "fine": the engine very nearly delivers what `inv_reg_lower_inc_gamma` promises and the
  PROMISE is weak at small α. **A relative metric would have reported a four-order emergency; the
  derived absolute bound reports 1.7×** — which is exactly why this family's metric is absolute. Remedy:
  a RELATIVE stop condition. α is sampled by `alphaSlide` and settable with `--gamma-alpha` ⇒ REACHABLE.
- **PROVENANCE: the `gate_at_mint` rule CANNOT be copied, and saying so is the point.** A
  high-precision cell CREATES evidence no gate had; naming a gate as its authority would be a Pattern-8
  lie. The PURPOSE (*a cell must not be the sole author of its own authority*) is preserved by a
  mandatory `Derivation`: a committed generator whose **sha256 is recomputed IN RUST at mint AND at
  load** (so an edited generator makes every cell `GOLDEN UNTRUSTED`); `method` + `dps`; `dps_hi` + a
  REQUIRED-EMPTY `dps_hi_disagreements`; MANDATORY `cross_checks[]`, each with a required-empty
  disagreement list and ≥1 at the full 25 digits; `bound_argument`; and `invariants` asserted on the
  FROZEN value with **neither the engine nor the oracle** (★ the `stochastic` check alone would have
  caught #189's `8.4e13` entry). `trust` is **DERIVED**, not declared — `required_trust` grants
  `"high-precision"` only with both earning checks present, so the strongest level is the one a cell can
  least easily claim. ⛔ **THE HONEST LIMIT, in the module docs:** for an `mcmc` cell the mint re-check
  is a FULL re-verification; here it is a set of NECESSARY CONDITIONS, because Rust cannot re-derive a
  60-digit reference — which is exactly why the second algorithmically different route is MANDATORY.
- **★ mpmath `eigsy` is NOT the right mandatory cross-check for a model-file generator, and the reason
  is itself a finding.** Its deviation from the primary route is **FLAT at 8.2e-18 across dps
  60/100/140** — no precision closes it — because it answers the FORCE-SYMMETRISED question:
  `ReversibleExp::new` AVERAGES `S`'s off-diagonals, and a model file's `subrate` satisfies detailed
  balance only to f64 accuracy, so `max|S_ij − S_ji|` is **6.1e-17 (LG08) / 7.1e-17 (ECM)** and EXACTLY
  0 for a `build_gtr_q` generator. That measured asymmetry is now a TERM in the bound (recomputed in
  Rust, never frozen), the eigen route CALIBRATES it, and the mandatory cross-check is
  `expm(method='pade')` — a rational approximant with a LINEAR SOLVE vs a truncated polynomial with no
  division — agreeing at all 25 digits on **every** fixture.
- **NO new crate, and a `[dev-dependencies]` arbitrary-precision crate is DECLINED too** — the lib IS
  the wasm `cdylib` and `BuildInfo.float_deps` is asserted at exactly 4 (the `sha2`-refusal precedent).
  The oracle is FROZEN DATA in three representations (`values_dec` 25 digits · `values_hex`
  correctly-rounded bits, so an `Exact` cell asserts BITS · `round_residual_ulp`, the oracle's own
  rounding made explicit instead of hidden in the bound), and the loader CHECKS
  `parse(values_dec) == values_hex` and `|residual| ≤ 0.5` ULP.
- **TS-INDEPENDENCE re-verified WITH the new family present, not inherited:** `env -i PATH=<empty dir>`
  on the already-built binaries ⇒ `golden_kernel` **16 passed exit 0**, `golden_mcmc` **12 passed exit
  0** (control: not even `sh` resolves). ⚠ Run the BUILT binaries — `env -i PATH=<empty> cargo test`
  fails `linker 'cc' not found` exit 101, a toolchain artifact with nothing to do with TypeScript. The
  scanner was WIDENED in the SAME change (else [[hand-maintained-list-drift-class]]); ★ the first
  attempt was WRONG in an instructive way — a BARE `mpmath` needle tripped on a verify-path test that
  legitimately asserts a cell's recorded `derivation.tool` NAMES mpmath, i.e. a PROVENANCE assertion,
  not a dependency. Needles are therefore QUOTED-COMMAND/QUOTED-PATH shaped (`"python`, `.py"`), and the
  kernel family additionally asserts `Command::new` count == **0** (an absolute, not an allow-list ⇒
  cannot drift) + zero `include_str!`/`include_bytes!`. The scanner tripped on ITSELF twice more.
- **The question digest is SEPARATE from `input_digest`, deliberately:** generalising it would have
  moved the four committed `mcmc` cells' digests ⇒ all FIXTURE STALE at a moment when re-minting needs
  TS, i.e. breaking a green tier for a shape preference. `kernel_question_digest` covers
  `probe ‖ params ‖ oracle_method ‖ dps ‖ bound`, because changing what was computed — or what is being
  ASSERTED — changes what is being asked. ★ That also makes widening a bound non-silent.
- **Cost:** the kernel tier verifies in **0.07 s**; generation is ~10 min one-off, dominated by the two
  A=61 ECM cells. **ECM is frozen at ONE `t` (0.3), not two** — 3721 entries × three representations is
  ~330 KB and a second branch length adds a data point, not a distinct question; `t = 1.0` is reachable
  via `--only ecm61`. Named, not silently taken.

### `+I` native-vs-TS: CLOSED at exactly 0.00e+0 — the invariant class's ZERO generator went through the eigensolve (2026-10-31)
- `doc/findings/invariant-class-zero-generator-expm-2026-10-31.md`. The reported canary was
  `--gtr --invariable --gamma 4` (3 differing trace rows at iterations 94/95/96, 1.42e-14, `-o` identical) and the
  conjunction looked load-bearing. **★ PLAN CORRECTION — it is not: the discriminator is `p_inv > 0` ALONE.** Measured
  at 400 iterations: `--gtr` / `--gtr --gamma 4` / `--gamma 4` / base are **exactly 0**, while `--invariable` ALONE
  diverges at **iteration 3** (23 rows), `--invariable --gamma 4` without GTR at 17, `--gtr --invariable` at 17 (first
  iteration 226 — and **0 rows at 200**, a window artefact, as is the canary's own 0 at 60 iterations). `--gtr` has no
  causal role; it only reshapes the move stream.
- **MECHANISM.** TS folds `+I` into `params.sub` as `buildZeroRateMatrix` (`ts/tkf.ts`) — an identically **ZERO**
  `DenseRateMatrix` — and then read its transition matrix through the generic reversible eigensolve. For `Q ≡ 0` the
  symmetrised `S = 0`, so `P_sym` returns **exactly `I`**, and the de-symmetrisation's last step
  `P_ii = (1/√π_i)·P_sym_ii·√π_i` (`rust/src/numerics/matexp.rs:145-147`) degenerates into a **`√π`
  multiply-divide ROUND-TRIP** = `1 − 2⁻⁵³` wherever `π_i` makes it lossy — **3 of 20 states for the CLI's default
  LG08** (9, 10, 16) ⇒ a log-transition diagonal of `−1.11e-16` instead of exactly `0`, **t-INDEPENDENT** (a property
  of π, not of the branch length), in the invariable class's CLV at every node of every column. The Rust engine never
  paid it — `PeelSpec::block_rev(PeelBlock::Invariant)` is `None` and both `build_felsenstein_params_spec` and
  `mixture_logexp_blockdiag` write the EXACT identity. **The third instance of the lossy-round-trip canary class.**
- **The fix is TS-side; the ENGINE IS UNCHANGED and was right throughout** (`exp(0·t) = I` is exact mathematics with
  no modelling content — there is no spec reading under which a `+I` transition diagonal below 1 is correct, so this
  was a rounding bug in the reference, not a port gap). `ts/submat.ts` `DenseRateMatrix.zeroGen`: an all-entries-zero
  predicate short-circuits `logExpBlocks` → exactly `{0 diag, −∞ off}` **and** `exp`/`expBlocks` → exactly `I`.
  **Both are required**: the carried-CLV attachment scorer reads `expBlocks()` + `Util.log` (`ts/carried-clv.ts
  logExpMatrixBlocks`), deliberately NOT the reversible-WASM log path. Keyed on the matrix's **STRUCTURE**, not on
  `pInv > 0`, because TS inserts the zero block on SLOT presence while Rust's `blocks()` keys on `pv > 0.0`.
- **AFTER: 15 of 15 configs at exactly `0.00e+0`** (both seeds, 60/200/400 iterations, a gapped fixture, and all four
  non-`+I` controls). **Provenance triple — ★ INVERTED, because the fix is TS-side:** the NATIVE trace is
  byte-UNCHANGED 15/15 (nothing under `rust/`), the TS trace CHANGED in exactly the 8 already-divergent configs and is
  byte-UNCHANGED in the other 7, and post-fix TS == pre-fix NATIVE byte-for-byte 15/15. **No currently-passing config
  moved bytes**, and both logHR goldens pass unchanged (no re-baseline).
- **⛔ WHY EVERY GATE WAS BLIND — TWO layers, both MEASURED.** (1) **FIXTURE**: the lossiness is a pure function of π,
  and *every* rate matrix in the 1012-test `engine-logsub-parity` backstop has a π for which the round-trip is EXACT
  — `protGtr` is uniform 1/20 (0 of 20 lossy), `dnaGtr` is `[.3,.2,.25,.25]` (0 of 4) — so a hand-written "nice-π"
  generator cannot express a π-DEPENDENT float defect (NEW entry in the blindness catalogue, next to two-hop legs, one
  array fed to both sides, and `-o`-only assertions). (2) **SCALE, the deeper one**: fixing (1) is NOT enough —
  `engine_log_sub_invariable`/`_gamma` on LG08 over a `(p_inv,α,K)` grid reads `0.00e+0` **with the fix reverted**,
  because ~1e-16 in one `logSumExp` term is 100× below 1 ULP of a logL of ~70. **No direct-value likelihood comparison
  can see this at all**; it needs accept-decision amplification over a chain.
- **GATES** (each verified NON-VACUOUS by `git stash`-ing the fix): `ts/__tests__/native-cli-invariable-zero-generator.test.ts`
  (15) — native vs TS CLI at **DEFAULT move weights**, `--trace --thinning 1` compared byte-for-byte AND `-o`,
  per-iteration max|Δ| asserted `=== 0`, the four non-`+I` controls in the SAME describe, every cell labelled with its
  MEASURED pre-fix divergence and both window-artefact cells called out as such; non-vacuity off TS stderr
  (`Subtree realignment` proposed, `pInvSlide` proposed AND accepted). Plus the `P2 (+I) BLINDNESS REPAIR` describe in
  `engine-logsub-parity.test.ts` (7) — **bit-level on the operand**, not on anything summed into it: the folded `+I`
  class's log-transition must be EXACTLY `{0, −∞}` and its `exp` exactly `I`, through BOTH accessors, 6 branch lengths
  × 5 `(p_inv,α,K)` configs (5/5 fail reverted at `1.11e-16`). Both carry an **anti-blindness assertion** that the
  fixture's π still HAS a lossy-√π state, and the backstop one also pins that `protGtr`/`dnaGtr` do NOT.
- **Byte-neutral for the backstop, MEASURED not argued**: for both backstop fixtures the pre-fix eigensolve-derived
  zero block is bit-identical to the exact identity at all 6 branch lengths and all entries, so every
  `engine-logsub-parity` family is unaffected (confirmed by the full re-run).
- **NAMED, NOT FIXED (cost makes it Ian's call):** the lossy `√π` round-trip is removable for EVERY generator by
  taking `p[(i,i)] = p_sym[(i,i)]` directly in `matexp.rs` (mathematically identical). NOT done here — TS reaches that
  same Rust code, so it would shift `exp(Q·t)` by up to 1 ULP for every model on BOTH tiers at once, i.e. a broad
  deliberate re-baseline of the goldens and of every parity family. It would NOT subsume the engine's
  `PeelBlock::Invariant` shortcut, which should stay (exact AND skips an eigensolve).

### plain `--mixdom` native-vs-TS: CLOSED at exactly 0.00e+0 — the d3f1 wire's lossy `exch` round-trip (2026-10-31)
- **The last `--mixdom` canary (181 of 200 trace rows differing, first at iteration 7, max 2.273737e-13 = 16 ULP,
  `-o` byte-identical) was ONE expression in the native d3f1 ASSET, not a kernel defect.**
  `rust/src/models/mixdom_d3f1.rs` `mixdom_d3f1_term_wire` pushed `exch = (sExch·π_b)/π_b` (the
  `extractExchFlat` round-trip) and `build_gtr_q` then recomputed `Q_ab = exch·π_b` — multiply, divide,
  multiply — while TS plain `--mixdom` evaluates `Q.setRate(a,b, S[a][b]*pi[b])` in ONE multiplication
  (`ts/io/mixdom-d3f1.ts mixDomParamsFromRaw`, and `\secref{mixdom}` specs the generator as RAW `S^{(d)}π^{(d)}`).
  The round-trip is lossy on **57 of 1140** off-diagonals (5.0%, max rel 2.576e-16); a 20-letter per-domain
  peel over every column amplifies that to up to 16 ULP of logL. FIX = push the RAW `sExch` when `!train`.
- **★ The ENCODING IS PER-PATH because the TS reference has TWO producers for the same fixed model that
  differ by 1 ULP.** Plain `--mixdom` sets no `mixdom.*` slot, so `mixDomParamsFromSlots` returns `base`
  unchanged and TS never round-trips; `--sample-mixdom` seeds the slots via `mixDomSlotsFromParams` →
  `extractExchFlat` and rebuilds through `buildGtrRateMatrix`, so TS ITSELF round-trips. One wire cannot
  serve both, so the fix gates on the `train: bool` the builder already took (the `train` arm is the SAME
  expression as before ⇒ `--sample-mixdom` is bit-identical by construction). Unifying TS's two producers
  would re-baseline a TS path and is **deliberately NOT done** — left as a named question for Ian.
- **Measured 0 differing rows / trace + `-o` byte-identical on 9 configurations** (4 × `--mixdom` on the
  4-taxon gapless fixture at seeds 42/7/11 × 60/200/400 iters, 2 × `--mixdom` on a 5-taxon GAPPED deg-3-root
  fixture, 3 × `--sample-mixdom`), all non-vacuous (47–115 distinct logL values). Provenance: the **TS** trace
  is BYTE-UNCHANGED across the fix and the post-fix **native** trace is BYTE-IDENTICAL to the PRE-fix TS trace
  — the native moved onto TS. Controls unmoved: plain TKF92 / `--gamma 4` / `--gtr` / `--gtr --gamma 4` /
  `--gtr --invariable` all 0.
- **⛔ BOTH existing mixdom gates were blind BY CONSTRUCTION.** `native-cli-parity` N9-mixdom is a TWO-HOP
  (native binary vs `engine_run_mcmc_native`, both legs the same Rust engine) fed a TS-built reference wire
  that itself round-tripped, asserting only on `-o` — it passed with AND without the fix, because a 1-ULP
  `cur_ll` shift flips no accept at N=60; it is repaired to build `exch` RAW when `train=false`.
  `engine-logsub-parity` §A0-MixDom-2a feeds ONE `exch` array to both `buildGtrRateMatrix` and the wire, so
  the encoding can never disagree there. NEW gate `ts/__tests__/native-cli-mixdom-exch-parity.test.ts` (7):
  native vs the **TS CLI**, DEFAULT weights, `--trace --thinning 1` byte-compared **and** logL max |Δ|
  asserted `=== 0`, plus `-o`, with non-vacuity read off the TS acceptance table (the native prints nothing
  on success). **Lesson: an asset/config-construction defect needs a gate whose two legs are DIFFERENT TIERS
  and whose assertion is the per-iteration score — `-o` alone cannot see a mis-scored run.**
- **★ PLAN CORRECTION shipped with it:** `--gtr --invariable` IS now exactly 0 (the Holmes-Rubin
  outside-association fix `59cd4fdc` closed it) — but **`--gtr --invariable --gamma 4` is NOT**: 3 differing
  rows (iterations 94/95/96), Δ 1.4210854715202004e-14, `-o` identical, confirmed by two independent
  measurements at this HEAD. A relayed "both are exactly 0" claim is wrong for the `--gamma 4` variant.
  `doc/findings/rust-port-mixdom-exch-roundtrip-2026-10-31.md`.

### T4.2 golden fixtures — frozen, provenanced engine answers that assert WITHOUT TypeScript (2026-10-30)
Plan `doc/plans/rust-port-ts-retirement.md` Tranche 4 (which now carries the **full enumeration by name**
of everything still TS-dependent — R1…R9 — so the next increment is a lookup, not a re-derivation).
The Phase-4 prerequisite: every CLI-level correctness gate here is DIFFERENTIAL (spawns `npx tsx
ts/cli/evolmoves.ts` and compares bytes), which is right while TS is the reference and evaporates the
moment it is retired. A golden fixture replaces the question: not "does Rust agree with TS?"
(unanswerable without TS) but **"is this the engine we certified?"**
- **Where the assertion lives.** NOT jest — the host of every differential gate. Each cell is verified by
  a `#[test]` in `rust/tests/golden_mcmc.rs` (12 tests, **0.43 s**; + 12 lib unit tests — 8 in `cli::golden` incl. the mint gate, 2 sha256 FIPS-vector, 2 provenance), spawning
  `env!("CARGO_BIN_EXE_evolmoves")`. **PROVEN independent:** the whole tier passes 12/12 under
  `env -i PATH=<empty dir>` — not even `sh` resolves, let alone `node`/`npx`/`tsx`/`npm` — plus a
  structural test that no `golden_*.rs` references the TS CLI or spawns anything but the native binary
  (⚠ that scanner's needles are assembled at runtime, because the first version failed on itself).
- **Four verdicts, four exit paths, no overlap** (`cli::golden::Verdict`; CLI exit codes 0/2/1/3/4):
  **OK** · **FIXTURE STALE** (the `input_digest` differs ⇒ the harness is asking a DIFFERENT question —
  reported BEFORE the binary runs, naming the field: `seed: golden asks "42", harness supplies "7"`, and
  never counted as a regression) · **ENGINE CHANGED** (same question, different answer; names the first
  layer to break and, for a float, both hex forms + the **ULP distance**) · **INDEX DESYNC** (a declared
  cell with no file, or a file no index entry declares — deleting a frozen cell must FAIL) · **GOLDEN
  UNTRUSTED** (blank `gate_at_mint`, empty `cross_checks`, a non-Audit `exec_mode`, or frozen bytes
  edited out from under their own recorded sha256). All five refusals are gated.
- **★ MEASURED: the three redundant artifact layers are LOAD-BEARING, not belt-and-braces.** Against a
  real zero-edit behaviour change (dropping `--reproducible` ⇒ the Throughput reassociated/SIMD kernels),
  over the four cells: **trajectory-digest 4/4 differs, `trace.tsv` 2/4, `out.sto` 0/4.** So `out.sto` —
  the artifact every existing `native-cli-*` gate compares — is BLIND on every cell, because reassociation
  shifts `log_hr` by ~1 ULP without flipping an accept on a short chain. Layers are checked
  digest → trace → `out.sto` and the FIRST to break is reported. The control test fails if it ever goes
  vacuous (the real risk — [[o0d3-rust-direct-db-reproof]] measured configs where `--fast` and
  `--reproducible` give identical trajectories) **and** if `out.sto` ever starts discriminating.
- **★ PLAN CORRECTION — `wall_clock_ms` is NOT nondeterministic.** The design expected it to be a timing
  read and to make the tier flaky. The native trace writer emits literal `0` for `tree_distance` /
  `alignment_distance` / `wall_clock_ms`, and the TS CLI's trace is byte-identical on all four cells, so
  **all eight columns are frozen and `ts_comparable`**. The per-column policy is still recorded as DATA
  (`native-cli-tkfdp` declares two columns non-comparable in a buried prose comment), so a future
  genuinely non-comparable column can say so in the fixture.
- **Freezing a WRONG value is the dominant risk** (a golden has zero statistical power about correctness;
  a wrong certification makes the bug immortal and PROTECTS it). Six mechanical defences:
  **(1)** `minted.gate_at_mint` is mandatory and must name the live differential jest test that was green
  — the freeze is a TRANSCRIPTION of existing evidence. **(2)** `scripts/golden/mint.ts` asserts native ==
  TS byte-for-byte at the cell's exact argv AND at the gate's own argv — and then `evolmoves golden mint`
  **re-reads the TS bytes in Rust** and refuses unless they equal the native bytes it is about to freeze,
  so the certification is a CHECKED FACT, not a flag the TS driver can assert into existence.
  **(3)** `cross_checks[]` must be non-empty, with `ts-only` cells tagged `trust: "single-oracle"` in the
  index and COUNTED every run (today 4/4 — the honest statement of how much rests on one implementation).
  **(4)** Audit only. **(5)** `--reason`-mandatory regen, append-only `history[]` (prior artifact digests +
  prior build block), and `minted.oracle` flips to `rust-regen` so decayed cells stay queryable.
  **(6)** The tamper gate. ⛔ **Frozen fixtures are ADDITIVE until TS is retired: a golden disagreeing with
  a GREEN TS gate is INFORMATION — report it, never `golden regen` it away.**
- **New CLI surface** (all additive; absent ⇒ byte-neutral): **`evolmoves golden {verify,mint,regen}`** (+ **`mint-kernel`**, T4.ABS) ·
  **`evolmoves build-info`** (the provenance block as JSON — `--version` prints only `evolmoves 0.1.0`,
  which cannot interpret a frozen f64) · **`evolmoves mcmc --move-stats <file>`** (per-move-type
  `accepted/proposed` TSV from `runner::summarize_acceptance`). ★ `--move-stats` exists because the native
  binary **prints NOTHING on a successful run** — which two gate headers already call out as a blindness
  source, since they read non-vacuity off the TS acceptance table, a reference that disappears with TS.
  It makes **non-vacuity RE-MEASURED on every verify** rather than remembered: a frozen golden that
  exercises nothing passes forever (this repo has been bitten twice — BMTR at weight 1, MutSel ×
  reattachMtm at default weights), so a cell that stops proposing its subject is a FAILING cell.
  **Independently cross-checked at mint:** all **24** counter pairs over the four cells agree exactly
  with the TS CLI's own acceptance table (e.g. base-dna native `alignSubtree=9/17 alignBranch=10/10
  alignNode=15/16 reattachMtm=14/43 treeScale=6/6 branchSlide=5/8` vs TS's `9 / 17`, `10 / 10`,
  `15 / 16`, `14 / 43`, `6 / 6`, `5 / 8`; the lumped `termOperator` matches the summed term-op rows —
  gtr `2/9` = exch `0/5` + freq `2/4`, gamma4 `3/3` = alphaSlide, gy94 `0/1` = omegaSlide).
- **Provenance** (`rust/build.rs` → `cli::build_info::BuildInfo`; no `build.rs` existed before): full
  `rustc -vV` incl. LLVM version, target triple, enabled `target_feature` set with **`fma` called out**
  (detgemm's target-independence rests on not emitting one — measured here: `fxsr,sse,sse2`, `fma: false`,
  empty RUSTFLAGS, i.e. the generic baseline), the release-profile knobs incl. `debug_assertions` (Batch C
  ⑨ showed that one is load-bearing), the cargo features, the exec mode, and `name@version` for the four
  deps that can move a float — read from the committed `Cargo.lock` (`libm@0.2.16`, `wide@0.7.33`,
  `nalgebra@0.33.3`, `serde_json@1.0.150[float_roundtrip,preserve_order]`). ⚠ **DIAGNOSTIC, deliberately
  EXCLUDED from the pass/fail comparison**: no sensitivity of the Audit-tier floats to any of these fields
  has been demonstrated, and comparing them would turn the tier red on every rustc bump — whose natural
  response is a mass regen, i.e. exactly the rubber stamp the freeze exists to prevent. On a mismatch the
  harness prints both blocks and names the differing fields as *candidate* causes, with that caveat in the
  message. A `profile_block_matches_manifest` test pins the three fields cargo does not expose.
- **`rust/src/numerics/sha256.rs`** — a dependency-free, `unsafe`-free SHA-256 (FIPS vectors + a
  chunking-invariance test), so a cell's `input_digest` is a real content hash and agrees with the Node
  side's `crypto.createHash('sha256')` by specification. Adding `sha2` would have put a dependency in the
  wasm build for a test-tier concern; an independent implementation AGREEING with Node is itself a
  cross-check, and the first `verify` after a mint re-computes every digest Node wrote.
- **The first tranche: four cells**, 4-taxon, `--reproducible`, inputs COPIED into the golden tree
  (content-addressed under `inputs/<sha-prefix>/` — a golden pointing at `ts/__tests__/__data__/` silently
  changes question if that file is edited, and that directory is the one Phase 4 deletes):
  `mcmc/base-dna` · `mcmc/gtr` (folded generator + block-Gibbs) · `mcmc/gamma4` (the blocky rate-mixture
  path) · `mcmc/gy94-codon` (a factor-override owner at A=61 with the realigning topology mover live — the
  exact shape `0da62b26` fixed). All four at DEFAULT move weights with the realign + topology movers
  firing and accepting; 0.05–0.18 s each.
- **★ PLAN CORRECTION — the gate anchors.** The design named
  `native-cli-default-weights-parity.test.ts` as the green gate for all four and
  `native-cli-resume-gtr.test.ts` as the fixture source. Measured: `default-weights-parity` is an OWNER
  sweep with **no base/`--gtr`/`--gamma` rows at all**; the live TS-differential gate at those exact
  flags is **`native-cli-resume-cross-tier.test.ts`** (Batch G, leg 1 native-straight == TS-straight) on
  its 4-taxon 10-column DNA fixture, so three cells are anchored there and only `gy94-codon` to
  `default-weights-parity`. The mint also re-runs each gate's OWN argv and asserts equality, so the cell
  is tied to existing green evidence and not only to the argv invented for the freeze.
- **★ PLAN CORRECTION — `topology-changed` is not freezable today.** The design specified per-move-type
  `proposed / accepted / topology-changed` counters. `MoveChainOut` exposes `per_iter_move_type` +
  `per_iter_accepted` only; a topology-change counter would be an ENGINE edit, which a freeze increment
  must not make (the engine has to stay byte-neutral). So the frozen counters are proposed/accepted, a
  topology mover's ACCEPTS are the live non-vacuity assertion, and the RF/topo-Δ evidence stays with the
  TS gate, recorded as text in `minted.non_vacuity_at_mint`.
- **★ The trajectory digest is `certified_by: "native-self"`, not TS-certified** — the TS CLI has no
  `--trajectory-hash` (or `--move-stats`) counterpart, so the mint CANNOT and does not claim TS witnessed
  those layers; their cross-tier anchor is `native-cli-trajectory-hash.test.ts` (native == wasm per move),
  whose five cases do not yet include these argv (named as R6 in the plan). Recorded per layer in the
  fixture rather than implied.

### The C-mixture native-CLI canary — the `mix.weights` SEED was the raw file weight (2026-10-30)
Finding: `doc/findings/rust-port-cmixture-class-weight-seed-1ulp-2026-10-30.md`. A DEFAULT
`--sample-cmixture` run diverged native-vs-TS at iteration 12 (`-114.72678649126301` vs
`…303`, 1 ULP) with the output history **byte-identical** — the whole class of defect `-o`-only gates
cannot see.
- **CAUSE: one f64, two producers.** `model.rs load_cmixture_model_file` pushed the RAW `weight` field into
  the `--sample-cmixture` wire's `mix.weights`; TS `mixtureParamsFromRateMatrix` pushes
  `BlockyRateMatrix.getClassWeight(c)` = `Σ_i eqmProbs[c·A+i]` = `Σ_i (w_c·π^(c)_i)` — the block's
  RECOMPUTED equilibrium mass. They agree only when a class's `rootprob` sums to exactly 1.0 in f64;
  `lg-c10.json` sums to 0.9999999999999997…1.0000000000000007, so **8 of 10 classes differed by 1–3 ULP**,
  propagating `class_w → ln → terms_c → logZmix → γ_c → classMass → Dir(α+n) → the accepted cur_ll`.
- **★ THE ASSOCIATION IS LOAD-BEARING, and uniquely pins the fix.** Against the live TS seeder, hex-for-hex
  over all 10 classes: mult-first ascending `Σ_i (w·π_i)` matches **10/10**; the raw weight **2/10**;
  **sum-then-multiply `w·Σ_i π_i` only 4/10** (also measured end-to-end: it zeroes the headline canary and
  still leaves 3 configs divergent, one WORSE). `comp.weight * pi.sum()` vs `pi.map(|p| w*p).sum()` differ
  by one pair of parentheses and only the second reaches 0.
- **★ PLAN CORRECTION — the fix is NOT in the loader** (all three independent isolation passes proposed that;
  it REGRESSES TKF-DP). That one loader has **two consumers with two TS conventions**:
  `--sample-cmixture` SEEDS the `mix.weights` slot ⇒ pre-folded (`CMixtureLoaded::seed_weights()`); but
  `--sample-tkfdp` seeds **no slot** — `columnCRPCap2Prior` reads `params.sub`, the matrix as loaded — so its
  wire weights stay **RAW** and `tkfdp_class_weight` applies `getClassWeight` once. A loader edit applies the
  `Σπ≠1` factor TWICE there, breaking a parity measured exactly 0 (trace + `-o`) both before and after.
- **Measured:** canary 26 → **0** differing trace lines (maxΔlogL **exactly 0.00e+0**, whole trace file
  byte-identical); DEFAULT weights 0 at seeds 1/7/11/42 incl. 600-iteration runs with 2/6/1/0 ACCEPTED profile
  moves; `mixWeightGibbs`-only 36→0, `mixProfileGibbs`-only 242→0, `mixExchGibbs`-only 52→0,
  reattachMtm×profiles 80→0. The fix also moves the native's TARGET by 1–3 ULP (the class weights are part of
  `cmixture_log_sub_h`'s root prior) — i.e. ONTO TS's target, the correct direction.
- **Single-sourced** as `pub fn engine::class_weight` (`engine/submodels/cmixture.rs`), with the four
  hand-written copies of that three-line fold routed through it (`cmixture_estep`, `tkfdp_class_weight`,
  `engine_holmes_rubin_estep_gtrmix`, the new CLI seed) — this is the SECOND time this value was got wrong
  (`rust-port-cmixture-estep-eigensolve-1ulp-2026-09-30.md` was the first, one level downstream).
  Byte-neutral, MEASURED: **17/17 non-cmixture configs identical (`-o` AND full `--trace`)** vs the pre-fix
  binary, incl. GTR+Γ4 (the `gtrmix` site).
- **A SECOND, INDEPENDENT residual** (`alignSubtree`/`alignNode` × `mixProfileGibbs`) was left OPEN by this
  fix and **CLOSED later the same day — see the next section**; neither of the two candidates named at the
  time (`block_log_exp_at`, the triad/`SampleMidpoint` emission) was the cause.
- **Gates:** `ts/__tests__/native-cli-cmixture-class-weight-seed.test.ts` (now **10**) — native
  `--reproducible` vs the TS CLI comparing **`--trace --thinning 1` as well as `-o`**, at DEFAULT move
  weights, plus the TKF-DP raw-convention regression guard and (since the close-out below) the five
  realign × `mixProfileGibbs` cells (non-vacuity read off TS's stderr, since the native prints nothing on
  success); + 2 cargo tests pinning the mult-first association as three distinct f64s.
  **⛔ Lesson, second instance: compare the TRACE, not just `-o`.** Every pre-existing cmixture gate compared
  `-o` (byte-identical in all 20+ configs here), and `native-cli-parity`'s N9 cell is a TWO-HOP whose both
  sides take the native loader — blind by construction.

### The realign × `mixProfileGibbs` canary — the mixture Holmes-Rubin OUTSIDE pass was mis-ASSOCIATED (2026-10-30)
Finding: `doc/findings/rust-port-cmixture-holmes-rubin-outside-association-2026-10-30.md`. The second of the
two C-mixture 1-ULP residuals, carried for a day as an `OPEN CANARY` describe. **CLOSED: exactly `0.00e+0`
on the canary AND on all four amplified siblings, including the 2.3e-06 one.**
- **CAUSE: one expression, two groupings.** `rust/src/kernels/holmes_rubin.rs column_eig_contribs` built the
  outside message into child `c` by SEEDING the accumulator with the parent's outside value —
  `((ov[a]·m_{s1})·m_{s2})` — where TS `columnEigContribs` builds the SIBLING product on its own from `1`
  and multiplies `ov[a]` in LAST: `ov[a]·(1·m_{s1}·m_{s2})`. f64 `*` is not associative, so the two differ
  **as soon as a node has TWO siblings, i.e. ≥3 induced children** — and that is the COMMON case, not an
  edge case: `chooseRoot` takes the MAX-DEGREE node and the CLI merges out the input Newick's degree-2 root,
  so the E-step root has three induced children on every full column. With ≤1 sibling they agree exactly
  (`1.0*m == m`), which is why a chain or a strictly-binary rooted column cannot see it.
- **Why the trigger needed BOTH halves.** Mixture frozen ⇒ the E-step never runs. `mixProfileGibbs` alone ⇒
  the E-step only ever sees the INPUT alignment, whose induced trees never change. A realign changes the
  column set ⇒ changes which nodes are present ⇒ changes how many induced children the root has, feeding
  the E-step inputs it had not seen; a later `Dirichlet(α+n)` profile draw then lands on the other side of a
  representable boundary. It is a carried-`cur_ll` seam: every structural trace column was bit-identical and
  `-o` byte-identical throughout.
- **★ PLAN CORRECTION — do NOT make the same edit to the single-class `holmes_rubin_estep`**, although the
  TS twin `holmesRubinEStep` has the identical `ov.map(… reduce(…, 1))` shape. TS **delegates** the
  single-class E-step to this Rust kernel over WASM (`holmesRubinEStepAuto`); the pure-TS function is only
  the module-absent fallback ⇒ **Rust is the authority there**, the association is not a parity question, and
  re-associating would RE-BASELINE every `--gtr` answer on BOTH tiers at once (TS's leg moves with it,
  through the wasm) for no parity gain. Left alone, with the reason inline. (A native-only A/B of that edit
  was reported as 178 rows / 5.2e-10 — the same stale-wasm trap as the next bullet, not a defect.)
  The MIXTURE kernel is the opposite case: `ts/substmodels/cmixture.ts` calls the pure-TS
  `holmesRubinMixtureEStep` DIRECTLY ⇒ TS is the reference ⇒ the association must match it, and the MixDom
  training E-step is a third consumer in the same position (bonus bullet below).
- **★ PLAN CORRECTION — "the fix breaks `--gtr --gamma 4`" was a STALE-WASM artifact.** One isolation pass
  measured that config going 0 → 39 rows / 4.88e-08 under the patch and concluded no single association
  could be right for both paths. It had rebuilt only the NATIVE binary, while TS reaches
  `engine_holmes_rubin_estep_gtrmix` over **WASM** — i.e. through the very function being changed. With
  `npm run build:wasm` in the same change both legs move together and `--gtr --gamma 4` is native == TS
  byte-identical again. **⛔ Lesson: a change under `rust/src/` that TS reaches over WASM cannot be A/B'd by
  rebuilding the native binary alone.**
- **★ BONUS, MEASURED: the MixDom PARAM-TRAINING path was also divergent and is now exactly 0.**
  `holmes_rubin_mixdom_estep` shares the same kernel and its TS twin `holmesRubinMixDomEStep` is pure TS ⇒
  TS is the reference there too. **`--sample-mixdom`** (built-in LG, seed 13, 120 iters) went from
  **65 differing trace rows / first it 34 / max 2.56e-13** to **0, trace byte-identical** — a residual
  nobody had looked for. ⚠ **`--mixdom`** (FIXED per-domain params, which never calls the E-step) is a
  FOURTH, separate, PRE-EXISTING residual: 68 rows / 5.68e-14, and its native trace is **byte-identical
  pre vs post** (checked against a `git worktree` build of clean HEAD), so this fix does not touch it.
  Named, not guessed at.
- **The gtrmix path is a deliberate RE-BASELINE** (Rust is its authority): `--gtr --gamma 4`,
  `--gtr --invariable` and `--gtr --invariable --gamma 4` move on BOTH tiers together. `--gtr` alone,
  `--gamma 4` alone, plain TKF92, `--sample-tkfdp` and every `--sample-cmixture` configuration are
  byte-identical to the pre-fix binary on `-o` AND the full trace. No golden fixture covers GTR × a rate
  mixture (`mcmc/{base-dna,gtr,gamma4,gy94-codon}`), so none needed re-freezing.
- **⚠ A THIRD residual exists and is PRE-EXISTING, not caused by this fix:** at clean HEAD,
  `--gtr --invariable` (17 rows, first it 41) and `--gtr --invariable --gamma 4` (9 rows, first it 32) are
  already native-vs-TS divergent at 1.42e-14, while `--gtr` and `--gtr --gamma 4` are exactly 0. So the
  discriminator is the INVARIANT class, not GTR or the mixture as such. After the re-baseline they are 9
  rows / 2.84e-14 and 9 rows / 1.42e-14. **Its own ticket, its own isolation pass — deliberately not
  guessed at here** (CLAUDE.md's `p_inv = 0` seed window under `MixtureCfg::is_trivial()` is the obvious
  first place to look, and that is a hypothesis, not a finding).

### Owner-composition FOLLOW-UP pass — a restated constant, a term-op ORDER bug, 3 more unmirrored asserts (2026-10-29)
Finding: `doc/findings/owner-composition-sweep-followup-2026-10-29.md`; plan `doc/plans/rust-port-ts-retirement.md`
Batch H2. The 2026-10-28 sweep's OWN cells, re-measured against its shipped fix. Engine numerics unchanged; a
**23-config byte-neutrality sweep (`-o` AND `--trace`) is 0/23** for every restructuring here.
- **★ `--sample-indel` was an owner-INDEPENDENT SILENT WRONG ANSWER on a flagship flag, under `--reproducible`.**
  `commands/mcmc.rs` computed the λ-prior rate as `1/LAMBDA` with the MODELLESS `LAMBDA = 0.05` while TS
  `run-analysis.ts:665` defaults the prior mean to `params.indel.lambda` — the MODEL's λ. With `-m lg.json`
  (insrate 0.01) that is **h = 20 native vs h = 100 TS**; `h` enters the prior as `ln(h) − h·λ`, so `ln(h)`
  cancels in the accept delta but `−h·Δλ` does NOT ⇒ the **rateScale axis** (the only axis that scales λ) got
  its prior delta ~0.24 nat wrong at σ=0.3 and occasionally FLIPPED an accept. MEASURED: isolated, first
  divergence at trace line 13/14/17/12/9 for seeds 1/2/3/7/11, 53 of 61 rows differing at seed 11; passing
  `--indel-rate-prior-mean 0.01` to BOTH tiers made it byte-identical, which is the decisive test. After the
  fix: DEFAULT weights × 200 iters × seeds 42 and 11 ⇒ `-o` SAME + trace SAME 201/201, non-vacuous
  (rateScale 6/8, kappa 5/5, r 9/10); `--mixfrag --sample-indel` identical too; the MODELLESS path
  byte-UNCHANGED. MECHANISM: three sites needed "the model's (λ,μ,r) else the modelless defaults", two
  DERIVED it and the third RESTATED it — now one `(init_lambda, init_mu, init_r)` producer.
  ★ PLAN CORRECTIONS: it is NOT "a ULP seam in the state.rs ~2788 accept assembly", NOT the σ adaptation at
  iteration 99 (the divergence precedes it by 80+ iterations), and NOT owner-specific.
- **★ BOTH tkfdp silent wrong answers were ONE term-op ORDER bug.** `EngineState::new` pushed the TKF-DP ops
  (109/110/111) into `term_axes` AFTER the Mode-2 dated ops (19-24, 34), the trait ops (104-107) and
  ancestral (108); TS registers `columnCRPCap2` **20th** — BEFORE `traitCTMC` (25th) and the Mode-2 terms
  (26th-29th). **The pool order IS the `selectMove` order**, so with tkfdp co-active the tiers drew a
  DIFFERENT op. ONE block moved ⇒ `--sample-tkfdp --time-tree --yule` goes from `-o` DIFF + 39/41 trace rows
  differing (tree_height already differing at it=2) to byte-identical 41/41, and `--sample-tkfdp
  --trait-ctmc` likewise; both highly non-vacuous. It had never bitten because substitution owners are almost
  all MUTUALLY EXCLUSIVE, so the engine's intra-owner push order is normally UNOBSERVABLE — tkfdp × Mode-2 /
  × trait are among the few reachable relative orders. ★ PLAN CORRECTION: the handover gave these two
  DIFFERENT root causes (an accept fold, and the TRAIT push being last); the accept folds were already
  correct and it is TKFDP's push that sat last. The tell that it was SELECTION not scoring: the structural
  `tree_height` column already differed at iteration 2.
- **Three more engine asserts had no graceful CLI mirror** (Pattern 6 again) — `--mixdom --sample-indel`,
  IUPAC input × the m·A owners, and `--sample-cat --local-envelope` were all exit **101** carrying correct
  deferrals. Fixed as a MECHANISM: `owner_caps_refusal` now mirrors the WHOLE capability row (it covered only
  `check_owner_caps`, so `owns_indel` had NO mirror while its structural sibling `--summed-out-msa
  --sample-indel` exited 1 only because someone hand-wrote that one pairing), pinned by
  `the_cli_mirror_covers_every_capability_assert` which scans the engine's assert loop for every `caps.<bit>`
  and requires each to be declared in `CAPABILITY_MIRRORS` AND read by the `pub fn` named there. Two NEW
  declarative bits: `composes_with_extended_leaf_obs`, `allows_local_envelope` (+ `local_env_msg`).
- **Two hand-maintained lists had drifted BOTH WAYS.** (a) `fixed_topology`/`fixed_alignment` were bound
  ~1300 lines BELOW the `mode2_json` dated-weight write, so the forcing reached the Mode-1 `eff_*` weights
  and nothing else; TS unions `MODE2_NATIVE_TOPOLOGY_MOVES` into both disabled sets and ZEROES
  timeValidSlide/-Mtm. Six owners now byte-identical, with a no-owner NON-VACUITY control (TS: Time-valid
  subtree-slide 1/4 accepted, 1 topology change). Unreachable at DEFAULT weights (both flags default 0) ⇒
  always a narrowing, never a wrong answer. (b) The 13-term electric-monk OR-list OMITTED
  `--sample-raser-persite` (⇒ exit 101 where twelve siblings exited 1) and REFUSED `--sample-cat` /
  `--partition` (⇒ measured byte-identical gapped AND gapless); both replaced by
  `OwnerCaps::composes_with_gaps_as_missing` + `gaps_as_missing_uncomposed_owner`.
- **`--samples` silently dropped the `#=GF param.unsimulable` marker** — `grep -rc unsimulable rust/src/`
  returned ZERO. NOT cosmetic: TS `posterior-predictive` REFUSES a trace carrying it, so a natively-produced
  samples file lost that guard and would be simulated from. `-o` can NEVER see this. Now DERIVED from the
  embedded `plugin_descriptors.json` (the factor plugins are exactly the descriptors declaring
  `factorComposition` — 20 of 42 — and the dump preserves registry order, so the payload's set AND order
  follow TS).
- **`--partition-model unlinked-gtr` on a SPARSE base Q was a SILENT NO-OP** — exit 0, a plausible 448-byte
  Stockholm, and ONE distinct `(logL, tree_height, total_tree_length)` triple across 20 iterations (ECM-rest
  has 1567 of 1830 exchangeabilities EXACTLY 0, so every category's ρ_k seeds at its Dirichlet boundary);
  TS dies loudly. Refused by name; two gated controls prove the premise is SPARSITY (a DENSE Q gives 13
  distinct triples and is byte-identical; `linked-rate` on the same sparse Q is byte-identical).
- **Four Pattern-8 message corrections** (a refusal asserting a false/stale fact): `--summed-out-msa
  --invariable` cited a pre-Pattern-5 mechanism (re-measured: it PANICS at construction like its `--gamma`
  sibling); `--summed-out-msa --sample-indel` claimed "there are no base TKF92 indel rates to sample" —
  FALSE, `summed_out_ell` is `seq_ll + summed_out_aux_total(full, q, pi, lambda, mu, r)` so λ/μ/r are LIVE
  (the real blocker is the #86/#90D wrong-factor class in the indel-slide arm); `--final-target`'s "TS
  validateLikelihoodOverrideOwnership throws" is false for exactly `--sample-cmixture` (which folds into a
  blocky `params.sub` like GTR), though the refusal itself is right (lifted + measured: DIVERGENT);
  `--samples`'s "v1 supports FIXED-parameter Mode-1 runs" premise is MET by `--mixdom`.
- **★ `MoveCtx::target_likelihood` bundles all four `engine_likelihood` factor arguments.** `#[inline(always)]`
  on it is a PERF choice (three hot move sites), **NOT** a bit-identity pin.
  ⛔ **RETRACTED 2026-10-30 — "`#[inline(always)]` IS LOAD-BEARING / Audit-tier bit-identity is sensitive to an
  LLVM INLINING DECISION" WAS FALSE.** It claimed a plain `#[inline]` shifted 2 of 23 configs
  (`--sample-cmixture`, `--branch-omega` by ~2 nats of trace logL from iteration 3 with accept flips). It does
  **not reproduce**: a 23-config Audit sweep (`-o` + `--trace --thinning 1`) gives **0 of 23 differing**, at HEAD
  *and* at `6d773ad8` where the claim originated. Two controls prove the sweep could have seen a change — the
  attribute DOES change codegen (distinct, reproducible binary sha) and the blamed frame IS emitted under the
  hint (`nm`: 0 `target_likelihood` symbols with `always`, exactly 1 with the hint). Decisive: **`#[inline]` and
  `#[inline(never)]` compile to the BYTE-IDENTICAL binary**, so the "forced frame" discriminator carries no
  information and the original bisection cannot have measured what it claimed. Likely origin of the "2 of 23":
  `--sample-cmixture` has a genuine native-vs-TS residual of **−1.42e-14 at iteration 12 present regardless of
  the attribute**, so a sweep run under only one build flags it for an unrelated reason; the branch-omega 2-nat
  figure reproduces in no pairing. The pinning test `target_likelihood_is_always_inlined` is **DELETED** — it
  enforced a falsehood. **Reusable tell: a ~2-nat gap by iteration 3 is NOT a float-reassociation/libm
  signature** (those open a ULP residual that may LATER amplify); that magnitude that early means a different
  QUANTITY is being scored. Byte-neutrality is the backstop's job, not a source scan's.
- **★ A PLAN CORRECTION that cost a passing gate, worth remembering:** broadening a guard's PREDICATE is a
  behaviour change for EVERY row and must be re-measured row by row, not inherited. Merging "the
  gaps-as-missing wildcard" and "an extended leaf index" into one bit (both install the same
  `ObsTable::iupac`) NARROWED `--sample-tkfdp`, whose gate fixture uses `*` internal-node placeholder rows
  that also set `uses_extended`. Split into two MEASURED bits, every unmeasured owner keeping its pre-guard
  reachability.
- **★ Also corrected by measurement:** the 2026-10-28 finding's §2 row #4 claimed IUPAC ingest was fixed
  "for EVERY OWNER" — it was fixed for no-owner / +Γ / +I / cat / partition only, and the m·A compound owners
  still PANICKED; and its §4 item 8 called the `--samples` refusal "triggered precisely BY the owner" — it is
  owner-INDEPENDENT (`--samples --gamma 4` with no owner is refused too). The `factor_source_guards` drift
  guard also scanned `state.rs` ONLY, while the same class had bitten `align/moves.rs`; it now scans BOTH
  producers, tags each call with its enclosing fn, and allow-lists the deliberate sites BY FUNCTION NAME with
  their reasons. Non-vacuity was PROVEN for every new guard by reintroducing the exact bug it catches.
- **Declared BY NAME (12 items, follow-up finding §5)** — including the three undeclared `--summed-out-msa`
  narrowings (`--gamma`, `--invariable`, `--sample-indel`: for all three TS is the SUPERSET and the refusal is
  a real port gap, re-measured with the guards lifted), the deliberately over-broad electric-monk guard for
  raser/raser-persite (byte-identical on GAPLESS input), `--rate4site` × the 12 per-column owners (the readout
  is chain-inert, so refusing the RUN is strictly stronger than necessary), and the `--mixdom --samples`
  canary — now pinned to a CONSTANT **1.7053025658242404e-13** offset in the reported `#=GF logL`, identical
  on every record, with the chain byte-identical ⇒ a READOUT assembly-order difference, not a chain
  divergence (the handover had it as a ~1.28e-13 per-row trace canary of unknown shape).
- **★ A TS-side fix too: `ts/cigartree.ts` now reads MULTI-CHAR alphabet tokens.** It read the stored
  sequence one character at a time (`for (const ch of n.sequence)`, ~line 211), assuming one char == one
  symbol, so TS `--resume` on a CODON fixture died `Symbol 'T' not in alphabet` — OWNER-INDEPENDENTLY, while
  the NATIVE tier resumed fine (the native was the SUPERSET). Task #36's generic fixed-width tokenizer
  migration missed this file; `alphabetTokenWidth`/`tokenizeFixedWidth` were NOT imported there (the
  handover said they were — a plan correction). BYTE-NEUTRAL for single-char alphabets (width 1 ⇒ one token
  per character = the old loop). After the fix TS codon `--checkpoint`+`--resume` exits 0 AND straight-20 ==
  10+resume-10 is BYTE-IDENTICAL — the resume-continuity contract, previously not even evaluable. Gated in
  `cli-checkpoint-resume.test.ts`, pinning the SHAPE not the letter (the failing letter is the first
  nucleotide of the first codon, i.e. fixture-dependent). ★ AND THE DESIGNED SIGNAL FIRED:
  `native-cli-resume-cross-tier.test.ts` carried two cells asserting TS resume FAILS with "not in
  alphabet", explicitly so the gate would break when TS was fixed. It broke. Both are UPGRADED to the
  full FOUR-LEG cross-tier assertion (native-straight == TS-straight == native-resume == TS-resume) for
  `--sample-gy-omega` and `--sample-site-omega` on a codon alphabet.
- **One more drifted hand list: the CENSUS OPERAND ORDER.** `commands/mcmc.rs` pushed `--sample-tkfdp` 3rd
  into the substitution-owner census while `factorPluginRegistry` (and `SUBSTITUTION_OWNERS`, itself
  drift-guarded against the embedded registry) has it 11th; the pairwise exclusivity message names its
  operands in census order, so the native printed "--sample-tkfdp / --sample-raser each own …" where TS
  prints "--sample-raser / --sample-tkfdp each own …". Decision-identical, invisible to the pre-existing
  `--gtr × --sample-cat` pin (gtr precedes tkfdp on BOTH tiers). Fixed + guarded source-side by
  `the_mcmc_census_pushes_substitution_owners_in_registry_order`, closing registry →
  `SUBSTITUTION_OWNERS` → census at both links.
- **FOUR cells the 2026-10-28 pass FIXED and left UNGATED are now gated** (a fixed cell with no gate can
  regress silently): `electric-monk × --final-target` (NO cell anywhere combined `--final-target` with an
  indel owner — the only configuration where the `recompute_cur_ll`/`IndelFactor::Rates` defect could
  appear); `branch-site-omega-moving × trait-ctmc` (bdbcea10 fixed TWO trait sites; only the cat one was
  exercised); `--sample-raser-persite × +I+Γ` (the table pinned each flag separately, never the pair); and
  `--final-target <same model>` as an exact NO-OP **under every indel-factor resident** — a NATIVE-ONLY
  identity, so it cannot be satisfied vacuously by two tiers agreeing on the wrong thing.
- **★ Still open TS-side, and the handover's mechanism for it is REFUTED:** TS `--electric-monk --resume`
  always fails the CIGAR length check, and the "PROVEN" gap-count explanation is wrong — a GAPLESS 4-taxon
  protein fixture fails the same way (`child length 11 from CIGAR ≠ stored 10`), so it is an off-by-ONE, not
  an off-by-gap-count. The native refuses checkpoint/resume for this owner by name, so the cross-tier risk is
  nil, but any resolution resting on the gap-count mechanism must be re-derived first.

### Owner-COMPOSITION sweep — 650 native-vs-TS cells at DEFAULT weights; 7 silent wrong answers + 4 panics killed as CLASSES (2026-10-29)
Finding: `doc/findings/owner-composition-sweep-2026-10-28.md` (the full matrix, every deferral, the 10 class
patterns).  Motivating observation: **an owner's own gate passing says nothing about its compositions** —
`--summed-out-msa` alone was byte-identical while SIX of its compositions were broken.  That had never been
swept for the other owners.  **No cell was a numerics bug**; every one was a convention RESTATED by a human
instead of DERIVED from one source (the Batch-C finding, reproduced exactly).  The engine's numerics are
UNCHANGED (full `engine-logsub-parity` backstop re-run at 1012/1012, every maxHRΔ exactly 0.00e+0).
- **★ THE BIG ONE — a move site RE-SPELLING a likelihood factor by hand (11 sites, 2 files, ONE mechanism).**
  Six adjacent term-op arms (`pInvSlide`/`alphaSlide`/`exchBlockGibbs`/`freqBlockGibbs`/gy94 ω/gy94 κ) wrote
  `&IndelFactor::Rates{..}` instead of reading the resident factor, so with an indel OWNER resident
  (`ConstantZero` for `--electric-monk`, `Override` for `--mixfrag`) `new_ll − cur_ll` carried a spurious
  non-cancelling `logIndel_TKF92 − logIndel_owner` ⇒ a **WRONG STATIONARY LAW**, and on accept the wrong value
  was written back into `cur_ll` and propagated.  PROVEN not inferred: every mixfrag cell's first divergent
  trace row is off by EXACTLY `−0.11494744132320989` = the independently measured
  `logL(no mixfrag) − logL(mixfrag)`; a clean 2×2 factorial (owner alone ✓, slide alone ✓, conjunction ✗)
  isolates the conjunction in all 7 combinations.  The arm IMMEDIATELY BEFORE them (`indelSlide`) did it
  CORRECTLY by matching on `indel_factor` ⇒ per-call-site drift.  Same class in `align/moves.rs`: the cat +
  branch-site realign folds passed a literal `None` for the TRAIT argument, so after the first ACCEPTED
  owner-realign `cur_ll` lost the §A5 trait contribution.  **FIXED AT ONE PLACE:**
  `EngineState::indel_factor()` (the sibling of `sub_owner()`/`SubOwnerRef::sub_factor()`) is now THE
  indel-factor dispatch — `recompute_cur_ll` was a 7th instance and is fixed by the same accessor — and
  `MoveCtx`'s existing `trait_ref` is threaded into the two folds.  Guarded by **SOURCE-TEXT cargo tests**
  (`engine/state.rs mod factor_source_guards`, 4): every `engine_likelihood(` call in the dispatcher must read
  both factors from the resident values, the `IndelFactor::Rates{lambda: *lambda,..}` literal must survive at
  exactly ONE construction site, and a scanner tripwire stops the guards passing vacuously.  A source test is
  the only form that catches a NEW arm written the old way — which is how the six drifted in.
  ⛔ The 4 remaining literal `None` trait args in `align/moves.rs` (mixdom 424/425, summed-out 510/511) are
  SOUND, not drift: those owners now REFUSE `--trait-ctmc` by name, so no reachable config wants a trait
  factor there.
- **★ `-o` IS THE WRONG INSTRUMENT.** `--mixfrag --gamma 4` was `-o`-identical for 200 iterations while
  **51 of 60 TRACE rows differed**; `--electric-monk --gamma 4` diverged from trace iter 5 and reached `-o`
  only at it=42.  Every parity cell in the new gate compares `--trace` at `--thinning 1` AS WELL AS `-o`.
  Also: `--adapt-weights-interval` defaults to **200**, so four probe cells had recorded "VACUOUS —
  iteration-100 adaptation boundary" citing the wrong mechanism entirely; re-run past 200 the axis is
  non-vacuous AND byte-identical.
- **Two SILENT-WRONG-ANSWER ingest defects, ten lines apart, with the correct sibling in the same file.**
  `io/mod.rs is_gap_token` matched ONE-char tokens only (contradicting its own doc comment), so a codon gap
  `"---"` fell through to `index_of_residue`, returned −1, and DROPPED THE WHOLE ROW ⇒ native emitted disjoint
  per-leaf blocks with ZERO homology, exit 0.  And the decode loop resolved residues against the **base**
  alphabet (its comment claimed "as TS does" — FALSE; TS routes through `tolerantInput`→`decodeResidue`
  lenient), so any IUPAC code destroyed the row the same way.  Both diverge at **n=1 with identical branch
  lengths** ⇒ pure ingest, not a chain divergence.  `parse_tree_and_msa_fixed_gaps_as_missing` already did
  BOTH correctly.  Fixed + `--strict-input` implemented (it was undefined ⇒ clap exit 2).  ⚠ The decode fix is
  NOT parser-local: emitting extended indices needs the matching `ObsTable::iupac`, so `ParsedTreeMsa` now
  reports `uses_extended` → `NativeRunConfig::extended_obs` (B3 step 1's `peel_blocks()`-canonical
  `rederive_blocks` makes this coherent for free).
- **The MODELLESS run was a silent wrong answer for every owner.** `-m` carried `default_value = "jc69"`, so a
  copied TS command line with no `-m` ran JC69 + the native indel defaults while TS auto-detected the alphabet
  and ran its modelless HKY85(κ=2) + 0.01/0.011/0.5 — diverging at the INITIAL likelihood.  Proof it is
  exactly those two things: native modelless == native `-m jc69` == `−34.16697999489598` EXACTLY, and native
  `--alphabet dna` == TS modelless == `−34.84554149083296` EXACTLY.  `-m` is now `Option<String>` and
  `ts/alphabet-detect.ts` is ported (`io/mod.rs classify_residues` / `detect_alphabet_spec`).
  (NB `-m <built-in name>` stays a native-only extension — TS's `-m` is a FILE path only.)
- **Four PANICS (exit 101), each killed as a mechanism.** (a) `{c-mixture,tkfdp} × --gtr` seeded GTR from the
  C-mixture loader's PLACEHOLDER ZERO Q *before* the `ActiveComposition` census ⇒ the flag-only census is
  HOISTED above every model-/alphabet-derived seed, which also fixes `--sample-cmixture --sample-gy-omega`
  reporting the WRONG REASON ("requires a codon model").  The model-load guard cannot cover it — with the owner
  present the C-mixture model IS legal.  (b) `state.rs`'s `bo_code if bo_code >= 67 && has_branch_omega` was an
  UNBOUNDED catch-all that swallowed SEIR 99-103 and trait 104-107 (`index out of bounds: the len is 2 but the
  index is 33` = 100−67); bounded to the owner's own range, so every FUTURE op family above 67 is safe, and
  both compositions are now byte-identical + non-vacuous.  (c) `raser-persite × --invariable` — a live instance
  of Batch-C item ⑧: `MixtureCfg::is_trivial()` is `p_inv<=0 && gamma_k<=1` but `--invariable` SEEDS `p_inv=0`,
  so the owner guard (keyed off the numeric value) did not fire; it now keys off the STRUCTURE flags
  (`SubMoveCfg::has_invariable`/`has_gamma`).  Two `cli/validate_composition.rs` rows had ALSO drifted from the
  embedded TS registry — `--sample-raser-persite` said it does not conflict with +Γ/+I, and `--sample-tkfdp`
  had NO ROW AT ALL — both fixed + cross-checked by `substitution_owners_match_plugin_registry`
  (`--sample-tkfdp --gamma 4` used to HANG on both tiers; now a clean TS-identical refusal).  (d) `c-mixture ×
  dated topology` panicked carrying a PERFECTLY WORDED deferral that was an `assert!` with no CLI mirror ⇒ the
  CLI refusals are now DERIVED from `OWNER_CAPS` (`owner_caps_refusal`), the `replica_uncarried_owner` /
  `resume_uncarried_owner` discipline, so a `false` row cannot exist without its graceful mirror.
- **★ A REFUSAL MESSAGE THAT ASSERTED A PARITY FACT WAS FALSE ON BOTH CONJUNCTS.** `commands/mcmc.rs`'s
  electric-monk +I+Γ deferral claimed "+Γ and +I each compose byte-identically with electric-monk, but the
  combined +I+Γ C·A missing-leaf peel has a residual divergence — a knife-edge accept-flip at ~iter 4".  The
  single-axis neighbours were NOT identical either, and the cause was the re-spelled indel factor, not the
  peel.  With that fixed the composition is MEASURED byte-identical (`-o` equal over 150 iters at seeds
  42/7/99), so the refusal is **LIFTED**, not re-worded.  Same shape as the retracted codon-slideNode claim.
  **Rule now encoded in the gate: a deferral message that asserts a measured parity fact must be gated by a
  test that FAILS when the fact stops holding.**
- **Two UNFAITHFUL-PERMISSIVE gaps mirrored** (native exit 0 with EMPTY stderr where TS refuses by name):
  `--checkpoint/--resume × --adapt-weights` (substantively right, not merely mirrored — `snapshot.rs` has NO
  adapt field and there is no `resume_adapt`, so a resume would silently restart from the TEMPLATE weights)
  and a non-conforming `--constraint` (the start-of-run `firstNonConformingClade` check was absent, so an
  unsatisfiable constraint produced a plausible-looking output file from a run that sampled NOTHING).
  Messages are TS's verbatim.  ⛔ **PLAN CORRECTION: the handed-over sibling item `--checkpoint × --time-tree`
  was NOT acted on.** Refusing it would have DELETED a shipped, GATED capability —
  `native-cli-resume-mode2.test.ts` ("C1 (I3b slice)") proves native straight == resume byte-identically for
  the constant coalescent AND Yule, because `Snapshot.mode2` captures the whole drifted `Mode2State`.  The
  refusal was written, the gate it would break was found, and it was reverted; it is a deliberate native
  SUPERSET.  **General lesson: before mirroring a reference refusal, grep for a gate asserting the native CAN
  do it.**
- **`--replica --swap-interval < --thinning` was a silent wrong answer, PROVEN by md5**
  (`TS(swap5)==TS(swap10)==native(swap10) ≠ native(swap5)`): TS normalises the swap interval up to the
  thinning stride and prints a note; the native did neither.  Owner-independent ⇒ a flag-normalisation gap.
  Ported, note included.
- **`--electric-monk` output rendering** (external-tester #40, never picked up natively): the native emitted
  the MODEL alphabet's case and printed the restored gap as the wildcard `*`.  `#=GF NH` was byte-equal ⇒ the
  CHAIN was already bit-identical, rendering-only.  `io/mod.rs restore_fixed_leaf_rows` ports TS
  `restoreFixedLeafRows`, and the native now renders against the EXTENDED alphabet like TS (byte-identical for
  canonical input, `N`/`X` instead of `*` for degenerate).
- **★ THE FLAG SURFACE WAS STALE BY THIRTY-SEVEN, not five.** The handed-over plan named five
  (`--max-seconds`, `--ledger-tier`, `--manifest`, `--diagnostics-json`, `--trace-dashboard`, all clap
  **exit 2 "unexpected argument"** — `--max-seconds` helpfully suggested `--masco`).  A FULL diff of the TS
  `mcmc` option spec against the native clap set (**366 vs 352** long flags) found **ELEVEN** more
  (`--shared-topology-moves/-beta/-mtm`, `--allow-ts-fallback`, `--rung-concurrency`, `--adapt-ladder`,
  `--s-coup`, `--ladder-coup`, `--leaf-annotations`, `--tabulate-time-grid`, `--trait-kind`) plus the
  **26-flag `--sample-dynfield` / `--dynfield-*` / `--weight-dynfield-*` family**.  ALL 37 are now DEFINED +
  refused BY NAME (the dynfield 26 `hide`-den from `--help` and sharing ONE message that says the omission
  is a DIRECTIVE, not a missing port; `--trait-kind` refused only when non-default, so a manifest replay
  still works).  **The claim is now ENFORCED, not asserted:** `native-cli-flag-surface.test.ts` gains a
  COMPLETE-SURFACE test that probes EVERY `command: 'mcmc'` flag in the TS spec against the binary and
  fails on any clap `unexpected argument` — because "the surface covers every TS flag" is exactly the kind
  of prose claim nobody re-measures (Pattern 8, again, about this very sentence).
- **DEFERRED-BY-NAME, declared:** `{mixdom, mixdom-sampled, summed-out} × --trait-ctmc` (a NEW declarative
  `OwnerCaps::composes_with_trait` field drives both the engine assert and the CLI refusal).  Those owners'
  carried targets are `mixdom_forward_logz_ordered` / `summed_out_ell`, which have NO additive trait term, so
  the trait factor was silently dropped from `cur_ll` and then CLOBBERED by the trait term-ops — measured as a
  CONSTANT 14.9491-nat offset (mixdom) and ~100 nat (summed-out), **both exit 0**.  TS RUNS these, so this is
  a declared NARROWING; composing properly needs `trait_log_likelihood` folded into both owner targets at TS's
  exact float sites.  Also deferred by name: the owner-INDEPENDENT 1-ULP `--invariable` trace-logL canary (it
  flips no accept and `-o` is identical, but by the project's canary rule it deserves its own investigation);
  the standalone fixed-codon-Q path (ONE pre-existing guard — a bare `-m ecm-rest.json` with NO owner gets the
  identical refusal, so it is not three composition defects); `--subst-model`; `--final-target`'s
  broader-than-justified guard; `--samples`' per-draw param trace.
- **REFUTED and NOT to be re-opened** (the handover's claims, measured): the "hand-written single-class model
  file" divergence (invalid fixture — `lg.json` OMITS the diagonal; the residual is a **TS** input-validation
  gap, ownership inverted); "`--gtr --electric-monk --invariable` diverges the same way" (it is EQUAL);
  "the electric-monk gate is blind BY CONSTRUCTION (forced weights)" (it was blind because it was too SHORT);
  "mixfrag's `EngineState::new` drops the override, a one-shot iter-1 window" (construction is fine; the error
  RECURS on every accepted sub-param move); "cat writes lowercase" (ZERO lowercase under `--alphabet`);
  "native silently DROPS `--calibrate`" (does not reproduce — **the native-refusal-inventory entry should be
  retracted in writing**); "partition-rate `-o` differs at byte 31" (`-o` is byte-EQUAL; only `--trace`
  differs, and **TS is the inconsistent tier** — 0/60 accepts with constant state yet 6 distinct trace logLs);
  tkfdp axis 0b's 1.0565-nat divergence.
- **★ A GATE RE-BASELINE, stated loudly: `engine-io-parity`'s codon case had the WRONG REFERENCE**, not a
  wrong expectation.  It called `parseTreeAndMSA(..., decodeChar = undefined, tokenizeRow = tokenizeCodonRow)`
  — the raw `parseMSA`, whose gap test is `c === gapChar`, so `'---'` was NOT a gap and the row was dropped
  (seq_len 5 not 4).  That is not the path `parse_tree_and_msa` implements: the native CLI's TS counterpart is
  `tolerantInput(codonAlphabet, strict)` → `decodeToken`, which maps an all-gap-char token to −1 via the
  central `isGapToken`.  Reference switched to the CLI-faithful decoder, with the reasoning in the test.
- New gates: `native-cli-combination-matrix.test.ts` gains two describes (**36 tests** — 16 parity cells +
  the replica-bump cell + 19 message-pinned refusals, every refusal pinned on the MESSAGE and, where TS
  refuses too, on the TS message in the SAME test so a TS-side fix makes the gate fail and the narrowing can
  be lifted deliberately) + **7 cargo guards** (4 source-text factor guards, 2 `OWNER_CAPS` row guards, 1
  registry drift guard).

### Rust-port Batch C — the 7 ACTIVE audit bugs, each killed as a CLASS where it was cheap (2026-10-26)
A 4-detector audit found 7 active bugs; **every one was a hand-maintained list or a per-call-site human
choice that had drifted**, so each fix replaces the mechanism, not the instance. The engine's numerics are
UNCHANGED (backstop + native-cli byte-identity gates green). New gates:
`ts/__tests__/native-cli-latent-state-refusals.test.ts` (19) + 3 cargo tests + 3 sweep cases.
- **① The C-mixture dummy ZERO rate matrix was REACHABLE and silently mis-scored — now REFUSED BY NAME at
  all THREE leak sites.** `model.rs model_spec`'s C-mixture branch returns a PLACEHOLDER zero `q` + class-0
  `pi`; with NO owner installing a `CMixtureResident` that zero became BOTH the target generator
  (`SubFactor::Folded`) AND the align-proposal base (`exp(0·ℓ)=I`). **Measured:** plain
  `-m lg-c10.json` exits 0 with a COMPLETELY different tree from the TS CLI; `--gtr` PANICKED in
  `gtr_params_from_rate_matrix`; `marginal-likelihood` printed `log p(D) = -inf ± NaN` exit 0.
  **★ PLAN CORRECTION — "build the real generator" is NOT achievable today.** TS's cmixture term is
  **FOLDED, not a factor override**, and the engine's `(alphabet,q,pi)` triple holds ONE A×A matrix while a
  profile mixture is C per-class `(Q_c,π_c)`. Per-class π exists only behind `PeelSpec::profile_mixture` /
  `PeelBlock::OwnQ`; `MixtureCfg` is strictly a RATE mixture (one shared π, scaled rates) and
  `build_smide_emission_tables` reads that shared `pi`, so the align/topology PROPOSAL cannot express it.
  A plain run has alignNode/alignSubtree/reattachMtm at nonzero DEFAULT weight ⇒ a fixed resident would fix
  the TARGET and leave those three proposals wrong, and zeroing them would silently NARROW what TS runs —
  the exact seam already pinned as the `--sample-cmixture` `known-divergence` case. So: ONE shared
  `require_profile_mixture_owner` guard (allow-list `--sample-cmixture` | `--sample-tkfdp`) at `-m`,
  `--final-target` and `marginal-likelihood -m`; the real generator is DEFERRED-BY-NAME on that seam.
  **★ B3 Phase 2 UNBLOCKED that seam** (`SubSpace::profile` carries per-class `(Q_c, π^(c))` through both
  the proposal AND the weight), but the plain-model path still needs its OWN increment, deferred by name
  here: a cmixture resident must be installed where there is no OWNER (with `class_q_raw`, the LOADED raw
  per-class Q — the `build_gtr_q` round-trip is 3.7e-7 off for lg-c10), and the cmixture owner PRIOR must
  be SUPPRESSED (TS's plain path registers no term, and the prior does not cancel through a K-trial
  `logSumExp` — the Class-E pattern). The refusal stays until that is built + gated.
  Also caught 2 extra silent mis-scores of the same class (`--sample-cat` / `--sample-raser` with a mixture
  model: native -81.0/-151.9 vs TS -65.9/-63.4) and TS's own `--gamma` refusal.
- **② A THIRD instance of the Mode-2 reject-rederive bug (the `adf6c0a1` fix was INCOMPLETE) — now
  STRUCTURAL.** The axis-34 tip-date-slide REJECT path re-DERIVED `history.branch_length` instead of
  restoring the pre-move cache. The two producers (the cache as last written vs a fresh `B=ρ·(t_p−t_n)`)
  need not agree bit-for-bit and TS discards the proposed state on reject. FIX = ONE wrapper
  `with_mode2_bl_proposal` (`engine/timetree/densities.rs`) owning save → derive-proposed →
  (accept | RESTORE verbatim); **both** dated arms (19..24 and 34) route through it, so there is no other
  path to a dated bl proposal. **★ An end-to-end CLI gate CANNOT see this** (4 seeds × {200,600} iters ×
  `--date-uncertainty`: native==TS with AND without the fix — the re-derive happened to be bit-equal), so
  the gate is a DIRECT cargo contract test that plants a 1-ULP cache entry a fresh derive would not
  reproduce (`mode2_bl_proposal_restores_verbatim_on_reject`; verified to FAIL against the pre-fix shape).
- **③ `use_fast_logsub` derived from ONE predicate.** `batch_reattach_move` re-spelled
  `reattach_mtm_move`'s TS `useFastLogSub` conjunction and had drifted — missing `raser` AND **both
  tempering conjuncts** (so a tempered `--replica` BMTR rung took the ~1e-12-different carried-CLV peel
  where TS takes the exact tempered one; the tempering gap was NOT in the audit report). Both sites now
  call `weight_fast_logsub_allowed(ctx, mutsel, raser)`, which also folds in the new
  `SubOwnerRef::is_factor_override()` (the nine per-column owners — defensive: all are
  `TopoSet::NONE`), and `raser` is threaded into `batch_reattach_move` so wiring RASER×BMTR later cannot
  re-open the hole.
- **④ MutSel × reattachMtm at DEFAULT weights: MEASURED byte-identical.** The one sweep designed to catch
  default-weight narrowing omitted `--sample-mutsel`, and `native-cli-mutsel-topology.test.ts` zeroes
  reattachMtm by construction — so the documented default invocation was gated by nothing. It is
  native==TS byte-for-byte at seeds 7/11/42 × 20/60/80 iters, NON-VACUOUS (reattachMtm proposes 7–32,
  changes topology 4–15×). **This RETIRES the "known native-vs-TS K=4-MTM divergence under investigation"
  note** carried by `OWNER_CAPS`'s `mutsel` row and that test's header — it is stale. Added
  `--sample-mutsel` / `--sample-gy-omega` / `--sample-raser` to `native-cli-default-weights-parity`.
- **⑤+⑦ The two latent-state carry lists are now DERIVED from `OWNER_CAPS`.** `replica_unsupported` and
  `is_resumable` were hand lists of owner names and both had drifted, OMITTING `--sample-raser-persite`,
  `--sample-tkfdp` and `--summed-out-msa` — none of which is in `replica.rs RungCarry` or has a
  `resume_*` restore field, so the ν-class z-map+weights / cap-2 partition+Potts-H+α_Z / ancestral overlay
  silently RESET at every swap interval or on resume (and `run_fp` never mentioned those flags either, so
  a mismatched resume was invisible). FIX = TWO new declarative `OwnerCaps` fields
  (`carried_across_replica_blocks`, `captured_in_snapshot` — **★ plan correction: ONE bit is not enough**,
  the two carries cover different owner sets: `cat`/`site_omega`/`branch_omega`/`branch_site_omega`/
  `mutsel_sites`/`mixdom` are resumable but NOT replica-carried) + `pub fn replica_uncarried_owner` /
  `resume_uncarried_owner` (the only two `pub` escapes from the crate-private table, since the `[[bin]]` is
  a separate crate). Both CLI sites keep their non-owner conjuncts + original message and append the named
  owner; adding an owner now needs no CLI edit.
- **⑥ The summed-out construction-time rng draw: REFUSED, with a lib-level backstop.** `EngineState::new`
  draws the ancestral overlay at construction with no skip-on-resume guard (unlike the +Γ/+I draws, which
  `run_mcmc_native` skips on `resume_sub_mix`) because there is no `resume_summed_out` to skip in favour
  of. ⑤+⑦ make it unreachable from the CLI; `run_mcmc_native` now also asserts
  `!(summed_out && resume_rng_hex)` for direct-engine/wasm callers.
- **⑧ The `(q, pi, table)` coherence invariant — shipped as a real `assert!` at the single chokepoint
  `build_felsenstein_params_spec`, but ★ `max(table.flat) < alphabet_size` IS NOT AN INVARIANT OF THIS
  ENGINE and cannot be asserted as stated.** Asserting it literally made `--electric-monk --invariable`
  PANIC (exit 101) on a config that is byte-identical to TS. Mechanism: the gaps-as-missing CSR is built
  with `C = block_count` from the STRUCTURE flags (`run.rs`, 2 for +I), while `MixtureCfg::is_trivial()`
  is `p_inv <= 0 && gamma_k <= 1` and `--invariable` SEEDS `p_inv = 0` — so `EngineState::new`'s initial
  `cur_ll` takes the SINGLE-class peel (`aug = 1·4`) against that 2-block (max state 7) table. Benign (the
  value is always replaced by `recompute_cur_ll` right after `sample_initial_pinv` / the resume restore)
  and the trivial collapse is itself a PINNED reduction (`engine_log_sub_invariable(p_inv=0) ==
  engine_log_sub`), so neither side can simply change. And **no predicate over `(table, a, aug)` alone can
  separate that benign widening from the RASER base-A-vs-m·A WIRING mistake** — `m·A` is also a whole-block
  widening of `A`. SHIPPED instead: (i) offsets well-formedness (monotone, `last == flat.len()`);
  (ii) the table addresses a WHOLE number of `a`-wide blocks ⇒ it was built over the SAME base alphabet
  (a different base, or a CSR off-by-one, breaks the modulo); (iii) the table provides AT LEAST the spec's
  `c` blocks (fewer ⇒ the leaf light-up under-lights the augmented CLV — the base-A-ProposalTable-into-m·A
  direction). The remaining direction (table WIDER than spec, which writes past the leaf's own CLV slice —
  the source of the confusing "len is 20 but the index is 20" panics) stays unasserted-BY-NECESSITY; closing
  it needs `ObsTable` to carry its own `block_count` (17 construction sites, incl. wasm entries fed from JS
  arrays that do not know it) plus a coherent fix for the +I `p_inv=0` window — DEFERRED-BY-NAME.
  The lookup-MISS case (silently all-zero/all-−∞ leaf CLV) is now a named panic in BOTH leaf fills —
  **free**, since the `if o+1 < offsets.len()` branch already existed.
- **⑨ The two RELEASE-ONLY guards.** (a) `make_peeled_log_sub`'s single-class precondition
  `debug_assert!` → `assert!`. (b) `recompute_cur_ll_folded` / `recompute_cur_ll_owner` COLLAPSED to one
  `recompute_cur_ll` that always dispatches via `self.sub_owner().sub_factor(...)` — the folded case IS
  `SubOwnerRef::default()` — so the per-call-site human choice at 13 sites (whose folded doc warned it
  "would silently corrupt `cur_ll` for a per-column owner") is GONE.
- **★ BONUS, found by the canary: a pre-existing cross-test race on the process-global `ExecMode`.**
  Adding two tests shifted cargo's scheduling and `engine_move_chain_runs_natively` began failing
  ("trajectory digest must be reproducible", `7c42cce0…` vs `730b7f7c…`). Root cause: the
  `EXEC_MODE_TEST_LOCK` discipline — a COMMENT saying "any test that depends on the default-Audit global
  must take the lock" — had drifted: `felsenstein_probspace.rs`'s throughput-vs-audit test mutated the
  global mode WITHOUT taking it, racing the four engine tests that did. A lock only works if every party
  takes it. FIX = `ExecModeGuard` (`numerics/exec_mode.rs`), an RAII type that takes the lock AND restores
  `Audit` on drop; all 6 call sites converted, so neither obligation can be forgotten. 3 consecutive full
  cargo runs green.

### Rust-port Batch B — declarative engine abstractions + native-CLI faithfulness repairs (2026-10-26)
- Four byte-neutral restructurings plus the faithfulness fixes they exposed. **The engine's numerics are
  UNCHANGED**: the full `engine-logsub-parity` backstop re-ran at **1012/1012, every maxHRΔ exactly
  0.00e+0**, and every `native-cli-*.test.ts` byte-identity gate is green under `--reproducible`.
- **Cluster B — the declarative owner-capability table.** NEW `rust/src/engine/move_classes.rs`:
  `OwnerCaps`/`AlignSet`/`TopoSet`/`MoveWeights` + `const OWNER_CAPS: [_;15]` + `check_owner_caps` +
  `owner_active` (PURE DATA + pure fns keyed by a tag — the `SubFactor`/`TreePriorKind` idiom; precedent
  `engine/adapt.rs:adapt_move_class`). Replaces ~48 hand-rolled `EngineState::new` asserts: 6 copies of the
  align+topology weight conjunction, 4 of the topology-only one, **12 verbatim `let m2_dated_topo = …`
  copies**, 13 `assert!(sub.mix.is_trivial())` copies, the 13-conjunct sliceBranch `is_none()` chain and the
  `[bool;13]` mutual-exclusion census. Every refusal MESSAGE lives verbatim in the table (the stderr-pinning
  refusal tests are unaffected), and a MIGRATION test pins each row against the predicate it replaced
  (transcribed from `46b785e4:state.rs:529-741`) — landed BEFORE any consumer was flipped. The table makes
  two accumulated ASYMMETRIES visible instead of hiding them in copies, and transcribes them AS-IS (each
  flip is a behaviour change needing its own gate): **only the RASER row constrains `batchReattach`**, and
  **only `summed-out` is missing from the sliceBranch refusal set**. Single-source guard
  `owner_caps_match_plugin_registry` cross-checks `owns_substitution`/`owns_indel` against the embedded TS
  registry (`plugin_descriptors.json`); the MOVE flags canNOT come from there yet — only `electric-monk`
  declares `disablesMoves` in TS, the seven owners here hand-roll their disables in `ts/run-analysis.ts`.
- **Cluster A — ONE substitution-factor dispatch + ONE owner prior.** `engine/target.rs` `SubOwnerRef<'a>`
  = the nine per-column/per-branch/cluster owners as one all-`Copy` descriptor with `sub_factor(q,pi,mix)`
  written ONCE (the former 12-positional-arg `sub_factor_core`): collapses its 16 call sites, drops 9 params
  from `apply_score_accept` + 7 from `fbd_sa_toggle_move`, adds `EngineState::sub_owner()`, and
  `MoveCtx.sub_owner`/`MoveCtx::sub_factor()` replace the hardcoded `SubFactor::Folded` literals at the 8
  topology `cur_ll`-refresh sites + the 3 align `match branch_omega` sites (that param is now redundant and
  gone). `owner_log_prior` folds the TWO verbatim 13-arm owner-prior if/else chains (one literally carrying
  a "KEEP IN SYNC" comment) into one tag dispatch. **The prior-fold ASSOCIATION is untouched** — the flat
  left-fold `(((engine_prior+owner)+mixdom)+bl)+dated` is what makes a combined chain bit-identical to TS
  `sumPrior` (task #83); only the owner TERM's dispatch moved.
  ⚠ **5 of the 28 `SubFactor::Folded` literals are NOT the active factor and must stay Folded**:
  `recompute_cur_ll_folded` is the deliberately-folded path, and `align/moves.rs` 396/479/569/724 are the
  DECOUPLED BASE inside the `mixdom`/`summed_out`/`cat`/`branch_site` realign folds — which run with that
  owner RESIDENT, so routing them through the owner dispatch would break the live §A2-CAT / §A0-MixDom
  gates. `MoveCtx.sub_owner` correspondingly zeroes `cat`/`branch_site_omega` (passed `&mut` to the
  diverting arms — also a borrowck constraint, since `SubOwnerRef` has ONE lifetime parameter) and `tkfdp`
  (which declares NO move restrictions, so carrying it would change what a `--sample-tkfdp` realign scores
  — a named latent gap: its `cur_ll` is the TkfDp factor while a realign's `new_ll` is the base fold).
- **★ RETRACTED: the "pre-existing codon-model slideNode defect" does not exist** (removed from
  `engine/state.rs`, `native-cli-mutsel-topology.test.ts`, `doc/plans/rust-port-ts-retirement.md` T2.9).
  `slide_node_move` is alphabet-agnostic, and a plain codon run PROVES it: `-m ecm-rest.json
  --sample-gy-omega --weight-slide-node 1` is native==TS **BYTE-IDENTICAL** and non-vacuous (24 proposals /
  4 accepted / 4 topology changes). The observed nonzero exit was the engine's OWN guard panicking PLUS the
  separate bare-codon CLI refusal, contaminated by the zero-Q codon loader fixed in `0da62b26`. The TRUE,
  narrower fact is a **COVERAGE gap** — slideNode had never been exercised at A=61 in any tier
  (`engine/tests.rs` has zero `slide_node`; every codon case in engine-logsub-parity sets `slideNode: 0`)
  — now gated. Re-evaluated on merits: MutSel × slideNode AND × slideNodeAlign are both native==TS
  byte-identical + non-vacuous (27/7/7 and 27/8/8), so the refusal was pure unwired-ness and is LIFTED;
  MutSel now defers only Mode-2 dated topology. **Lesson (encoded in the tests): pin a refusal on the
  stderr MESSAGE, never on `status !== 0` — an exit code cannot say WHICH guard fired, and that
  circularity is how the false claim survived a release.**
- **Cluster I — two raw PANICS became correct behaviour.** `--sample-site-omega` reached the engine with
  the DEFAULT reattachMtm/alignBranch/alignNode weights and panicked (exit 101); it now joins the native
  `fixed_topology` + `fixed_alignment` forcing lists, reproducing TS exactly (which zeroes
  `FIXED_ALIGNMENT_DISABLED_MOVES` for it), so a DEFAULT `--sample-site-omega` run is native==TS
  byte-identical. `--sample-mutsel-sites` is deliberately NOT forced — **TS has NO disable block for it**,
  so TS RUNS the realign move and then dies on the pre-existing codon-realign TypeError
  ([[codon-alignment-rewind-bug]]); silently zeroing would make the native emit a trajectory TS cannot
  produce, so it gets a graceful deferred-by-name refusal instead.
- **Cluster E — the 2 outgrown blanket Mode-2 asserts deleted** (MixDom × `--time-tree`, summed-out ×
  `--time-tree`): `log_prior_full` already folds `mixdom_prior` then `mode2_log_prior_onto` in CLI order,
  the dated movers seed from `param_prior_const`, and the ψ/ancestral reconcile is branch-keyed while a
  dated move changes lengths not the branch set. Dated TOPOLOGY stays refused per row. **FINDING that
  blocks the byte-identity gate: the TS REFERENCE throws on both compositions** —
  `--time-tree --mixdom`/`--sample-mixdom` gives `withIndelOrdering(mixdom): the 'indel.ordering' slot is
  unset` and `--time-tree --summed-out-msa` gives `withAncestralSeqs(...): the 'ancestral.sequences' slot
  is unset`. The Mode-2 auto-seeded-plugin clash fix (`ts/mcmc-runner.ts:3951-3977`) re-seeds a term whose
  DECLARED `stateSchema` slots are missing, but the WRAPPER-owned slot is not covered — a TS-side bug. So
  the native CLI refuses the composition BY NAME at the faithfulness boundary rather than emitting an
  unreproducible trajectory, and `native-cli-owner-caps.test.ts` ALSO pins the TS throw, so the gate fails
  the moment TS is fixed and the refusal can be lifted.
- **The native `mcmc` flag surface.** Ten TS flags were undefined, so a copied TS command line died with
  clap's `unexpected argument` (exit 2). IMPLEMENTED: **`-q/--quiet`** (suppresses the informational notes;
  display-only, `-o` byte-identical — this also closes the gap `util.rs` flagged in prose) and the TS
  BOOLEAN spelling of **`--gpu`** (`num_args(0..=1)`, valueless ⇒ `both`; the 3-valued native spelling and
  the default are unchanged). REFUSED BY NAME (exit 1, each naming what is missing): `--families`,
  `--family-workers`, `--shared-tree`, `--auto`, `--chains`, `--asdsf`, `--subst-model`,
  `--nn-log-trajectories`. `--json` needed nothing — TS `mcmc` has no `--json` either, pinned on both tiers.
- Prior commits folded into this batch's record: **`0da62b26`** the codon model loader builds the full ECM Q
  + model indel (was a dummy zero Q — the contaminant behind the slideNode false alarm); **`46b785e4`**
  Batch A, the "implies `--time-tree`" auto-implies port (closing a silent WRONG-RESULT class where a
  Mode-2-only flag was ignored) + the modelless-alphabet trio + ml guards, which removed 3 named deferrals
  and re-pointed 2 stale tests.
- New gates: `native-cli-owner-caps.test.ts` (8), `native-cli-flag-surface.test.ts` (11), 2 new MutSel
  variants + a codon-slideNode coverage describe in `native-cli-mutsel-topology.test.ts`, and 4 cargo tests
  in `move_classes.rs`. Compiler warnings identical to the pre-batch build (lib + cli).

### Rust crate re-layout: engine split + module groups + native CLI split (2026-10-24)
- The 28k-line `rust/src/engine.rs` is now a module directory (37 files, largest `state.rs` ≈5.2k =
  `impl EngineState`). PURE code motion: private items widened to `pub(crate)`, every submodule does
  `use crate::engine::*;`, `engine/mod.rs` glob re-exports ⇒ all `crate::engine::X` paths unchanged.
  Verified: identical compiler warnings (cli/test/wasm features), clippy CI gate clean, 191 cargo tests green,
  and the native binary's outputs (history, trace, stdout/stderr, per-move `--trajectory-hash`) BYTE-IDENTICAL
  to the pre-split binary across 16 configs × {`--reproducible`, fast} (base, GTR, +Γ+indel, BMTR, Electric
  Monk, LG protein, CAT, TKF-DP, MixFrag, time-tree, Yule, FBD+dates, BDSKY, RASER, replica MC³, CAT+indel).
  Older plans/findings citing `engine.rs:<line>` refer to the pre-split file — find items by name.
- The flat `rust/src/` modules are grouped into `numerics/ kernels/ models/ io/ analysis/ cli/` (paths
  rewritten, no shims; map in `lib.rs`), and the 4.9k-line native `main.rs` is now `src/bin/evolmoves/`
  (`args.rs` clap defs, helpers, `commands/<subcommand>.rs` each `run(cmd)` — the arm body verbatim behind a
  `let`-else on the same `Cmd` pattern, so the clap surface is untouched). Both re-verified the same way
  (+ every subcommand's `--help`/error output identical). `commands/mcmc.rs` is still one ~1.65k-line fn.

### Rust-port native-CLI closeout (CO-1..CO-9) — the native binary is a REAL, bit-identical CLI (2026-10-21)
- A working native binary `rust/src/bin/evolmoves/main.rs` (clap, 15 subcommands; build with **`cargo build --release
  --features cli`** — the `[[bin]]` has `required-features=['cli']`, so a plain `cargo build --release` is
  lib-only and leaves the binary stale/absent, [[native-binary-build-features-cli]]) runs `evolmoves mcmc`
  BYTE-IDENTICALLY to the TS CLI, gated by 66 `native-cli-*.test.ts` suite files. Closeout increments this session:
  CO-1 canary-hygiene; CO-2 RASER/branch-ω/MutSel × alignment co-sampling; CO-3 summed-out-msa; CO-4 burnIn>0
  σ/K/S adaptation + adapt-weights mixed/classWeights (§X4b/c); **CO-5** native single-chain flag wiring
  (branch-site-moving, beast-mode/indel-model, weights-file, summed-out-msa, **--adapt-weights** §X4c
  raw/class split, **--rate4site** 3-TSV report-render); **CO-7** native `--replica` for the FOLDED sampled-param
  rungs (--sample-indel/--gtr/--sample-gy-omega/--sample-raser/--sample-mutsel) + the +Γ/+I rate mixture
  (per-rung `RungCarry` carry + swap-along + the sampleInitial-skip-on-resume guard); **CO-9** mixture×BMTR
  validation gate + graceful deferred-by-name refusals (--bmtr-defer-pendant / --weight-cat-topology, +
  --sample-raser×topology → die not panic, + the --snapshot-interval loud note). Native resume (I3b) is
  remarkably complete (11 families straight==resume byte-identical). DEFERRED-BY-NAME tail: owner/Mode-2/trait
  resume+replica rungs, CAT-topology (tkfdpTopology) move, periodic snapshot write, TS-exact manifestDigest,
  CAT data-informed profile move (#146). dynfield (cap>2) is OMITTED from the port by directive — NOT a gap.
- **★ Native codon-model loader fix (2026-10-26) — `-m <codon.json>` (ecm-rest) × a sub factor-override
  (`--sample-gy-omega`/`--sample-mutsel`/`--sample-site-omega`/…) is now byte-identical native vs TS CLI.**
  `model.rs load_codon_model_file` returned a DUMMY ZERO rate matrix (+ `resolve_model_with_rates` returned
  `indel=None`), so the native binary ran the align-PROPOSAL base generator (`scorer_q`) as `exp(0)=I` and the
  modelless default λ/μ/r — while the TS CLI `loadModel` builds the FULL ECM Q (`subrate`+#163 unit-rate rescale)
  + the model's own indel. For a factor-override the realign PROPOSAL scores under the BASE `params.sub`
  ([[align-proposal-base-vs-current-sub]]), NOT the sampled GY94/MutSel (which only drives the WEIGHT), so the
  zero-Q diverged every realigning regraft (reattachMtm/SPRA/alignBranch…) ⇒ a different chain. FIX:
  `load_codon_model_file` builds the full Q via `load_model_dense_json` (the #163 port, already codon-alphabet-
  aware; STANDARD_CODON_ORDER check kept) + `resolve_model_with_rates` routes a codon file through it returning
  the model indel. Resident GY94/MutSel + WEIGHT byte-UNCHANGED (pi=rootprob); only the proposal base + indel
  corrected. Gate: a GY94×reattachMtm-K=4 codon case in `native-cli-trajectory-hash.test.ts` (matched by
  `loadModel` on both tiers ⇒ native==wasm by construction). Not a #132 compile bug — a native config-construction
  divergence (the part-(a) pivot). [[rust-port-native-cli-faithfulness]] divergence #4.

### Rust-port P0 ("close the kernel gaps") — P0.1 + P0.3 SHIPPED, P0.2 measured-skip (2026-09-24)
- Plan `doc/plans/rust-port.md` §5; outcome `doc/findings/rust-port-p0-2026-09-24.md`. Rust stays the production
  ENGINE, TS the executable spec.
- **P0.1** — `felsenstein_batch_columns_log_profile` (the last log-space Felsenstein WASM export, biggest single
  WASM consumer; drives `logHistoryRootPSWM`) → **probability space**. Added `column_log_profile_probspace_into`
  (shared prune extracted from `column_log_prob_probspace`; per-symbol read-out `ln(clv_root)+log_scale_root`).
  WASM signature unchanged ⇒ drop-in. Machine-precision (~1e-12, NOT byte-identical to log-space), so the two
  logHR goldens (branch-length-migration / attachment-proposal) were re-baselined at the ULP (logHR_bits only, no
  accept/moveType flip). 2.73×/col at A=20.
- **P0.3** — the reversible `exp(Q·t)` eigensolve was ALREADY Rust (d8de9501); shipped the residual mathjs-wrapper
  strip: `ReversibleExp::log_exp_at` = `ln(max(exp(Q·t),0))` in one WASM crossing + `RateMatrix.logExpBlocks?`
  (Dense via the WASM handle / mathjs fallback, memoised in `logExpCache`; Blocky per-class; Tabulated logs its
  interpolant); `precomputeFelsensteinParams` routes to it. **BIT-IDENTICAL** (same exp bytes, same wasm libm ln,
  same `max(·,0)` clamp) ⇒ goldens UNCHANGED; 3.61× on the log-transition build (LG08 A=20 cache-miss).
- **P0.2** (batch `det_log_sum_exp`) — MEASURED 1.3–2.3× SLOWER (per-call `number[]`→`&[f64]` alloc/copy/free >
  the fewer-crossings saving; per-scalar `det_exp` allocates nothing) ⇒ **skipped** (reverted the dead code). P0.3
  already moved the biggest per-cell `det_ln` source (the `log(exp(Q·t))` loop) into Rust.

### Rust-port P1 (regraft machinery in Rust) — the up-down SWEEP shipped (2026-09-24)
- `doc/findings/rust-port-p0b-2026-09-24.md`; `doc/proposals/incremental-subst-clv.md` §8b (Phase 0b).
  Incremental-CLV Phases 0+1 (fast up-down carried scorer + DB-neutral `logLHPrime`) were ALREADY shipped in
  TS (2026-07-15); this ports the sweep's numeric core to the Rust crate.
- The inside+OUTSIDE (up-down) sweep — the ~25% "regraft peel" hot spot (`reattach-peel-probspace.ts`
  `insideProbspace`+`outsideProbspaceRestAtP`) — is now `felsenstein_batch_updown` in the Rust crate
  (`felsenstein_probspace.rs` `updown_column_probspace_into`: the OUTSIDE pass on top of P0.1's shared inside
  prune). ONE batched WASM dispatch over all columns → per-column per-node `down`/`restAtP` (log). Wired into
  `contentKeyedWholeTreePeel` (BMTR whole-tree peel) via `felsensteinBatchUpDown`; TS-sweep fallback
  (`setRustUpDownDisabled`). **BYTE-IDENTICAL** to the TS sweep (parity `felsenstein-updown-rust-parity` =
  0.00e+0; `reattach-wholetree-peel` pins Rust whole-tree vs TS `contentKeyedEdgePeel` edge-by-edge; goldens/
  BMTR/DB unchanged, NO re-baseline). **3.67×** on the peel (8-leaf protein, 150 cols: 128.6→35.0 ms/peel).
  `contentKeyedEdgePeel` stays TS (the independent reference).
- **Remaining P1:** the per-candidate carried-CLV combine + the reverse density
  (`logSplitAndAlignProbDecomposed`) still TS; then Phase 2 (carried-scored weight, realign winner —
  DB-relevant). See `incremental-subst-clv.md` §9.

### Rust-port P2 (the ENGINE, not just kernels, in Rust) — foundation SHIPPED (2026-09-24)
- `doc/findings/rust-port-p2-2026-09-24.md`; plan `rust-port.md` §5 P2. This is the answer to "is it a real
  port": the engine layer now exists in Rust, validated bit-for-bit vs the TS spec, so a whole likelihood /
  move crosses the WASM boundary ONCE (P0/P1's per-kernel boundary tax is why those could be slower +
  revertible; P2 is past it).
- `rust/src/engine.rs` (~700 lines): a Rust `History` (from serialized `HistoryData`) + `most_probable_state_path`
  + `BuildMSA` + `SubtreeRoot` + `engine_log_sub` (port of `computeLogSub`) + the indel half —
  `tkf92_joint_log_transition` (5×5 TKF92 joint = TKF91 joint + r-correction) + `tkf92_root_length_log_prob`
  + `math::log_hypergeom_2f1` + `log_gap_prob`/`log_pair_align_gap_prob` + `engine_log_indel` (port of
  `computeLogIndel`). Tree nav (`canonical_root`/`directed_topology`/`postorder`/`anc`/`desc`) in `tree.rs`.
  Pairwise stored CANONICAL (lo,hi) as `PairwiseAlignmentMap`; `build_msa` re-orients per branch.
- `rust/src/numerics/rng.rs`: MT19937 **byte-compatible** with the npm `mersennetwister` (`ts/rng.ts seededRNG`) —
  `to_bits()`-identical f64 stream. `branch_slide`/`tree_scale` (ports of `BranchSliding`/`TreeScaling`) +
  `EngineState` (resident History+RNG+logL, `step()`) + `engine_move_chain` run a REAL multi-move chain
  (treeScale + branchSlide, WITH the runner's move-SELECTION draw) ENTIRELY in Rust, whole chain = one crossing.
  The wasm **`EngineHandle`** (`engine_handle_new`/`step`/`current_log_target`/`branch_lengths_json`) keeps the
  History RESIDENT so TS drives move-by-move (one crossing PER MOVE) — the plan's `move(handle,rng)` API.
- **Slice 3 — a REAL prior term folds into the accept (`--bl-prior-rate`).** `engine.rs log_bl_prior` = iid
  `Exp(rate)` per-branch `Σ_b[ln(rate)−rate·ℓ_b]` (port of `exponentialBranchLengthPrior`); `engine_full_target
  = logSub+logIndel+log_bl_prior`; threaded as `bl_prior_rate` (`≤0` ⇒ absent ⇒ byte-identical). No
  operators/slots ⇒ no rng ⇒ only the accept THRESHOLD shifts by `newPrior−curPrior` — the runner's
  branch-length path. **The whole engine also runs a real chain NATIVELY** (`engine_move_chain_runs_natively`
  cargo test: no WASM, no boundary — 200 moves, 174 accepted).
- **Slice 4 — the engine SAMPLES the TKF92 indel params (`--sample-indel`).** Three scalar Metropolis slides on
  `[λ,μ,r]` (κ=λ/μ holding μ; scale λ,μ; r), ports of `IndelSlideOperator` — each one Box-Muller `sample_normal`
  (2 rng) + accept; join the selection as TERM-OPS after the core moves (`selectMove` order), so the rng flow
  stays synced ⇒ selection bit-identical. `log_indel_rates_prior`=`ln(h)−h·λ+ln(λ)−2·ln(μ)` folds into the
  target; `IndelMoveCfg` (`h`≤0 ⇒ absent). Per-axis σ init 0.3 with the runner's **σ ADAPTATION ported**
  (2026-09-25): even at `burnIn=0` the runner fires ONE `op.adapt` finalise at iter 99 (the
  `isFirstPostBurnIn` branch) — `σ = clamp(σ·exp(accepted/proposed−0.44), 1e-3, 5)` per axis — so the
  slides at iter ≥100 use the adapted width. (The earlier "σ fixed 0.3, exact for burnIn=0" claim was
  WRONG — exact only for `N ≤ 99`; the mixed-move chain test caught the drift. `burnIn>0`'s multiple
  hundred-boundary adaptations remain DEFERRED — the engine has no burnIn param.)
  **The Box-Muller cos/exp/ln are the SAME wasm `libm` `detmath` binds to** (det-math exports are std
  `.cos()`/`.exp()`/`.ln()` ⇒ same libm on wasm) ⇒ bit-identical under WASM.
- Gates (`engine-logsub-parity.test.ts` + `rng`/`engine` cargo tests): logSub/logTarget Δ=0.00e+0 vs TS
  (logIndel ≤3.55e-15); MT19937 bit-exact; branch-slide N=40 vs a hand harness; multi-move N=60 vs the **REAL
  `runMCMC`** (prior `()=>0`); slice 3 vs `runMCMC`+`exponentialBranchLengthPrior(10)`; slice 4 vs
  `runMCMC`+`indelRatesPrior({init},burnIn:0)` — ALL with **0 move-selection mismatches, 0 accept mismatches**,
  logHR Δ≤5.7e-14, **final branch lengths AND final `[λ,μ,r]` Δ=0.00e+0 (bit-identical)**; the bl-prior changed
  17–18/60 accepts and the indel sampler moved `[λ,μ,r]` off the start substantially (both non-vacuous). 79
  cargo tests + mcmc/goldens/up-down parity green; purely additive (`bl_prior_rate`/`indel` default disabled).
- **Align-move groundwork — the AlignNodes atom + SamplePaths ALL bit-identical (2026-09-24).** A parallel
  comprehension workflow mapped the align subsystem (`doc/findings/rust-port-p2-2026-09-24.md` "align" section):
  the smallest self-contained realign move is **alignBranch** (numeric core = AlignNodes), whose CPU/WASM
  traceback tier is the FULL-matrix `smideTraceback` (default `forwardMemoryBudget=Infinity`), and whose one
  swing risk was gap B (`logHistoryRootPSWM`, no Rust equivalent). All kernel pieces are now ported +
  bit-validated vs TS (`engine-logsub-parity.test.ts`): (1) `log_history_root_pswm` (gap B) — profile at every
  node maxΔ=**0.00e+0** incl. −∞ zeros; (2) `align_nodes` (fwd) — sampled path BIT-IDENTICAL, logProb
  Δ=0.00e+0, logFwd ≤7e-15 vs TS AlignNodes over every branch × both orientations; (3) `log_align_nodes_prob`
  (rev) — vs TS 1.8e-15 AND == the sampler density Δ=**0.00e+0** (the DB firewall); (4) `sample_paths` +
  `log_sampled_paths_prob` (GapTraceback's own rng convention) — per-branch paths BIT-IDENTICAL, logProb/rev/
  self all Δ=0.00e+0. Plus `smide_traceback` (full-matrix port of `smideTraceback`: [M,I,D,S] order, feasibility
  filter, `r<=acc`), `gap_traceback` (one draw/gap cell incl. deterministic legs, exp-then-ln round-trip), the
  TKF92 emission tables (M-emission `logπ_i+ln(exp(Q·ell)_ij)`), `state`-less helpers.
- **★ The alignBranch REALIGN MOVE SHIPPED — the first move over the ALIGNMENT space in Rust, bit-identical to
  runMCMC end-to-end (2026-09-24).** `align_branch_move` (port of `tryAlignBranchProposal` → `AlignSubtree`
  region `{u,v}` root `u`, one DEG rewind iter) + `state_path_to_pair_align` + `delete_branch` (split the History
  at the edge) + `History:Clone`. Forks the move rng from the chain rng (1 chain draw); child rng flow = canonical
  branch pick (1) → SamplePaths gap draws → AlignNodes SMIDE traceback → accept (1). Augmented-MH logHR =
  `(log_h2−log_h1)` + `(log_rev−log_fwd)` + `Δ full-target` (bl/indel priors cancel). `EngineState.step` gains an
  alignBranch arm accumulated FIRST (selectMove `wAB` before `wTS`); `w_align_branch=0` ⇒ byte-identical to the
  prior chain. Gate: a 40-iter alignBranch chain vs the REAL `runMCMC {alignBranch:1}`, full envelope, burnIn:0 —
  **0 selection/accept mismatches, logHR Δ≤1.4e-14 (protein bit-identical), and the FINAL MSA (every branch's
  pairwise) BIT-IDENTICAL** (gapped DNA + protein). alignBranch is Gibbs ⇒ ~100% accept at full envelope.
- **The 13-state Triad Forward kernel + SampleMidpoint SHIPPED, all bit-identical vs TS (2026-09-24)** — the
  numeric core that unblocks alignNode/SplitAndAlign (node realignment). A comprehension workflow extracted the
  exact spec; ported piece by piece (`engine.rs` triad section), each validated bit-for-bit
  (`engine-logsub-parity.test.ts`): `triad_elim` (Schur complement on the ID=7 null state) maxΔ **0.00e+0** vs
  TS `TriadElim`; `triad_forward` + `triad_traceback` (the subtract-from-r STRICT-`<` rng convention, DISTINCT
  from smide_traceback) — sampled path IDENTICAL + logProb Δ **0.00e+0** vs `TriadForwardMatrix.traceback`;
  `triad_restore_null_state` (binary `rng()<pK0` geometric ID re-insertion) path IDENTICAL + logProb Δ **0.00e+0**
  vs `TriadRestoreNullState`; `sample_midpoint_core` (triad-then-restore, the EXACT draw order) — phi_lm/phi_mn
  BIT-IDENTICAL + logProb Δ **0.00e+0** vs `SampleMidpoint`; `log_sampled_midpoint_path_prob` (+ `compose_triad_path`)
  Δ **0.00e+0** vs `logSampledMidpointPathProb` AND == the sampler density (inverse identity). Plus `split_triad_path`
  (F_Y/F_Z tables), `strip_path`, `triad_mid_symbol`, `log_path_trans_prob_triad`, `triad_index` + the emit
  mask/consts. The 13×13 triad TRANSITION matrix + state/YZ tables were already in-crate (`tkf92_triad_log_transition`).
- **★ The alignNode 3-star REALIGN MOVE SHIPPED — bit-identical to runMCMC (2026-09-24).** The Redelings-Suchard
  node realignment (the heaviest orchestration), assembling the triad kernel + SampleMidpoint + AlignNodes +
  SamplePaths + the history surgery. `engine.rs`: `add_branch`/`split_branch`(node-id reused)/`merge_branches`
  (+`compose_pairwise`)/`compose_smide_state_paths`/`canonicalize_pairs`; `split_and_align` (=SampleMidpoint∘
  AlignNodes) + `log_split_and_align_prob`; `align_node_move` — pick a degree-3 node (canonical) → SamplePaths on
  the 3 region branches → peel (1 STD + 1 DEG, specialised for {m,a,b,c}) → rewind (DEG AlignNodes, STD
  SplitAndAlign) → the augmented-MH logHR `Σ(log_h2−log_h1) + (log_rev−log_fwd) + Δtarget`. `w_align_node` step
  arm (selectMove `wAN` after `wAB`; default 0 ⇒ byte-identical). Gate: 40-iter chain vs `runMCMC {alignNode:1}`,
  full envelope, burnIn:0 — **0 selection/accept mismatches, logHR Δ≤7.8e-14, final MSA BIT-IDENTICAL** (DNA +
  protein; protein accepts 14/40, DNA rejects 40/40 and TS agrees). Passed parity on the first run.
- **★ The general alignSubtree MOVE SHIPPED — the align-move family COMPLETE, all bit-identical to runMCMC
  (2026-09-24).** `sample_subtree` (+ `fisher_yates_shuffle`) — random connected subtree, validated bit-identical
  over 120 seed×p×fixture cases; `align_subtree_record_splits` (general N-iter peel) + `align_subtree_rewind_splits`
  (general reverse replay) + `align_subtree_move` (SampleSubtree → SamplePaths → peel → rewind → augmented-MH H-R).
  `w_align_subtree`/`subtree_expansion_prob` step arm (selectMove `wAS` first). Gate: 40-iter chain vs
  `runMCMC {alignSubtree:1}`, expansionProb 0.5, full envelope, burnIn:0 — **0 selection/accept mismatches (incl.
  structural rejects), logHR Δ≤8.9e-14, final MSA BIT-IDENTICAL** (DNA 8/40 + protein 12/40 accept). First-run pass.
  So all THREE realign moves (**alignBranch, alignNode, alignSubtree**) are in the Rust engine, bit-identical to
  production — the entire SMIDE + triad + history-surgery + augmented-MH machinery.
- **★ The topology-move family — pruneGraft (SPR) + reattachMtm — SHIPPED, bit-identical to runMCMC on the
  4/6/8-taxon × DNA/protein matrix (2026-09-25).** The MTM regraft is a DIFFERENT machinery from the align
  moves (attachment proposal + realign forward + augmented-MH weight + length caps): `engine.rs`
  `enumerate_attachment_candidates`/`propose_attachment_point` (uniform), `prune_graft_forward` (non-realigning
  SPR breakdown) + `prune_graft_align_forward` (SplitAndAlign realign + the w_z weight), the shared
  `reattach_weight`, `standard_normal` + `log_normal_multiplier_sample`/`_log_density` (the σ-pendant
  multiplier), `CapCfg`/`max_proposed_node_len`/`respects_length_cap` (the length-cap machinery threaded
  through EVERY move + the wasm boundary, validated at the live default ratio=2), and the two moves
  `prune_graft_move` (MT=8) + `reattach_mtm_move` (MT=9, the K=4 MTM). Wired into `EngineState::step` +
  exposed via `engine_move_chain`/`engine_handle_new`. Gates in `engine-logsub-parity.test.ts`: pruneGraft
  chain + D5.1/D5.2 breakdowns + D5.3 reattachMtm chain (0 selection/accept mismatches, final topology +
  branch lengths + MSA bit-identical, maxHRΔ≤2.6e-13) + cap-binding tests (the forward guard fires inside the
  realign path). D5.3 ports the **uniform-attach corner** (the runMCMC CONFIG default); the CLI/production
  default `'likelihood'` is D3 (next bullet).
- **★ The likelihood-weighted attach policy — the CLI/production default — SHIPPED (D3, 2026-09-25), so
  reattachMtm + pruneGraft are now bit-identical to a DEFAULT CLI run.** `engine.rs` `CarriedClvScorer`+
  `score_edge` (port of `makeCarriedCLVScorer.scoreEdge` — the carried-CLV ∝exp(β·s_sub) edge score, a
  MIXED probspace/log assembly of `column_log_prob_probspace` + `updown_column_probspace_into` +
  `pull_up_log`/`pull_up_log_via_prob` + `column_log_profile_into`, each matched to its TS primitive's
  numeric space) + the selection machinery `pick_proportional_log`/`selection_log_q`/
  `propose_attachment_point_likelihood`/`attach_log_hr_likelihood` (port of
  `likelihoodWeightedAttachmentProposal`; `logAttach = log q(rev) − log q(fwd)`), wired into
  `reattach_mtm_move`+`prune_graft_move` via `attach_likelihood: Option<f64>` (None ⇒ uniform ⇒
  byte-identical; wasm `attach_beta ≤0 ⇒ None`). Gate: reattachMtm + pruneGraft `{reattachAttach:
  'likelihood', β=0.1}` vs runMCMC on DNA-4 + protein-6/8 — **0 selection/accept mismatches, final MSA +
  branch lengths bit-identical, maxHRΔ≤5.4e-13**. `score_edge` vs TS scoreEdge is **BYTE-IDENTICAL
  (0.00e+0) on DNA-4 + protein-6/8** after the child-order fix (below), so the D3 selection is STRUCTURALLY
  bit-identical; the residual ≤5.4e-13 in the chain logHR is the pre-existing align/indel-density
  machine-precision (same as every realign move), not `score_edge`. Deferred-by-name (unreachable in the
  single-class binary scope): the degree>3-j per-edge fallback, the leaf-peel IUPAC/mixture invMap, the
  `candidateScorer` residual seam (D4), `attach:'nn'` (rust-port.md §15 D3). Adversarial-review-gated.
- **★ Child-order determinism fix (2026-09-25) — TS `computeDirectedTopology` now sorts adjacency ascending
  (canonical, content-derived), matching Rust `directed_topology`.** TS previously built child order from
  tree-Set-insertion (build-history-dependent) order — a latent resume/platform nondeterminism, and the
  cause of D3's DNA-4 7e-15 (a degree-3-rooted peel's 3-way CLV product reordered). One-line fix in
  `ts/tree.ts`; every Felsenstein/CLV peel routes through it (Children → parentToChildrenMap → all peels;
  BuildMSA + Newick via Children too). DB-neutral (likelihood is child-order-invariant — only the summation
  order re-labels). Full fast suite green (0 failures); the only shift was 2 `history.test.ts` Newick-string
  pins (canonical child order reorders the serialization — decision-preserving) which were re-baselined.
  Makes the ported engine's internal-rooted peels bit-identical (not machine-precision), e.g. D3 score_edge.
- **★ NNI + nniAlign topology moves — SHIPPED (2026-09-25), bit-identical to runMCMC.** The two
  nearest-neighbour-interchange moves = `reattachMTMProposal {K:1, pendant:'inherited', attach:'nn'}`
  (the symmetric NNI policy). `engine.rs` `enumerate_nni_moves` (port of `enumerateNNIMoves`: edge-first,
  the 2(n−3) interchanges) + `propose_nni_point` (1-draw `nnAttachmentProposal.sample`) + `nni_move_impl`
  (MT=10 nni / MT=11 nniAlign) = the `prune_graft_move` structure with the 1-draw nn attachment +
  count-invariant `logAttach=0`, forward = `prune_graft_forward`/`prune_graft_align_forward`. Wired into
  `EngineState::step` (`w_nni`/`w_nnia`, selectMove order) + `engine_move_chain` + wasm. Gate: nni +
  nniAlign vs runMCMC on DNA-4 + protein-6/8 — **0 selection/accept mismatches, final MSA + branch
  lengths bit-identical, maxHRΔ≤8.5e-14** (DNA-4's degree-2 root ⇒ 0 interchanges ⇒ empty-set reject path
  in rng lockstep; protein accepts). Both are now **CLI-default-faithful**: NNI (non-realigning) has no
  realign flags; NNIA's CLI default `realignOnlyWhenNecessary=true` (the F2.10 Part-1 DB-safe downgrade to
  non-realigning `prune_graft_forward` when the pendant homology is fully cross-topology-persistent) is
  **SHIPPED** — `all_matches_persistent` (port of `allMatchesPersistent`) + the `use_realign` downgrade,
  threaded as `realign_only_when_necessary`. Gate runs nniAlign realignOnly=true (CLI default) AND false,
  both bit-identical to runMCMC (non-vacuous: the downgrade fires — accepts 17/21 vs 18/24). `minimalRealign
  Envelope` (Part-2) stays deferred but its CLI default is false ⇒ not a CLI-default gap; also unblocks
  SPRA. Adversarial-review-gated (rust-port.md §15 NNI).
- **★ PERF (the P2 thesis, measured 2026-09-25, CPU-isolated):** the Rust engine chain
  (`engine_move_chain`, whole chain = ONE WASM crossing) is **6.5× faster on protein-6 / 4.1× on
  protein-8** than TS `runMCMC` (per-move JS + per-kernel crossings) on the full mixed move set —
  validating "move the ENGINE into Rust, not just the kernels." Already this fast WITHOUT the deferred
  carried-CLV per-column memo. Repeatable: `ts/experiments/engine-vs-ts-bench.ts` (run CPU-isolated).
- **★ +I / +Γ likelihood + moves SHIPPED (2026-09-25).** The rate-MIXTURE (+I invariant-sites, +Γ
  discretised-Γ, +I+G) substitution likelihood is byte-identical (`engine_log_sub_invariable` /
  `engine_log_sub_gamma` vs TS `computeLogSub` = **0.00e+0** on 4/6/8-taxon × DNA/protein; `rust/src/numerics/gamma.rs`
  ports the Yang rates + Lanczos logΓ + NR incomplete-Γ; the byte-identity hinged on `log_pi=ln(w·π)`,
  the product-then-ln, matching TS `eqmProbs.map(ln)`). The two moves — `pInvSlide` (logit-RW) +
  `alphaSlide` (log-RW) — are ported as TERM operators (a Copy `SubModel` threaded through every move +
  `engine_full_target`, which folds the +I Beta / +Γ Exp(α) priors): a treeScale+branchSlide+pInvSlide+
  alphaSlide chain vs the REAL runMCMC is **0 selection/accept mismatches, final (p_inv, α) + branch
  lengths BIT-IDENTICAL**, logHR Δ~1e-14 (the trace grouping, same as every P2 move). Non-adapting slides
  ⇒ no σ-adaptation needed (unlike indel). rust-port.md §15 [1b/2b]. Adversarial-review-gated.
- **★ GTR Holmes-Rubin block-Gibbs SHIPPED (2026-09-25) — the substitution-PARAMETER move track is now
  COMPLETE (+I, +Γ, GTR freq+exch).** `freqBlockGibbs` (CLI default, uniformization sub-simplex Dirichlet)
  + `exchBlockGibbs` (opt-in, Gamma-conditional block), data-informed with the reverse-E-step firewall.
  A GTR chain OWNS the generator (resident q/pi DERIVED from exch/freq via `build_gtr_q`, rebuilt on
  accept); `block_gibbs.rs` ports the samplers/uniformization/Dirichlet, `engine.rs` `GtrModel` + two
  arms + the K/S adaptation (ported like the indel σ). Gates at **N=120 (>99 ⇒ adaptation fires)** vs
  runMCMC: **0 selection/accept mismatches, final exch/freq + branch lengths BIT-IDENTICAL, GTR ×
  alignBranch co-sampling final MSA BIT-IDENTICAL** (GTR's single-class Q drives the align profile
  correctly — the mixture-profile gap does NOT apply to GTR). Adversarial-review-gated. rust-port.md §15.
- **★ GTR block-Gibbs × +I/+Γ rate MIXTURE — SHIPPED (2026-09-26, spec-first); a coherent NEW capability
  the reference lacked (it silently ran an incoherent single-class E-step on a blocky matrix).** When a
  GTR generator is composed with a rate mixture, `tkf92ParamsFromState` folds it into a BLOCKY `params.sub`;
  the Holmes-Rubin E-step must POOL the shared-ρ/π sufficient statistics across rate classes — `N_ij=Σ_c
  N^(c)_ij` (summed counts), `T̃_i=Σ_c s_c·T^(c)_i` (RATE-weighted dwell), `r_x=Σ_c r^(c)_x` (summed root
  occupancy), with the invariant class (`s=0`) dropping out of the substitution stats — and the freq/exch
  conditionals read the BASE Q/π, not the augmented block-diagonal. LaTeX `\secref{gtrmixgibbs}` (substitution
  appendix; `\eqref{eq:gtrmixpool}`; the rate scale `s_c` recovered as the equilibrium-flux ratio, matching
  both tiers bit-for-bit). TS: `holmesRubinGtrMixtureEStep` + `gtr-blockgibbs.ts` `foldedStats` (single-class
  ⇒ the ordinary `holmesRubinEStepAuto`, byte-identical; mixture ⇒ the pooled E-step). Rust:
  `holmes_rubin.rs` `holmes_rubin_mixture_estep` (port of `holmesRubinMixtureEStep`, per-class responsibility
  weighting, branch-accumulation in TS `columnEigContribs` order) + `engine.rs`
  `engine_holmes_rubin_estep_gtrmix` (pooling) + `hr_estep_gated` (gates the 4 GTR-arm E-step calls on
  `sub.mix.is_trivial()`). DB by the reverse-E-step firewall (the pooling affects mixing, not the stationary
  law — like the single-class GTR + CAT-GTR moves). Gates: pooled-aggregation reduction (identical rate-1
  classes → single-class; s_c recovery + rate-weighted dwell vs a manual reference); **GTR freq+exch chain
  under {+Γ, +I+Γ} × 4/6/8-taxon × DNA/protein vs runMCMC = 0 selection/accept mismatches, final exch/freq +
  branch lengths BIT-IDENTICAL, maxHRΔ≤7.82e-14** (N=120 ⇒ the K/S adaptation fires). Single-class 185/185
  parity + 84 GTR/holmes + mcmc.test byte-identical. rust-port.md §15.
- **★ serde_json `float_roundtrip` — whole-class wasm-boundary bit-identity fix (2026-09-25).** The
  DEFAULT serde_json f64 parser is ≤1 ULP lossy; `features=["float_roundtrip"]` (rust/Cargo.toml) makes
  every float crossing the wasm boundary as JSON (HistoryData branch lengths, `*_json` configs, GTR
  exch/freq) parse to the SAME bits TS holds. Latent + masked by "nice" decimals; exposed by GTR exch
  `1.9000000000000001`→`1.9`. Full suite (3029) + cargo + parity green after. [[serde-json-float-roundtrip]].
- **★ mixture × align/topology — ALL SEVEN align+topology moves under +Γ bit-identical to runMCMC —
  COMPLETE (2026-09-25).** The realign PROPOSAL scoring runs over the C·A augmented alphabet under a
  mixture (block-diagonal `new_blocky` + block-confined odds), AND the MTM/SPR weight likelihood
  (`logLHPrime` in `prune_graft{,_align}_forward`) is now mixture-aware (`log_sub_history_mix`, not
  single-class — that single-class `log_sub_history` in the reattach/pruneGraft/nni weight was the ONE
  genuine +Γ bug: the align moves score via the already-mixture-aware `engine_full_target`, so only the
  topology movers diverged, by ~0.7 nats DNA-4 / ~22 nats protein). Gate: a 60-iter MIXED chain
  (treeScale+branchSlide+move) under fixed +Γ (K=4, α=0.5) vs runMCMC over **7 moves** (alignBranch,
  alignNode, alignSubtree, reattachMtm, pruneGraft, nni, nniAlign) × DNA-4/protein-6/8 (21 tests):
  0 selection/accept mismatches, final MSA byte-identical, maxHRΔ≤1.14e-13. Single-class stays byte-identical
  (134/134 parity gates green). rust-port.md §15 [mixture × align/topology].
- **★ The "realign-move −∞ divergence" was RETRACTED (2026-09-25) — NOT an engine bug, two test-config
  omissions.** The reported finite-engine-vs-TS-−∞ on evolved histories was a REPRO ARTIFACT of the gate
  omitting two REQUIRED `MCMCConfig` fields: (1) `bandWidth: Infinity` (omitted ⇒ `undefined` ⇒
  `logAlignNodesProb`'s envelope-membership guard fires on `K !== Infinity` ⇒ TS scores the out-of-envelope
  reverse path −∞ where the engine's hardcoded FullEnvelope — the production default — stays finite ⇒ the
  alignNode "divergence"); (2) `subtreeExpansionProb` (omitted ⇒ `rng() < undefined` = false ⇒ TS never
  grows the subtree ⇒ every alignSubtree structurally rejects while the engine grows ⇒ the alignSubtree
  "divergence"). With both pinned (as the passing MIXED gate always did), single-class align/topology is
  bit-identical. Write-up: `doc/findings/rust-port-realign-loghr-inf-divergence-2026-09-25.md`.
- **★ The likelihood-weighted attach (D3, CLI default) × mixture — SHIPPED bit-identical (2026-09-25).**
  Under +Γ, TS folds the mixture into `params.sub` (BlockyRateMatrix), so its attach-selection scorer
  (`makeCarriedCLVScorer.scoreEdge`) peels block-aware. Ported: `CarriedClvScorer` takes `mix` (aug=C·A,
  block-diagonal pendant/half via `mixture_logexp_blockdiag`, block-broadcast leaf); the two ULP-sensitive
  builds gated on `mix.is_trivial()` so single-class stays byte-identical. Gates: `engine_carried_clv_score_edge_mix`
  vs TS `scoreEdge` under +Γ = **0.00e+0** (4/6/8×DNA/protein); mix-align `reattachMtm-L`/`pruneGraft-L`
  (likelihood attach, +Γ) vs runMCMC bit-identical (maxHRΔ≤8.53e-14). 143/143 single-class parity green.
- **★ mixture × align/topology under +I+Γ — ALL SEVEN moves (uniform AND likelihood attach) bit-identical
  too — COMPLETE (2026-09-26); the divergence was TWO TS reference bugs, the ENGINE was CORRECT.** Extending
  the mix-align gate to +I+Γ (an INVARIANT class) exposed a reattachMtm/pruneGraft/nni logHR divergence
  (~3–5 nats) from two pre-existing `ts/mcmc-runner.ts` bugs, both the SAME class: a single-class
  substitution FAST-PATH silently ran under a mixture (which `tkf92ParamsFromState` folds into a BLOCKY
  `params.sub`, NOT a `factorOverride`) and mis-scored the invariant/identity block; the engine's full
  `column_log_prob_probspace` peel was correct throughout (~1e-14 vs exact). **Bug 1 (DB-affecting):** the
  reattach WEIGHT `logLHPrime` peeled/up-down fast-paths (`usePeel`/`usePeelBatch`/`useFastLogSub`;
  `useFastLogSub` guarded only on `factorOverrides.size===0`) mis-scored the weight by ~4 nats under +I —
  FIX `subIsSingleClass = params.sub.getConnectedComponents().length===1` gates all three ⇒ any mixture uses
  the exact full `computeLogSub`. **Bug 2 (proposal-only):** the D3 likelihood-attach SELECTION scorer
  `makeCarriedCLVScorer.scoreEdge` mis-combines a mixture's invariant block through a DEGENERATE node
  (degree-2 / empty-seq) — decisive 3-way (protein-8, +I+Γ, degree-2 host): `engine==exact` (Δ2.8e-14),
  `TS-peel` off 4.306; under +Γ the SAME host gives peel−exact 0.000 ⇒ it's the invariant class not the
  topology — FIX `scoreAll`/`scoreG` fall back to the exact per-edge score when `params.sub` is multi-class
  AND the history is degenerate (`historyIsAttachDegenerate`); single-class/+Γ/non-degenerate keep the fast
  path (peel==exact ⇒ bit-identical, no common-run perf cost). BOTH fixes TS-side; the engine is UNCHANGED.
  Gate: mix-align now loops `{+Γ, +I+Γ}` — 7 moves × 3 fixtures × 2 mixtures = 54 tests, 0 selection/accept
  mismatches, final MSA bit-identical, maxHRΔ≤5.68e-14; full parity 179/179, goldens+mcmc.test+resume+BMTR
  byte-identical. **PLUS a SAMPLED-mixture × topology gate** (treeScale+branchSlide+reattachMtm[likelihood]
  +pInvSlide+alphaSlide under +I+Γ, N=100, 4/6/8×DNA/protein) — the mixture is SAMPLED (p_inv 0.2→~0.7,
  α 0.5→1.86) so reattachMtm's weight + attach track a CHANGING `params.sub`: final (p_inv,α)+branch
  lengths+MSA all Δ=0.00e+0, maxHRΔ≤8.53e-14. `doc/findings/rust-port-reattachmtm-invariant-class-loghr-2026-09-25.md`; rust-port.md §15.
- **★ ALL engine-vs-TS parity residuals ELIMINATED to 0.00e+0 (Classes A–F, 2026-09-27).** The entire
  `engine-logsub-parity` suite (185/185) now has EVERY maxHRΔ = 0.00e+0 — no machine-precision floor
  remains. Each residual was a REAL structural omission / order divergence (a canary), never irreducible
  float noise. Detail: `doc/findings/rust-port-residual-elimination-2026-09-27.md`. D (1.75e-8, c1410f2f)
  the reattach edge-peel content key wrongly included INTERNAL nodes so it couldn't map across the
  contracted-vs-m-spliced trees — fixed to observed-leaf-only (`columnObservedResidueKeyPacked`,
  guard `cache-canonical-hash.test.ts`); E (2.84e-14, 9fa078c1) the reattach/pruneGraft/nni WEIGHT prior
  omitted the sub-mixture (+I/+Γ) + indel priors TS's `priorLogProb` includes (they cancel in exact
  arithmetic but not through the K-trial `logSumExp`) — fixed by routing the weight prior through the full
  `engine_prior`; F (1.07e-14, cf332cf3) the likelihood-attach carried-CLV `score_edge` used the peel on
  DEGENERATE multi-class hosts where TS `scoreAll` falls back to the EXACT carried logSub — fixed by
  porting `history_is_attach_degenerate` + the exact fallback into the selection + logAttach.
- **★ GY94-M0 (Goldman-Yang codon) engine ω/κ sampling — SHIPPED bit-identical (2026-09-28, commit
  40963eb0, rust-port.md §18.1).** `rust/src/models/codon.rs` (61 sense codons KGH07 + genetic code + single-nt
  connectivity + `build_gy94_rate_matrix`, reversible/unit-rate; 3 cargo tests) + `engine.rs` `Gy94Model`
  (q derived from ω/κ rebuilt on accept, pi=codon_freqs fixed) + ω/κ multiplicative log-slides (TERM ops,
  σ round-tripped via detm ⇒ matches TS `ScalarLogSlideOperator`). Gates (`engine-logsub-parity`):
  gy94-matrix / gy94-basic (N=120>iter-99) / gy94-fastpath (reattachMtm-L+alignBranch+ω) — **all
  0.00e+0**, final ω/BL/MSA bit-identical. **Two real bugs fixed en route:** (1) `carried-clv.ts
  logExpMatrixBlocks` bare `log(v)`→NaN for tiny-negative reversible-eigensolve exp off-diagonals (61-codon
  Q at t~1e-4) ⇒ spurious NoTracebackPath in the reattach edge-peel; now `log(max(v,0))` (bit-identical for
  positive v ⇒ +Γ unchanged). (2) the align/reattach PROPOSAL emission is scored at `params.sub` — BASE for
  a factor-override (GY94 ω not folded) but CURRENT for a folded model (GTR/+Γ via `tkf92ParamsFromState`);
  engine `prop_q = gy94.is_some()?scorer_q(base):q(current)` for the proposal, current `q` for the target.
  Phase-2 (Ian-approved, deferred): unify on sampled-params proposals via `override.proposalSub`
  ([[align-proposal-base-vs-current-sub]]; `doc/findings/align-proposal-emission-matrix-override-vs-folded-2026-09-28.md`).
- **★ §A5 trait-CTMC (Lemey discrete-trait phylogeography) engine port — SHIPPED bit-identical (2026-10-11,
  task #100).** The trait DATA likelihood is a THIRD additive likelihood factor (`engine_likelihood =
  sub.log_sub + indel.log_indel + trait_log_likelihood`, matching TS `makeTargetLogLikelihood =
  logSub+logIndel+logTrait`), wired via a dedicated `trait_json` wasm arg (LAST positional; empty ⇒
  byte-identical) → a `TraitModel` resident (`parse_trait`), threaded through all 40 `engine_likelihood`
  sites + the 12 move-fn signatures as `trait_ref: Option<&TraitModel>`. The trait CTMC is REVERSIBLE
  (Λ=δ·S·π unit-rate-normalised ⇒ the probspace peel/`ReversibleExp` apply — no Padé; the closeout plan's
  "non-reversible" note was wrong). 4 term-ops: exchMove(104)/freqMove(105) SimplexDirichlet (κ·max(x,**1e-12**)
  floor — distinct from CAT's raw κ·p; κ adapt `exp(0.44−acc)` clamp[1,1e4]), rateSlide(106) log-RW (σ adapt
  `exp(acc−0.44)` clamp[1e-3,10], OPPOSITE sign), indicatorFlip(107) BSSVS single-bit (logHR 0, no adapt);
  the trait prior (Dir+Dir+Gamma[+BSSVS]) lives in the arms + `log_prior_full`. **★ trait × reattachMtm took
  THREE faithful-port fixes to reach EXACTLY 0.00e+0** (adversarial-review M3; chased per the canary rule — an
  earlier "move-class floor" read was WRONG). The align/slide moves score via `engine_likelihood` (already
  trait-aware); the reattach/SPR/nni moves run a DIFFERENT path (the `log_lh_prime` WEIGHT + a separate weight
  PRIOR, both omitting trait): (1) the WEIGHT likelihood (`prune_graft_forward` + `prune_graft_align_forward`)
  missed the trait factor — TS's weight = full `makeTargetLogLikelihood` incl. logTrait ⇒ 3–18 NATS; FIX
  `+ trait_log_likelihood(h')`; (2) `use_fast_logsub` must DROP the carried-CLV weight fast-path when trait is
  present — TS gates `useFastLogSub` on `factorOverrides.size===0` and the 'trait-ctmc' override lives in
  `factorOverrides`, so TS falls to the full `logTarget` peel (the engine stayed on the ~1-ULP-off fast peel ⇒
  ~1e-14); FIX `&& trait_ref.is_none()`; (3) the reattach WEIGHT PRIOR (4 `engine_prior` calls) omitted
  `trait_prior` — TS's weight prior is the full `priorLogProb(H')`, CONSTANT across a reattach but
  non-cancelling through the K-trial `logSumExp` (the **Class-E** pattern) ⇒ ~2.8e-14; FIX `+ trait_prior_const`
  (K=1 moves cancel it exactly ⇒ only the K=4 MTM needs it). All three byte-neutral for non-trait
  (`None`⇒`+0.0`, `trait_ref.is_none()`⇒`&& true`; 651-test suite unchanged). Gates `engine-logsub-parity`
  §A5 (treeScale+branchSlide+4 trait moves) + §A5b (+reattachMtm: topology/MSA/BL/trait-params + logHR) =
  **ALL exactly 0.00e+0**; §A5c = a direct-value gate (NEW `engine_trait_loglik` export) == TS
  `traitLogLikelihood` on EVOLVED/spliced topologies = 0.00e+0 (bisected the residual: proved the trait PEEL
  is exact); §A5d (+reattachMtm LIKELIHOOD-attach β=0.1, the CLI PRODUCTION default — §A5b/D5.3 use the
  uniform corner) = 0.00e+0 (the D3 carried-CLV SELECTION scorer is substitution-only ⇒ needs no trait fold;
  the 3 fixes cover it). N=120 (>99 ⇒ κ/σ adapt fires), D=3 (BSSVS flip non-vacuous), 4/8-taxon × DNA/protein.
  Lesson: a NEW additive likelihood factor + its prior must enter EVERY scoring path (`engine_likelihood`, the
  reattach WEIGHT likelihood AND the weight PRIOR) and honour TS's fast-path gates (the #86 wrong-factor class
  generalised to an additive factor). Adversarial-review-gated (M4 TS-default reproduction + L5 D≥2 guard
  fixed; DEFERRED-BY-NAME: #101 accept-prior fold for trait × bl-prior/Mode-2/2nd-family; #102 engine-wide
  Dirichlet +∞ op_hr). [[rust-port-trait-ctmc]]
- **Remaining P2:** the carried-CLV peel's degree-2 invariant-block ROOT-CAUSE repair (a
  perf-recovery — Class F makes the ENGINE bit-identical by ALSO disabling the peel on degenerate hosts,
  matching TS; the peel-repair-so-the-fallback-isn't-needed is the deferred perf item); non-default
  kappaRange; IUPAC/mixtures; the `minimalRealignEnvelope` opt-in (Part-2, not a CLI-default); burnIn>0
  adaptation; a fixed shared summation order for byte-identical audit parity (→ P3, the runner + native CLI in Rust).

### Rust-port §I1 — the runMCMC RUNNER orchestration in Rust: ladder R1–R8 COMPLETE, bit-identical 0.00e+0 (2026-10-11)
- Plan `doc/plans/rust-port-runner-i1.md`; memory [[rust-port-runner]]. The runner is a DETERMINISTIC
  recording/reduction layer OVER the already-bit-identical `engine_move_chain` trajectory — it adds ZERO rng,
  so every rung is a readout proven byte-neutral when its recording flag is off. Independently backstop-verified
  (`engine-logsub-parity` §I1-runner: **35 tests, 0 failures, every maxHRΔ=0.00e+0**; slice/align spot-check 18/0).
  R1 bare-trace → R2 thinning/burn-in → R3 sampled-History accumulator → R4 `lengthCapRejections` + per-iter
  move-type/accept arrays → R5a logL ESS/R-hat (`traceStopESS`) → R5a-2 `--target-ess` loop-stop (logL) → R5b
  alignment/topology/mixed structure-metric stop → R6 `classWeights`≠1 × `adaptMoveWeights` (raw/effective split)
  → R7 `result.iterations` + `stoppedReason` (targetESS vs iterations) → R8 trace projection + `finalRngState`
  (all 624 MT words + mti bit-identical — the finest whole-run canary). **Two canaries chased to EXACTLY 0 en
  route:** R4's 2⁻⁴⁷ realign bl-prior-delta (the 3 realign moves omitted the `priorLogProb(h')−priorLogProb(h)`
  fold TS's `buildAlignProposal` adds; `realign_prior_delta` folds the full `engine_prior` delta, provably 0.0
  with no prior) and R6's L6 `classWeights` non-associativity (`(C+bl')−(C+bl) ≠ bl'−bl` — pass RAW `m_i`+`C`,
  reweight RAW, `·C` in TS's order). **NOW SHIPPED (the native-CLI closeout, 2026-10-21):** the config-struct
  `run_mcmc_native` native-binary entry (I6, `rust/src/bin/evolmoves/main.rs`); native I/O (I5, #71 — Newick/FASTA/Stockholm);
  native resume (I3b — 11 families); `--replica` serial MC³ (I2/C2b — base + folded sub/indel + +Γ/+I rungs).
  **STILL DEFERRED-BY-NAME:** the OTHER resume/replica families (per-column owners + Mode-2 + trait rungs), the
  periodic `--snapshot-interval` write (end-of-run snapshot only), the TS-exact `manifestDigest` sha256 (native
  uses a self-consistent Rust-internal fingerprint; matters only for cross-tier TS↔native checkpoint interop).

### Rust-port §A2 — onHistoryProposed reconcile hook: COMPLETE for every CLI-reachable consumer, all 0.00e+0 (2026-10-12)
- Plan `doc/plans/rust-port-onhistoryproposed.md`; memory [[rust-port-onhistoryproposed-cat]]. The reconcile
  +Hastings hook ported as BESPOKE align arms (mirror `align_branch_move_mixdom`; NOT the generic-seam-first — DRY
  unification → Phase-2 #32). CAT (F2.5) moving-alignment born-only column repair (port of `cat-repair.ts`) for
  **alignBranch**: `draw_by_weights` (linear subtractive CRP sampler), `cat_column_changing_repair`, `cat_realign_fold`
  (the exact `buildAlignProposal` fold, acceptDraw LAST; the base substitution logL is NOT telescoped — computed
  twice so it cancels in float the SAME way TS does, else a ~1e-14 canary). Gate §A2-CAT 9/9 **0.00e+0** (CAT-Poisson
  + CAT-GTR + bl-prior, N=120, K up to 5 real born-seat corrections). **★ alignNode + alignSubtree CAT SHIPPED
  too (#109 CLOSED, `8b067163`, 2026-10-12)** — §A2-CAT-NS 6/6 **0.00e+0** (non-vacuous: alignNode 7 +
  alignSubtree 9 nonzero-hook accepts, K→4/7); the full CAT realign family is bit-identical. **#109's root
  cause was a latent TS `canonicalizeTree` LEDGER-REPRODUCIBILITY bug** — it built adjacency from the `Tree`
  Set's INSERTION order, so internal-node canonical ids were build-history-dependent not content-derived (the
  #12 `computeDirectedTopology` class, MISSED by the 2026-09-26 canonical-order audit; the engine already
  sorted ⇒ was correct). FIX `68f255c7`: sort BranchKeys (`[...tree].sort`), full fast suite 342 suites/0 fail,
  bit-neutral (NO re-baseline — every passing history's Set order already == sorted).
  `doc/findings/rust-port-cat-moving-align-multibranch-2026-10-11.md`.
- **★ INC-4 (standalone ancestral) + INC-3 (branch-site-ω) SHIPPED too (2026-10-12).** INC-4 (`3cef5f9d`): the
  standalone `ancestralSequencesTerm` plain hook fires ONLY on reattachMtm (no realignDecoupledFactors ⇒ not
  the align `repair` path) and ONLY at K=1 (TS throws MTM+hook at K>1); engine `reattach_mtm_move` panics
  k_tries>1+hook + fires `sample_ancestral_sequences` at K=1 behind `ancestral_onhp` — §A2-Ancestral-OnHP 5/5
  0.00e+0.  INC-3 (`28421037`): branch-site-ω finite-mixture born-repair (Cat(w), no G₀; bespoke
  `branch_site_realign_fold` + `branch_site_column_changing_repair`), alignBranch + alignNode — direct-value
  probe gate vs TS `branchSiteColumnChangingRepair` 0.00e+0/10 seeds (a LIVE chain gate is blocked by the
  pre-existing TS gapped-codon realign crash [[codon-alignment-rewind-bug]], so a synthetic-toggle probe, like
  the TS DB gate).  **★ INC-2 (MixDom ψ-reconcile alignNode + alignSubtree) SHIPPED too — §A2 is now COMPLETE
  for every CLI-reachable consumer (2026-10-12, `fa9ae3e7`).** Generalized `withIndelOrdering`'s ψ-reconcile from
  alignBranch to all three realign moves: `reconcile_ordering` (general multi-branch port, CANONICAL sorted-BranchKey
  order; alignBranch collapses to it as the singleton case) + the shared `mixdom_realign_fold` + `md_arm` diverts on
  `align_node_move`/`align_subtree_move` (alignSubtree folds §X3 env into rewind_hr first). ★ The TELESCOPED fold
  (which omits the decoupled base logSub+logIndel) was bit-exact for single-branch alignBranch but left a ~5e-15–1.4e-14
  **multi-branch** logHR canary (base terms don't cancel at the ULP once psiHR has ≥2 fresh-draw terms) — FIX = the
  NON-telescoped fold reproducing `buildAlignProposal`'s exact float sites (one `engine_likelihood(Folded base)` eval
  serving both the kernel target AND the hook's baseOwnedLL, since MixDom owns both factors). Also a 2nd TS
  ledger-reproducibility fix: `reconcileOrdering`'s fwd(rng)/rev(float-sum) loops now iterate sorted-BranchKey (the
  `canonicalizeTree`/#12 class; byte-neutral for the singleton alignBranch, load-bearing for ≥2 non-carried branches)
  — recorded in [[canonical-enumeration-ledger-reproducibility]] as a 2nd instance the 2026-09-26 audit missed.
  Gate §A2-MixDom-NS (treeScale+branchSlide+alignNode+alignSubtree+resampleOrdering, N=60, DNA-4/protein-6/-8) 3/3
  **maxHRΔ=0.00e+0** (non-vacuous: alignNode 18-20 fires, alignSubtree 9-13 fires w/ accepts, resampleOrdering 10-12,
  final MSA+ψ+BL bit-identical); tightened §A0-MixDom-B/1 from `<1e-9` to `toBe(0)` (it was always exact — a loose
  bound that hid the canary distinction). DEFERRED-BY-NAME: the other K=1 reattach-family ancestral hooks + BMTR batched,
  branch-site alignSubtree + the CLI→engine `moving` wire (#82), DEFER-c `withAncestralSeqs`, MixDom × bl-prior ~1-ULP
  realign priorDelta (fixed-topology — shared with the alignBranch arm).
  Plan `doc/plans/rust-port-onhistoryproposed-consumers.md`.
- **Phase-2 OPTIMIZATION plan prepped (`doc/plans/rust-port-optimization-phase.md`, 2026-10-11)** — the perf +
  more-native-patterns roadmap (ExecMode audit/throughput gate; resident ReversibleExp; MoveCtx/SubOwner refactors;
  align-reconcile-seam dedup; GPU-resident engine). Phase 2 starts only after the port is bit-identically COMPLETE
  (incl. the native binary) + the main-merge close-out; numerics reordering goes behind `ExecMode::throughput` so
  the audit build stays 0.00e+0.

### Batch G — the GATE-BLINDNESS AUDIT: which gates are blind BY CONSTRUCTION? (2026-10-27)
Canonical: **`doc/findings/gate-blindness-audit-2026-10-27.md`** (the reusable map — every gate classified by
WHICH TWO TIERS it compares). Three consecutive batches shipped defects no gate could see; this enumerates the
uncovered cells instead of rediscovering them one defect at a time.
- **Four blindness mechanisms, with counts.** **TWO-HOP** — `native-cli-parity.test.ts` (**71 tests, the
  largest native gate**) compares the binary to `engine_run_mcmc_native`: *both sides the same Rust fn*, so it
  validates CLI→config wiring and says NOTHING about TS — and it was the ONLY coverage of the 14 Mode-2 tree
  priors. **ZERO-HOP** — the **entire resume family (10 files / 33 tests)** compares native-straight to
  native-resume, so a systematic native-vs-TS divergence appears identically on both sides and PASSES; 16 files
  total are native-only. **NON-DEFAULT WEIGHTS** — only ~8 tests anywhere compared the tiers at genuinely
  default move weights (`--class-weight-topology 1` also *neutralises* the CLI default of 3).
  **INTERACTION-ZEROING** — in `engine-logsub-parity`, **73 describes run `treeScale+branchSlide` only**, 38
  zero every Mode-1 builtin, 50 run no chain, and exactly ONE runs ≥9 builtins together. Also: the **179 cargo
  tests contain ZERO numeric comparisons against TS** (every TS reference there is a static fixture or a
  registry dump). ★ The batch-brief's framing "every native-cli owner gate is two-hop" is TOO STRONG — 44 of 66
  do put TS on one side; the accurate statement is narrower and worse (the *largest* gate is two-hop, the
  *whole resume family* is zero-hop).
- **Probed by MEASUREMENT, all byte-identical native==TS** (previously ungated): the **14 Mode-2 tree priors**
  at default weights with realign LIVE (+4 × `--strict-clock`); the 3 owners absent from the 12-owner sweep
  (`--mixdom`, `--branch-site-omega`, `--branch-site-omega-moving`); **gy94 × dated topology × realign** (the
  B3 shape generalised — `TopoSet::ALL` permits it, nothing gated it); `--trait-ctmc`; gy94/mutsel × BMTR(w6);
  `--sample-cat --time-tree`; MixFrag; `--partition-model unlinked-gtr`; and **cross-tier resume** for 7 families.
- **★ `--summed-out-msa` × every composition was broken, and its own gate passes.** `native-cli-summed-out`
  runs the owner ALONE (byte-identical); measured native-vs-TS: `--gtr` and `--invariable` were **SILENT
  WRONG ANSWERS** (both tiers exit 0, outputs differ at byte 31); `--gamma 4` / `--sample-indel` /
  `--sample-raser` **PANICKED (exit 101)**; `--sample-cat` **RAN natively while TS refuses**. All six now
  refused by name from one shared `owner_flags` array. `--invariable` is keyed on the FLAG not the engine's
  runtime `is_trivial()` — `--invariable` seeds `p_inv=0` (reports trivial, assert never fires) and p_inv then
  slides off zero, the **live manifestation of Batch-C note ⑧**.
- **★ `--weight-slice-branch` × owner: B2-e's premise went STALE and the native was refusing what TS runs.**
  B2-e die()'d on "TS deliberately KEEPS sliceBranch live" for summed-out; Cluster H then gave every
  `override-single-class` owner a DERIVED `disablesMoves:['sliceBranch']` + the generic applicator. Measured:
  TS prints `DISABLED move(s) [sliceBranch]` and is byte-identical to the no-flag run. The hole was wider —
  `eff_slice_branch` consulted only `fixed_alignment`, so the owners that keep the alignment LIVE hit the
  engine assert as a raw **exit-101 PANIC** (`--sample-cat`, `--sample-raser`, `--mixdom`). Fixed by ONE
  derived predicate (every `OWNER_CAPS` row declares `allows_slice_branch:false` ⇒ "an owner is resident" IS
  "sliceBranch must be zero"); all four now byte-identical. `native-cli-owner-caps` re-baselined refuse→parity.
- **NEW GATES.** `ts/__tests__/native-cli-combination-matrix.test.ts` (#174, 37 cells) — the
  (owner × move-class × mode) sweep at DEFAULT weights, non-vacuity read off the TS acceptance report, with a
  `SKIPPED` list that is **part of the gate** (asserted non-empty, one reason per entry).
  `ts/__tests__/native-cli-resume-cross-tier.test.ts` (10) — **needs NO checkpoint interop**: each tier resumes
  its OWN checkpoint and all four legs are asserted separately, incl. **`native-resume == TS-resume`**, the leg
  nothing gated before. Plus the cargo guard `owner_caps_slice_branch_matches_registry` (the FIRST cross-check
  of an `OWNER_CAPS` *move* flag against the TS registry, enabled by deserializing `disablesMoves` /
  `factorComposition`; one-directional — TS disables ⇒ engine must refuse; engine-stricter must be NAMED). It
  caught the stale `summed-out` record on its first run.
- **THREE TS-side defects found, pinned not fixed — ★ now TRACKED as issues #68/#69/#70 (filed 2026-11-27; they had been prose-only here for a month):** `--sample-gy-omega`/`--sample-site-omega` + `--resume` (**#68**) →
  TS writes a checkpoint (exit 0) then **dies** `Symbol 'T' not in alphabet` (codon seqs decoded against the
  nucleotide alphabet; the native resumes fine); `--summed-out-msa --checkpoint` → TS writes an **unresumable**
  checkpoint then dies `unknown StateSlot kind: 'AncestralSeqs'` (**#69**); `-m lg-c10.json --gtr` → TS dies with a raw
  wasm `RuntimeError: unreachable` instead of refusing at config time (the native refuses cleanly) (**#70**).
- **PLAN CORRECTIONS.** (a) `--sample-cmixture --gamma 4` "panics natively while TS exits 0" **does not
  reproduce** — both tiers refuse with the identical message (Cluster H closed it). (b) "`-m lg.json`
  crashes TS under a cmixture path" **does not reproduce**; nor does the variant the code comment asserted
  (`-m lg.json --summed-out-msa` is byte-identical). Both RETRACTED. (c) The `summed-out` `ownsSubstitution`
  question is **settled the opposite way** from its framing as drift: flipping it would make
  `checkFactorExclusivity` newly refuse `--summed-out-msa --gtr`, and `ancestral-target.ts`'s `seqOverride`
  **READS `p.sub`**, so a folded generator composes by construction; TS's override-collision check
  (`validateLikelihoodOverrideOwnership`) operates on the override MAPS, not the boolean. The declaration is
  correct; the missing guard was native-side. (d) **The `TERM_OPS` descriptor table is DECLINED as measured** —
  `run_move` has 81 arms, 63 drawing `sample_normal`, but three nominally-similar slides differ in rng draw
  count/order, mutate-in-place vs clone, whether the likelihood is recomputed at all, and — the binding
  constraint — the **float association of the prior fold** (`full_prior_from_param(e_prior+trait_prior)` vs
  `mode2_log_prior_onto(param_prior_const+log_bl_prior)` vs a **telescoped** `owner_prior−cur+new`). A table
  would need either a stored per-op fold closure (FORBIDDEN) or ~one enum variant per arm: no dedup, large
  byte-risk, no gain.
- **Gate discipline:** engine numerics UNTOUCHED — the only `rust/src/engine/` hunk is inside `#[cfg(test)]`
  and the **wasm artifact is byte-identical after a full rebuild** (sha256 `3d70196903cbc74d…` before and
  after), which is a stronger proof than the 95-min backstop it makes a formality.

### Cluster H — the TS side of the override-owner mis-score class, killed by ONE declarative bit (2026-10-27)
- **`FactorPluginDescriptor.factorComposition`** (`ts/factor-registry.ts`) — `'folded-composable'` (GTR
  only) | `'folded-exclusive'` (C-mixture only) | `'override-single-class'` (the other 18 factor owners)
  — is now declared by every factor owner, and `deriveFactorComposition` DERIVES the two consequences
  every override owner shares, so neither can drift again: **(a)** `conflictsWith:
  ['gamma-rate-mixture','invariable-sites']` for a substitution owner that is not folded-composable (an
  override never sees a +Γ/+I mixture folded into `params.sub`); **(b)** `disablesMoves: ['sliceBranch']`
  for every `override-single-class` owner. Union-based ⇒ the 10 pre-existing `conflictsWith` declarations
  and Electric Monk's 13-move `disablesMoves` are reproduced byte-for-byte. Drift guard
  `ts/__tests__/factor-composition.test.ts`.
- **Both hand-maintained lists HAD drifted (all reproduced before fixing).** `conflictsWith` was missing
  from `raser-persite`/`tkfdp`/`dynfield`/`mixdom-sampled` ⇒ `--sample-raser-persite --gamma 4` exited 0
  with +Γ silently ignored. `sliceBranch` stayed LIVE under **ten** owners (not the seven first suspected:
  + `--sample-mixdom`, `--summed-out-msa`, and both MixFrag owners, since `gtilde` calls `computeLogIndel`
  directly and so bypasses an INDEL override too) — and `sliceBranchMoveProposal` takes **no `TargetConfig`
  parameter at all**, scores `makePeeledLogSub(history, params.sub, …)` on the BASE model, and returns
  `kind:'gibbs', logHR: 0`, i.e. it ACCEPTED a wrongly-scored slice with probability one (a wrong
  stationary law, not a rejected proposal). Measured 6/6 accepts before, 0 after. `--weight-slice-branch`
  defaults to 0, so it bit only on explicit opt-in.
- **`--sample-mutsel-sites` gained the `FIXED_ALIGNMENT_DISABLED_MOVES` block** its structural sibling
  `--sample-site-omega` always had: its `site.mutselClass` latent is COLUMN-KEYED and it declares no
  `onHistoryProposed` repair hook, so a realign silently re-seated every born column to profile 0 (a wrong
  but FINITE likelihood). It logged "FIXED alignment" and then "Subtree realignment 1 / 2 (50.0%)".
- **`ts/run-analysis.ts` gained the GENERIC descriptor-driven move-disable applicator** — the Electric-Monk
  block was hard-coded to `find(p => p.name === 'electric-monk')` and so ignored `disablesMoves` on every
  other plugin. Electric Monk keeps its bespoke log wording (pinned by `cli-beast-import.test.ts`).
- **Native follow-through** (`commands/mcmc.rs`): the binary refused `--sample-mutsel-sites` at DEFAULT
  weights *because* TS had no disable block; that premise was the TS defect, so mutsel-sites now joins
  `fixed_alignment`/`fixed_topology` and mirrors the zeroing like site-omega. `mcmc --sample-mutsel-sites 2`
  at default weights is now **byte-identical native == TS** (`native-cli-default-weights-parity.test.ts`
  re-baselined `refuse` → `parity`).
- **FLAGGED, not fixed:** `sliceBranch` pins `temperature = 1` for its `computeLogIndel` while
  `priorLogProb` is tempered via `sumTermLogProbsTempered` — a latent MC³ inconsistency (inert today).
  Also: `summed-out` installs a substitution override but leaves `ownsSubstitution` UNSET in TS (the Rust
  `owner_caps_match_plugin_registry` guard exempts it), so derivation (a) does not reach it — whether
  `--summed-out-msa --gamma` should refuse is an OPEN question, deliberately not changed here.

### Rust-port CO-10 — origin/main (+ PRs #64/#58, issue #65) MERGED + integrated into the port branch (2026-10-21)
- `origin/main` (27 behind) merged into `rust-port-p0-kernel-gaps`; issue #65 (child-order determinism) was
  ALREADY fixed on-branch by task #12 (`computeDirectedTopology` canonical sort). Three integration gaps found
  + fixed (memory [[rust-port-merge-integration]]): (1) **the both-branch cache auto-merge → NaN** — git
  textually combined PR #64's column-memo "representative node presence" key (a MATCHED store/lookup pair across
  `felsenstein-wasm.ts` + `column-memo.ts`) with the branch's content-key work and DESYNCED the two sides ⇒ a
  cross-eval memo lookup missed ⇒ `makeTKFLogLikelihood returned NaN` on every plain TS CLI run; FIX = restore
  the branch's matched content-keyed pair (`9e34cba2`). #64's order-key/presentNodes were workarounds for main's
  order-DEPENDENT kernel — SUPERSEDED by #12/#65 (the kernel is order-invariant; engine-logsub-parity 1012/1012 at
  0.00e+0 proves the memo bit-exact). Flipped #64's `column-memo.test.ts` 'order IS part of context' assertion to
  order-INVARIANCE. (2) **native dump drift** — `rust/src/{options_spec_data,plugin_descriptors}.json` (embedded
  via `include_str!`) regenerated from the live TS registries (`dump-*.ts`) + native rebuilt. (3) **FBD-SA CLI
  faithfulness** — the native binary ACCEPTED `--weight-fbd-sa > 0` under `--fbd`, but the live TS CLI REFUSES it
  (`fbdSampledAncestorUnsupportedReason`); added the TS-exact upfront refusal to `main.rs` + a guard test (`6465fe58`).
  **Lesson:** the per-increment targeted `-t` gates don't run the dump-parity drift-guards — run the FULL `npm test`
  (excl. the native-cli suites, which time out under full jest parallelism; validate those isolated) at every
  merge/closeout. Capstone: fast suite 358/358 (ex native-cli; the 2 dump-parity now green), native-cli 317/317
  (isolated), engine-logsub-parity backstop re-run vs the post-merge TS.

### Rust-port Phase 2 (perf / native re-baseline) — INC-O0 gate-opener COMPLETE (2026-10-21)
- Plan `doc/plans/rust-port-optimization-phase.md`; memory [[rust-port-phase2-inc-o0]]. Phase 2 STARTED after
  the Phase-1 port + CO-10 merge closeout. INC-O0 (the prerequisite scaffolding for ALL numerics-reordering
  work) is DONE + pushed: **O0a** CI (`ci.yml`) now runs `cargo test --features cli` + makes the det-math
  seam-guard ENFORCING (`clippy -D clippy::disallowed_methods`, lib + cli); **O0b** the cross-engine
  trajectory-hash gate PROVES native==wasm PER MOVE (`engine::trajectory_fnv1a` + native `--trajectory-hash`
  + wasm `engine_run_mcmc_native_trajectory_hash` + `native-cli-trajectory-hash.test.ts` 5/5) — the foundation
  INC-O3 rests on; **O0c** `rust/src/numerics/exec_mode.rs` `ExecMode{Audit,Throughput,GpuF32}` as the SINGLE SOURCE of
  detgemm's reproducible flag (bit-neutral at default Audit — full engine-logsub-parity backstop 1012/1012 at
  **exactly 0.00e+0**) + TS `ExecModeKind`/`execModeToLedgerTier`; plus the **criterion `engine_chain` bench**
  (baseline `p2-pre`: dna4 54ms / protein8 840ms — the before-numbers INC-O2/O3 compare against;
  ⚠ **STALE BY ~2× as of 2026-11-19** — re-measured 40.25 / 416.80 ms on the current tree, so treat
  `p2-pre` as a historical marker, not a live comparison point) + a
  branch-wide **typecheck-clean** fix (49 pre-existing latent errors) + lint hygiene. O0d (`EVOLMOVES_ENGINE=
  ts|rust` DB-backend switch) is DEFERRED dependency-correctly to just-before-INC-O3 (INC-O1/O2 stay 0.00e+0 ⇒
  bit-identity still carries DB). NEXT: INC-O1 bit-neutral dedup/refactor (MoveCtx / SubOwner enum / the align
  reconcile seam [5 align_branch_move variants] / term-op dedup) — each a backstop-gated 0.00e+0 refactor.

### Batch B2 — engine capability clusters: 3 OWNER_CAPS gaps CLOSED + PeelSpec/PeelTables/peel-prefix dedup (2026-10-26)
- **Two REAL, CLI-reachable defects, found by MEASUREMENT not by reading the table** (`engine/move_classes.rs`):
  (1) **`summed-out` × `sliceBranch` was a SILENT MIS-SCORE** — `allows_slice_branch` was `true` (recorded as
  "a named latent gap"; it is not). Bisected: `--summed-out-msa --weight-slice-branch 1` gives native ≠ TS,
  the SAME run without the flag is byte-identical. `slice_branch_move`'s slice density `g̃` is the
  single-class FOLDED peel over the resident `q`+`indel_factor`, but a summed-out chain's carried target is
  `summed_out_ell` (both-factors ancestral overlay) ⇒ the slice samples a DIFFERENT density than the target
  = wrong stationary law. NOT a TS move-weight question (TS deliberately KEEPS sliceBranch live here:
  `summedOutDisabled = FIXED_TOPOLOGY_DISABLED_MOVES` excludes it) — the ENGINE cannot score it ⇒ refused by
  name, like every other override owner (cf. `gy94`, also absent from TS's disable blocks).
  (2) **`tkfdp` had NO capability row at all** ⇒ nothing refused `--sample-tkfdp` × align/topology, and the
  align arms fall through to the base `align_branch_move` (folded factor) while `cur_ll` came from
  `SubFactor::TkfDp`. Refusal is the faithful fix: TS zeroes `FIXED_ALIGNMENT_DISABLED_MOVES` here and the
  one align move it keeps is `--tkfdp-realign`'s PINNED-PAIR realign — a different kernel, already refused
  by name. The row's `needs_trivial_mix` also turns a HANG into a refusal (`--sample-tkfdp` alone completes;
  `+ --gamma 4` does not terminate in 90 s on EITHER tier).
  (3) The third WAS an accumulated omission as suspected: `TopoSet::NONE.batch_reattach` `true`→`false`
  (TS refuses BMTR for all these owners — `batchReattach ∈ MODE1_TOPOLOGY_MOVES`; RASER was not "the one row
  that constrains batchReattach", it was the only row that had it RIGHT). A pure widening.
  Both reachable refusals also get a graceful native-CLI exit 1 (the engine asserts alone exit 101).
- **★ The missing GATE SHAPE** `ts/__tests__/native-cli-default-weights-parity.test.ts` (10 tests): native
  binary vs `npx tsx ts/cli/evolmoves.ts mcmc` at **DEFAULT move weights, NO `--weight-*` overrides**,
  byte-for-byte. Almost every `native-cli-*` owner gate is a TWO-HOP (native `out.sto` ==
  `engine_run_mcmc_native(cfg)` — BOTH sides the same Rust fn ⇒ validates CLI→config wiring, says NOTHING
  about TS), and `native-cli-parity.test.ts` passes explicit `--weight-branch/node/align 0` for cmixture +
  site-omega ⇒ blind BY CONSTRUCTION to a narrowed move surface. (`native-cli-owner-caps.test.ts` WAS already
  a true native-vs-TS default-weights gate for site-omega — so "every gate is two-hop" was too strong — but
  there was no systematic sweep.) Includes a **non-vacuity backstop** read off the TS acceptance table (the
  NATIVE binary prints NOTHING on a successful run — 0 bytes both streams).
- **`--sample-cmixture` × align/topology was a PINNED KNOWN DIVERGENCE — ★ SHIPPED by B3 Phase 2 (see
  below); this entry is kept only for the diagnosis trail.** TS has NO cmixture disable block
  (`ts/run-analysis.ts` never touches `moveWeights` for it) so TS runs alignSubtree/alignBranch/alignNode/
  reattachMtm at default weights 5/3/3/4, while the native listed `sample_cmixture` in BOTH
  `fixed_topology` and `fixed_alignment`. Measured shape at the time: the engine did NOT crash when widened
  (exit 0); per-move isolation vs TS gave treeScale+branchSlide **and alignBranch IDENTICAL**, while
  **alignNode / alignSubtree** (triad / SampleMidpoint emission) and **reattachMtm** (carried-CLV edge peel)
  diverged — all three needing per-class `(Q_c,π_c)`. The two named functions (`block_log_exp_at` in
  `align/kernels.rs`; `build_scorer_revs` feeding `mixture_logexp_blockdiag` in `topology/carried_clv.rs`)
  are both DELETED now, folded onto `PeelSpec::block_rev`. ⚠ The diagnosis was INCOMPLETE in one respect
  that only showed up on the fix: the **WEIGHT** side (`history_weight_target` / `prune_graft_forward` /
  `log_lh_prime`) had the identical defect and is NOT reachable from the three proposal-side names — it
  peeled the BASE matrix where TS's weight is the full folded blocky `params.sub`.
- **Cluster D `PeelTables` newtypes** (`TargetTable`/`ProposalTable`, threaded as ONE field on `MoveCtx`):
  `prune_graft_align_forward` took the m·A TARGET table and the base-A PROPOSAL table as two ADJACENT,
  mutually-assignable `&ObsTable` params, and 3 call sites passed `table, table` with a
  `/*deferred for RASER*/` comment standing in for a type. Now a compile error; the 3 sites pass the ctx's
  distinct pair. Cluster D's conclusion that "the 2 RASER refusals were ATTEMPTED and KEPT because the table
  was NOT the only blocker" was **CORRECTED by B3 below** — both panics WERE the table, at 2 call sites the
  newtype did not reach. ⚠ **The vacuity trap (still live advice)**: at `--weight-batch-reattach 1` BMTR is
  proposed ONCE, rejected, and native==TS byte-identically; only at weight 6 / 40 iters (TS 21 proposed /
  6 accepted) does it exercise anything. A refusal-lift gate that does not force accepts proves nothing.
- **★ B3 — the PROPOSAL-SPACE seam: `ObsTable` carries its own `aug`, and `SubSpace`/`TargetSpace`/
  `ProposalSpace` make the base-A-vs-m·A crossing a COMPILE ERROR (2026-10-27).** TS cannot have this bug
  class because its table is a DERIVED FUNCTION of the rate matrix (`RateMatrix.getAlphabetMapping()` →
  `buildObservationMap`) ⇒ a space and its table cannot disagree; Rust threaded raw `(q, pi, mix)` with the
  table as an INDEPENDENT 4th param.
  - **Step 1 — the canonical `C`.** There were TWO notions of the block count: the STRUCTURE flags
    (`run.rs`: `(has_gamma ? gamma_k : 1) + has_invariable`, a config-time constant sizing the
    gaps-as-missing obs-table) and what the PEEL does. **The peel's is canonical**, now spelled
    `MixtureCfg::peel_blocks()` (`1` where `is_trivial()` routes to the single-class peel, `block_count()`
    else — `== PeelSpec::blocks.len()`): it is the dimension the CLV is allocated at, it is TS's choice, and
    it is the ONLY notion that can be single, since the structure flags are blind to the RASER/site_nu
    COMPOUND axis (which widens `aug` to m·A with no rate mixture at all). The flag expression is demoted to
    a prediction of it and DELETED; the table is DERIVED at `peel_blocks()` (`ObsTable::rederive_blocks` at
    `EngineState::new` + a `resync_obs_tables()` hook on `recompute_cur_ll`, the "substitution state
    changed, re-score" chokepoint). The one config where the two disagreed is a `+I` chain's
    pre-`sampleInitial` window (`p_inv` still the `0.0` placeholder ⇒ peel C=1 while the flags claim 2 ⇒ that
    transient peel wrote m·A states past a base-A CLV slice). ⛔ **Why re-deriving and NOT seeding the
    placeholder / making the invariant block structural:** either of those flips `is_trivial()` at
    construction time, and `is_trivial()` is load-bearing for the `OWNER_CAPS needs_trivial_mix` + the
    `sliceBranch` asserts in `EngineState::new` ⇒ could turn a currently-constructing config into a panic.
    Re-deriving moves exactly ONE value, the window's `cur_ll`, which both the `p_inv` draw and the
    `resume_sub_mix` restore unconditionally replace.
  - **`ObsTable` now carries a PRIVATE `aug` + `src: ObsSource`** (`Legacy` / `Iupac{base_alph}` /
    `Compound{m,a}` / `Supplied`; pure data, no closures), settable only by a deriving ctor
    (`legacy`/`iupac`/`iupac_blocks`/`compound`/`supplied`) ⇒ `max(flat) < aug` is a THEOREM of
    construction. `build_felsenstein_params_spec`'s guard is therefore plain EQUALITY in BOTH directions,
    replacing the modulo/≥ pair that had to leave the "table wider than the spec" direction (the one that
    reached the kernel) open. ★ **PLAN CORRECTION:** the missing piece was NOT `base_alph` — only 1 of the 4
    families is a function of it, so no single "derive the CSR from base_alph" ctor exists; what IS derivable
    one level up is `aug`. `Supplied` (the wasm boundary) declares `aug = 0`: TS is the deriving authority
    there, and one host CSR may legitimately serve peels at SEVERAL `aug`s, so a declared `aug` would be a
    FALSE invariant.
  - **Step 2 — `SubSpace{q,pi,mix,table(private)}` + the `TargetSpace`/`ProposalSpace` role newtypes +
    `PeelSpaces`** (Cluster D's `PeelTables` folded in and deleted). `prune_graft_align_forward` LOSES its
    `q`/`pi`/`scorer_q`/`scorer_pi`/`mix` params (rebound from `spaces` at the top of the body ⇒ byte-identical);
    `MoveCtx.tables` → `MoveCtx.spaces`, assembled at the one site in `run_move`. `candidate_logits_for_host` /
    `propose_attachment_point_likelihood` / `attach_log_hr_likelihood` / `score_dated_edge_exact` take a
    `ProposalSpace`; `CarriedClvScorer::new` takes a role-agnostic `SubSpace` (callers unwrap the role out loud).
  - **★ 3 crossings became compile errors** (verified adversarially by re-introducing them): `batch_reattach_move`'s
    `candidate_logits_for_host` and `time_valid_slide_move`'s 2 `score_dated_edge_exact` calls all passed
    `scorer_q/scorer_pi` with `tables.target()`. ★ **CORRECTION to Cluster D:** BOTH of its measured panics were
    THIS crossing, at the 2 sites that still took a loose `&ObsTable` — the arithmetic proves it
    (`len 20 index 20` = a `block_a = scorer_pi.len() = 20` scorer lit at state 20 by the m·A table;
    `len 140 index 140` = `6·20 + 20`, the last of 7 nodes' 20-wide CLV slices, **NOT** m·A at 7 classes).
  - **★ `--sample-raser × batchReattach` REFUSAL LIFTED** — byte-identical to TS across 9 NON-VACUOUS configs
    (protein-6 + DNA-4 × seeds 3/7/42 × realign / `--bmtr-no-realign` / subsampled `--bmtr-candidates 2` /
    `--bmtr-external uniform` × m = 2/3/7; 1-5 accepts of 6-9 proposals, 1-5 topology changes).
    Gate `native-cli-raser-bmtr.test.ts` asserts proposed>1 ∧ accepted>0 ∧ topo-Δ>0, so the vacuity trap is
    excluded. `--sample-raser × Mode-2 dated topology` stayed refused on a surviving ONE-ULP
    derived-branch-length difference — **★ CORRECTED + LIFTED in Phase 2 below: that residual was NOT
    RASER's**, it reproduces with no owner at all.
  - **★ PLAN CORRECTION #2 — `SubSpace::new` deliberately does NOT check its pairing.** The design had it
    assert `table.aug == mix.peel_blocks()·pi.len()`, making disagreement unrepresentable. That does NOT hold
    at the `MoveCtx` level: for a per-column substitution OWNER the ctx's `q`/`pi` are not the generator the
    target peel uses (the owner's `SubFactor` builds its own per-class generators).
    `--sample-raser-persite` is the counterexample — a `site_nu` chain gets the m·A compound obs-table
    (`aug = 16` on DNA) while `q`/`pi` stay BASE (4), since `site_nu` is absent from the `q_res`/`pi_res`
    owner list; asserting there turned all 6 `native-cli-raser-persite` byte-identity cases into exit-101.
    So: the TYPE makes the pairing inseparable + non-interchangeable (what closes the crossing), and the
    CHECK lives at `build_felsenstein_params_spec`, the one chokepoint holding the real `PeelSpec`.
  - Gates: 4 new `b3_obs_coherence_tests` (aug bounds every derived CSR; re-deriving reproduces the demoted
    structure-flag build BYTE-FOR-BYTE and is idempotent ⇒ no steady-state alloc; `peel_blocks()` == the
    `PeelSpec` block count over +Γ/+I/+I+Γ; the compound-table-into-a-base-A-peel crossing is a LOCATED
    failure naming both dims). Steps 3-5 shipped in Phase 2, next.
- **★ B3 Phase 2 — steps 3-5: the proposal space can be a PROFILE MIXTURE; `--sample-cmixture` × align/
  topology WIDENED; and a LIVE dated branch-length-derive defect found + fixed (2026-10-27).**
  - **Step 3 — `SubSpace` gains `profile: Option<ProfileMix>` + ONE canonical `peel_spec()`.** The other
    half of the C-mixture blocker: a `SubSpace` could describe only ONE A×A generator under a rate mixture,
    because **`MixtureCfg` is strictly a RATE mixture — one shared π, rate-scaled classes**. A PROFILE
    mixture is C per-class `(Q_c, π^(c))`, and per-class π existed ONLY behind `PeelSpec::profile_mixture` /
    `PeelBlock::OwnQ`, which the align/topology PROPOSAL could not reach. TS has no such split: a FOLDED
    C-mixture IS `params.sub` as a blocky per-class matrix (`factorComposition: 'folded-exclusive'`), so
    TS's realign emission, its triad/SampleMidpoint emission AND its carried-CLV attach peel all see
    per-class generators. `SubSpace::peel_spec()` is now the SOLE `(q,pi,mix,profile) → PeelSpec`
    derivation — nine call sites had each re-decided it with their own `if mix.is_trivial() { single } else
    { mixture }` ladder. `ProfileMix` is pure data (all borrows ⇒ `SubSpace` stays `Copy`, `MoveCtx` stays
    an all-`Copy` bundle). ⛔ **The wire recipe is MEASURED**: RAW per-class `class_q` (via `class_qs()`,
    which returns the loaded raw Q when present and otherwise rebuilds `build_gtr_q(ρ,π^(c))` exactly as TS
    does per tier — the round-trip on a LOADED lg-c10 is **3.7e-7** off, not a ULP) + the RAW slot
    `weights` (NOT a renormalised `class_weight(c)`).
  - **TWO duplicate per-block generator builders DELETED**, both structurally incapable of a per-class
    generator (they knew only `Invariant`/`Scaled`): `align/kernels.rs block_log_exp_at` and
    `carried_clv.rs scaled_rev`. The one mechanism is `PeelSpec::block_rev` (+ a `block_log_exp_flat`
    evaluator spelling the `None` ⇒ identity convention once) ⇒ the align PROPOSAL emission and the TARGET
    peel build each block the SAME way by construction. Every proposal-side entry point takes a space:
    `build_smide_emission_tables`, `log_history_root_pswm`, `build_scorer_revs`,
    `midpoint_seqm_edge_peel`, `align_nodes`, `log_align_nodes_prob`, `split_and_align`,
    `log_split_and_align_prob`, `align_branch_core`, `align_subtree_rewind_splits`,
    `CarriedClvScorer::new`.
  - **Step 4 — `MoveCtx.scorer_q`/`scorer_pi` are GONE.** They held the base-vs-current PROPOSAL selection
    under a name that said "the `-m` base", and that lie is exactly how `605c761e`'s bug happened. One
    spelling now: `spaces.proposal()`.
  - **Step 5 — the WEIGHT side had the IDENTICAL defect**, so `history_weight_target`,
    `prune_graft_forward`, `log_lh_prime` and `make_peeled_log_sub` take the `TargetSpace` and peel via a
    new `log_sub_history_space`. Without this the reattach/SPR/nni WEIGHT peeled the BASE matrix while TS's
    weight is the full folded blocky `params.sub`.
  - ⛔ **The INTENTIONAL duality is preserved and now NAMED**: the mixdom / summed-out / CAT / branch-site
    align arms score the DECOUPLED BASE, which IS the target space's generator, via
    `ProposalSpace::decoupled_base(TargetSpace)` — the only other way to mint a proposal space, so the
    crossing stays a compile error everywhere else and each exception is greppable.
  - **★ `--sample-cmixture` × align/topology WIDENED** (the approved widening). TS has NO disable block
    for cmixture, so TS runs alignSubtree/alignBranch/alignNode at 5/3/3 and reattachMtm at 4 BY DEFAULT
    while the native listed `sample_cmixture` in BOTH `fixed_topology` and `fixed_alignment` and zeroed all
    four — the documented default invocation ran a silently NARROWED sampler on one tier. Now
    **byte-identical to the TS CLI across 29 non-vacuous configs** (C10 × seeds 3/7/11/42/99 × 40/80/150
    iters, C20, DNA, exch block-Gibbs, BMTR, the non-default movers, bl-prior, `--sample-indel`) PLUS
    per-move isolation — and the three moves that USED to diverge (alignNode, alignSubtree, reattachMtm)
    are among them. Gate `native-cli-cmixture-moves.test.ts`; `native-cli-default-weights-parity`'s
    cmixture row re-baselined `known-divergence` → `parity`.
  - **★ A LIVE faithfulness defect in an ALREADY-SHIPPED config, found by chasing the dated canary.**
    `time_valid_slide_move`'s accept arm re-derived EVERY branch length (`B = ρ·(t_p−t_n)`); **TS
    re-derives NONE in Mode-2** — its dated reattach returns `proposedExtra: star.extra` + `hPrime` and the
    runner's `tree.branchLengths` mirror refresh is gated to `treeMode === 'mode1'`; only the time-tree
    TERM-OPS re-derive, which `with_mode2_bl_proposal` already mirrors exactly. An ALIGN move in Mode-2
    rewrites the edges it re-splits as `(l_a + l_b) − l_a`, a few ULP off the exact product; TS keeps that,
    and the blanket re-derive silently "repaired" it. Symptom: a **TRANSIENT** ~1-ULP difference in ONE
    leaf's output branch length that HEALS at the next Mode-2 term-op accept — bisected to the iteration
    (seed 11, `--weight-timevalid-slide-mtm 1`: the dated MTM accepts at 150 ⇒ divergence; alignNode at 151
    ⇒ still divergent; upDown accepts at 152 ⇒ gone). It needs dated-topology accepts AND realign traffic
    together. `native-cli-timevalid-slide.test.ts` passed only because 80 iterations falls outside a
    window. Gate `native-cli-dated-bl-derive.test.ts` pins the bisected window edges and forces both
    ingredients.
  - **★ PLAN CORRECTION — the dated residual was NOT RASER's**, and that was the SOLE stated reason
    `--sample-raser × --time-tree` stayed refused. It reproduces on a PLAIN `--time-tree` chain with no
    owner (seed 11 @150 iters, seed 42 @240). With the engine fixed, `--sample-raser × --time-tree` is
    byte-identical over **45+ non-vacuous configs** (DNA-4/protein-6/protein-8 × 11 seeds × dated weights
    1/2/4 × m=2/4/7 × single-try/MTM/both × contemporaneous/`--dates` × uniform/likelihood attach ×
    200/300/600 iters; the dated MTM fires 39-246 times with 15-118 accepts and 2-67 topology changes), so
    the refusal is **LIFTED** and the `raser` row refuses NOTHING (`TopoSet::ALL`).
    `native-cli-owner-caps`'s refusal pin became a runs-clean pin.
  - **★ A SEPARATE pre-existing defect CLASS found while reviewing the step-5 diff: `--summed-out-msa` ×
    a substitution owner.** `summed-out` installs a substitution factor OVERRIDE but declares
    `owns_substitution: false` (`OWNER_CAPS`; TS likewise leaves `ownsSubstitution` UNSET — the
    `owner_caps_match_plugin_registry` guard exempts it), so the substitution-owner mutual-exclusion census
    does NOT separate it from a real substitution owner and BOTH claim the factor. MEASURED (all
    pre-existing, none caused by this batch): **`--summed-out-msa --sample-cmixture` native ≠ TS** (before
    AND after step 5 — step 5 MOVED it, from one wrong answer to another, because the summed-out realign
    arm's DECOUPLED BASE is the target space's generator) ⇒ now **REFUSED BY NAME**, since a composition
    measured as wrong must not stay silently wrong; **`--summed-out-msa --gtr` native ≠ TS** (UNCHANGED by
    step 5); **`--summed-out-msa --gamma 4` PANICS natively** (exit 101, `state.rs`) while TS exits 0 —
    exactly the "whether `--summed-out-msa --gamma` should refuse is an OPEN question" Cluster H flagged;
    and **`-m lg.json --summed-out-msa` CRASHES the TS tier**. The last three are DEFERRED-BY-NAME: whether
    `summed-out` should declare `ownsSubstitution` is a TS-side modelling decision, not this batch's call.
  - **Lesson:** a "known residual" attributed to an owner must be RE-MEASURED WITHOUT that owner before it
    is recorded as the owner's blocker. BOTH refusals this batch lifted were held by defects that had
    nothing to do with the owner named in the refusal message — one was the obs-table crossing at two
    unconverted call sites, the other a general dated bl-derive bug.
  - Byte-neutrality MEASURED not argued: the refactor binary vs the pre-refactor binary across **28 + 31
    native configs, all BYTE-IDENTICAL** in `-o`/stdout/stderr; plus 4 new cargo tests that make the claim
    a THEOREM — the unified per-block emission loop reproduces the former single-class branch and the
    former rate-mixture branch `to_bits()`-exactly (including a forced zero-π entry, the one input where
    the dropped explicit guard could have mattered).
- **Cluster C `PeelSpec`** — ONE `build_felsenstein_params_spec` keyed by
  `PeelBlock{Base,Scaled(s),Invariant,OwnQ{class}}` replaces the 3 near-identical builders (the 3 old names
  survive as thin wrappers ⇒ no call-site churn); the 2 byte-identical per-column loops
  (`log_sub_history_mixture` + `cmixture_log_sub_h`, a verbatim copy) collapse onto `peel_columns_sum`.
  ⛔ **`Base` is NOT `Scaled(1.0)`**: `Base` passes `Q`'s DIAGONAL AS LOADED, `Scaled(s)` RECOMPUTES it as
  `−Σ_{j≠i} s·Q_ij` ⇒ collapsing them is a re-baseline. `log_pi` stays PRODUCT-then-ln (`(1.0·p)` IS `p` in
  IEEE ⇒ bit-identical to the old `pi.map(ln)`). Also: `log_sub_history`'s `#[cfg(feature="gpu")]` offload is
  gated on `params.block_size == a`, which is TRUE for a mixture too (mixtures set `block_size=a`,
  `alphabet_size=C·a`) — safe only because it lives in the single-class FUNCTION, so the loop extraction left
  it in place (its comment's "block_size = C·A for a mixture" claim is wrong; inert, `gpu` off by default).
- **Cluster F** `column_peel_inputs` — the uniform per-column peel PREFIX (present/column_nodes/
  leaf_residues/subtree_root) extracted at 11 of 16 sites. The plan's `fold_columns(…, f: fn)->f64` shape was
  NOT used: the sites don't share an accumulation (some `+=`, some `push`, `tkfdp.rs` does `p_smarg[ci]=v` AND
  `f_sub+=v` AND a coord key), so a `->f64` fold would RE-ASSOCIATE the sum. 4 sites deliberately left inline
  with reasons (cat interleaves leaf-obs votes; summed_out builds two residue vectors; carried_clv ×2 build an
  FxHashMap and never call `subtree_root`; one readouts site needs `present` downstream).
- **Byte-neutrality MEASURED, not argued** (pre-refactor binary via `git stash` vs post): 13 native runs
  BYTE-IDENTICAL — base, +Γ4, +I, +I+Γ4, GTR, GTR+Γ4, RASER, CAT, partition, summed-out, C-mixture,
  sliceBranch, BMTR — covering both trap surfaces.
- **Reported, not fixed: ~48 `ObsTable::default()` back-doors.** An EMPTY table makes `light_up` take the
  LEGACY `obs + c·bs` replication branch (no IUPAC expansion). Most are `*_from_data` wasm/value-gate twins,
  but **3 are in LIVE `pub(crate)` fns** (`tkfdp.rs` `tkfdp_sub_logl`, `tkfdp_reassign_sweep`,
  `pair_column_log_prob_partial`) which IGNORE the chain's actual table. Currently **LATENT, not live**:
  `cfg.gaps_as_missing` (`--electric-monk`) is the ONLY producer of a non-empty obs table and it refuses every
  owner incl. tkfdp. Becomes live the moment gaps-as-missing is allowed with an owner.
- ⚠ **A separate PRE-EXISTING shared defect found en route** (not a port gap): `--gtr` with a BLOCKY
  (profile-mixture) model fails on BOTH tiers — native panics `gtr_params_from_rate_matrix: non-positive
  exchangeability sum`, TS dies `RuntimeError: unreachable`. Neither produces a wrong answer; both just fail
  ugly. `--sample-tkfdp --gtr` with a PLAIN model is cleanly refused on both tiers (TS-identical message).

### Rust-port Phase 2 — INC-O1 (dedup) + INC-O2a–d (perf) + CLI fast-default flip SHIPPED (2026-10-22)
- Plan `doc/plans/rust-port-optimization-phase.md`; memory [[rust-port-phase2-inc-o0]]. The post-INC-O0 perf
  passes, each backstop-gated (the bit-neutral ones re-prove engine-logsub-parity 1012/1012 at **exactly
  0.00e+0**; the CLI flip re-proves every `native-cli-*.test.ts` byte-identity gate via `--reproducible`).
- **INC-O1** (bit-neutral dedup): (a) `119313ec`/`0de710fd` — the 5 `align_branch_move` variants
  (base/mixdom/summed-out/cat/branchsite) share an extracted `align_branch_core` (verbatim prefix +
  AlignNodes/reverse-density/install); + branch-wide typecheck/lint hygiene. (b) **item 6 `MoveCtx` SHIPPED
  (2026-10-22):** a single `struct MoveCtx<'a,'b>` (all-`Copy`: shared refs + `SubModel`/`CapCfg`/`GtrPriorArgs`/
  `Gy94PriorArgs`) bundles the ~16 run-constant config params (`q/pi/scorer_q/pi, λ/μ/r, bl_prior_rate,
  indel_h, sub, gtr, gy94, caps, attach_likelihood, table, prop_table, indel_factor, band_width,
  param_prior_const, beta_power, trait_ref`) that threaded through every move fn; built ONCE per `run_move`
  from the current resident state, passed `&ctx`, and **destructured back into the same-named locals at each
  fn top** so the body stays byte-identical. **16 of 17 move fns** converted (prune_graft/reattach_mtm/
  batch_reattach/nni/pga/slide_node/slice_branch/time_valid_slide + the 3 align mains + 4 owner-variants);
  `fbd_sa_toggle_move` stays on individual params by design — its arm sits PAST the `gtr.as_mut()` term-op
  arm, so threading the gtr-borrowing `ctx` there would over-extend the borrow (and it needs no gtr). The
  base-vs-current `prop_q/pi` selection is the ctx `scorer_q/pi` source; renames (`prop_q`↔`scorer_q`,
  `bl_rate`↔`bl_prior_rate`) handled at the per-fn destructure. 0.00e+0 by construction — full
  engine-logsub-parity backstop **1012/1012, every maxHRΔ=0.00e+0** + 155 cargo tests. All subsequent
  move/plugin additions now thread ONE param, not ~16.
- **INC-O2 perf (callgrind-guided — `updown_column_probspace_into`, the inside+outside up-down sweep, is
  ~80% of a likelihood-attach reattach move; op-counting was ~100× off ⇒ use callgrind):** **O2a** (`2d427f3e`)
  per-run cache of the reversible eigendecomposition (bit-identical; ~6-7% native). **O2b** (`a29bae8d`) hoist
  the base-history `logLHHistory` out of the reattach K-try loop (bit-identical; ~flat — the whole-tree peel
  is a small slice). **★ O2d (`0de94cab`) — the big BIT-NEUTRAL win: reattach EDGE-PEEL REUSE.**
  `midpoint_seqm_edge_peel`'s per-column `by_content` up-down sweep is invariant across a reattach direction's
  K tries (the forward-split varies only in the fraction u → cheap half-matrices; the reverse-density call is
  base-only), so it is built ONCE per direction and reused — an `Option<EdgePeelByContent>`
  (`FxHashMap<Vec<(Node,u8)>,(Vec<f64>,Vec<f64>)>`) build-on-first-use cache threaded fwd+rev through
  `midpoint_seqm_edge_peel`/`split_and_align`/`log_split_and_align_prob`/`prune_graft_align_forward`; the
  reattach + dated K-loops declare one cell pair per direction, EVERY other caller (align_node/subtree, pg/nni,
  BMTR per-candidate, test) passes a fresh `&mut None` ⇒ byte-identical (-t "(D3)" 18 + "BMTR" 33 + "§29" 147
  all maxHRΔ=0.00e+0). **reattach move 2.18×, mixed chain 1.76×, ALL TIERS** (Audit default unchanged ⇒
  wasm/browser/TS benefit too, not just `--fast`). **O2c** (`87b73226`/`c1d12bb3`) a `--fast`-ONLY
  `wide::f64x4` dual-accumulator contiguous-load dot for the residual up-down-sweep mat-vecs
  (`dot_fast_reassoc`, gated `!ExecMode::is_audit()`; Audit/wasm keep the scalar loop ⇒ bit-identical); stacks
  ~1.2-1.3× on the reattach move over the O2d baseline.
- **★ CLI fast-default flip (#154, 2026-10-22, Ian-directed):** the native binary now runs **FAST
  (ExecMode::Throughput) BY DEFAULT** — the reassociated/SIMD hot kernels; DB-correct + deterministic
  per-binary, but NOT cross-tier bit-identical (the GPU-tier posture). **`--reproducible` / `--ledger`** opts
  into the bit-identical, native⇔wasm-reproducible, ledger-auditable **Audit** path (`main.rs dispatch()`:
  `detgemm::set_reproducible(cli.reproducible)`; `--fast` is a deprecated parse-only no-op that errors ONLY if
  combined with `--reproducible`; **NO env var** — Ian rejected it). **The lib DEFAULT stays Audit** ⇒ wasm/TS
  + every non-CLI embedder are byte-identical exactly as before (only the `[[bin]]` flips — `main.rs` is the
  sole `set_reproducible` caller, and it is cli-feature-gated). Every `native-cli-*.test.ts` byte-identity gate
  now spawns the binary with **`--reproducible` prepended** (44 suites), so the ledger-audit tier is ALWAYS
  TESTED (Ian: "ledger mode always accessible + always tested, but a niche use case"). Gate: the full native-cli
  suite green byte-identical via `--reproducible` (e.g. the 400-state TKF-DP peel: `output==true
  maxLogLΔ=0.00e+0`).

### Rust-port §29 Mode-2 (dated time-tree) — FOUNDATION + Inc 2–19 (COMPLETE) SHIPPED, all bit-identical 0.00e+0 (2026-09-28)
- Plan/live tracker: `doc/plans/rust-port-mode2.md` (19-increment dependency-ordered); memory
  [[rust-port-mode2-foundation]]. The engine's dated time-tree: `EngineState.mode2` (node ages + per-edge
  clock rates + explicit root); `history.branch_length` DERIVED (`B_n=ρ_n·(t_p−t_n)`), re-derived per move;
  ONE `mode2_json` wasm arg (empty ⇒ Mode-1 byte-identical). Dated tree-prior/clock moves are TERM-OPS
  (codes 18–34); the dated TOPOLOGY moves are BUILTINS (MT 54 timeValidSlideMtm / 55 timeValidSlide).
- **Foundation** (33feedcc/02035287/0cb8c2f0): constant-Ne coalescent + Erlang neGibbs, strict + **UCLN** clock,
  nodeHeightSlide/timesScaling/rootHeightSlide/upDown/clockRateSlide/Swap.
- **Inc 2 tree-prior SEAM** (`TreePriorKind` dispatch, 19cd792a) + **3 Yule** (6308a5c0) + **4 growth-exp**
  (a7916dcc) + **5 growth-logistic** (042b559e) + **6 crBD** (c31f1d09) + **7 FBD r=1** (428c8c4e) + **8 tip-date
  uncertainty** (cd6e964c, first ADDITIVE term) + **9 calibration-naive / 10 Heled-Drummond** (monophyly-
  conditioned poly-DP marginal) + **11 BDSKY** (continuity-matched E-recursion) + the four hardest ODEs **12
  BDSIR / 13 PhyDyn / 14 EpiInf / 15 BDMM** (RK4, all first-run bit-identical) + **16 dated-topology
  timeValidSlide/-Mtm** (d5579670) + **17 dated constraint seam** (79b4e3b8: monophyly candidateFilter
  Extension I, applied symmetrically fwd+rev + a logProb indicator; non-vacuous) + **18 FBD sampled-ancestors**
  (1b8976ad: Gavryushkina r<1 density `fbd_log_density_sa` + the reversible-jump leaf↔SA toggle MT=56;
  r≥1 routes through Inc-7 byte-identically; the degree-2 observed-internal likelihood is bit-identical —
  `_diag_fbd_sa_engine_peel`; a TS-reference fix added `constraints.preserves:['derivedBranchLengths']` to
  the toggle so it passes runMCMC's Mode-2 validation). Gate `engine-logsub-parity`
  §29: each dated chain vs runMCMC over
  4/6/8-taxon × DNA/protein — **0 selection/accept mismatches, final ages/rates/branch-lengths/topology/MSA +
  sampled prior params BIT-IDENTICAL, maxHRΔ=0.00e+0**.
- **Inc 16 (dated topology)** = the DATED branch of reattach_mtm: prune degree-3 j → time-valid target edges →
  K age+rate tries (dated_wrapper: t_m + Box-Muller ρ_mn/ρ_mx) → MTM-select → reverse-reachability guard
  (ik∈rev_set); MT 54 (K=pendantTries, reach=slideReach) / 55 (K=1, reach=∞), guarded on m2.ucln; dated attach
  uses the EXACT `scoreCarriedEdgeSub` not the peel. **Two bit-critical bugs fixed:** (a) t_mn FP round-trip
  `(l_lm+l_mn)−l_lm≠l_mn` → `sample_midpoint_core(t_mn_override)` uses l_mn DIRECT (a ULP flips a triad
  traceback → rng desync); (b) phi_ln orientation — `sample_paths` stores anc→desc per the PRUNE root but
  `time_valid_edges` orients per the DATED root, so on a root-adjacent empty-ancestor edge phi_ln is
  transposed → reorient to l→n (no-op for reattach_mtm). Gate: 12 tests (MTM K=2/3, K=1, uniform + β=1,
  reach ∞/finite) × DNA-4(degree-2 empty-root)/protein-6/8, all 0.00e+0, non-vacuous.
- **Inc 19 MASCO structured coalescent** (COMPLETE) — the non-reversible-expm increment. `masco_log_density`
  (port of `mascotLogDensity`): per-lineage deme-prob `p` propagated through `exp(Gᵀ·dt)`; `ln(λ)` at each
  coalescence is the ONLY det-math transcendental (the expm interior is pure `+,−,*,/`). `TreePriorKind::Masco`
  + 4 dispatch arms + run_move arms **57 mascot.NeSlide / 58 mascot.migSlide** (`PositiveVectorSlide`, σ DIRECT,
  BOTH adapt at iter 99 clamp[1e-3,**10**]) + wire/state `mascot_*` + leaf-deme i64→usize from-wire. **The
  non-reversible-expm bit-match/perf tension (flagged to Ian) RESOLVED by his decision — "re-baseline TS to the
  analogous rust version of expm": authored ONE shared scaling-&-squaring Padé-13 (Higham 2005),
  `ts/timetree/expm.ts` (expmPade13) ⇄ `rust/src/numerics/matexp_pade.rs` (expm_pade13), same f64 op ORDER ⇒
  bit-identical by construction (NO transcendental inside; hex-validated 0.00e+0, `expm-pade-parity.test.ts`);
  `ts/phylogeo/mascot.ts` re-baselined off mathjs `math.expm`/transpose/multiply → the shared array routines
  (Ian: keep the two impls — the density is dual-implemented anyway; TS stays the WASM-independent reference).**
  Landmines respected: `extant` = order-preserving `Vec` (NOT FxHashSet — the #1 pairwise-penalty f64 canary);
  events ASCENDING node-id then STABLE sort; LEFT-point interval Ne; LU first-max (strict >); scaling by
  doubling. Removed the `n==1` `Math.exp`/`f64::exp` fast path (latent libm seam — the general Padé is 1×1-safe
  and yields EXACTLY [[1.0]] at a=0). Gate §29 (Mode-2 × MASCO): K=1 (Kingman/serial anchor) / K=2 asymmetric
  (transpose discriminator) / K=3 / skyline L=2 equidistant / skyline L=3 EXPLICIT non-equidistant CT × serial +
  contemporaneous × 4/6/8-taxon DNA/protein — **18 tests, maxHRΔ=0.00e+0, 0 sel/acc mismatch, final Ne/mig/
  ages/rates/branch-lengths bit-identical** (slides adapt at N=120>99; non-default prior rates 1.3/0.8).
  Adversarial-review-gated (14 findings; 1 real fix = the n==1 seam; rest test-completeness closed or
  deferred-by-name). DEFERRED-BY-NAME: `seir-phydyn.ts` expm re-baseline (sibling mathjs-expm site, unblocked
  by the shared Padé but out of Inc-19 scope).
- Tree-prior/topology slides do NOT adapt at burnIn=0 (guard isBurnIn) ⇒ gated at N=120 (>99) to confirm (EXCEPT
  BDMM migSlide + MASCO Ne/migSlide, iter-99 clamp[1e-3,10]); FBD serial-tip sum canonicalised (ascending node-id).
  Per-increment `-t "§29"` + batched full runs. **The dated time-tree family is COMPLETE in the engine.**
  (Mode-2 under `--replica` on the PARALLEL rung path — the TS worker-pool follow-up, NOT a Rust-engine item —
  SHIPPED as task #69; see the F3.6 section.)

### CLI/browser interface audit repairs (2026-09-27, #54)

UI/CLI findings 1–4, 8–14, 17–19 and 21–25 are repaired; the general sampled-ancestor alignment/rate
proposal in finding 5 remains deferred. The converter wires extracted BDMM types
and reports unsupported BDSIR/PhyDyn/custom datatype conversion. ⛔ **CORRECTED 2026-12-16 — that
sentence was TRUE OF THE REFERENCE AND FALSE OF THE RUST PORT until `1c4e8dea`.** ✔ MEASURED: on a
BDSIR or PhyDyn XML the native emitted ZERO unsupported entries against the reference's one, so a
converted epidemic analysis silently became whatever the fallback tree prior is; and `import` of a
BDMM XML exited 1 (`requiredOptionKeys` refusing the missing `--bdmm-deme-data`) where the reference
exited 0 with a runnable manifest — i.e. EVERY BDMM analysis was unconvertible. Both are fixed and
gated by three new corpus fixtures (`h-bdmm-multitype`, `i-bdsir-epi`, `j-phydyn-seir`). ⚠ They
survived because the corpus was BLIND BY FIXTURE: 0 of its 13 XMLs carried a bdmm/bdsir/phydyn spec,
so no gate could express the question. CLI iteration
counts and manifest shapes fail early; help/version select a non-probing backend
before the compute graph initializes. `doc/beast-compatibility-matrix.md` now
separates automatic conversion from manually available model capabilities.

EvolBrew validates the active input source, rejects all-empty observations, and
uses inline tip-date TSV/model JSON in the actual worker setup. Configuration is
locked during/after runs until Reset. The Assistant keeps key controls accessible,
reports storage failures truthfully, and disposes terminal workers. Hard stops
expose Reset when continuation is unavailable; optional viewer failures preserve
results/exports. Regression coverage spans CLI, Vitest and production Chromium /
WebKit runs (`cli-interface-sweep`, `interface-inputs`, `interface-sweep.spec`):
124 Vitest tests and 14 production-browser checks, including inline-date/path precedence.

### External-tester issue sweep (#38–#54) — FIXED (2026-09-26)
Krishna's (blizzard-labs) bug reports, all reproduced then fixed with regression tests:
- **Resume** (#39): `--resume` appends to the trace/samples files and **burn-in is seamless across a
  checkpoint** — the snapshot records burnIn/thinning (a resume under different values is refused), the
  adaptive ops' partial 100-iter windows, and (for `--auto-burn-in`) every thinned record, so the cut is
  computed over the combined trace. Straight N == N/2 + resume N/2, byte-identical files
  (`cli-resume-trace-continuity.test.ts`). The snapshot also restores Map/Set iteration order.
- **CLI safety**: path collisions refused before any sink opens (#45, `ts/cli/path-collisions.ts`);
  all-gap input refused (#54); taxon names with Newick metacharacters/whitespace refused (#49,
  `ts/io/taxon-names.ts`); `import` refuses unmappable BEAST dataTypes (#54); BEAST calendar /
  backward dates parsed via `parseSamplingDate` (#42).
- **Tools**: `init --newick` maps sequences to leaves by name (#38) and keeps ambiguity codes (#41);
  `score-msa` checks residue identity (#47); one shared alphabet detector `ts/alphabet-detect.ts`
  (IUPAC DNA no longer read as protein, #50); Electric Monk output restores the input gaps (#40).
- **Science/kernel**: `logGapProb` underflow → NaN H-R (#48, PR #61); branch-site-ω column cache crash
  after a column-changing realign (#43); `--samples` records `#=GF param.<slot>` per draw and
  `posterior-predictive` simulates from each draw's parameters (#46, `ts/postproc/sample-params.ts`).

### ⚠ The "EvolMoves mixes topology worse than BAli-Phy" claim is a FALSE ALARM — MEASURED, do NOT re-open (2026-09-24; its open item CLOSED 2026-12-10)
★★ **CLOSED BY DIRECT MEASUREMENT 2026-12-10, and the verdict is CONFIRMED rather than merely argued.**
The finding's own "open item" said the instrumented-fork MoveStats dump was *"not on this machine"*; ✔ it
IS (`~/baliphy/inst/bin/bali-phy`, `HEAD -> move-instrumentation` commit 3033caf), and that sentence was
the only thing keeping the question open.  BB12029, **600 s per sampler, LG08 on BOTH sides, idle box**:
**topology attempts 3943 (6.55/s) ours vs 64726 (107.9/s) theirs — 16.5× — while accepted change PER
ATTEMPT is 0.56 % ours vs 0.091 % theirs, i.e. ~6× in OUR favour**; net 22 vs 59 changes, RF/s 0.093 vs
0.330.  ⇒ **the entire per-second gap is ATTEMPT THROUGHPUT.**  ⛔ Mechanism 3 in its purest form:
stopping at *"59 topology changes against our 22"* yields a mixing-gap conclusion the decomposition
destroys.  ★ And **83 % of BAli-Phy's topology attempts are plain NNI** — its cheapest move — while our
bench mix sets `--weight-nni 0` and spends every attempt on the REALIGNING `nniAlign`, so part of the
16.5× is a weighting choice we control; re-running with `--weight-nni > 0` is the named next measurement.
⛔⛔ **CORRECTED 2026-12-11 — the 16.5× is NOT an engine-speed gap, and the TWO sentences above are the
part that is wrong.**  Ian asked whether this was measured *"with matched kernel weights … the same type of
prune-graft-reattach move with the same hyperparams concerning number of pendant branch lengths"*.  ✔ It was
NOT, on three axes; matched numbers in `doc/findings/baliphy-per-move-cost-decomposition-2026-12-11.md`.
**(a)** BAli-Phy's 2-way NNI calls `sample_A5_multi` — it **REALIGNS** over a 5-node neighbourhood — so the
"cheapest move" reading above is false and their NNI is comparable to our `nniAlign`.  **(b)** ✔ MEASURED in
isolation, our `reattachMtm` costs **33.3 ms/attempt at K=1+uniform against 312.5 ms at the DEFAULT
K=4+likelihood** — a **9.4× multiplier we impose on ourselves**, and at 25.7 % of the bench mix that is
~73 % of total wall clock.  Mechanism (`moves.rs:316`/`:391`): K=4 is **4 forward + 3 REVERSE realigns =
SEVEN** (Liu-Liang-Wong balance) at ~29.7 ms each, where BAli-Phy calls `sample_tri_multi` **ONCE** per SPR
attempt and serves its attachment scan from **cached per-branch CLVs** (`P.cache_likelihood_branches()`).
⇒ at matched hyperparameters the residual is **~2-6×, not 16×** — an ESTIMATE, since BAli-Phy exposes no
per-move timing.  ⚠ `k_star` confounds the K=1/K=4 pair IN OUR FAVOUR (K=4 gets `use_edge_peel` +
`use_fast_logsub`, K=1 does not), so 9.4× is a LOWER bound.  ⛔ And it is NOT yet an argument to lower K:
that needs **RFdist/sec**, not moves/sec ([[minimal-envelope-topology-mixing-loss]]) —
`scripts/aws/balibase/reattach-cost-benefit.sh` is written for it and UNRUN.
⚠ Two limits: our denominator counts no-op proposals where BAli-Phy's X2 is already `dist≥1`-filtered (so
6× is a LOWER bound, and closing it needs T4.2's deferred `topoChanges` counter), and the indel models
still differ (TKF92 fixed vs RS07 sampled).  ⛔ **A SEPARATE, independent result worth acting on: four
EvolMoves chains from the SAME warm start ended on FOUR DIFFERENT topologies (pairwise RF 4-12), seed 1
holding one topology for ~370 s with logL flat at ≈ −12810 — a flat logL that reads like convergence and
is not.**  Harness `scripts/aws/balibase/baliphy-bench.sh` (rewritten: it drove the retiring TS CLI
through a now-missing micromamba env and `--diagnostics-json`, which the native refuses) +
`scripts/aws/balibase/rf-per-sec.sh`.
- **Canonical:** `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`. Every time this is traced, EvolMoves
  and BAli-Phy turn out to run the **same algorithm** (Gibbs-∝-likelihood SPR, scored by the same full-tree
  substitution likelihood, alignment marginalized at accept) with **comparable per-attempt topology-change rates**.
  The only measured gap is **runtime per attempt**: BAli-Phy caches per-branch CLVs (≈8× RF per wall-second on
  globins) → `doc/proposals/incremental-subst-clv.md`, not a new move.
- It keeps resurfacing through five traps: (1) BAli-Phy's SPR `X0` ("22–30% accept") counts no-op/adjacent
  re-attachments and branch-length/alignment-only moves, and SPR (all) counts staying put — use the dist ≥ 1 bin
  of `SPR_stats`; (2) a BAli-Phy iteration is a full sweep, ours is a single move, so per-sample lag-RF and the F4.5
  "ESS per 1,000 iterations" are not comparable across tools; (3) a per-second gap misread as an acceptance gap;
  (4) June-2026 BB12029 "0%" figures repeated as current facts; (5) the guard memories were machine-local and old
  branches forked before the correction. Before claiming a gap, follow the comparison checklist in that file.

### Generic structured-coalescent import — corrected (2026-09-08)

The specific structured-coalescent mapping now precedes the generic coalescent substring match. Generic
and qualified `StructuredCoalescent` names select MASCO and wire the extracted deme TSV; missing demes
receive the existing unsupported diagnostic. Import/launch regressions and the complete importer corpus
pass: 92 tests in 4 suites. The complete fast suite and typecheck pass; two independent CLI audits
reproduced the baseline failure and verified structured imports, launches, and ordinary-coalescent compatibility.

### Calibrated manifest replay — corrected (2026-09-08)

CLI-written manifests record the calibrated weights file as an absolute path, like their primary inputs,
so `launch` can replay from another working directory. Effective class weights and explicit overrides are
preserved; only the serialized options copy is normalized. Regression coverage includes byte-identical
replay with and without an explicit topology-weight override (2 tests), plus 15 passing manifest,
calibration, and checkpoint tests. The complete fast suite and typecheck pass; two independent CLI
audits verified cross-directory replay, all four class-weight overrides, and unchanged original trajectories.

### BEAST fixed-alignment import advice and ingest — corrected (2026-09-08)

The import warning and BEAST reference docs now recommend `--electric-monk` (or `options.electricMonk:
true` before launch), enabling the existing fixed-column, gaps-as-missing, indel-off profile. Import
still defaults to joint alignment sampling. Fixed-mode ingest now connects leaf-only input columns
through every internal node, and re-reads original gap observations after tree-less BioNJ initialization.
`electric-monk-input.test.ts` compares production input assembly with an independent JC69 enumeration
of the original columns, covering supplied-tree Stockholm, tree-less Stockholm/FASTA, and the legacy alias.
The complete fast suite and typecheck pass. Two independent CLI audits confirm the reference likelihood,
gap/codon handling, and byte-identical default joint histories and traces.

### Move-weight calibration (`calibrate-weights`) — SHIPPED (2026-07-12)
- **The fixed (state-independent) move-class weighting is the productized winner** from the
  neural move-type study: a well-chosen adaptive-operator weighting matches the best learned
  policy. `ts/calibrate-weights.ts` + CLI `evolmoves calibrate-weights` tunes the **cross-class
  TOPOLOGY weight** (`C_topology` in `w_i = C_class·m_i`, the lever `--adapt-weights` leaves fixed)
  by **topology trace-ESS** (long-term mixing), NOT ESJD. Objective choice is principled: ESS is
  self-balancing (starving alignment tanks it ⇒ a real interior/plateau optimum), whereas ESJD can
  keep rising with churn. On protein fixtures topology up-weighting ~2×'s topo-ESS (20.5→43.1 over
  C_topology 1→4, plateau ~C≈3) — measurable only at adequate chain length (short pilots under-read
  it). Fixtures from a **reference MSA**
  (`--input`, BioNJ warm-start) or **model simulation** (`--simulate`, random tree →
  `SimulateHistory` → BioNJ warm-start). Frozen-topology chains score ESS 0 (a stuck grid point
  can't win). Emits a weights JSON (`--emit-weights`) loadable by `mcmc --weights`.
- **Data-driven default**: `run-analysis.ts:DEFAULT_CLASS_WEIGHT_TOPOLOGY` sets the default
  `--class-weight-topology`; `1` is byte-identical to the pre-calibration behaviour. Tests
  `calibrate-weights.test.ts`.
- **The F2.11 neural-kernel verdict is REOPENED** (`doc/findings/nn-movetype-kernel-2026-07-11.md`,
  roadmap F2.11 `~`): the move-type study measured topo-ESS at ~1000 iters (too short to resolve it)
  and trained on a short-window reward — both under-powered, as this calibration exposes (a plain fixed
  topology up-weight ~2×'s topo-ESS once chains are long enough). So the fixed baseline is stronger than
  the study indicated and the verdict doesn't settle the NN question. Resumed on `nn-kernel` as an
  **actor-critic targeting ESS directly** (a critic supplies the per-step credit a terminal-ESS reward
  lacks) + the never-tried **auxiliary-momentum moveState**. This calibrator is the fixed-policy
  productization of that thread.

### Task #36 — generic MSA tokenization + central gap config — SHIPPED (2026-07-11)
- **ONE generic fixed-width column tokenizer** `sequence.ts:tokenizeFixedWidth(row, N)` +
  `alphabetTokenWidth(alphabet)` (throws unless all tokens are the same length N): single-char = N=1,
  codon = N=3, any custom set = N=k. The `tolerantInput` codon special-case is DELETED — `build-run.ts`,
  `warm-init-input.ts` (`tokenizerFor`) and `codon.ts` (`tokenizeCodonRow` is now a 3-line delegate)
  all route through it. A token column mixing gap + non-gap chars (`'A-A'`) THROWS naming row+column;
  ragged final column throws (`/whole number/`); all-gap column = gap; `'***'`/`'*'` placeholder
  pass-through preserved.
- **ONE central gap config** `ts/gap-config.ts` (`DEFAULT_GAP_CHARS = {-,.,~}`; `setGapChars`/
  `resetGapChars`/`isGapChar`/`isGapToken`) is the single source of truth — every hardcoded
  `['-','.','~']` set / `=== '-'` gap test (iupac, build-run, warm-init, cli `encodeCodonWithGaps`,
  msa-score, model-finder) routes through it; `iupac.GAP_CHARS` re-exports the central default.
  BYTE-IDENTICAL: single-char keeps the default `Array.from` splitter (tokenizeRow undefined), codon
  ingest unchanged. Gate: `tokenize-gap-config.test.ts` (15). (NB: unrelated to the factor-registry
  "task #36" note below, which is options-in-descriptor — a numbering collision, not this work.)

### F4.6 checkpoint / resume CLI flags — SHIPPED (2026-07-10)
- **`--checkpoint <file>` / `--resume <file>` / `--snapshot-interval <n>`** on `evolmoves mcmc`
  (single-chain, free-branch-length). Exposes the EXISTING resumable-kernel machinery as CLI flags —
  NO new checkpoint format. `--checkpoint` writes a full resumable `MCMCSnapshot` (`ts/mcmc-runner.ts`)
  every `--snapshot-interval` iterations AND at the end of the run, through the injected
  `fsCheckpointStore` (the pre-existing pluggable `checkpointStore` seam — the CLI constructs it, so
  `run-analysis.ts` stays fs-free; the runner's lazy `require('./checkpoint-store')` is ESM-broken under
  tsx, so injection is mandatory not incidental). `--resume` reloads the snapshot and continues for
  `--iterations` MORE iterations (`numIterations = startIter + iterations`).
- **The snapshot now captures EVERYTHING for bit-identical continuation** — the MCMCSnapshot was
  extended (still the same serializers) with: the EXACT MT19937 stream position (`rngState`, `mtStateToHex`),
  every adapting move's `serializeState()` (`moveState`, keyed `${termName}.${op.name}`), and a
  run-identity fingerprint (`manifestHash`) — alongside the already-present cigartree `history` +
  `serializeExtra`'d owned slots. Resume threads them into the runner as `resumeRngState` /
  `resumeMoveState` / `resumeExtra` / `resumeIter` (the SAME trio the ledger epoch checkpoint,
  `ts/ledger/epoch.ts`, restores) ⇒ a FULL resumeExtra re-seeds no term ⇒ consumes no RNG ⇒
  bit-identical. `tree.*` mirror slots excluded (regenerated from `history.branchLength`).
- **★ The make-or-break gate**: `cli-checkpoint-resume.test.ts` — a straight run of N iterations is
  BYTE-IDENTICAL (final `-o` history Stockholm) to `N/2 --checkpoint` then `--resume` for N/2, for base
  TKF92 AND with `--gtr` (sampled params + an adapting Metropolis slide — proves both `extra` and
  `moveState` restore). Plus the clean-error contract: `--resume` on missing / corrupt / mismatched-run
  (different seed ⇒ fingerprint mismatch) checkpoints fails with a clear message + exit 1; refused with
  `--replica`/`--families` (single-chain only).
- **The run-identity fingerprint** = `manifestDigest` over the raw commander opts MINUS the per-invocation
  controls (checkpoint/resume paths, iteration count, output sinks, wall-clock), computed CLI-side and
  stamped into the snapshot; `--resume` refuses a checkpoint whose fingerprint differs.
- **Deferred (named, refused with a clear message):** resume under `--adapt-weights` (move-weight
  adaptation is iteration-index-dependent — the adapted weights are not yet restored),
  `--time-tree`/dated tree priors (Mode-2 state carry through the checkpoint), `--auto`/`--target-ess`
  (non-deterministic run length), `--replica`/`--families` (multi-chain).

### F4.6 checkpoint/resume BIT-IDENTICALITY — whole-class hardening (2026-07-14)
- **A move must depend ONLY on current-state CONTENT, never on how the state was BUILT.** Two bug
  mechanisms broke straight-vs-resume bit-identicality for the topology sampler (reattachMtm, now the
  default) and were eliminated as a CLASS ([[checkpoint-resume-safety-class]]):
  (1) **Set-ITERATION-ORDER.** Topology/alignment moves selected a candidate by `rng()`-indexing a list
  built in `history.tree` (a `Set`) INSERTION order — an artifact of the move history, not the content.
  The cigartree round-trip on resume rebuilds the same branches in a DIFFERENT Set order ⇒ the same RNG
  draw picked a different branch. FIX: enumerate in CANONICAL (sorted BranchKey/node int) order at EVERY
  rng-indexed selection — `enumerateAttachmentCandidates`/`proposeAttachmentPoint`/the distance- &
  likelihood-weighted attach `sample`/`enumerateNNIMoves` (incl. its `x=find(≠b)` neighbour scan)/
  `tryAlignNodeProposal` (internal + the {a,b,c} triple)/alignBranch/sliceBranch branch lists/the batched
  & dated reattach j,x,kids picks/`timeValidEdges` (timetree/topology.ts)/`indel-ordering.ts`/
  `multifamily-sharedtree.ts`. (mcmc.ts SampleSubtree/BranchSliding were ALREADY canonical — precedent.)
  Uniform-over-a-set is order-invariant in distribution ⇒ sorting only re-labels rng→candidate ⇒
  DB-preserving; re-baselined the attachment-proposal / branch-length-migration goldens + the
  deferred-reattach-batched fingerprint (invariant preserved, only the absolute trace shifted).
  (2) **RUN CONSTANT FROM THE INITIAL STATE.** reattachMtm's Exp pendant `rate` defaulted to
  `1/mean-INITIAL-branch-length`, baked at start-of-run; on resume `initialHistory` is the EVOLVED
  checkpoint ⇒ the rate drifted. FIX: a logNormal MULTIPLIER of the CURRENT pendant,
  `ℓ_mx = ℓ_jx·exp(σ·N(0,1))`, σ data-independent (`DEFAULT_PENDANT_SIGMA=1.0`, CLI `--pendant-sigma`,
  `MCMCConfig.pendantSigma`). Resume-stable (scale = restored current pendant; no baked constant) AND
  DB-correct per direction (the home weight uses the PROPOSED-state pendant as source; the multiplier's
  inversion symmetry leaves exactly the −log ℓ Jacobian). `PendantPolicy` is now `'inherited' | {sigma}`.
  **The LaTeX (`\secref{timingwrapper}`, main body) still specs the source-independent `q(ℓ_mx)`** — an
  amendment is PROPOSED (`doc/proposals/pendant-multiplier-proposal-latex-amendment.md`), awaiting approval.
- **Guards**: `mcmc-resume-invariance.test.ts` (straight==resume, in-memory store, DEFAULT config, EVERY
  move — fails if either mechanism returns) + `pendant-multiplier-proposal.test.ts` (density normalises,
  inversion=Jacobian, Gamma-recovery DB). Validated: reattach DB gate no flux violation, exact 'inherited'
  reduction, Mode-2 dated reattach reconstruction-invariant. **Also** disabled the MCP-server typecheck
  false alarm (`tsconfig.typecheck.json` excludes `ts/mcp` — optional `@modelcontextprotocol/sdk` dev-dep,
  not used in regular operation). NB Mode-2 single-chain checkpoint/resume stays DEFERRED (tree.* slots
  excluded from the snapshot).

### F4.6 trace-dashboard HTML (task #26) — SHIPPED (2026-07-11)
- **`--trace-dashboard <file.html>`** on `evolmoves mcmc`: emits ONE self-contained standalone HTML file
  (inline CSS/JS + the trace embedded as a JSON blob; NO external CDN/network — matches the reproducibility
  posture; opens offline). Renders the run's trace: per-iteration logL + logPosterior with the auto-burn-in
  cut marked, ESS (logL/alignment/topology) + Vats-Knudson R-hat tiles (via `traceStopESS`), per-parameter
  trace + running-mean plots for every sampled scalar (the generic `RealArray`-slot extractor — indel rates,
  GTR exch/freqs, ω, +Γ α, tree-prior params; structural `RealMap`/`StringMap` slots skipped; wide arrays
  capped), and per-move + per-term-operator acceptance-rate bars. Charts are drawn with vanilla `<canvas>`
  (NO charting dependency).
- **Browser-safe renderer** `ts/trace-dashboard.ts` (`renderTraceDashboardHTML(data)` + `extractScalarParamSeries`
  + `TraceDashboardData`) — imports NO node builtins, so the web results view can reuse it. The CLI
  (`ts/cli/evolmoves.ts`) assembles `TraceDashboardData` from the returned `MCMCResult` + `abCut`.
- **DB-neutral**: a post-run READOUT. Per-parameter traces need `MCMCConfig.recordSampledExtras`, GATED on the
  flag in `run-analysis.ts` (pure additive storage ⇒ kernel byte-identical when off). For `--replica`, `result`
  is the cold (T=1) rung, so the dashboard summarises it (flagged as such; per-param panels appear only where
  `sampledExtras` was recorded — single-chain).
- Gates: `trace-dashboard.test.ts` (self-contained HTML, no `src=`/`href=`/`http(s)://`, data blob round-trips
  the series, burn-in marker, `</script>` break-out escaped, empty-inputs safe; `extractScalarParamSeries`
  fan-out + caps + skip-structural-slots) + `cli-trace-dashboard.test.ts` (e2e: file written + self-contained,
  `--sample-indel` param traces captured, absent-flag writes nothing). NO LaTeX (post-run tooling).

### F2.6 within-locus partitions — UNLINKED per-category GTR SHIPPED (2026-07-10, spec-first)
- **The named deferred extension of the shipped `--partition` relative-rate v1**: `--partition-model
  unlinked-gtr` gives each user-supplied category k its OWN reversible GTR generator `Q_k =
  buildGtrRateMatrix(ρ_k, π_k)` (own exchangeabilities + frequencies, unit-rate normalised) ON TOP OF
  the per-category relative rate — a strict superset. Per-column Felsenstein dispatches column c to
  `Q_{κ(c)}` scaled by `r_{κ(c)}` (`partitionedUnlinkedLogSub`, `ts/substmodels/partition-rate.ts`).
  ρ_k / π_k sampled INDEPENDENTLY per category by a shared `PerCategorySimplexSlideOperator`
  (Dirichlet-RW MH, one move for freqs `partition.freqSlide` + one for exch `partition.exchSlide`,
  each picks a category uniformly — the cat.profileSlide / CAT-GTR shared-ρ pattern). New slots
  `partition.freqs` / `partition.exch` (packed `[K,L,…]`); seeded at the base model's GTR decomposition
  (`gtrParamsFromRateMatrix`) so init ≈ base. Owns the substitution factor (already registered). FIXED
  alignment. LaTeX `\secref{partitionunlinked}` (`\eqref{eq:partitionunlinkedlik}`, substitution appendix).
- **Reductions**: `--partition-model linked-rate` (default) is BIT-IDENTICAL to v1 (only `partition.rateSlide`,
  no freq/exch slots — Object.is-pinned); unlinked with ALL categories sharing identical GTR + q=p is
  machine-precision equal to a single shared-GTR `computeLogSub` (<1e-10). Both in `partition-rate.test.ts`.
- **DB gate** `_stat_db_partition_unlinked`: Part 1 — a BINARY-alphabet freqSlide grid-vs-MCMC (each
  category's π_0 is one free scalar ⇒ independent 1-D marginals; the real operator vs the exact target,
  both categories' mean/quartiles/spread match); Part 2 — a DNA freq+exch recovery (transition-biased vs
  transversion-biased categories recover the right per-category exchangeability). SMOKE-tunable
  (`PARTITION_UNLINKED_DB_ITERS`). **Deferred (named):** per-category +Γ shape α_k.

### F2.7 ModelFinder-style model-selection sweep — SHIPPED (2026-07-10)
- **A selection UTILITY (not a sampler)**: `evolmoves model-finder <msa> [--ic aic|aicc|bic]`
  (`ts/model-finder.ts`, pure/browser-safe) fits a menu of substitution models × rate schemes on
  ONE shared **BioNJ guide tree** (`bionjHistoryFromAlignedMSA`) and ranks by information criterion
  (à la IQ-TREE ModelFinder / jModelTest). Menu: nucleotide **JC69/K80/HKY85/GTR**
  (`buildNucleotideRateMatrix`/`buildGtrRateMatrix`) + protein **LG/WAG/JTT/Dayhoff**
  (`buildBuiltInMatrix`), each × **{base, +G, +I, +I+G}**. Fitted logL MAXIMISED over the free
  continuous params (κ, 5 GTR exchangeabilities, +Γ shape α [Yang median-method `yangGammaRates`],
  +I p_inv, plus a nuisance tree-length scale) by **coordinate-wise golden-section** search;
  per-column mixture likelihood is `logSumExp` over the discretised-Γ categories + an explicit
  invariable-site class (precomputed constant-column table). NO LaTeX (tooling).
- **IC**: `AIC=2k−2lnL`, `AICc=AIC+2k(k+1)/(n−k−1)` (→AIC if n−k−1≤0), `BIC=k·ln(n)−2lnL`; n = #sites.
  **k** counts subst params + empirical-π (+F: HKY 3, GTR 3; JC/K80/protein 0) + scheme (+G 1, +I 1);
  branch lengths + the tree-scale are CONSTANT across candidates ⇒ omitted (ranking-invariant).
  Alphabet auto-detected (nucleotide vs amino-acid) or forced via `--seq-type`.
- CLI prints a ranked table + winner (or `--tsv`); `--emit-model <file>` writes a winner JSON hint;
  `--models`/`--schemes`/`--gamma-categories` restrict the sweep. **DB-neutral** (a fixed-alignment
  fitter, touches no MCMC kernel). Tests: `model-finder.test.ts` (IC arithmetic pins + alphabet
  detection + recovery: on κ=6 synthetic DNA a ts/tv-aware model beats JC69, κ recovered ≈6; +G/+I
  param-count) + `cli-model-finder.test.ts` (e2e: table/winner/tsv/emit-model + clean refusals).
- **PER-PARTITION selection SHIPPED (2026-07-10, unblocked by F2.6).** `evolmoves model-finder <msa>
  --partition <spec>` reuses F2.6's `parsePartition` (`codon` or explicit 1-based ranges): each
  partition category's columns are selected out of ONE shared BioNJ guide tree + guide MSA and the FULL
  menu is fit + ranked INDEPENDENTLY on that category (à la IQ-TREE — per-partition model selection on a
  SHARED tree). `modelFinderPartitioned`/`renderPartitionedModelFinder`/`partitionedWinnerModelHint`
  (`ts/model-finder.ts`): the single-partition `modelFinder` + the per-partition path SHARE `prepareSweep`
  + `runSweep`, and each guide-MSA column maps back to its input column via any leaf residue's
  `colAssignments` (`msaColInputColumn` — homologous leaves share the column) ⇒ category subsets preserve
  order. Combined score = Σ per-partition best IC (k = Σ per-partition params). CLI prints a per-partition
  ranked table + winner + combined line (or `--tsv` with a leading partition column); `--emit-model` writes
  a `partitions[]` array of winner hints + a `combined` block. **Reduction:** a single partition covering
  the whole alignment reproduces `modelFinder` BIT-FOR-BIT (same guide, same `msaCols` order —
  `toBe`-pinned). Recovery: a two-block MSA (κ=1 vs κ=8) picks JC69 for the neutral block, K80 (κ>2) for
  the ts/tv-heavy one. Tests in `model-finder.test.ts` (reduction bit-check + codon/range column-assignment
  + per-partition recovery) + `cli-model-finder.test.ts` (`--partition` table/tsv/emit-model e2e).
- **Deferred (named):** per-partition GUIDE TREE (v1 shares one BioNJ tree — the IQ-TREE default) +
  per-partition empirical base FREQUENCIES (v1 shares whole-alignment π, like the tree); ML-optimised
  (vs empirical) base frequencies; a proper Nelder-Mead for the GTR 5-D fit (coordinate-golden is adequate
  but slow on the full menu — restrict `--models`/`--schemes` for speed).
### F1.7 Electric Monk Mode (fixed-alignment profile) — PLUGIN RE-ARCHITECTURE SHIPPED (2026-07-10, task #35, no new LaTeX)
- **`--electric-monk`** (Douglas Adams' Electric Monk believes things so you don't have to — here it
  believes the input alignment so the sampler doesn't co-sample it; formerly `--beast-mode`, kept as a
  documented back-compat ALIAS). A fixed-alignment, gaps-as-missing-data, indel-OFF profile — pure
  Felsenstein substitution over the fixed columns — now built from FOUR composable declarative pieces,
  REPLACING the old three ad-hoc core seams (`TargetConfig.indelOff` is GONE):
  (1) **Indel → constant**: an `ownsIndel` `FactorPluginDescriptor` `electric-monk` (`ts/factor-registry.ts`);
  `electricMonkIndelTarget()` (`ts/substmodels/electric-monk.ts`) is a `factorOverrideTerm` registering an
  `indel-pairhmm` override returning CONSTANT `logIndel=0` — flows through the SAME override branch in
  `makeTargetLogLikelihood`/`makeTKFLogLikelihoodComponents` (`ts/mcmc.ts`) that MixFrag uses, so the
  per-branch `TKF92JointPairHMM`+gap block is never BUILT, and the re-aligning moves are disabled, so no
  O(L²) pairwise Forward DP runs per iteration (the perf win — **measured ≈3.2× faster/iter**: 102 vs 327
  ms/iter, startup-amortised, on globins 10×159 protein @ n=3000). The win is a COMPLEXITY-CLASS win, NOT
  a length-inflation effect: the monk pays only the O(L) column-wise Felsenstein per iteration, whereas the
  joint sampler's re-aligning moves run an O(L²) pairwise Forward DP ⇒ the per-iter RATIO grows ~O(L) with
  sequence length (≈3.2× at L=159, widening at larger L). The sampled internal lengths stay data-constrained
  near the posterior mean — the `maxInternalSeqLenRatio=2` cap is a long-tail safety valve, not where the
  chain sits. (A naive small-n wall-clock is startup-dominated and shows no gap.) As an `ownsIndel` owner it is
  AUTO mutually-exclusive with `--mixfrag`/`--summed-out-msa`/MixDom via `checkFactorExclusivity` +
  `validateComposition` (the 'indel-factor' group), and `--sample-indel` is refused (the indel model is off
  ⇒ no rates to sample); COMPOSES with any substitution owner (GTR/CAT/+Γ/+I/codon — verified).
  (2) **Gap-wildcard alphabet**: declarative `PluginDescriptor.ingestGapsAsMissing?` (`ts/plugin-registry.ts`),
  consumed by `ingestGapsAsMissingActive(opts)` in `ts/evolbrew/build-run.ts` (`decodeResidue(...,gapsAsMissing)`
  — the EXISTING IUPAC `extendedObservedAlphabet` wildcard path).
  (3) **Rectangular-alignment precondition**: `assertRectangularFixedAlignment` at ingest (all rows incl. gaps
  equal length; `validateComposition` is a config-time gate with no alignment data, so this DATA precondition
  is enforced at ingest with a clear error).
  (4) **Disable realigning moves**: declarative `PluginDescriptor.disablesMoves?` (the `requiresBinaryTree`
  pattern), applied generically in `ts/run-analysis.ts`, = the effect-derived `ELECTRIC_MONK_DISABLED_MOVES`
  (`ts/mcmc-runner.ts` = `ALIGNMENT_MOVES` ∪ `REALIGNING_TOPOLOGY_MOVES` ∪ `sliceBranch`) — zeroes every
  RE-aligning move but KEEPS the non-realigning topology (`pruneGraft`/`nni`/`slideNode`/`timeValidSlide` —
  a BEAST-style run searches topology) + branch-length + substitution-parameter moves.
- **Naming**: `--electric-monk` (primary, opts key `electricMonk`) / `--beast-mode` (alias, key `beastMode`);
  `normalizeElectricMonkAlias(opts)` sets `electricMonk ||= beastMode` early on every path so old manifests
  carrying `beastMode:true` and the descriptor's `flagKey` both resolve. Term-codec spec `electricMonk`.
- **★ The make-or-break gate**: `electric-monk-felsenstein.test.ts` — a `--electric-monk` target likelihood
  equals an INDEPENDENT pure-Felsenstein `computeLogSub` over the fixed alignment **bit-exactly** (`Object.is`,
  via the plugin's override config), zero indel contribution (`L_off = L_full − logIndel` to 12 dp);
  gaps-as-missing yields a rectangular history + leaves the substitution likelihood unchanged (wildcard =
  summed out); default-off (`{}`) byte-identical to base TKF92. Plus `electric-monk-moves.test.ts` (the
  descriptor `disablesMoves` === `ELECTRIC_MONK_DISABLED_MOVES` membership pin + the run-analysis zeroing +
  the constant-0 override term) + `_stat_db_electric_monk_topology.test.ts` (tree-sampler DB via
  `priorTerms:[electricMonkIndelTarget()]`).
- **No new LaTeX** (the missing-data / Felsenstein math is already specced). **Deferred (named):** Phase 2
  incremental dirty-node CLV cache in `felsenstein.ts` (the real BEAST-parity speed lever — a SEPARATE
  follow-up, NOT built here). **Tree-less gaps-as-missing ingest shipped 2026-09-08**, along with internal
  column connectivity for leaf-only input with a tree; both paths have independent JC69 reference tests.
  Design: `doc/proposals/beast-fast-mode.md`.

### F3.6 BEAST compatibility — `evolmoves import` CLI + S3 corpus SHIPPED (2026-07-10)
- **`evolmoves import <xml> [-o dir]`** (`ts/cli/evolmoves.ts`, a thin fs wrapper over the
  browser-safe `beastToBuilderConfig`): parses a BEAST2 XML → writes `manifest.json`
  (`buildRunManifest`) + `input.sto` (Stockholm) + `dates.tsv`/`trait.tsv` sidecars, REPOINTING the
  manifest's sidecar option values (`dates`/`mascoDemeData`/…) at the written files so the manifest
  is directly runnable via `evolmoves launch`. Prints warnings + unsupported constructs to stderr
  (never dropped); refuses cleanly (exit 1) if `validateComposition` fails or the XML is missing/malformed.
- **S3 round-trip corpus** `ts/__tests__/beast-roundtrip-corpus.test.ts`: every
  `doc/examples/beast/*.xml` → `beastToBuilderConfig` → `validateComposition` (asserts OK) →
  `buildRunManifest` → RunManifest export golden (byte-stable JSON round-trip), each cross-checked
  against its `.expected` asserted-flags line (positive + `NOT --x`). Added fixture `m`
  (constant coalescent + UCLN **relaxed** clock, dated — the combo none of a-l covered).
- E2E `ts/__tests__/cli-beast-import.test.ts` (spawns the CLI): manifest + sidecars written, valid
  mcmc manifest, dates/trait sidecars repointed, clean refusals, AND the emitted manifest is
  consumed by `evolmoves launch` (a tiny replay). NB: the run-trace export writers
  (`renderBeastLog`/`renderTreeAnnotatorNexus`, `ts/io/writers.ts`) consume MCMC-trace output, which
  belongs to a run — NOT to a static import — so the import "export golden" is the RunManifest JSON.

### F2.13 trace-averaged OutputType→renderer plumbing — SHIPPED (2026-07-10)
- **The shared output-rendering infra** several plugins DEFERRED (per-site/per-node substitution
  reports + phylodynamics I(t)/Ne(t)/R_e(t) trajectories). Turns a run's TRACE (post-burn-in thinned
  `{history, extra}` samples) into per-`OutputType` TSVs, TRACE-AVERAGED (not final-state). NO LaTeX
  (it renders already-specced quantities).
- **`ts/output-renderers.ts`** (PURE, browser-safe): `OUTPUT_RENDERERS: Map<OutputType, Renderer>` —
  registry-driven dispatch, NOT per-plugin special-casing. Three renderers: `siteQuantityRenderer`
  (`site-quantity`/`site-label` → per-site posterior-mean TSV), `nodeLabelRenderer`
  (`node-label`/`node-quantity` → per-branch mean, branch decoded to parent/child names),
  `trajectoryRenderer` (`trajectory` → resample each sample's series onto a common `[0,maxTime]`
  grid + emit `time, mean, lo(2.5%), hi(97.5%)`). A `ReportSource` (plugin-contributed) declares its
  `outputType` + `name` + `label` + `extract(sample)`; `renderReport(source, samples)` is the driver.
- **`ts/plugin-reports.ts`** (imports plugin closures; LAZILY loaded by the CLI): `buildTraceReportSources(opts, params, seed)`
  returns the `ReportSource[]` for the ACTIVE plugins — codon site-ω (per-site ω̄ from the sampled
  ω-class trace), per-site RASER (per-site ν̄ + per-branch expected #shifting-sites), branch-site ω
  (per-site P(positive)), BDSIR (R_e(age)), PhyDyn (prevalence I(t_fwd)), growth-coalescent exp/logistic
  (Ne(age)). Adding a trace-rendering plugin = ONE builder here; the CLI loop is generic.
- **The trace-extras seam:** `MCMCConfig.recordSampledExtras` (opt-in) makes the runner snapshot each
  thinned `extra` REFERENCE into `MCMCResult.sampledExtras` parallel to `sampledHistories` (safe — term
  ops return fresh Maps on accept, no aliasing). `run-analysis.ts` sets it only when a reporting plugin
  is active ⇒ **DB-neutral / byte-identical** otherwise (pure additive storage). The CLI writes
  `<output>.<name>.tsv` per source, honoring the auto-burn-in `abCut` slice. The old hardcoded
  final-state raser-persite TSV block was REPLACED by this generic path.
- Tests: `output-renderers.test.ts` (9, renderer shapes + registry dispatch + null fall-through) +
  `trace-reports.test.ts` (2, E2E: `--sample-site-omega`→`.site-omega.tsv`, `--growth-coalescent-exp`
  →`.growth-ne-exp.tsv`). **Deferred:** `coupling-matrix` + `scalar-posterior` renderers (no
  trace-averaged plugin needs them yet).

### EvolBrew §3.4 viewer → rate-coloured 3-D structure pipeline — SHIPPED (2026-07-11)
- **An OPT-IN 3-D structure panel in the Results view** (`web/src/structure/`) that fetches a reference
  structure from public services and PAINTS it by the per-site quantity the app already computes (v1 =
  per-column posterior support / column confidence), using the SAME `supportColor` ramp as the MSA track
  (`web/src/panels/msa-palette.ts` — `supportColor`/`rgbToInt` hoisted out of `ConfidenceMsa` so the two
  surfaces share one source of truth).
- **Accession = annotation-then-search** (`structure/accession.ts` `resolveAccessionsFromStockholm`,
  reuses the browser-safe `ts/io/stockholm-annotations.ts:decodeStockholmAnnotations`), resolution order:
  (1) a PDB `DR` / UniProt `AC` from the input Stockholm `#=GS`; (2) a **UniProt entry-name / mnemonic**
  lookup on the row name — `isUniProtEntryName`/`entryNameCandidatesFromNames` + `fetch-structure.ts:
  searchUniProtByEntryName` (query `(id:<name>) AND (reviewed:true)` — the `reviewed` clause is LOAD-BEARING:
  a bare `id:HBB_HUMAN` top-hits the INACTIVE secondary P02023 [no AlphaFold model → 404]; the reviewed
  Swiss-Prot P68871 is the one with a structure) — this is the **globin-example fix** (headers `MYG_HUMAN`,
  `LGB1_LUPLU`, … are entry names, not accessions ⇒ `AF-<acc>-F1` needs the accession first);
  (3) a UniProt **sequence search** (`searchUniProtBySequence`, gaps stripped via the central
  `ts/gap-config.ts:isGapChar` before querying — an alignment row is gapped). A user may paste any of an
  accession / PDB id / entry name into the panel (`StructurePanel.tsx`; a mnemonic is resolved on Show).
  LIVE-FETCH URLs: AlphaFold — the CIF URL is read from the **prediction API** `/api/prediction/<acc>` →
  `results[0].cifUrl` (`resolveAlphafoldCifUrl`), NOT a hardcoded version: AlphaFold RETIRES old model
  versions (v4 → v6 as of 2026), so a hardcoded `model_v4` URL 404s for every accession; `AF_DEFAULT_VERSION`
  (=6) is only the offline fallback. RCSB `<id>.cif`; all fetches fail gracefully (404/429/offline → message,
  no crash). CSP `connect-src` allowlist = `STRUCTURE_CONNECT_SRC` (alphafold.ebi.ac.uk / files.rcsb.org
  / rest.uniprot.org / www.ebi.ac.uk); the app sets NO CSP today so none was added.
- **Mapping** (`structure/mapping.ts`): alignment column → reference-row ungapped residue index →
  structure residue number (`firstResno + i`, auth numbering; `mapColumnValuesToResidues`); gapped/NaN
  columns contribute no residue.
- **NGL viewer** (`structure/StructureViewer.tsx`): the 3-D renderer is **NGL**, imported ONLY here and
  `React.lazy`-loaded (`StructurePanel.tsx`) so NGL (three.js + molecular viewer, ~1.3 MB) lands in its
  OWN Vite chunk (`StructureViewer-*.js`) that downloads on demand — **verified absent from the entry
  bundle** (NGL package signature 0× in `main-*.js`, 1× in the lazy chunk). Extended (backward-compatibly)
  with optional `highlightResno` (spotlight a residue with a ball+stick overlay) + `onHoverResno` (forward
  NGL's `stage.signals.hovered` residue number out) — the two hooks the LINKED view drives.
- **react-msaview LINKED MSA↔structure viewer — SHIPPED (2026-07-11).** `structure/LinkedMsaStructureView.tsx`
  is the SECOND heavy lazy component: it imports **react-msaview** `5.5.0` (`MSAView` + `MSAModelF`) — which
  drags in `@jbrowse/core` + `@jbrowse/mobx-state-tree` + `@mui/material` + `mobx` + `tss-react` — and it also
  statically composes `StructureViewer`, so `React.lazy(() => import('./LinkedMsaStructureView'))` in
  `StructurePanel` puts that WHOLE graph in its OWN Vite chunk (`LinkedMsaStructureView-*.js`, 676 kB / 220 kB
  gzip). **Chunk-split VERIFIED against the built assets**: `jbrowse`/`mobx-state-tree`/`tss-react`/`@mui/material`
  signatures are **0× in `main-*.js`** and present in the lazy chunk (jbrowse 5×, mobx-state-tree 3×, tss-react 6×);
  the single `react-msaview` token in main is a UI **tooltip string**, not library code. Entry bundle **621.16 kB →
  623.19 kB (+2.03 kB** = the view toggle + the pure `linked-selection` mapping; the react-msaview graph adds
  nothing to `main`). A `StructurePanel` **View** toggle picks `linked` (default) vs `ngl` (the NGL panel is the
  unchanged plain-3-D fallback — NOT deleted); both stay opt-in / no-fetch-on-render.
- **The link** = react-msaview's documented cross-repo hover contract (`model.mouseCol` volatile +
  `model.setMousePos(col,row)` — the SAME seam jbrowse-plugin-protein3d uses to sync MSA↔3D): a mobx `autorun`
  on `mouseCol` → `columnToResidueNumber` → `StructureViewer.highlightResno`; NGL hover → `onHoverResno` →
  `residueNumberToColumn` → `model.setMousePos` (a `suppressRef` guard breaks the ping-pong). The column⟷residue
  arithmetic is the PURE, unit-tested `structure/linked-selection.ts` (`columnToResidueNumber` /
  `residueNumberToColumn` inverse pair / `buildResidueToColumn` / `msaToFasta` consensus→FASTA-for-react-msaview).
- Tests: `web/src/__tests__/structure-pipeline.test.ts` (**31**, vitest, **fetch injected/mocked** — accession
  resolution present/absent, the gapped column→residue map, palette↔MSA colour parity, graceful fetch errors,
  the linked-selection column⟷residue round-trip + `buildResidueToColumn`↔paint-map parity + `msaToFasta`
  gap/dedup/out-of-range, PLUS the entry-name resolution block: mnemonic regex accepts `MYG_HUMAN`/`LGB1_LUPLU`
  + rejects accession/species-name, `entryNameCandidatesFromNames` order/dedup, `searchUniProtByEntryName` `id:`
  URL + parse + graceful failure, annotation-AC-over-entry-name order, sequence-search gap-strip). Gates: `cd web && npm run build` + `npx tsc --noEmit` + `npx vitest run` all pass.
  **Deferred (named):** reading the chain-offset auth numbering from the mmCIF (v1 assumes auth from 1 for both
  paint + link); painting a plugin `site-quantity` (per-site ω / RASER ν / Rate4Site) once those surface in the
  browser results; a Playwright smoke for the linked hover (the pure column⟷residue core is unit-tested; the
  DOM-mounted mobx/NGL hover wiring is not).

### EvolBrew platform — SHIPPED + LIVE (2026-07-09)
- **evolbrew.org is live**: a single-page React/TypeScript web app (`web/`) running the
  EvolMoves MCMC kernel **in-browser via WASM** — a live run dashboard, a post-run
  results/analysis view (consensus MSA + consensus tree + diagnostics + export), a
  "contribute to the shared ledger" flow, an admin page (owner-authenticated chain
  controls: close/reopen, allow/ban lists, max-iterations), and contributor-key
  management (browser Ed25519 identity in localStorage — backup / import-from-another-
  machine / confirmation-gated irrevocable erase).
- **api.evolbrew.org is live on AWS**: the ledger backend — DynamoDB + API Gateway HTTP
  API (v2) + Lambda + an EventBridge cron recomputing reputation. Code in `ts/ledger/`
  (`StoragePort` → `DynamoDbStore`/`InMemoryStore`, EigenTrust reputation, mutual
  key-claims, capability URLs, a shared `dispatch.ts` route table used by both the
  node:http shell and the Lambda adapter); infra-as-code (AWS SAM) in `infra/ledger/`.
  **Rank + anti-spam SHIPPED (2026-07-10):** `ts/ledger/rank.ts` `computeRanks` =
  EigenTrust reputation × verified-work accrual × forfeit-on-burn per consolidated
  key-cluster (`rank = reputation·verifiedWork·burnPenalty^{#burns}`; verified work =
  block `steps` credited to confirmers + confirmed discoverers, wasm-f64 only; product
  ⇒ trust-without-work and work-without-trust both rank ~0); burns are append-only ledger
  state (`StoragePort.putBurn`/`listBurns`, all three stores + SAM `BurnsTable`), written
  by the deferred dispute/bisection protocol (NOT built — out of scope); read routes
  `GET /rankboard` + `/rank?signer=` (`LEDGER_BURN_PENALTY`, default 0 = total forfeit).
  `ts/ledger/antispam.ts` = PoW-lite (hashcash leading-zero-bits) bound to `(blockId,
  signer)`, verified in `postBlock` (`LEDGER_POW_BITS`, default 0 = disabled ⇒
  backward-compatible; `SignedBlock.powNonce` rides alongside, not in blockId/signature);
  stateless + cheap-to-verify + no rank gate on newcomers. The SERVER stays
  plugin-agnostic (no burn-submission endpoint; a burn is a fraud-proof OUTCOME, not a
  server judgement). Tests `ledger-{rank,antispam}.test.ts`. Still remaining:
  dispute/bisection fraud-proof protocol + full audit-tier bit-exactness.
- **Reproducibility firewall**: the kernel is a pure function of (manifest, checkpoint) —
  no env vars, wall-clock, filesystem, or ambient randomness reach kernel moves, enforced
  by `ts/__tests__/kernel-firewall-guard.test.ts`. Blocks are content-addressed; a block
  carries a signed-but-not-in-the-block-id code hash + platform fingerprint for
  traceability (concordance-preserving provenance).
- **Landing pages** (`sites/`): evolmoves.org (the software) and the maintaining
  organization's page (Evolutionary Software Foundation / evoldoers.org).
- **Sampler UX refactors**: a class×move product-weight model (effective weight
  `w_i = C_class · m_i`, default 1 ⇒ byte-identical — `doc/archive/proposals/sampler-intent-
  redesign.md`) and a `MoveDescriptor` registry (`doc/proposals/move-descriptor-
  schema.md`) that drives the web Moves panel, so a new kernel move surfaces in the UI
  with no hand-maintained list — BMTR (batched multiple-try reattachment), including its
  batched-GPU-Forward path, is surfaced there.
- **Config-page sampler-panel intent-redesign — SHIPPED (2026-07-11, incs 1-4;
  `doc/archive/proposals/sampler-intent-redesign.md`).** The MCMC-sampler section reorganised
  around INTENT (Goals / Moves / Tuning). **(1) Data** — `MoveDescriptor` gains `policyDeps`
  (which `GLOBAL_POLICIES` a move reads, optionally conditional via `activeWhen`) +
  `canPreserveAlignment` (`'always'|'conditional'|'never'`); `ts/moves/move-registry.ts` adds the
  `GLOBAL_POLICIES` registry (bandWidth / preserveAlignmentsWhenSafe / reattachAttach + β) + the
  `visibleGlobalPolicies(activeMoves, settings)` derived-visibility (union over active moves, honouring
  `activeWhen`) — the same descriptor-derived logic that drives compat grey-out. **(2) Class×move
  weights** — the product model + within-class adaptation were ALREADY in the kernel
  (`MCMCConfig.classWeights`, `class-move-weights.test.ts`); this wires the four `--class-weight-{alignment,
  topology,branch-length,param}` levers (NO default ⇒ absent ⇒ `C_class=1` ⇒ byte-identical) through
  `options-spec.ts` → `run-analysis.ts` (single-chain) + `cli/evolmoves.ts` (replica) →
  `MCMCConfig.classWeights`, plus a web Goals tier (intent PRESETS → concrete `C_class` + an effort-lever
  strip, `web/src/panels/MovesSection.tsx` + `model-helpers.ts`). **(3) Global-policy surfacing** — a shared
  "Sampler tuning" area rendering only the policies an active move depends on + the headline "Preserve
  alignments when DB-safe". **★ Load-bearing pin** (`web/src/__tests__/config-flags.test.ts`): the DEFAULT
  config emits NO class-weight keys ⇒ byte-identical manifest; "Balanced" preset clears the levers (identical);
  "Hard topology" resolves to `classWeightTopology=3`; derived-visibility (band-only for an alignment move,
  +preserve/attach/β for SPRA, β hidden under uniform attachment). Also `ts/__tests__/move-policy-visibility.test.ts`.
  **(4) Per-class ESS guidance (SHIPPED 2026-07-11)** — a live-dashboard "Mixing efficiency" strip showing the
  ALREADY-tracked structure/scalar ESS **per move class as ESS-per-second** + a plain-language "a class is
  starving → raise its effort lever" line. DB-NEUTRAL diagnostics READOUT (the sampler is untouched; runs are
  byte-identical). The worker (`web/src/sampler.worker.ts:computeClassEss`) combines, at each epoch end on the
  COMPOUNDING trace, the per-class ESS (alignment/topology via `alignmentTraceESS`/`topologyTraceESSGuarded`,
  guarded against frozen quantities; branch-length via the tree-length scalar `effectiveSampleSize`; param via
  the BOTTLENECK/min ESS over the sampled model-param scalars) with the per-class wall-clock (compounded
  `trace.wallClockByMoveType`, grouped by `moveClassOf(moveRegistry[name])`) into an additive
  `RunSummary.classEss = {ess, wallSeconds}`. The pure derivation `web/src/panels/ess-guidance.ts`
  (`buildClassEssRates` → ESS/s table; `deriveEssGuidance` → flags a class ≥`LAG_RATIO`(=2)× below the MEDIAN of
  the others, names it + its `--class-weight-*` lever) is unit-tested (`web/src/__tests__/ess-guidance.test.ts`,
  8 tests); rendered by `DashboardPanel.tsx:ClassEssPanel`. ONLY "Auto-balance classes" (off-by-default
  cross-class adaptation) remains deferred.
  **Negation-boolean encoding — FIXED (2026-07-11).** The web previously serialised every `--no-…` negation
  boolean (`realignOnlyWhenNecessary`, `minimalRealignEnvelope`, `gtrNormalize`, `cmixtureNormalize`) as literal
  `false` at manifest build (`parseOptions` coerced the absent flag via `!!undefined`), so the "Preserve
  alignments when DB-safe" toggle was reflective AND — worse — the DEFAULT web manifest carried
  `realignOnlyWhenNecessary:false` etc., which `launch` reads as "feature OFF" (`opts.x !== false`), silently
  DISABLING a default-on feature. Root-cause fix: `options-spec.ts:isNegationBoolean` (keys off the `--no-`
  cliFlag prefix) makes `coerceOption` map an ABSENT negation boolean to `true` (its commander default) — so an
  omitted key launches ON — and `manifest-builder.ts` OMITS a negation boolean at its default (true), emitting
  `false` only when the user flips it OFF. Positive booleans keep the `!!v` encoding — only `--no-…` flags
  changed. Gates: `web/src/__tests__/config-flags.test.ts` (new negation block: default omits + launch-ON,
  flip⇒false⇒launch-OFF, positive-bool unchanged); the `--class-weight-*` levers + band/attachment policies are
  fully functional.

### Engine/GPU and statistical validation changes (#54, separate review)

Pinned node realignment rejects zero reverse-support proposals before partition
relabeling, preserving the final acceptance RNG draw. Felsenstein cross-evaluation
memo keys include the representative column's ancestral node presence and ordered
tree traversal: mathematically equal pruning paths can differ by an f64 bit, so
leaf residues/topology alone were insufficient for exact serial/parallel parity.
`column-memo` and `pinned-realign-move` pin the reproduced failures.

GPU/statistical harnesses use current APIs and release their hosts. The CAT gate
measures adjacent topology transitions, excluding nonreversible ordered Gibbs
sweeps; visit-ratio gates account for each ratio's serial variance and reference
covariance. See `ts/__tests__/STAT_TESTS.md` for pilot selection, multiplicity,
full-support partition-rate integration, statistical limitations and the retired
multi-report wrapper.

### MCMC kernel
- **AlignSubtree augmented-MH** is derived, validated, and DB-correct (the old
  "AlignSubtree H-R / envelope refactor investigation" and the "0.227-nat
  rewindLogHR bias" are RESOLVED).
- `alignBranch` (Holmes-Bruno) is a verified **Gibbs** move (100% accept @ full envelope);
  `alignNode` (Redelings-Suchard 3-star) is a DB-correct **MH** move.
  Both default-on in CLI.
- **Forward-density underflow** fixed via `mathutil.safeLogSub` + forward-only
  reject guards in PG/PGA/AS.
- **odds-emission PSWM bug** fixed.
- **Async-unification rollup complete**: `makeTKFLogLikelihood`, `runMCMC`,
  `PruneGraftAlign`, `displaceHistory`, replica runner all `async`.
  `makeTKFLogLikelihoodComponents` is the SYNC `(h)→{logIndel,logSub}` companion.

### F5.5 plugin framework — all seven extensions A-G landed (2026-06-11)
See `doc/plugin-author-guide.md` for the one-page reference.  Briefly:
- **A** Named tempering-axes registry (`TKF92Params.temperatures`, `getTempAxis`).
- **B** Decomposed `logProb` (`LogTargetTerm.logProbDecomposed?` → `Map<axis,Real>`).
- **C** Likelihood-factor override registry (`'substitution-felsenstein'` first).
- **D** `StringMap` and `RealMap` slot codecs.
- **E** Gibbs operator variant (`Operator.kind: 'gibbs'` accepts deterministically).
- **F** Operator adaptation hook (`Operator.adapt?` called every 100 iters during burn-in).
- **G** Topology-validity hook (`LogTargetTerm.isValidHistory?`).

### Plugin registry (PluginDescriptor) — tree-prior increment SHIPPED (2026-07-01)
- `ts/plugin-registry.ts` `PluginDescriptor` (aligned with `doc/archive/evolbrew-dashboard.md`
  §"Plugin discovery" — the SAME descriptors will drive the future EvolBrew UI): CLI-integration
  fields (`flagKey`/`cliFlag`/`exclusiveGroup`/`impliesTimeTree`) + optional EvolBrew/export
  fields (`parameters` with STATISTICAL types, `outputs` with the CLOSED `OutputType` enum:
  `timed-tree`/`alignment` + the systematic {site,node}×{label,quantity} grid
  `site-label`/`site-quantity`/`node-label`/`node-quantity` + `trajectory`(per-time)/
  `coupling-matrix`(per-pair)/`scalar-posterior`(global) — each maps to ONE file format + ONE
  renderer; a plugin picks, never invents).
- `ts/timetree/tree-prior-registry.ts` `treePriorRegistry` + `selectTreePrior(opts)`: the 6
  `exclusiveGroup:'tree-prior'` terms (yule/birth-death/fbd/bdsky/bdsir/masco) each a descriptor +
  lazy `build`. The CLI's per-prior mutual-exclusion (was 6 N²-conflict-prone blocks) + genealogy
  `if/else` collapsed to `selectTreePrior` + `activeTreePrior.build(opts, {mascoDemes})`. Adding a
  tree prior is now a descriptor, not scattered CLI edits. Plan: `doc/plans/plugin-registry.md`.
- `ts/factor-registry.ts` `factorPluginRegistry` + `checkFactorExclusivity(opts)`: the
  substitution-felsenstein / indel-pairhmm factor owners; ONE central upfront check replaces the
  ~8 scattered, asymmetric "mutually exclusive with X||Y||Z" lists (closing their latent gaps,
  e.g. `--summed-out-msa --sample-cat`). **Fixed spurious cross-factor bugs:** `--sample-dynfield`
  and `--sample-cat` wrongly excluded `--mixfrag` — they own only the SUBSTITUTION factor, MixFrag
  only the INDEL factor, so they compose (verified end-to-end; dynfield now matches its cap-2
  sibling `--sample-tkfdp`). Adding a substitution plugin is now a registry entry, not an edit to
  every sibling. **NEXT:** options-in-descriptor (generate options-spec from the registry) + remove
  the now-redundant per-plugin comment stubs (task #36).

### EvolBrew 0B (browser-WASM path) — SHIPPED (2026-07-02, Node byte-identical)
- **The in-browser entry point + host-agnostic WASM loader** (EvolMoves.org groundwork; plan
  `doc/archive/evolbrew-execution-plan.md` Phase 0B). `ts/browser.ts` = a curated node-builtin-FREE
  kernel entry (its 100+-file import closure has ZERO eager node builtins — excludes `trait-ctmc.ts`
  (self-registers→fs), mcmc-runner/replica/io/cli/fsa-pipeline). `ts/wasm/wasm-loader.ts`:
  `isBrowser()` (window||importScripts probe), `getWasmModuleSync()` (Node lazy `createRequire`;
  browser throws pre-init), `initBrowserWasm()` (async `instantiateStreaming` of `rust/pkg-web`). All
  7 wasm shims (smide/felsenstein/felsenstein-paired/dynfield/holmes-rubin/mixdom/fsa) migrated to it;
  `felsenstein.ts`/`mcmc.ts` node-builtin uses guarded behind `isBrowser()`/`typeof process`.
- **Node ESM load (fixed 2026-09-24):** `package.json` is `"type":"module"`, so under tsx a bare `require` is
  undefined. The loader takes `createRequire` from (1) CJS `require` (jest), (2) `process.getBuiltinModule`
  (Node ≥ 20.16), or (3) `ts/wasm/node-preload.ts`, a Node-only module every Node ENTRY POINT imports FIRST (CLI,
  MCP server, benchmarks, ledger server, `ts/webgpu/scripts/*`; the worker boot `.mjs` files stash it inline).
  It MUST be first, because `detmath.ts` binds its transcendentals eagerly at module load and would otherwise
  settle permanently on `Math.*`. The CLI refuses to run (unless `--allow-ts-fallback`) if either the kernel or
  det-math fell back. Gate: `cli-wasm-load.test.ts` (spawns the real ESM CLI, including with
  `process.getBuiltinModule` deleted). A new Node entry point must import the preload first.
- `package.json`: `build:wasm:node`/`build:wasm:web` (fixed the `--out-dir`-before-`--features` flag
  bug), an exports map (browser/node conditions), `sideEffects:false` (audited — registries are pure
  `export const`). `--target web` build produces `rust/pkg-web/` (gitignored, like `rust/pkg/`).
- **Node byte-identical** (the migration is transparent on Node): the wasm-parity suite + `mcmc.test.ts`
  (the canonical WASM-drift catcher) + smide all green. **Deferred (named):** mathjs slim + the
  mcmc-runner node-builtin split (for the in-browser RUNNER, not just the kernel); the Vite React app +
  size-limit (EvolBrew 0A/0C).

### S0 codon site-ω selection mixture (FUBAR-style) — SHIPPED (2026-07-01, spec-first)
- **The first substitution-axis fan-out plugin** (per-site positive-selection detection; the
  substitution-model roadmap's #1). LaTeX `\secref{codonsiteomega}` in the NEW quarantined
  `doc/tex/substitution.tex` (`\input` by main.tex, sibling of phylodynamics.tex). Literally
  **CAT with the DP frozen to a fixed finite ω-grid** (Murrell et al. 2013 FUBAR): a per-column
  ω-class over a fixed grid of GY94 matrices `Q^{(g)}` (`\eqref{eq:gy94omega}`), mixture likelihood
  `\eqref{eq:siteomegamix}`, per-site Gibbs reassignment + CONJUGATE weight draw `w|z~Dir(δ+n)`
  (`\eqref{eq:siteomegagibbs}`). At G=1 reduces to Goldman-Yang M0 (bit-checked). `\cite{GoldmanYang1994,YangNielsenGoldmanPedersen2000,YangWongNielsen2005,MurrellEtAl2013}`.
- **Design + math workflow-verified** (reuse map checked line-by-line); adversarial pass gave the
  key guards: bit-check the `subOverride` return ALONE (not full logProb) vs `computeLogSub`;
  `omegaBlockSizes` must be FULL-length-G INCLUDING zeros (not `catBlockSizes`); explicit-z
  augmented sampler (conjugate weights only valid with explicit z); per-site ω is EMPIRICAL-BAYES
  (weight-dominated), not a per-site MLE; the DB reference is CLOSED-FORM (no MC).
- `ts/substmodels/codon-site-omega.ts` `codonSiteOmegaPrior` (owns `site.omegaClass` StringMap +
  `siteOmega.weights`; one GY94 matrix per grid cell, cached; `siteOmega.reassignGibbs` +
  `siteOmega.weightGibbs`, both kind:gibbs). `FactorPluginDescriptor` (outputs
  `['site-quantity','scalar-posterior']`); CLI `--sample-site-omega` (61-codon model; FIXED
  alignment; composes with `--mixfrag`); term-codec `codonSiteOmega`.
- Tests `codon-site-omega.test.ts` (M0 reduction bit-check to 12 dp + wiring + omegaBlockSizes) +
  `_stat_codon_site_omega_db.test.ts` (the (z,w) Gibbs reproduces the CLOSED-FORM 2-column
  class-pair posterior, TV<0.02).

### S1 RASER / covarion (heterotachy across lineages) — global-ν v1 SHIPPED (2026-07-02, spec-first)
- **The second substitution-axis plugin** (rate variation ACROSS lineages, not sites). LaTeX
  `\secref{raser}` in `doc/tex/substitution.tex`. A hidden rate class switches ALONG branches at
  rate ν, tensored with the substitution CTMC ⇒ the DENSE compound (rate-class × residue)
  generator `Q = ν(F−I)⊗I + I⊗diag(r_k·Q_base)` (`\eqref{eq:rasercompound}`), reversible w.r.t.
  `π(k,x)=w_k·π_base(x)`. The substitution factor is the ORDINARY per-column Felsenstein on the
  m·A compound state, each leaf residue x BROADCAST to the m copies {k·A+x}. NOT block-diagonal
  (the switch couples classes ⇒ the +Γ fast path doesn't apply; m² cost is the price of rate
  shifts). Covarion (Tuffley-Steel 1998; Galtier 2001); RASER = Penn et al. 2008.
  `\cite{FitchMarkowitz1970,TuffleySteel1998,Galtier2001,PennEtAl2008}`.
- **The leaf-broadcast landmine** (adversarial-verified): `DenseRateMatrix` sizes its matrix from
  `observedAlph.length`, so the compound mapping MUST use `observedAlph` of size m·A + `observedSym
  = sym%A` (a LatentAlphabetMapping/dummy-A mapping would give A×A — WRONG).
- `ts/substmodels/raser.ts` `raserPrior(base, opts)` (owns `raser.nu`, + `raser.gammaAlpha` if
  `sampleAlpha`); `buildRaserCompoundQ`; multiplicative log-space RW-MH `nuSlide`/`alphaSlide`
  (op names carry NO term prefix — runner shows `raser.nuSlide`). Compound prefels cached by
  `(ν,α,branch-lengths)`. `FactorPluginDescriptor` (owns substitution; outputs `['scalar-posterior']`);
  CLI `--sample-raser` (any alphabet — DNA/protein/codon; composes with `--mixfrag` AND — unlike
  the per-column mixtures — with alignment/topology co-sampling, since ν/α are global scalars with
  no column-keyed latent); term-codec `raser` (needs ctx.base).
- **Reductions** (`\eqref{eq:raserreductions}`, machine-precision): ν=0 ⇒ block-diagonal ⇒ the
  standard +Γ across-site mixture; m=1 ⇒ the base generator. Between them = genuine heterotachy.
- Tests `raser.test.ts` (leaf-broadcast=m·A, compound-Q REVERSIBILITY π_iQ_ij=π_jQ_ji, m=1→base,
  ν=0→+Γ logSumExp, ν>0≠ν=0, term wiring) + `_stat_raser_nu_db.test.ts` (the ν-slide reproduces
  the fine-grid 1-D ν posterior, grid-vs-MCMC mean/quantiles — the goldman-yang ω-DB analog).

### S1 RASER per-site ν (increment 2 — the full rate-shift detector) — SHIPPED (2026-07-02, spec-first)
- **The FUBAR pattern applied to the switching rate ν** (per-site heterotachy detection). LaTeX
  `\secref{raserpersite}` in `doc/tex/substitution.tex`. A per-column latent `z_c` allocates each
  column to one of a FIXED ν-grid (`\eqref{eq:raserpersitemix}`; cell 0 = ν=0 = static-rate,
  inheriting `\eqref{eq:raserreductions}`), each cell a `buildRaserCompoundQ` generator. Literally
  the codon-site-ω mixture (`\secref{codonsiteomega}`) with the grid axis being ν not ω — the SAME
  two exact-Gibbs kernels (per-site reassignment + CONJUGATE `w|z~Dir(δ+n)`).
- **The shift-branch report** (`node-label` output): under the column's assigned cell `Q^{(z_c)}`,
  `ancestral.ts:sampleAncestralColumn` (Nielsen-2002 stochastic map) decodes the hidden rate class
  at every node; the per-branch ENDPOINT class-change probability is the shift indicator. **The
  decode landmine** (adversarial-verified): `augSymToClass(s, A)` with **A=baseQ.getSize()** (base
  alphabet size), NOT `params.blockSize` (=m·A: the dense compound matrix is one connected
  component) — the v1 leaf-broadcast landmine inverted; using m·A ⇒ every symbol decodes to class 0
  ⇒ P(shift)≡0 silently. Pinned by the ν=0⇒no-shifts + ν>0⇒shifts-appear contrast test.
- `ts/substmodels/raser-persite.ts` `raserPerSitePrior(base, opts)` (owns `site.nuClass` StringMap +
  `siteNu.weights`; `siteNu.reassignGibbs`+`siteNu.weightGibbs`, both kind:gibbs; reuses a private
  `ColumnLLCache` like codon-site-ω) + `raserPerSiteNuPosterior` (per-site ν̄ / P(ν>0), the
  `site-quantity` empirical-Bayes readout) + `accumulateRaserShiftReport` / `raserShiftReportSample`
  (the node-label report) + `raserSwitchCountSample` / `accumulateRaserSwitchCountReport` (the F2.13
  node-quantity expected-switch-count report). `FactorPluginDescriptor` (outputs `['site-quantity','node-label','node-quantity','scalar-posterior']`);
  CLI `--sample-raser-persite` (any single-class alphabet; FIXED-ALIGNMENT — column-keyed z_c,
  UNLIKE v1; emits a `<output>.raser-persite.tsv` + stderr summary from the final state); term-codec
  `raserPerSite` (needs ctx.base).
- Tests `raser-persite.test.ts` (G=1 ν₀>0 bit-check vs v1 override, all-pinned=single-generator,
  `nuBlockSizes` full-length-G, decoder pin ν=0→no-shifts + ν>0→shifts-appear, term wiring) +
  `_stat_raser_persite_db.test.ts` (the (z,w) Gibbs reproduces the CLOSED-FORM 9-cell class-pair
  posterior — the codon-site-ω proof-grade reference with the compound grid, TV<0.02).
- **F2.13 expected switch COUNT via full Nielsen-2002 stochastic mapping — SHIPPED (2026-07-10).**
  The strict superset of the endpoint indicator: per branch, `E[#class-switches | sampled compound
  endpoint states, branch length, ν-compound Q]` = the Minin-Suchard (2008) robust-counting
  conditional `[∫₀ᵗ e^{Qs}Be^{Q(t−s)}ds]_{a,b}/[e^{Qt}]_{a,b}` with register `B=L∘Q` masking Q to the
  class-changing (residue-preserving switch) rates (`classSwitchRegister`; `B≡0` at ν=0 ⇒ 0 count),
  the ∫ evaluated by the Van Loan (1978) 2n×2n block-triangular expm (`vanLoanTransitionIntegral`).
  `raser-persite.ts` `raserSwitchCountSample`/`accumulateRaserSwitchCountReport` (K ancestral draws
  integrate the endpoints out; trace-average integrates z_c out) → a NEW `node-quantity` ReportSource
  `raser-switch-count` (`<output>.raser-switch-count.tsv`, `expected_switch_count`) in
  `plugin-reports.ts`. DB-neutral (a report over the sampled trace). Unit: Van Loan == analytic
  2-state telegraph λtanhλ/λcothλ (10dp) + independent quadrature (1e-13) + ν=0→0 + count ≥ endpoint
  indicator superset (`raser-persite.test.ts`); e2e `cli-raser-switch-count.test.ts`. (Branch-site ω
  has no along-branch switching CTMC ⇒ N/A.) **TRACE-averaged report rendering is now SHIPPED**
  (2026-07-10, see "F2.13 OutputType→renderer plumbing" below): per-site RASER now writes both a
  `site-quantity` (per-site ν̄) AND a `node-label` (per-branch expected shifting-site count) report
  FROM THE TRACE; codon-site-ω writes its `site-quantity` (per-site ω̄) from the trace too.

### F2.12 branch-site ω (the two-ratio branch model — lineage-specific selection) — SHIPPED (2026-07-02, spec-first)
- **The per-BRANCH generator-dispatch seam** (F2.12 machinery), with the PAML two-ratio branch model
  as the worked example: a FOREGROUND clade/edge under its own dN/dS ω vs a BACKGROUND ω — positive
  selection on SPECIFIC LINEAGES (aBSREL/BUSTED/PAML branch test). LaTeX `\secref{branchmodel}` in
  `doc/tex/substitution.tex` (`\eqref{eq:branchmodellik}`; under the NEW substitution standing
  exemption granted 2026-07-02). NOT a per-column mixture (codon-site-ω): each BRANCH is assigned to
  one of C ω-classes. `\cite{YangNielsen1998,ZhangNielsenYang2005,KosakovskyPondEtAl2011,GoldmanYang1994}`.
- **Route-A prefels splice** (NO felsenstein.ts edit): build one `precomputeFelsensteinParams` per
  class Q, then a merged params object takes each branch's log-matrix from its assigned class and
  every class-INDEPENDENT field (logPi, blockMembers, blockSize, tree maps) from class 0 — EXACT
  because each GY94 Q is a single dense irreducible 61-codon matrix reversible w.r.t. the SAME π
  (getConnectedComponents → 1 component). **The cache landmine** (adversarial-verified): the per-branch
  prefels must be keyed by (class, length), NEVER length alone — Route A gives each class its OWN
  length-keyed cache (a separate precompute call) so same-length-different-class branches never
  collide; do NOT share one cache. The column-LL fingerprint MUST include the ω-VECTOR (it slides).
- **Root-independence** is the one new correctness claim beyond M0 — proved from the shared-π
  reversibility (pulley principle branch-by-branch) + a numeric backstop test.
- `ts/substmodels/branch-omega.ts` `branchOmegaPrior(opts)` (owns `branchSub.classParams` length-C
  RealArray; per-class `ClassOmegaSlideOperator` — multiplicative log-space, names `omegaSlide0`/
  `omegaSlide1` carry NO term prefix ⇒ runner shows `branchOmega.omegaSlide0`) + `foregroundBranchSet`
  (mrca/Parent/Descendants/SubtreeBranches; stem=one edge, clade=stem∪subtree; SINGLETON foreground
  OK — a terminal-branch test; whole-tree stem THROWS) + `computeLogSubBranchwise`/`branchMaskedPrefels`
  (exported, the reference for the reductions + DB grid). `FactorPluginDescriptor` (outputs
  `['scalar-posterior','node-label']`); CLI `--branch-omega "A,B"` / `--branch-omega-mode stem|clade`
  (61-codon model; FIXED-TOPOLOGY — κ is topology-keyed, so topology moves are disabled but alignment
  + branch-length moves STAY, UNLIKE the per-column mixtures); term-codec `branchOmega` (self-contained,
  no ctx.base).
- Tests `branch-omega.test.ts` (C=1→M0 bit-check vs computeLogSub + GY override; degenerate 2-class
  ω_0=ω_1→M0 — the LOAD-BEARING splice-routing guard; genuine 2-class differs; root-independence
  ~1e-13; foreground selector stem/clade/singleton/whole-tree-throws; term wiring) +
  `_stat_goldman_yang_branch_omega_db.test.ts` (the two class-ω slides reproduce the 2-D (ω_bg,ω_fg)
  grid posterior — both marginals + correlation sign, on a non-ridged foreground-divergent fixture).
- **Deferred (named, NOT dropped):** moving-topology κ re-derivation (v1 is fixed-topology). (The full
  BRANCH-SITE model — site×branch — is now SHIPPED, see the next section.)

### F2.12 branch-SITE ω (Yang-Nielsen model A — site×branch positive selection) — SHIPPED (2026-07-02, spec-first)
- **The FIRST two-plugin composition** (owns ONE factor): the site×branch model that composes the
  per-BRANCH dispatch of `\secref{branchmodel}` with the per-SITE allocation of `\secref{codonsiteomega}`
  — a foreground clade may carry a FRACTION of sites under positive selection (ω2≥1) while the background
  is purifying/neutral (the PAML branch-site test / model A). LaTeX `\secref{branchsite}` in
  `doc/tex/substitution.tex` (`\eqref{eq:branchsiteclasses}` the 4-class table, `\eqref{eq:branchsitemix}`
  the per-site mixture; substitution standing exemption). `\cite{YangNielsen2002,ZhangNielsenYang2005,KosakovskyPondEtAl2011}`.
- **The 4 site-classes** (Zhang-Nielsen-Yang 2005 Table 1): 0 (ω0 everywhere), 1 (neutral ω=1 everywhere),
  2a (bg ω0 / fg ω2), 2b (bg **1** / fg ω2). Exactly THREE distinct generators `Q(ω0),Q(1),Q(ω2)`; each
  class is a per-branch splice. **The landmine** (encoded as one explicit `SITE_CLASS_OF` table): class-2b
  BACKGROUND is `Q(1)` (index 1), NOT `Q(ω0)` — a copy-paste from 2a would silently get it wrong.
- `ts/substmodels/branch-site-omega.ts` `branchSiteOmegaPrior(opts)` — the MIXTURE half (per-column
  `branchSite.siteClass` StringMap, conjugate `branchSite.weights` Dir(δ+n), reassignment Gibbs
  `p(z_c=k)∝p_k f_c(k)`) is the codon-site-ω pattern with G=4; the per-BRANCH-DISPATCH half
  (`foregroundBranchSet` + `branchMaskedPrefels`) is the branch-ω pattern. Owns `branchSite.omegas`
  `[ω0,ω2]` (ω2≥1 −∞-reject in logProb, NOT in the slide — Hastings symmetry intact; ω0 unconstrained).
  **The ω-KEYED cache** (`BranchSiteColumnLLCache`, keyed `${ω0}|${ω2}|${branchSig}`) rebuilds the 3
  matrices + 4 branch-masked prefels on an ω-slide — NOT codon-site-ω's fixed-grid `ColumnLLCache`.
  Ops `branchSite.reassignGibbs`/`weightGibbs` (gibbs) + `omega0Slide`/`omega2Slide` (mult-log RW MH).
  `branchSiteClassPosterior` = per-site `P(z∈{2a,2b})` empirical-Bayes readout. `FactorPluginDescriptor`
  (outputs `['site-quantity','scalar-posterior','node-label']`); CLI `--branch-site-omega "A,B"` /
  `--branch-site-omega-mode stem|clade` (61-codon; FIXED alignment + topology — column-keyed z AND
  branch-keyed fg); term-codec `branchSiteOmega` (self-contained, no ctx.base).
- Tests `branch-site-omega.test.ts` (R1-R5 bit-check reductions to 10dp: C=1/ω0=1/empty-fg collapse to
  codon-site-ω, the 2b-background-routing guard, term wiring) + `_stat_branch_site_omega_db.test.ts`
  (the (z,w) Gibbs + ω slides reproduce the class-pair posterior, TV=0.00793).
- **Generative SBC + moving-ALIGNMENT SHIPPED (2026-07-10, spec-first).** (1) **SBC**
  `_stat_branch_site_omega_sbc.test.ts` — draw truth (ω0*~Γ, ω2*~Γ truncated ≥1, w*~Dir(δ)), a forward
  SUBSTITUTION simulator (per-column class z_c~Cat(w*), branch-masked GY94 `exp(Q·t)` propagation) makes
  the codon data, the term's Gibbs+slides resample, ranks of ω0/ω2/w0..w3 pool to uniform (χ²<16.3). The
  codon-plugin sibling of `_stat_sbc_indel`. (2) **Moving-alignment** (`\secref{branchsite-moving-align}`,
  substitution appendix, WAIVER): `ts/substmodels/branch-site-omega-repair.ts` `branchSiteColumnChangingRepair`
  is the term's `onHistoryProposed` (+ `realignDecoupledFactors:['substitution-felsenstein']`), the
  born-only re-seat — SIMPLER than CAT (finite 4-class mixture, no G_0 profile draw): the realign is scored
  DECOUPLED (base Felsenstein), persisting columns carry their class by coord key, born columns seat from the
  **Cat(w) prior predictive**, and the Hastings correction `\eqref{eq:branchsiterepairhr}` (`(L_bs−ℓ_base)`
  diff + `Σ_destroyed log w − Σ_born log w`) cancels the runner's multinomial priorDelta ⇒ net accept =
  align-H-R + ΔL_bs. Enabled by opts `base` (codec injects `ctx.base` when `moving:true`); CLI
  `--branch-site-omega-moving` (keeps alignBranch/alignNode live). Gates: `branch-site-omega-repair.test.ts`
  (EXACT born-seat reverse-density identity on born + destroyed codon fixtures, 9 dp — the PRIMARY DB proof;
  + fixed-alignment fields-inert bit-identical) + `_stat_db_branch_site_omega_moving.test.ts` (a SELF-CONTAINED
  synthetic reversible column-toggle flux gate vs the EXACT w-marginalised Dirichlet-multinomial (H⊕class)
  target — closed form, no IS needed unlike CAT).
- **The codon alignment-kernel bug (pre-existing, NOT this plugin):** whole-subtree/single-branch realign
  (`AlignSubtreeRewindSplits`/`rewindIterDeg`, `mcmc.ts:730` `xOdds[ix]` out-of-bounds) CRASHES on GAPPED
  CODON fixtures (verified with a plain codon `alignBranch`, no plugin). That is why the moving DB gate uses a
  synthetic column toggle, not the real kernel; the born-seat identity pin is the exact algebraic DB proof.
  The `--branch-site-omega-moving` CLI wiring keeps alignBranch/alignNode live but users hit this codon bug
  until it is fixed (a named separate fix, tracked at [[codon-alignment-rewind-bug]]).
- **Deferred (named):** moving-TOPOLOGY (the foreground clade is a taxon set → mrca, only well-defined where it
  stays monophyletic; a topology move can break it ⇒ needs an added regraft monophyly guard — the `cat-topology`
  pattern does NOT transfer since CAT classes are topology-independent); PAML's ω0∈(0,1) hard cap (one-line
  opt-in, deliberately not default); the codon realign-kernel fix (unblocks alignSubtree co-sampling).

### F2.13 Rate4Site per-site evolutionary-rate estimation — SHIPPED (2026-07-10, spec-first)
- **The classic per-site conservation score** (Pupko et al. 2002 / Mayrose et al. 2004) as a PURE
  READOUT — no sampler, no state slot, DB-neutral. Under the discretised-Γ rate mixture
  (`gamma.ts` `yangGammaRates`, uniform weights `w_k=1/K`) each column's empirical-Bayes posterior over
  the K rate categories is `p(r_c=r_k|c) ∝ w_k·f_c(k)`, `f_c(k)=ColumnLogProb(c | Q·r_k)` (rate-scaling
  = BRANCH-LENGTH scaling `t↦t·r_k`, exact since `e^{(r_kQ)t}=e^{Q(r_k t)}`); the Rate4Site score is the
  posterior-mean RELATIVE rate `r̄_c=Σ_k r_k p(k|c)` (grid mean 1 ⇒ r̄<1 conserved, r̄>1 variable) + a
  discrete central-95% band. LaTeX `\secref{rate4site}` (`\eqref{eq:rate4siteposterior}`/`rate4sitemean`,
  substitution appendix). `\cite{PupkoEtAl2002,MayroseEtAl2004}` (both verified, `note=` supporting quotes).
- `ts/substmodels/rate4site.ts` `buildRate4SiteConfig(base,{gammaK,gammaAlpha})` + `rate4SitePosterior`
  (per-site `{rateMean,rateLo,rateHi}`, `Rate4SiteLLCache` keyed on (α,K,branch-lengths)). Three
  `site-quantity` ReportSources in `plugin-reports.ts` (`--rate4site` → `<out>.rate4site{,-lo,-hi}.tsv`,
  trace-averaged). When `--sample-gamma` is active the readout reads the sampled α off each sample
  (`rates.gammaAlpha`), integrating the shape uncertainty out; else the fixed CLI α. **★ CORRECTION
  (2026-11-01): `--rate4site` is NOT fixed-alignment** — the earlier "FIXED-alignment" claim here (and the
  module header's) was wrong; a `--rate4site` run reports realign acceptances of 4/10, 7/7, 9/10. That is
  what exposed the alignment-blind `Rate4SiteLLCache` key (the issue-#43 shape, fixed 2026-11-01).
  CLI `--rate4site` / `--rate4site-classes` (K, default 4) / `--rate4site-alpha` (α, default 1).
- **Gates** (`rate4site.test.ts`): K=1 ANCHOR — every site r̄=1 EXACTLY, band=[1,1]; UNIFORM data ⇒ flat
  per-site rates; RECOVERY — a conserved block (all leaves equal) → r̄<1, a variable block (all leaves
  differ) → r̄>1, every conserved site slower than every variable site; band brackets the mean; sampled-α
  override. E2E CLI-verified (conserved cols 0.62<1, variable cols 1.30>1).
### MutSel mutation-selection codon model — SHIPPED (2026-07-10, spec-first)
- **The mechanistic alternative to the GY94 ω models**: a codon substitution `i→j` (single-nt
  neighbours) is `Q_ij = μ_ij·S_ij` = a nucleotide MUTATION rate (HKY: `μ_ij=φ_b·(ts?κ:1)`) × the
  Halpern-Bruno mutation-selection FIXATION term `S_ij=(F_j−F_i)/(1−e^{−(F_j−F_i)})` on per-amino-acid
  scaled fitnesses F (Halpern-Bruno 1998 / Yang-Nielsen 2008 FMutSel; the swMutSel amino-acid-fitness
  family). AMINO-ACID-level: every codon inherits its AA's fitness ⇒ synonymous changes are neutral
  (`S=1`); 20 AA fitnesses, 19 free + one reference pinned to 0. LaTeX `\secref{mutsel}` in
  `doc/tex/substitution.tex` (`\eqref{eq:mutselrate}`/`mutselstationary`; substitution standing
  exemption). `\cite{HalpernBruno1998,YangNielsen2008,GoldmanYang1994}`.
- **Reversible w.r.t. `π_i ∝ π^mut_i·e^{F_i}`** (`π^mut ∝ ∏φ`, restricted to sense codons) — proved from
  mutation reversibility + the fixation identity `e^{F_i}S_ij=e^{F_j}S_ji`; the CORRECT stationary is
  passed to `DenseRateMatrix` so `getEqmProbs` + root-independence hold. `ts/substmodels/mutsel.ts`
  `buildMutSelRateMatrix(fitness20, κ, nucFreqs4)` + `fixationTerm` (removable singularity `S(0)=1`,
  Taylor branch for tiny |d|, `Util.expm1` else). `mutSelPrior` owns `mutsel.fitness` (len-20, ref pinned)
  + optional `mutsel.kappa`; overrides `'substitution-felsenstein'` via `computeLogSub`. Moves:
  `fitnessSlide` (per-AA ADDITIVE symmetric RW ⇒ logHR 0; picks a random free AA; N(0,sd) prior) +
  `kappaSlide` (mult-log RW). `FactorPluginDescriptor` (`alphabetKinds:['codon']`, outputs
  `['scalar-posterior']`); CLI `--sample-mutsel` (61-codon; FIXED alignment; `--sample-mutsel-kappa`,
  `--mutsel-fitness-sd`, `--mutsel-nuc-freqs` [default: derived from the codon model composition]);
  term-codec `mutSel` (self-contained, no ctx.base).
- **Reductions/gates** (`mutsel.test.ts`): FLAT fitness ⇒ `Q` = the pure nucleotide-mutation codon
  process (12-dp bit-check vs an INDEPENDENT mutation-matrix builder) + stationary = π^mut; reversibility
  `π_iQ_ij=π_jQ_ji` <1e-12 for a general fitness vector (load-bearing); rows-sum-zero, unit-rate,
  fixation identity `S(d)/S(−d)=e^d`, override==computeLogSub, additive-symmetric slide + wiring. DB gate
  `_stat_db_mutsel.test.ts`: the fitness slide reproduces the 2-free-fitness (Lys/Asn) posterior marginals
  vs a bilinear-interpolant reference (the `_stat_goldman_yang_omega_db` methodology; MCMC-vs-interpolant is
  exact at any grid resolution; SMOKE-tunable `MUTSEL_DB_GRID_N`/`MUTSEL_DB_ITERS`).
- **CODON-LEVEL fitness + site-heterogeneous MutSel-CAT — SHIPPED (2026-07-10, spec-first).**
  (1) **Codon-level** (`--mutsel-fitness codon|aa`, default `aa` byte-identical): `buildMutSelRateMatrixCodon`
  (60 free sense-codon fitnesses ⇒ synonymous codons may differ = codon-usage selection, Yang-Nielsen
  FMutSel) + `codonFitnessFromAA` broadcast; `mutSelPrior({fitnessMode})` generalises the reference/free
  indexing. `buildMutSelRateMatrix(aaF) ≡ buildMutSelRateMatrixCodon(codonFitnessFromAA(aaF))` is
  Object.is-exact (the AA level is the synonymous-constant special case); codon-level reversibility <1e-12;
  DB `_stat_db_mutsel_codon` (synonymous AAA/AAG recovery). (2) **Site-heterogeneous MutSel-CAT**
  (`--sample-mutsel-sites <K>`, `ts/substmodels/mutsel-sites.ts` `mutSelSitesPrior`, `\secref{mutselsites}`):
  FIXED-K mixture of K SAMPLED amino-acid fitness profiles with a per-column class + conjugate Dirichlet
  weights + per-class additive fitness slides (the codon-site-ω / CAT pattern, mixing axis = a full fitness
  profile) + per-site empirical-Bayes profile readout (`mutSelSitesClassPosterior`). K=1 substitution factor
  is BIT-IDENTICAL to global MutSel (Object.is — same root/BuildMSA order). DB `_stat_db_mutsel_sites`
  (closed-form class-pair posterior for the (z,w) Gibbs [fixed profiles] + K=1 fitness-slide recovery vs the
  bilinear interpolant). term-codec `mutSelSites`; factor `mutsel-sites`. `\cite{RodriguePhilippeLartillot2010}`.
  **Deferred (named):** a full DIRICHLET PROCESS over the profiles (unbounded K + concentration prior — the
  exact Rodrigue-Philippe-Lartillot 2010 model; a large increment over the fixed-K MVP); codon-level per-site
  profiles; ML/sampled nucleotide mutation freqs; moving alignment (v1 fixed).

### F2.5b (TKF-DP column clustering) — SHIPPED (cap-2 Potts + cap>2 dynfield)
- LaTeX Appendix B (`\secref{tkfdp}`) is the definitive cap-2 spec (marginalised over
  per-column class assignments; cap-2 approximation to the Large & Holmes (2026) TKF-DP).
- **Cap-2 Potts SHIPPED** (`ts/cluster/column-crp.ts` etc., `--sample-tkfdp`, DP-0…DP-7
  incl. the `T_coup` replica axis; DB+SBC-gated, Rust/WASM pair-CTMC kernel).
- **Cap>2 dynamic latent field SHIPPED** (`ts/cluster/column-dynfield.ts`,
  `--sample-dynfield`, LF-0…LF-7 incl. Rust/WASM/WGSL perf port + SBC; exact, polynomial).
- **Archetype-DP rewrite — Increment A + DB-exact HR-Gibbs SHIPPED (2026-07-02, sync with ~/tkf-dp).**
  The free `(K_c,L,A)` `piField` tensor is replaced by an ARCHETYPE indirection
  `piField[c][θ]=piArch[archAssign[c][θ]]` (a second DP over a shared vocabulary of K_a archetype
  stationaries; `ts/cluster/dynfield-archetype.ts` `materialisePiField`), so the per-rate ELBO is
  UNCHANGED — only the prior over the (c,θ)→stationary map + which params the moves touch change.
  New slots `dynfield.{piArch,archAssign,rhoArch,alphaArch}`; a stale `dynfield.piField` read throws
  (codec migrated). **The DB-EXACT tempered block HR-Gibbs** (`dynfield-hr.ts`/`dynfield-hr-accum.ts`,
  `PiArchBlockGibbsOperator`): the SECRET-DESTINATION augmentation makes `π^(k)~Dir(κπ̄+N^(k))` an exact
  conjugate draw (vs the F81-only MAP), TEMPERED via `block-gibbs.ts:subSimplexBlockAlpha` (fixed
  data-size-independent concentration S≈8–80, adaptive) and **kind:'mh'** (the reverse-E-step firewall
  corrects the tempering exactly — the crux: a `kind:'gibbs'` draw was EMPIRICALLY 31% biased off-F81,
  exact once metropolized). `rhoChainGibbs` also metropolized. **α_prior (archetype-stationary Dirichlet
  base) = 0.5 = SPARSE** (Ian, 2026-07-02, REVERSING the earlier Laplace 2.0): the sparsity is DELIBERATE
  — it keeps the archetype stationaries distinct; a flat/Laplace base (α≥1) blurs them and the vocabulary
  COLLAPSES. The α<1 fractional-count NaN hazard is handled by CLAMPING (not by inflating α): `block-gibbs.ts:
  subSimplexBlockAlpha` now floors the effective concentration `α+count` at 1e-300 (was a throw — the clamp is
  symmetric ⇒ DB-safe) + `logDirichletDensity` floors the density argument x at 1e-12 for α<1.
  **Master reduction** (`K_a=K_c·L_max` + identity arch ⇒ bit-identical to the free-tensor model, 12dp
  Object.is) + augmented-Dirichlet π^(k) DB (off-F81 TV=0.0069) + ρ_chain grid-DB (0.08%) + closed-form-HR
  bit-check + SBC depth-1 (1.78e-15) all green.
- **Increments B & C (Γ+I rate axes) SHIPPED (2026-07-02).** B = per-CLUSTER field-flip-rate Γ+I (discretised-Γ
  quantile-MEANS + inv atom, OUTER logSumExp over bins); C = per-SITE substitution-rate Γ+I (per-column, threaded
  inner). `ts/cluster/dynfield-{field,site}-rate.ts` + `dynfieldBlockLogLikMarginalised`; HOST-PRECOMPUTE bakes C
  into every `branchP` builder (kernel/WASM/WGSL UNTOUCHED — no rebuild). Both bit-identical to base at K=1,p_inv=0
  (Object.is). Ops `dynfield.{field,site}Rate{Alpha,Pinv}Slide` (RW-MH, default weight 0 = off). CLI
  `--dynfield-{field,site}-rate-bins/-alpha/-pinv` + `--weight-dynfield-{field,site}-rate`. Spec: the
  `\secref{tkfdp-dynfield}` amendment (archetype-DP + B/C, under the scoped exemption) is APPLIED. DB gates:
  B (α_γ 2.061 vs 2.037, p_inv 0.470 vs 0.461), C (α_γ 2.054 vs 2.018, p_inv 0.488 vs 0.477), piArch regression PASS.
- **Archetype SPLIT-MERGE (full Jain-Neal MH) SHIPPED (2026-07-02, spec-first, workflow-designed).** The
  escape from a collapsed-archetype mode that single-cell reassignment can't reach under the sparse α=0.5.
  UNLIKE ~/tkf-dp (whose split-merge is a stochastic-EM HILL-CLIMB on the multinomial-SS proxy), the EvolMoves
  MCMC needs the **full reversible MH acceptance against the TRUE dynfield posterior**. LaTeX `\secref{tkfdp-dynfield}`
  `\eqref{eq:archsplitmerge}` (scoped exemption). `ts/cluster/dynfield-split-merge.ts` `ArchSplitMergeOperator`
  (kind:'mh', `dynfield.archSplitMerge`): random-pair {i,j} cell selection (same-arch⇒split, diff⇒merge; q_select
  1/C(M,2) cancels); **restricted-Gibbs scan** for the split assignment (NOT 2-means — deterministic ⇒ no tractable
  q); augmented-conjugate row draws `Dir(α+N^(k)(A'))` + the **reverse-E-step FIREWALL** against the true block
  Felsenstein (the PiArchBlockGibbs discipline — the FOUR count-state table is the central pin); freed dead-slot row
  **redrawn from + scored against Dir(α)** (never a Dirac — the absolute-continuity landmine); **RANDOMISED
  k_dead among all free slots + cell-order anchoring** (the mixing fix — see the mixing note below; the ONE
  net-new acceptance term is `+log F_free` evaluated at the MERGED endpoint in BOTH directions, F at the split
  state x' breaks the bit-check by exactly log(F/(F−1))≈0.693);
  **FIXED-dimension MH, no Jacobian** (the RJMCMC framing was a trap). Operator returns ONLY the q-ratio; runner
  adds ΔLL(true block)+Δprior. v1 untempered, `splitMergeRowTemper` τ knob (default 1) for the sparse-α peaked
  regime. **archReassignGibbs forced OFF when split-merge on** (F81-exact only ⇒ would bias the composite; loud
  throw if both explicitly >0). CLI `--weight-dynfield-split-merge` / `--dynfield-split-merge-row-temper`.
  **The decisive gate: the `log A_split = −log A_merge` bit-check residual = 0.000e+0 (EXACT)** — this + the
  acceptance being scored against the TRUE target via the runner PROVES REVERSIBILITY/DB (⇒ correct convergence
  ON the reachable component — but NOT ergodicity; the reachability defect below is exactly the gap the bit-check
  can't see), so it is the proof, the gate a backstop ([[reason-dont-experiment-for-db]]). Plus involution +
  self-reject guards (`dynfield-split-merge.test.ts`) + the DB gate `_stat_dynfield_arch_split_merge_db` (A=3
  off-F81, K_a=3, both α=2.0 and 0.5): near-exact **flux-balance** |split−merge accepts|/total ≈ 2–5e-5 (the
  decisive stationary-DB signal), the **proxy-leak discriminator** (chain tracks the TRUE Felsenstein IS ref, NOT
  the multinomial proxy — at α=0.5 true 0.150 vs proxy 0.423), violations=0. `\cite{JainNeal2004}`.
- **Mixing fix (A) randomised-k_dead SHIPPED (2026-07-02, workflow-designed).** The original deterministic
  lowest-empty-**above-parent** k_dead was a MOVE-GRAPH REACHABILITY DEFECT, not just slow mixing: splits
  self-rejected entirely on collapsed high-index configs (e.g. `[2,2,2]` — the free slots sit BELOW the parent),
  so the config marginal was biased (reversible ≠ ergodic — the bit-check + flux-balance can't see a reachability
  hole). Randomising k_dead uniformly among ALL free slots + cell-order anchoring (i=parent, j=child; drop the
  min/max + above-parent guards) makes the split↔merge bijection guard-free and the graph connected — DB-exact
  (bit-check residual 0.000e+0 INCLUDING k_dead BELOW parent, the config v1 forbade; wrong-F firewall PIN fires at
  log 2). Config-TV **α=2.0 0.098→0.0691** (the reachability fix); α=0.5 0.163 (the now-ergodic chain still mixes
  slowly at the sparse peaked rows — needs the deferred adaptive-τ, split-accept NOT collapsed at 22.6k). **(B)
  targeted-selection WIRED default-OFF** (`splitMergeSelectEps` default 1 = uniform, bit-identical; `--dynfield-split-merge-target`
  sets ε=0.1 — the biased pair-select density enters q symmetrically both ways, DB-exact, a protein-scale lever
  with no gain at the K_a=3 gate).
- **Deferred (named):** adaptive τ (the sparse-α=0.5 mixing lever — auto-tune `splitMergeRowTemper`; the design
  deferred it since split-accept is not collapsed); multi-sweep JN launch (proposal quality at protein |S|);
  incremental per-affected-block ℓ_block for large alignments; a joint
  (archAssign,ρ_arch) move; split-merge SUBSUMING archReassignGibbs entirely (a fully-DB-exact off-F81 assignment
  kernel — v1 just disables reassign when split-merge is on); CLI K_a exposure; eigendecomp-reuse for C (perf).
  Remaining (downstream, NOT F2.5b): cross-family pooled-H fitting → F2.8.

### F2.5 (CAT / PhyloBayes DP site-profile mixture) — CAT-Poisson SHIPPED + DB-validated (2026-07-01)
- **Spec-first**: LaTeX `\secref{cat}` is the definitive spec (the site-class DP that
  `\secref{tkfdp}` truncates — CRP/Ewens prior, per-class F81/Poisson equilibria, Neal
  Algorithm-8 non-conjugate reassignment with singleton-reuse, profile resample =
  CAT-Poisson case of `\secref{subparamgibbsmix}`, α slice; `\cite{Neal2000}` added).
  Applied from `doc/archive/proposals/cat-latex-amendment.md` (approved).
- **Plugin** `ts/cluster/cat.ts` (`catPoissonPrior`, a third sibling of
  `columnCRPCap2Prior`/`columnDynfieldPrior`) + `ts/cluster/cat-moves.ts`: owns
  `column.catClass` (coord-key→class), `cat.profiles` (growable per-class π),
  `cat.alphaZ`; overrides `'substitution-felsenstein'` (per-column F81 mixture, one
  prefels per occupied class — the MixDom pattern). `buildF81PoissonQ` = the
  uniform-exchangeability case of `buildGtrRateMatrix`.
- **Operators**: `cat.reassignGibbs` (Neal Alg-8 DP reassignment sweep; kind:gibbs),
  `cat.profileSlide` (per-class Dirichlet-RW MH; kind:mh), `cat.alphaZSlice`.
- **`--sample-cat`** (owns the substitution factor ⇒ mutually exclusive with
  `--gtr`/`--sample-cmixture`/`--mixdom`/`--sample-mixdom`/`--sample-tkfdp`/
  `--sample-dynfield`/`--sample-gy-omega`/`--mixfrag`; FIXED-ALIGNMENT v1). Term-codec
  round-trip (needs ctx.base).
- **Validated**: `cat.test.ts` (F81 reversibility, no-op reduction = base `computeLogSub`,
  per-column dispatch, operator validity) + `_stat_cat_db.test.ts` (the reassign+profile
  sampler reproduces the EXACT DP-mixture partition posterior on a 2-column fixture:
  MC-integrated G_0 marginals × the 1:α CRP ratio, |Δ|<0.035).
- **Moving-alignment column repair SHIPPED (2026-07-10, spec-first).** CAT now co-samples the
  alignment: `ts/cluster/cat-repair.ts` `catColumnChangingRepair` is the term's `onHistoryProposed`
  (+ `realignDecoupledFactors:['substitution-felsenstein']`), the born-only CRP re-seat
  (`\secref{cat-moving-align}`, the TKF-DP `repairBookkeeping` sibling minus coupling): the realign
  is scored DECOUPLED (base Felsenstein), persisting columns carry their class by lossless coord key,
  born columns seat from the CRP PRIOR predictive, and the Hastings correction `\eqref{eq:catrepairhr}`
  (class-aware ℓ correction + crp projectivity ratio + G_0 profile-draw terms) cancels the runner's
  Ewens+Dirichlet priorDelta ⇒ net accept = ΔL_CAT (`\eqref{eq:catmovingaccept}`). CLI enables
  alignSubtree/alignBranch/alignNode (topology still off). Gates: `cat-repair.test.ts` (born-seat
  reverse-density identity on born + destroyed fixtures; fixed-alignment fields-inert bit-identical) +
  `_stat_db_cat_moving_align.test.ts` (exact profile-marginalised (alignment⊕partition) oracle). Also
  hardened `cat.profileSlide` against the κ·π→0 Dirichlet-density blowup (non-finite HR ⇒ clean reject).
- **Data-informed profile move SHIPPED (2026-07-10, spec-first, opt-in).** The uniformization/
  expected-count-Dirichlet analogue of the blind `cat.profileSlide` (`\secref{cat-datainformed-profile}`
  in `doc/tex/substitution.tex`, appendix waiver): `cat-moves.ts` `catProfileInformedOperator`
  (`cat.profileInformed`, kind:'mh') proposes a class equilibrium from the DATA in that class's columns
  — `π'~Dir(n(π))`, `n(π)_a = δ + Σ_col[observed-leaf votes + posterior root-marginal under Q^(π)]`
  (`\eqref{eq:catoccupancy}`, exact Felsenstein `computeFelsensteinMatrix`) — for far faster profile
  mixing at protein scale. **Exact DB by the reverse-E-step FIREWALL** (mirrors the dynfield
  `PiArchBlockGibbs` discipline, minus the augmentation): the occupancy `n(·)` is DETERMINISTIC, so the
  proposal Hastings ratio `logDir(π;n(π'))−logDir(π';n(π))` (`\eqref{eq:catinformedhr}`) recomputes the
  SAME E-step at the proposed π' (the reverse E-step) ⇒ DB holds for ANY occupancy statistic — its
  quality only affects mixing, never the stationary law (a wrong statistic would merely mix like the
  blind walk, could NOT bias). CLI `--weight-cat-profile-informed` (default **0** = off ⇒ the operator
  is not even registered ⇒ shipped CAT byte-identical). Gates: `cat-informed-profile.test.ts` (opt-in
  registration + OFF trajectory bit-identical + MH-shape) + the decisive `_stat_db_cat_informed_profile.test.ts`
  (single fixed class; the informed move ALONE reproduces the exact profile posterior
  `p(π)∝Dir(a_π)Πf_c(π)` vs an INDEPENDENT importance sampler — per-component mean + π₀ marginal TV<0.05).
  `\cite{HolmesRubin2002,LartillotPhilippe2004,Neal2000}`.
- **Deferred** (`\secref{cat-scope}`): topology co-sampling (v1 realigns only), CAT-GTR
  (shared sampled ρ over DP classes), the cross-eval per-(column,class) likelihood cache (F5.10);
  the informed move's occupancy could be enriched with all internal-node marginals via an outside pass
  (a strictly-optional mixing refinement — DB is already exact for the leaf+root occupancy).

### F3.2 (time-tree representation) — Phase 1 migration complete (2026-06-11)
- Branch lengths now flow through canonical `'tree.branchLengths'` slot in
  `ChainState.extra` via the `branchLengthsFromState(extra, tree, base)` factory.
  All operators (TreeScaling, BranchSliding, PG, PGA, NNI, NNIAlign, AS, AB, AN)
  write via `proposedExtra` instead of mutating `history.branchLength` directly.
- Attachment-point logic factored out of PG/PGA/NNI/NNIAlign into
  `proposeAttachmentPoint(rng, history, nniOnly)` — Mode 2 (time-tree) extends
  the signature with `currentExtra` for state-aware time-validity filtering.
- **Bit-identicality regression test** (`branch-length-migration-bit-identical`)
  pins the post-migration chain trajectory; golden trace captures every move's
  logHR + post-move branch lengths in hex-encoded f64 for bit-exact comparison.
  Apply this pattern to any future state migration (see `doc/migration-playbook.md`).
- Phase 2 (actual time-tree mode: nodeTimes, clockRates, root, tree priors,
  Mode-2 operators) deferred to F3.1/F3.4 work.

### F3 Yule (pure-birth) tree prior — SHIPPED (2026-07-01, spec-first)
- LaTeX `\secref{yuleprior}` (approved amendment): the pure-birth diversification prior
  the coalescent's `\secref{otherpriors}` placeholder anticipated. Density (crown-
  conditioned, interval-backbone) `log p = (N-2)logλ − λL`, L = total tree time-length;
  Option-1 root-age Exp prior sets the scale. `\cite{Yule1925}`; Nee1994/Stadler2009
  named for the deferred BD (`\secref{bdpriors}`).
- `ts/timetree/yule.ts` `yuleTerm`: `ownsTreePrior` sibling of `constantCoalescentTerm`;
  owns `yule.lambda`; `yule.lambdaGibbs` samples the EXACT conjugate
  `Gamma(N-1, L+lambdaPriorRate)` (Erlang). `yuleTermFixedLambda` for DB tests.
- CLI `--yule` (implies `--time-tree`; mutually exclusive with `--masco`; selected as the
  Mode-2 genealogy prior via the same if/else that picks MASCO vs coalescent);
  `--yule-lambda-prior` / `--yule-root-prior` / `--weight-yule-lambda`. term-codec `yule`.
- Tests `yule.test.ts` (density, tree stats, logProb, conjugate λ-Gibbs mean/var).

### F3 constant-rate birth-death (crBD) tree prior — SHIPPED (2026-07-01, spec-first)
- LaTeX `\secref{bdpriors}` (approved amendment): the death-augmented generalisation of
  the Yule. Origin-conditioned reconstructed-tree density `\eqref{eq:bddensity}`
  `log p = N logρ + (N-1)logλ + 2 log p_1(t_1) + Σ_{i≥2} log p_1(t_i)`, with the two
  process functions `\eqref{eq:bdfunctions}` `p_0`(extinction), `p_1`(propagator),
  r=λ−μ; survival conditioning subtracts `2 log(1−p_0(t_1))`. Reduces to the ORIGIN
  form of the Yule `(N-1)logλ − λL` at μ=0,ρ=1 (bit-checked). `\cite{Nee1994,Stadler2009}`.
- `ts/timetree/birth-death.ts` `birthDeathTerm`: `ownsTreePrior` sibling of the Yule;
  owns `bd.diversification` (d=λ−μ, Exp prior, multiplicative-slide MH) + `bd.turnover`
  (ε=μ/λ, Uniform(0,1) prior, logit-slide MH) — the identifiable reparameterisation;
  NO closed-form conjugate under μ>0, so both are Metropolis. ρ fixed (default 1).
  `birthDeathTermFixed(λ,μ)` for DB / reduction tests; exports `bdP0`/`bdP1`/
  `birthDeathLogDensity`/`birthDeathTreeStats`/`lambdaMuFromDiversificationTurnover`.
- CLI `--birth-death` (implies `--time-tree`; mutually exclusive with `--yule` / `--masco`;
  same genealogy-prior if/else); `--bd-diversification-prior` / `--bd-sampling-fraction` /
  `--bd-root-prior` / `--weight-bd-{diversification,turnover}`. term-codec `birthDeath`.
- Tests `birth-death.test.ts` (p_0/p_1 closed forms + the `p_1=e^{−rt}(1−p_0)²` identity,
  density, Yule-reduction bit-check, reparam round-trip, logProb, slide HRs) +
  `_stat_bd_db.test.ts` (the (d,ε) slides DB-validated to marginal TV < 0.04 against an
  INDEPENDENT importance-sampling reference — cf. [[exact-grid-unreliable-for-ridge-posteriors]]).

### F3 fossilised birth-death (FBD, serially-sampled) — SHIPPED (2026-07-01, spec-first)
- **The through-time-sampling sibling of crBD** — the forward-time counterpart of the
  serial coalescent. LaTeX `\secref{fbd}` lives in the **phylodynamics appendix**
  (`doc/tex/phylodynamics.tex`, `\input` by main.tex; see the phylodynamics-exemption note
  below). Density `\eqref{eq:fbddensity}` (removal-on-sampling, r=1, NO sampled ancestors):
  `log P = N0 logρ + (N−1)logλ + Nψ logψ + log q(t_root) + Σ_internal log q(t_i) − Σ_serial log q(y_j)`,
  process functions `\eqref{eq:fbdfunctions}` `E(τ)` (no-sampled-descendant, `E(0)=1−ρ`) and
  `q(τ)=4e^{−c1τ}/D²` with `c1=√((λ−μ−ψ)²+4λψ)`, `c2=−(λ−μ−2λρ−ψ)/c1`. At ψ=0,ρ=1 collapses
  EXACTLY to crBD `p_0`/`p_1` (⇒ FBD→crBD→Yule bit-check). `\cite{Stadler2010,HeathHuelsenbeckStadler2014,MacPhersonEtAl2022,Gavryushkina2014,Stadler2013}`.
- `ts/timetree/fbd.ts` `fbdTerm`: `ownsTreePrior` sibling; reuses crBD `bd.diversification`
  (d) + `bd.turnover` (ε) slides (⇒ λ>μ, the fossil-calibration regime; R_e<1 is BDSKY's
  job) + OWNS `fbd.serialRate` (ψ, Exp prior, multiplicative-slide MH). Serial (dated) tips
  = leaves with age>0 (via `--dates`); extant = age 0 (ρ-sampled). `fbdTermFixed(λ,μ,ψ)` for
  DB/reduction tests; exports `fbdC1C2`/`fbdE`/`fbdLogQ`/`fbdLogDensity`/`fbdTreeStats`. FBD
  and crBD use DIFFERENT ρ<1 conventions (crBD Stadler-2009 substitution; FBD Stadler-2010
  c1/c2), coinciding at the default ρ=1.
- CLI `--fbd` (implies `--time-tree`; mutually exclusive with `--birth-death`/`--yule`/`--masco`;
  same genealogy-prior if/else); `--fbd-diversification-prior` / `--fbd-serial-rate-prior` /
  `--fbd-sampling-fraction` / `--fbd-root-prior` / `--weight-fbd-{diversification,turnover,serial-rate}`.
- Tests `fbd.test.ts` (E/q closed forms + ODE cross-checks, the two q forms agree, the
  crBD/Yule reduction bit-check, density assembly, term logProb, slide HRs) + `_stat_fbd_db.test.ts`
  (the (d,ε,ψ) slides DB-validated on a DATED tree to marginal TV < 0.05 vs an INDEPENDENT
  importance-sampling reference).
- **FBD sampled ancestors (r<1) — tree-prior level SHIPPED (2026-07-10, spec-first).** LaTeX
  `\secref{fbdsa}` (phylodynamics appendix): the Gavryushkina et al. 2014 removal-probability
  `r<1` generalisation. A serial sample is removed on sampling with prob `r`, else continues as a
  DEGREE-2 **sampled ancestor**. Density `\eqref{eq:fbdsadensity}` (`fbdLogDensitySA`): a terminal
  fossil at age z now weights `ψ(r+(1−r)E(z))` (removal OR non-removal-then-no-sampled-descendant),
  a sampled ancestor weights `ψ(1−r)` (its propagator telescopes to 1). At r=1 the fossil weight is
  `ψ` and any SA gives `log 0=−∞`, so with zero SAs it reduces to `fbdLogDensity` (12-dp bit-check;
  the DEFAULT `fbdTerm`/`fbdTermFixed` path is byte-identical — still calls `fbdLogDensity`).
  `fbdTreeStatsSA` classifies SAs by an explicit `fbd.sampledAncestors` node-set (IntegerArray slot),
  NOT by degree (the degree-2 root stays a branching node). **The RJMCMC toggle**
  (`makeSampledAncestorToggle`, `SampledAncestorToggleOperator`): flips one serial sample (picked
  uniformly among the flip-invariant `nSerial+nSA` set ⇒ 1/count cancels) between a degree-1 terminal
  tip (parent branching node `p` at free age t_p) and a degree-2 SA on the grandparent edge
  (delete/reinsert `p`). Fixed-dimension-matched, Jacobian 1, proposal factor `∓log(t_g−t_f)` (the
  uniform t_p draw the reverse uses); the runner adds the `fbdLogDensitySA` target ratio. Self-rejects
  when the flipped node is the origin (no grandparent) or the fossil can't lie on the grandparent edge
  (t_f≤t_c). **DB-gated `_stat_db_fbd_sa`**: on a minimal leaf/SA fixture the two-mode target is
  closed-form (1-D quadrature over t_p); the toggle reproduces P(SA)=0.6431 (emp 0.6463) and the
  leaf-mode t_p mean 0.5586 (emp 0.5597). CLI `--fbd-removal-prob <r>` (default 1) / `--weight-fbd-sa`
  (default 0).
- **Degree-2-node likelihood integration — likelihood SHIPPED (2026-07-10); the SA toggle is DB-exact only
  on the library fixtures (rates fixed at 1, single column). From the CLI `--weight-fbd-sa>0` is REFUSED
  (issue #54, `fbdSampledAncestorUnsupportedReason`): on a real clocked, multi-residue run the toggle has no
  clock-rate RJ proposal density and its alignment carry is not an involution. Unblocking it needs a
  `\secref{fbdsa}` amendment (rate-draw density + identity-parent-alignment restriction).** A sampled ancestor is a DEGREE-2 **observed-internal** node (one parent + one child,
  its sequence pinned like a leaf's). The likelihood already handled it almost entirely — the
  Mode-2 degree-2 root proves the indel `(deg−1)` marginal-length correction is degree-generic, and
  Felsenstein keys "observed" off `seqs` membership (`ColumnResidues`), so an observed node WITH a
  descendant peels as `(observed emission)×(peel from descendant)` for free. Three surgical changes:
  (1) `history.ts:observedInternalNodes` (seqs-key × degree===2) + `isValidHistory` relaxed to admit
  degree-2 SA nodes in `seqs` (and 1-child in the binary check), GATED on that set ⇒ **no-SA histories
  byte-identical**; (2) `mcmc.ts` routes SA-carrying histories to the **TS** `ColumnLogProb` path (the
  WASM/WGSL kernel is not validated for observed-internal nodes) — WASM parity preserved for every
  no-SA history (`observedInternalNodes` empty ⇒ condition unchanged); (3) the SA toggle
  (`fbd.ts`) now carries the ALIGNMENT through the topology change — leaf→SA composes through the
  deleted parent `p` (`a_gf=a_gp∘a_pf`, `a_fc=a_pf^T∘a_pc`), SA→leaf reinserts `p` as a copy of `f`
  (`a_pf=id`) — plus `seqLen`/derived `branchLength`. Gates: `fbd-sa-likelihood.test` (degree-2
  `computeLogSub` == the hand-assembled d-separation factorisation `P(f→c)·Σ_r π_r P(r→f)P(r→D)`,
  INDEPENDENT of the pruning code; indel per-branch+degree-generic reconstruction; no-SA
  byte-identical + `observedInternalNodes` empty) + `_stat_db_fbd_sa` **end-to-end** variant (the
  toggle + t_p resample sample the correct (SA-status, t_p) joint WITH the real subst+indel active:
  P(SA) ref 0.4338 emp 0.4484, t_p mean ref 0.6258 emp 0.6245 @ 20k SMOKE). Spec: `\secref{fbdsa}`
  "Degree-2-node likelihood" paragraph (phylodynamics appendix, WAIVER). **Leaf⟺degree-1 touched:**
  ONLY `isValidHistory` (the seqs/leaf equality + binary-child count), gated on `degree===2 ∧ seqs.has`
  so it is inert without SAs. **Deferred (named):** the length-1/single-column fixture makes the toggle a
  deterministic Jacobian-1 involution (DB-exact); for multi-residue sequences with genuine indel DOF the
  p=copy reinsertion reaches only the `a_pf=id` slice, so full DB relies on companion realign moves — a
  self-contained RJMCMC alignment integral for the toggle itself is the remaining increment; a generative
  SA SBC. `\cite{Gavryushkina2014}`.

### F3/P0 birth-death skyline (BDSKY, R_e(t)) — SHIPPED (2026-07-01, spec-first)
- **The piecewise-constant FBD — the genomic-epidemiology R_e(t) estimator** (the roadmap's
  highest-value epi feature). LaTeX `\secref{bdsky}` in the phylodynamics appendix; density
  `\eqref{eq:bdskydensity}` = the FBD telescoped form with per-interval rates, via a
  boundary-matched E-recursion `\eqref{eq:bdskyrecursion}` (`c2_i` fixed by CONTINUITY of E
  across interval boundaries, not the closed form) + accumulated `logQ`. At L=1 bit-reduces
  to FBD. `\cite{Stadler2013,Gavryushkina2014,MacPhersonEtAl2022,LoucaPennell2020}`.
- **Design + math independently verified by a workflow** (4 agents): the E-recursion +
  reduction confirmed against an independent Gavryushkina/Stadler backward recursion (max
  err 2.7e-15 over a 2000-trial sweep incl. the subcritical R_e<1 regime).
- `ts/timetree/bdsky.ts` `bdskyTerm` (ownsTreePrior): epi reparam **R_e=λ/δ** (per-interval
  skyline, LogNormal prior), δ=μ+ψ (shared, Exp), s=ψ/δ (shared, Uniform) — removes FBD's
  λ>μ restriction (R_e<1 = declining epidemic). ρ default **0** (serial epidemic: the most
  recent tip is a ψ-sample, ρ-DEPENDENT extant/serial split). Equidistant intervals tied to
  root (dynamic, recomputed every logProb — no stale grid) OR explicit `changeTimes`.
  Operators: `bdsky.ReSlide` (per-interval, random-interval), `bdsky.deltaSlide`,
  `bdsky.sSlide`. `bdskyTermFixed` for tests; exports `bdskyLogDensity`/`bdskyTreeStats`/
  `intervalOf`/`equidistantChangeTimes`/`lambdaMuPsiFromReDeltaS`.
- CLI `--bdsky` (implies `--time-tree`; mutually exclusive with `--fbd`/`--birth-death`/
  `--yule`/`--masco`); `--bdsky-intervals` / `--bdsky-change-times` / `--bdsky-rho` /
  `--bdsky-re-sd` / `--bdsky-delta-prior` / `--bdsky-root-prior` / `--weight-bdsky-*`.
- Tests `bdsky.test.ts` — the correctness backbone is an INDEPENDENT numerical-ODE
  cross-check (integrating E'/logQ' interval-by-interval, sharing no code with the closed
  form) on a ≥3-interval tree + the L=1→FBD reduction + adversarial guards (intervalOf
  low-closed/rootAge→L−1, ρ=0 extant-tip −∞, subcritical D>0 guard, empty-interval inertness)
  — plus `_stat_bdsky_db.test.ts` ((R_e,δ,s) slides DB-validated on a 2-interval dated tree,
  TV<0.05 vs independent IS).
- **Louca-Pennell:** rates are piecewise-constant only (smooth is unidentifiable); keep the
  interval count modest.

### F3/P1a birth-death SIR (BDSIR, mechanistic R_e(t)) — SHIPPED (2026-07-01, spec-first)
- **BDSKY with the per-interval λ pinned by a deterministic SIR solve** (Kühnert et al. 2014),
  delivering **R_0, susceptible population N, prevalence I(t)** — which the free skyline can't.
  LaTeX `\secref{bdsir}`: `λ(t)=β·S(t)/N`, `dS/dt=−βSI/N`, `dI/dt=βSI/N−δI`, `S(0)=N−1`,
  `I(0)=1`; β=R_0·δ, δ=μ+ψ, μ=δ(1−s), ψ=sδ; `R_e(t)=R_0·S(t)/N` declines as S depletes.
  Density = the skyline `\eqref{eq:bdskydensity}` with SIR-pinned rates `\eqref{eq:bdsirrates}`
  (forward↔backward flip `t_fwd=origin−α`, YOUNG-EDGE collocation). `\cite{KuhnertEtAl2014,LoucaPennell2020}`.
- **Design + math workflow-verified**; the adversarial pass fixed real traps: (a) young-edge
  (not midpoint) collocation; (b) the reduction is a LIMIT (N→∞, residual ∝1/N) PLUS an EXACT
  bit-check via frozen S (I0=0 ⇒ S≡N ⇒ λ≡β=R_0δ) → constant-rate skyline; (c) λ non-decreasing
  into the past (no epidemic inversion); (d) per-step S∈[0,N]/I≥0 blowup guard → −∞, strict
  S>0 floor, reject N≤#tips; (e) **N FIXED by default** (weakly identified — R_0/N confound;
  sample opt-in with informative prior), R_0 prior median 2.
- `ts/timetree/bdsir.ts` `bdsirTerm` (ownsTreePrior): reuses `bdskyLogDensity`/`bdskyTreeStats`/
  `equidistantChangeTimes`; owns `bdsir.R0` (LogNormal) + `bdsir.delta` (Exp) + `bdsir.s`
  (Uniform) [+ `bdsir.N` if `sampleN`]; `sirSusceptibleVector` RK4 solve (pure, recomputed every
  logProb — never memoised). `bdsirTermFixed(R0,δ,s,N,{I0})` for the reduction tests.
- CLI `--bdsir` (implies `--time-tree`; mutually exclusive with the other tree priors);
  `--bdsir-intervals`/`--bdsir-population`/`--bdsir-sample-n`/`--bdsir-r0-{mean,sd}`/
  `--bdsir-delta-prior`/`--bdsir-rho`/`--bdsir-root-prior`/`--weight-bdsir-*`.
- Tests `bdsir.test.ts` (young-edge collocation vs independent RK4, exact I0=0 + N→∞ reduction,
  λ-monotonicity/no-inversion, RK4 convergence + blowup guard, N≤tips −∞) + `_stat_bdsir_db.test.ts`
  ((R_0,δ,s) slides DB, TV<0.05).

### F3/P3a PhyDyn (ODE-structured SIR COALESCENT, mechanistic R_e(t)) — SHIPPED (2026-07-02, spec-first)
- **The coalescent analog of BDSIR** (Volz), and the mechanistic sibling of the growth coalescent: a
  deterministic SIR pins the coalescent effective size `Ne(t)=I(t)²/(2f)=N·I(t)/(2β·S(t))`, delivering
  R_0, recovery rate γ, prevalence I(t). LaTeX `\secref{phydyn}` in `doc/tex/phylodynamics.tex` (standing
  exemption): pairwise coalescence rate `2f/I²`, `f=βSI/N`; SIR ODEs of `\eqref{eq:bdsirode}` but with
  **δ ≡ γ = PURE RECOVERY** — sampling is a coalescent tip process that does NOT remove infecteds
  (Ian-locked decision; the key difference from BDSIR's δ=μ+ψ). `\cite{Volz2009,Volz2012,VolzSiveroni2018,KuhnertEtAl2014}`.
- **Two Ian-locked decisions:** (1) a sampled origin `phydyn.origin` strictly ABOVE the root (SIR solved
  forward from origin, I(0)=1; Ne read in age coords via `t_fwd=origin−age`) — NOT origin=rootAge like
  BDSIR; (2) δ≡γ pure recovery (no ψ). **Reductions** (`\eqref{eq:phydynreductions}`): frozen S (N→∞) ⇒
  `Ne=Ne0·e^{−gα}`, g=γ(R_0−1) ⇒ the exp-growth coalescent `\eqref{eq:growthcoalexp}`; R_0=1 ⇒ constant-Ne
  serial coalescent.
- `ts/timetree/phydyn.ts` `phydynTerm` (ownsTreePrior): owns `phydyn.R0` (LogNormal) + `phydyn.gamma`
  (Exp) + `phydyn.origin` (Exp>rootAge) [+ `phydyn.N` if sampleN]; `sirTrajectory` RK4 (pure, never
  memoised); Route-A hazard accumulator `A=∫2βS/(N·I)` on the SAME RK4 grid + SAME interpolant as (S,I)
  (route-A vs route-B agree 4e-14); slides `phydyn.{R0,gamma,origin[,N]}Slide` (mult-log RW-MH).
  `phydynTermFixed` for DB/reduction tests. **Guards:** origin>rootAge else −∞; `I(age)<#lineages` over
  any interval ⇒ −∞ (tiny-epidemic pathology, not just I>0); subSteps auto-scaled to |g|·origin e-foldings.
- **The seed-validity landmine (smoke-test-caught, NOT in the DB gate):** `sampleInitial` MUST seed a
  valid-by-construction origin (above rootAge AND large enough that I(origin)≥#leaves) + R_0>1 (a growing
  epidemic — R_0<1 with multi-tip data is −∞, a support constraint). The v1 seed drew origin from the
  PRIOR (mean 1, tree-blind) ⇒ initial logProb −∞ ⇒ every move's ratio NaN at iter 0. Fixed: read
  rootAge/#leaves from the `partial` ChainState, seed `origin=max(rootAge·1.5, ln(#leaves)/g)+Exp`, bump
  geometrically until finite. The `phydynTermFixed` DB test set origin by hand and never hit this — the
  CLI smoke test did (see [[phydyn-seed-validity-landmine]]).
- CLI `--phydyn` (registry-driven, implies `--time-tree`; mutually exclusive with the other tree priors);
  `--phydyn-population`/`--phydyn-sample-n`/`--phydyn-r0-{mean,sd}`/`--phydyn-gamma-prior`/
  `--phydyn-origin-prior`/`--phydyn-substeps`/`--weight-phydyn-{r0,gamma,origin,n}`. No term-codec (Mode-2
  single-chain, like all tree priors). `TreePriorDescriptor` (outputs `['timed-tree','trajectory']`).
- Tests `phydyn.test.ts` (independent-RK4, route-A/B cross-check 9dp, frozen-S→exp-growth 1/N residual,
  R_0=1→serial-coalescent, RK4 convergence, I≥k + origin>root guards, seed-VALIDITY finite-logProb
  regression, wiring) + `_stat_phydyn_db.test.ts` ((R_0,γ,origin) slides DB, all TV<0.05 vs independent IS).
- **Deferred (named):** structured/multi-deme SEIR PhyDyn (coalescent analog of BDMM, reusing MASCO
  bookkeeping). **I(t) trajectory RENDERING is now SHIPPED** (2026-07-10; PhyDyn writes prevalence
  I(t_fwd), BDSIR writes R_e(age), the growth coalescent writes Ne(age) — all trace-averaged via the
  OutputType→renderer plumbing below). **P3b EpiInf v1 SHIPPED** (see its section below); **NEXT (queued):** BDMM-Prime trajectories.

### F3/P1b parametric growth coalescent (exp + logistic Ne(t)) — SHIPPED (2026-07-02, spec-first)
- **The deterministic-demography sibling of the skyline** — read a growth rate off dated genomes
  (the classic BEAST "Coalescent Exponential"/"Coalescent Logistic"). LaTeX `\secref{growthcoalescent}`
  in `doc/tex/phylodynamics.tex` (under the standing exemption): the coalescent
  `\eqref{eq:coalescentdensity}` with the constant Ne replaced by a PRESENT-ANCHORED (age from the
  most-recent tip; NO origin term) time-varying `Ne(t)`. `\cite{GriffithsTavare1994,PybusRambautHarvey2000,DrummondEtAl2005,Kingman1982}`.
- **The anchoring landmine** (adversarial-verified): the logistic must be PRESENT-anchored (τ=age,
  N0=present size) NOT origin-anchored (τ=origin−age, the BDSIR forward-time idiom) — copying BDSIR's
  flip is a category error (N0 would mean root-size, inconsistent with the exponential Ne0 + BEAST).
  Present-anchoring removes the entire never-memoize-origin machinery.
- **Exponential** (`\eqref{eq:growthcoalexp}`): `Ne(t)=Ne0·e^{−g·t}`, `log P = −(1/Ne0)B(g) −
  (N−1)logNe0 + g·Σt_j`, `B(g)=Σ_i C(k_i,2)(e^{gb_i}−e^{ga_i})/g`. At g=0, B(0)=S ⇒ BIT-IDENTICAL
  to the constant-Ne coalescent (the load-bearing regression, Object.is-verified). Ne0 keeps the
  Gamma conjugacy: `1/Ne0~Exp ⇒ Gamma(N, B(g)+rate)` exact Gibbs. **Logistic**: `Ne(t)=K/(1+q·e^{−g·t})`,
  q=(K−N0)/N0; `1/Ne` is affine+exponential ⇒ elementary closed form, evaluated in the numerically
  stable `expm1` form (the naive antiderivative catastrophically cancels as g→0, the regime the
  mean-0 g prior visits); g→0 ⇒ constant-N0. No conjugacy (3 RW slides). Both signs of K−N0 allowed.
- `ts/timetree/growth-coalescent.ts` `growthCoalescentExpTerm`/`growthCoalescentLogisticTerm`
  (ownsTreePrior siblings; owns `growth.Ne0`+`growth.growthRate` / `growth.N0`+`growth.K`+`growth.growthRate`;
  `growth.Ne0Gibbs` exact-Gibbs + `growth.growthRateSlide` ADDITIVE symmetric RW (g is signed, NOT
  multiplicative) + logistic `growth.N0Slide`/`growth.KSlide` multiplicative). `...TermFixed` for tests;
  exports `expGrowthIntervalIntegral`/`logisticIntervalIntegral`(expm1)/`growthCoalescent{Exp,Logistic}LogDensity`.
  **Refactored `coalescent.ts`**: new exported `coalescentIntervalList` (per-interval {k,a,b,w} in EXACT
  event order); `coalescentIntervals` DELEGATES so S stays Object.is-identical (MASCO + serial-coalescent
  DB depend on it — all green). `drawErlang`/`stdNormal` now exported from yule.ts/birth-death.ts.
- CLI `--growth-coalescent-exp` / `--growth-coalescent-logistic` (imply `--time-tree`, mutually
  exclusive with the other tree priors — the registry auto-wires via `selectTreePrior`, NO CLI edit
  needed) + `--growth-{exp,logistic}-*` priors/weights. Two `treePriorRegistry` descriptors (outputs
  `['timed-tree','trajectory']`). NO term-codec (Mode-2 single-chain, like fbd/bdsky/bdsir).
- Tests `growth-coalescent.test.ts` (g=0 exp BIT-identity Object.is + independent-quadrature density
  cross-check exp+logistic + logistic g→0 + `coalescentIntervalList` S-identity + Ne0 conjugacy vs
  neGibbs + present-anchor + sign/blowup finiteness) + `_stat_growth_coalescent_db.test.ts` (exp
  (Ne0,g) AND logistic (N0,K,g) slides+Gibbs DB-validated on contemporaneous AND dated trees vs an
  INDEPENDENT importance-sampling reference, TV 0.007–0.025 < 0.05).

### F3/P2 BDMM (multi-type / structured birth-death-migration) — SHIPPED (2026-07-02, spec-first)
- **The multi-type generalisation of BDSKY + the birth-death analog of MASCO** — lineages carry a
  discrete TYPE (deme/host/variant) with per-type R_e + between-type FORWARD migration; structured
  epidemics (spatial spread, host jumps, variant competition). LaTeX `\secref{bdmm}` in
  `doc/tex/phylodynamics.tex`. `\cite{StadlerBonhoeffer2013,KuhnertEtAl2016,ScireEtAl2022,MullerEtAl2017masco,MacPhersonEtAl2022}`.
- **The coupled E-system** (`\eqref{eq:bdmmEsystem}`): `dE_i/dτ = −(λ_i+μ_i+ψ_i+Σm_ij)E_i + λ_iE_i² +
  μ_i + Σm_ij E_j`, E_i(0)=1−ρ_i (migration COUPLES types ⇒ no scalar closed form ⇒ RK4, like BDSIR).
  The per-lineage g-propagator (`\eqref{eq:bdmmGsystem}`, K-vector): `dg_i/dτ = [2λ_iE_i −
  (λ_i+μ_i+ψ_i)]g_i + Σ_{j≠i} m_ij(g_j−g_i)`. **The g-migration cross-term is +Σm_ij g_j** (the
  agent's substantive correction to the design's −: g is a provably-non-negative conditional
  likelihood; the K=1 reduction is sign-agnostic so it couldn't catch it — settled by non-negativity).
  Tip one-hot `g_i(y)=ψ_i·δ_{i,type}`, merge `λ_i·g_a,i·g_b,i`, root `logSumExp_i(log π_i+log g_root,i)`
  − survival conditioning; per-step max-rescale for underflow.
- **FORWARD migration WITHOUT transpose** (adversarial landmine — distinct from MASCO's backward
  rates); asymmetric-migration fixtures in both a reduction test AND the DB gate catch a transpose.
- `ts/timetree/bdmm.ts` `bdmmTerm` (ownsTreePrior; reuses `bdskyLogDensity` reparam + `mascot`'s
  `leafDemes`/`migrationGenerator`/`PositiveVectorSlide`(now exported); RK4 E-grid recomputed every
  logProb, NEVER memoised). Owns `bdmm.Re`(len-K) + `bdmm.delta` + `bdmm.s` + `bdmm.migration`(len
  K(K−1) forward off-diag). K=1 bit-reduces to BDSKY to **7.8e-9** (cubic E-interp + M=max(400,250·nEvents)).
  CLI `--bdmm` (implies `--time-tree`; per-leaf types via `--bdmm-deme-data`, like MASCO; registry
  auto-wires; `--bdmm-rho`/`--bdmm-re-sd`/`--bdmm-mig-prior`/`--weight-bdmm-*`). NO term-codec (Mode-2).
- Tests `bdmm.test.ts` (E==fbdE K=1 to 1e-8, E-ODE self-consistency, K=1→BDSKY to 7.8e-9, MASCO limit
  + type/migration sensitivity with ASYMMETRIC migration, long-branch rescale finiteness, term wiring)
  + `_stat_bdmm_db.test.ts` ((Re-vec,δ,s,mig) slides DB-validated on a dated 2-type tree with
  ASYMMETRIC migration vs an INDEPENDENT IS reference, 6 marginals TV<0.05, ESS 6.6%).
- **BDMM-Prime incidence/prevalence trajectories — SHIPPED (2026-07-10).** `bdmm.ts`
  `bdmmPrevalenceTrajectory`: a deterministic mean-field per-type expected PREVALENCE readout (the
  multi-type sibling of the BDSIR/PhyDyn I(t) rendering), forward ODE `dI/dτ=[diag(λ−μ−ψ)+Gᵀ]I` seeded
  at the origin type-prior (uniform 1/K), incidence = λ_i·I_i; age axis present=0. Migration inflow uses
  the TRANSPOSE Gᵀ (inflow FROM j INTO i = m_ji), distinct from the density's g-system (G direct). A
  per-type `trajectory` ReportSource in `plugin-reports.ts` (`--bdmm` → `<out>.bdmm-prevalence.tsv`, one
  series per type via the NEW `TrajectoryPoint.series` multi-series extension of `trajectoryRenderer` —
  single-series callers byte-identical). DB-NEUTRAL (a trace readout; the density/sampler untouched).
  LaTeX `\secref{bdmm}` `\eqref{eq:bdmmprevalence}`; K=1 reduces to `exp(δ(R_e−1)(t_o−age))`. Tests
  `bdmm.test.ts` (shape/non-neg/K=1-reduction/migration-mixing/guards) + `trace-reports.test.ts` (e2e TSV).
- **Per-type time-skyline R_e(t) — SHIPPED (2026-07-10, spec-first).** LaTeX `\secref{bdmmskyline}`
  (phylodynamics appendix): per-type R_e is PIECEWISE-CONSTANT over L intervals (the multi-type
  generalisation of the BDSKY skyline). `bdmm.Re` is now length **L·K, interval-major** (`Re[ℓ·K+i]`,
  interval 0 = present). δ, s and the FORWARD migration matrix stay SHARED across intervals (scope-tight:
  R_e only). `bdmmEsystemSkyline`/`flowBranchSky`/`bdmmLogDensitySkyline` integrate interval-by-interval
  (E-grid `M` rounded to a multiple of L so equidistant boundaries land on grid nodes ⇒ no RK4 step
  straddles a rate jump; `flowBranchSky` splits each branch at crossed change-times), and each event
  contributes λ_i/ψ_i at `intervalOf(event age)` — exactly the BDSKY per-interval lookup. CLI
  `--bdmm-intervals <L>` (default **1** ⇒ constant R_e, byte-identical) / `--bdmm-change-times <t,...>`.
  **★ Load-bearing gate:** at L=1 `bdmmLogDensitySkyline(…,[],[lam],…)` is **BIT-IDENTICAL (Object.is)**
  to the constant `bdmmLogDensity` (`bdmm-skyline.test.ts`), so the old numbers cannot drift; degenerate
  L=2 (both intervals equal) matches L=1, genuine L=2 differs. DB gate `_stat_db_bdmm_skyline.test.ts`
  (L=2, the (Re^{(0)},Re^{(1)},δ,s,mig) slides DB-validated vs an independent IS reference on a dated
  2-type tree, ASYMMETRIC migration, 7 marginals TV<0.05; SMOKE-tunable `BDMM_SKYLINE_DB_ITERS`/
  `BDMM_SKYLINE_IS_N`). Prevalence/ancestral readouts run at L=1 (skyline versions deferred: prevalence
  uses the present-interval R_e; ancestral self-guards to empty at L>1).
- **Skyline δ/s/migration — SHIPPED (2026-07-10, spec-first).** The named extension of the R_e-only
  skyline: δ, s AND the forward migration matrix may ALSO be PIECEWISE-CONSTANT per interval, opt-in per
  axis (`--bdmm-skyline-delta`/`--bdmm-skyline-s`/`--bdmm-skyline-mig`; default shared ⇒ byte-identical).
  `bdmm.delta`/`bdmm.s` grow to length L; `bdmm.migration` to length L·K(K−1) (interval-major).
  `bdmmEsystemSkyline`/`flowBranchSky`/`bdmmLogDensitySkyline` gained an optional per-interval
  `migOffdiagSky` (undefined ⇒ the shared G reference is reused for every interval ⇒ Object.is-identical);
  per-interval δ/s already flowed through the existing per-interval `muSky`/`psiSky`, so only the TERM's
  slot shapes + the generalised δ/s slides (`len===1` ⇒ NO extra rng ⇒ byte-identical default) changed.
  Reductions (`bdmm-skyline.test.ts`): per-interval mig=[m,m] Object.is shared; equal-per-interval δ/s
  matches L=1; genuine per-interval δ/mig differ. DB gate `_stat_db_bdmm_skyline.test.ts` (2nd `it`, L=2,
  the per-interval δ/s/mig + R_e slides — 12 params — DB-validated vs an independent IS reference;
  SMOKE-tunable `BDMM_SKYD_DB_ITERS`/`BDMM_SKYD_IS_N`). LaTeX `\secref{bdmmskyline}` extended.
- **Sampled origin-frequency vector π — SHIPPED (2026-07-10, spec-first).** The root/origin type-prior
  can be a SAMPLED K-simplex (`bdmm.originFreq`, Dirichlet(α) prior, Dirichlet-RW MH `bdmm.originFreqSlide`
  — the `cat.profileSlide` pattern) instead of fixed uniform 1/K, so the origin type-distribution is
  inferred; enters `\eqref{eq:bdmmdensity}` in BOTH the root read-out and the survival conditioning. CLI
  `--bdmm-origin-freq` / `--bdmm-origin-freq-alpha` (opt-in, K≥2; default uniform ⇒ density BIT-IDENTICAL,
  Object.is-pinned). DB gate `_stat_bdmm_db.test.ts` (2nd `it`, asymmetric-leaf fixture: the slide recovers
  a NON-uniform π posterior vs an independent IS reference; SMOKE-tunable `BDMM_OF_DB_ITERS`/`BDMM_OF_IS_N`).
  LaTeX `\secref{bdmm}` extended.
- **Deferred (named):** ancestral-type reconstruction (`node-label`, needs the outside pass + a
  renderer); skyline ancestral/prevalence readouts (the density is skyline-complete; the node-label /
  prevalence readouts still run at L=1).

### F3/P3b EpiInf (exact stochastic-epidemic tree likelihood) — v1 SHIPPED (2026-07-10, spec-first)
- **The stochastic-trajectory counterpart of the DETERMINISTIC-SIR mechanistic priors BDSIR/PhyDyn**
  (Vaughan, Leventhal, Rasmussen, Drummond, Welch, Stadler 2019): the EXACT sampled-tree density under
  a STOCHASTIC epidemic, integrating over the hidden prevalence trajectory. LaTeX `\secref{epiinf}` in
  `doc/tex/phylodynamics.tex` (standing exemption; `\eqref{eq:epiinfode}`). `\cite{VaughanEtAl2019}`.
- **v1 SCOPE = the analytically tractable LINEAR birth-death-sampling limit.** With density-INDEPENDENT
  per-lineage rates (λI, δI, ψI) the hidden lineages DECOUPLE, the master equation is exactly solvable,
  and the tree density is analytic — exactly the serially-sampled BD density of `\secref{fbd}`. The two
  carriers `E(τ)` (no-sampled-descendant prob) + `logQ(τ)` (branch propagator) solve the EpiInf ODEs
  `dE/dτ=μ−(λ+μ+ψ)E+λE²`, `d(logQ)/dτ=2λE−(λ+μ+ψ)`, which `ts/timetree/epiinf.ts` `integrateEpiinfEQ`
  integrates by RK4 (pure, recomputed every logProb, NEVER memoised — a stale E/Q would break DB under
  the slides), assembled into `epiinfLogDensity`. Reparam (R_e=λ/δ LogNormal, δ=μ+ψ Exp, s=ψ/δ Uniform,
  ρ default 0 serial); the slides are the DB-proven BDSKY/BDSIR kernels ⇒ DB inherits. `epiinfTerm`
  (ownsTreePrior) + `epiinfTermFixed`; CLI `--epiinf` (registry-auto-wired, implies `--time-tree`); NO
  term-codec (Mode-2 single-chain); `TreePriorDescriptor` outputs `['timed-tree']` (v1 has no prevalence
  trajectory — nothing to render).
- **The age-0-serial-tip landmine:** at ρ=0 the most-recent tip is a ψ-sample at age 0 (bdskyTreeStats);
  logQ(0)=0 so it contributes nothing, but the required-age integration must SKIP age 0 (`logQat` returns
  0 for age 0, the serial-tip guard is `y≥0` not `y>0`) — the initial `y>0` guard made every ρ=0 term
  logProb −∞ (caught by the term-wiring test, not the direct-density reduction test).
- Gates: `epiinf.test.ts` — (1) REDUCTION ANCHOR: `epiinfLogDensity` equals `bdskyLogDensity` (L=1, ρ=0)
  AND `fbdLogDensity` (ρ=1) to integration accuracy (~1e-6); (2) INDEPENDENT cross-check: a fine
  forward-Euler integration of the SAME E-ODE agrees with the RK4 `integrateEpiinfEQ` (sharing no code),
  RK4 E/logQ match the FBD closed form, RK4 shows order-4 convergence — plus `_stat_db_epiinf`
  ((R_e,δ,s) slides DB vs an INDEPENDENT IS reference, the `_stat_bdsir_db` methodology).
- **Deferred (named, NOT dropped):** the genuinely stochastic density-DEPENDENT SIS/SIR case (finite N,
  nonlinear incidence β·S·I/N ⇒ the depleting susceptible pool COUPLES the lineages ⇒ no closed form).
  Vaughan et al. handle it with a PARTICLE FILTER — a Monte-Carlo (pseudo-marginal) tree-density estimate,
  incompatible with this project's deterministic exact-logProb / detailed-balance kernel WITHOUT a
  pseudo-marginal MCMC treatment (a distinct construction, out of scope for v1). BDMM-Prime trajectories
  are a separate multi-type increment. **NEXT (queued):** P3a structured/multi-deme SEIR PhyDyn; BDMM increments.

### F3 Yule + crBD generative SBC — SHIPPED (2026-07-01)
- **Both diversification priors now have a generative simulation-based-calibration test**
  (`_stat_yule_sbc.test.ts` χ²=3.8; `_stat_bd_sbc.test.ts` (d,ε) χ²≈3–5; both ≪ 16.27 crit).
- The truth `(θ⁰,tree⁰)` is drawn from the term's EXACT joint `∝ exp(term.logProb)` by
  self-normalised importance resampling (`__test_helpers__/tree-prior-sbc.ts`) — NOT a
  forward simulator: a numerical check (`doc/findings/tree-prior-generative-sbc-2026-07-01.md`)
  showed the crown-conditioned density's times-normaliser `Z_times(θ)` is θ-dependent
  (Yule `∝1/λ`; crBD varies with (d,ε)), so the joint's parameter-marginal is NOT the
  hyperprior — a naïve forward-simulator SBC would target the wrong joint. Importance
  resampling of `exp(logProb)` is simulator-free and density-consistent by construction.
- Envelope: interval widths `w_k` from a mixture of `Exp(λ_j k + rootRate)`; Yule uses one
  component (exact conditional, ess≈K), crBD needs a `{d, λ}` 2-component mixture (its peak
  time-scale runs ~1/d→~1/λ; a single rate collapses worst-case ess ~17×).
- Remaining F3 (task #24): FBD **sampled ancestors** (r<1, degree-2 + SA moves —
  `\cite{Gavryushkina2014}`); a generative calibration SBC (deferred — the calibration has
  no sampled hyperparameter, so it needs a node-age-recovery harness, not the param-SBC
  harness). (crBD-serial FBD itself is SHIPPED above; tip-dating + serial coalescent/MASCO shipped.)

### F5.5 Extension I (pluggable attachment-candidate policy) + F3.3 monophyly/calibration — SHIPPED (2026-07-01, spec-first)
- **Extension I** (`\secref{pluggableattach}`, approved amendment): the regraft kernel's
  attachment-candidate policy is pluggable — a term supplies `attachmentPolicy.candidateFilter`
  (a per-candidate feasibility predicate) which `reattachMTM` applies IDENTICALLY to the forward
  AND reverse candidate sets, so the support restriction is **DB-preserving by the
  support-restriction lemma**. Two LaTeX contracts: (1) arbitrary/learned candidate weights
  affect mixing not correctness (the MTM Hastings owns invariance — the NN-proposal firewall of
  `doc/proposals/nn-mcmc-proposal-plan.md`); (2) a symmetric feasibility filter preserves DB.
  Reconciled with the existing NN-MCMC plan: the neural regraft residual `f_θ` is a later
  `candidateScorer` on this SAME seam (NOT a general async term-Proposal). Wired for Mode-2;
  Mode-1 filter is a later increment.
- **0D neural-proposal-kernel groundwork — SHIPPED (2026-07-02, always-off).** The candidateScorer
  seam is now realised: `priors.ts` `AttachScorerCtx` + `attachmentPolicy.candidateScorer?:(ctx)=>Real`;
  `mcmc-runner.ts` `likelihoodWeightedAttachmentProposal(params,beta,candidateScorers=[])` folds the
  residual `f_θ` into BOTH scoreAll paths via `withResidual` (zero scorers ⇒ **bit-identical**, pinned by
  `candidate-scorer-bit-identical.test.ts`), + `scoreCarriedEdgeSub`, `MoveOutcome.reattachTrace?`,
  `MCMCConfig.logTrajectory?`. Featurizer `nn-features.ts` (FEATURE_SCHEMA_VERSION=1, 6 frozen scalars,
  invariance-tested — invariance is correctness-adjacent for a learned proposal), windowed-MSD reward
  `nn-reward.ts`, JSONL trajectory logger (`nn-trajectory-logger.ts` — relocated to the production tier
  2026-07-02, was `experiments/`) + replay harness (`experiments/nn-replay.ts`). The CHAIN stays
  bit-identical (no term supplies a scorer yet); DB-safety rests on the Extension-I firewall lemma
  (arbitrary candidate weights affect mixing not invariance). See [[carried-clv-scorer]] / the NN-MCMC plan.
- **0D → P0 (trajectory logging) SHIPPED (2026-07-02, pure sink, single-chain).** `--nn-log-trajectories
  <file.jsonl>` (`ts/cli/evolmoves.ts` + `options-spec.ts`) streams each regraft move's forward
  attachment-selection trajectory (candidate edges + selection logits + chosen index, one versioned JSONL
  row/move) via `MCMCConfig.logTrajectory` + the logger's `onProposal` — banking the offline training data
  (P2). Only the likelihood-weighted attachment policy (`--reattach-attach likelihood`, the default)
  records rows; refused loudly with `--replica`/`--families`/multi-chain-ASDSF (single-chain only,
  `--target-ess` OK). Off ⇒ both config hooks undefined ⇒ bit-identical (`cli-nn-log-trajectories.test.ts`
  end-to-end; `nn-trajectory-logger.test.ts` at the library level). The `candidateScorer` **spec is now
  APPLIED** under the **Amendment Waiver** (`[[amendment-waiver]]`, Ian 2026-07-02 — a per-topic exemption
  like the phylodynamics/substitution appendices: add spec in a SEPARATE appendix, approval-as-read, NEVER
  edit the main body / core DP moves): the NEW quarantined appendix `doc/tex/nn-kernel.tex`
  (`\secref{nnkernel}`/`\secref{nnresidual}`, `\input` by main.tex) formalises the additive-residual seam
  + the canonical-invariance obligation, REFERENCING (not editing) `\secref{pluggableattach}`. Design
  record: `doc/archive/proposals/nn-candidate-scorer-latex-amendment.md`. NEXT: P2 offline REINFORCE + RLOO on the logs.
- **Monophyly** (`ts/timetree/monophyly.ts`): `tree.ts` `mrca`/`isMonophyletic` (fixed a latent
  `Leaves(n,T,root)` = all-leaves bug); `monophylyConstraintTerm` enforces via the
  `candidateFilter` (primary, "at proposal construction") + a correct-root `logProb` indicator
  backstop (reads the DATED root from extra — max-id differs in Mode-2). `graftKeepsClades`
  predicate is correct-by-construction (collapsed candidate tree + `isMonophyletic`), validated
  vs brute-force full-tree. DB-validated: `_stat_db_monophyly_constrained` — VIOLATIONS=0
  (chain never leaves the constrained space) + flux maxDev 0.405<0.5 on the constrained space;
  unconstrained regression unchanged.
- **F3.3 node-age calibration** (`\secref{nodecalibration}`, applied amendment;
  `ts/timetree/calibration.ts`): `nodeAgeCalibrationTerm` scores `t_MRCA(S)` under the
  offset+family density `\eqref{eq:nodeagecalibration}` (lognormal/exponential/gamma/uniform/
  normal), BINDS S monophyletic, `providesTimeCalibration` (mandate source 2). Naive
  multiplicative composition — Heled&Drummond (2012) double-counting flagged as a documented v1
  approximation (correction deferred, shares FBD's conditioned-tree machinery). `\cite`s
  YangRannala2006/HeledDrummond2012/Hohna2016.
- CLI `--constraint "A,B|C,D"` (monophyly) + `--calibrate "A,B:family:params:offset"` (both imply
  `--time-tree`; start-of-run conformity check). Mode-2 single-chain ⇒ no term-codec needed.
- **Heled-Drummond correction + recovery test SHIPPED (2026-07-10, opt-in).** The naive multiplicative
  composition double-counts the calibrated age against the tree prior's OWN marginal on that node (the
  induced marginal = product, not the user's density). `nodeAgeCalibrationTerm` gains opt-in
  `treePriorMarginalLogDensity?(age,state)`; when present logProb SUBTRACTS it (conditioning the tree
  prior on the calibrated age ⇒ the calibration density is the ONLY prior there). Absent (default) ⇒
  naive, **bit-identical** (Object.is-pinned). `coalescent.ts` `coalescentRootAgeMarginalLogDensity`
  (the TMRCA hypoexponential `Σ Exp(C(k,2)/Ne)`, the "double-counted marginal") + `...MarginalProvider`.
  CLI `--calibrate-correction` under the DEFAULT constant coalescent: a **root-age** calibration (taxa =
  all leaves, EXACT) AND — **NON-ROOT internal-clade EXACT monophyly-conditioned marginal SHIPPED
  2026-07-10 (task #38)** — `coalescentMonophyleticCladeAgeMarginalLogDensity(n,m,Ne,age)` +
  `coalescentMonophyleticCladeAgeMarginalProvider`, the EXACT clade-MRCA age CONDITIONED on the clade
  being monophyletic (a calibration binds monophyly). Ranked-history / coalescent-interval combinatorics:
  track (a,b)=(#in-clade,#out-clade lineages); monophyly ⟺ a→1 via in-in coalescences before any in-out;
  since the level sojourn is Exp(C(k,2)/Ne) INDEPENDENT of event type and k drops by 1 per event, the age
  is a mixture (over #out-out) of hypoexponentials with the distinct `{C(k,2)/Ne}` rates — a
  POLYNOMIAL-size DP over (a,b) accumulates `φ_sub=Σ_k A_k e^{−(C(k,2)/Ne)t}` (leaks into the in-out
  fail), `P_mono=Σ A_k Ne/C(k,2)`, conditioned density `φ_sub/P_mono`; every coeff stays a pure
  exponential (child rates strictly < C ⇒ no repeated-rate `t·e^{−ρt}`). Conditioning INFLATES the rate:
  n=3,m=2 ⇒ Exp(3/Ne) (not the sub-genealogy Exp(1/Ne)); m=n ⇒ P_mono=1 ⇒ the root marginal. This
  SUPERSEDES `coalescentInternalAgeMarginalLogDensity` (the sampling-consistency sub-genealogy marginal),
  which is RETAINED as the cheaper cladeSize-only approximation + shared root-marginal core. Non-coalescent
  tree priors still refused. Spec: `\secref{calibratedtreeprior}` in `doc/tex/phylodynamics.tex` (appendix
  waiver; `\eqref{eq:coalmonoclademarginal}` the monophyly-conditioned DP; references `\secref{nodecalibration}`,
  main body NOT edited). Tests: `calibration-hd.test.ts` (root N=2/3/4 pins; internal-clade block: exact
  n=3/m=2⇒Exp(3/Ne), n=4/m=2 + n=4/m=3 hand-derived mixtures, m=n⇒root, integrate-to-1, differs from
  sub-genealogy, + an INDEPENDENT Monte-Carlo (a,b)-process cross-check of the conditioned mean/tail;
  corrected−naive=−conditioned-marginal to 12dp) + `_stat_calibration_recovery.test.ts` (prior-only: CORRECTED root age recovers the
  lognormal mean 1.124/1.133 + var + quantiles; NAIVE reproduces the product-density mean 0.890/0.895,
  a real bias). `\cite{HeledDrummond2012}`.

### BMTR — batched multiple-try reattachment — Phase I SHIPPED + DB-validated (2026-07-07, spec-first)
- **The GENERALISATION of `reattachMTM` along the branch axis** (`\secref{batchreattach}`, Appendix N
  `doc/tex/batch-reattach.tex`, `\input` by main.tex — a per-change-approved amendment REFERENCING
  `\secref{prunegraftalign}`/`\secref{pluggableattach}` without editing the main body, the nn-kernel.tex
  pattern). The whole product space `(target branch, split, pendant [, dated rates])` of ONE prune is a
  single MTM trial set: evaluate all `N` realign-marginal weights, select `∝ W`, accept `min(1,ΣW/ΣW̄)`.
  `reattachMTM` is the single-target corner (one branch, K length-tries). `\cite{LiuLiangWong2000,RedelingsSuchard2005}`.
- `ts/mcmc-runner.ts` `batchReattachMTM` (+ `BmtrOpts`): REUSES `pruneGraftAlignForward`, the reattach-weight
  algebra, `makeCarriedCLVScorer`, `enumerateAttachmentCandidates`, `timeValidEdges`/`makeDatedWrapper`
  **verbatim** — the `reattachMTM` engine is byte-untouched (Approach B; the 5 existing DB gates + 2 goldens
  unaffected). **Two regimes**: EXHAUSTIVE (`N≥|𝒞|`, every branch once, the external proposal `g` inert) +
  SUBSAMPLED (`N<|𝒞|`, draw `N` branches `∝ g`, the `Z_g(H')/Z_g(H)` normaliser FOLDED into `logQ` — the
  branch-selection Hastings distributed into the weights, not a separate `logAttach`). External `g` =
  `'carried'` (`exp(β·s_sub)`, the carried-CLV surrogate) or `'uniform'`. **Both modes**: Mode-1 (free branch
  lengths) + Mode-2 dated (the batched time-valid subtree-slide; `opts.dated`, coalescent×clock prior via
  `terms`, `proposedExtra` re-keys nodeTimes/clockRates).
- **The reduction anchors** (the correctness proof; [[reason-dont-experiment-for-db]]): `N=1, external:'carried'`
  ⇒ reduces to `reattachMTM({K:1,attach:'likelihood'})` — the rng order is identical ⇒ proposed `h'`
  BIT-identical; `logA` algebra-identical to float summation order (~1e-13, the `g`-fold vs a separate
  `logAttach`). Dated `N=1 uniform` ⇒ `timeValidSlide` (~1e-15). Pinned by `batch-reattach-{,dated-}reduction.test.ts`.
- **DB gates** (flux-balance `maxDev<0.5` on the lumped (topology,alignment) state, the `reattachMTM`
  methodology): `_stat_db_batch_reattach` Mode-1 (exhaustive-uniform 0.219, subsampled-carried 0.486,
  subsampled-carried+resampled-pendant 0.280 @ 80k) + `_stat_db_batch_reattach_dated` Mode-2 (exhaustive
  0.280, subsampled 0.336). WASM-f64 byte-identical replay under `bitExactMode()` (`batch-reattach-wasm-parity`).
- **CLI** `--weight-batch-reattach` / `--bmtr-candidates <N>` / `--bmtr-external carried|uniform` /
  `--bmtr-no-realign` / `--bmtr-reach` (β reuses `--reattach-attach-beta`); the `batchReattach` MoveType is a
  Mode-1 topology move (auto-disabled in Mode-2 + under `--sample-tkfdp`/`--sample-dynfield` via
  `MODE1_TOPOLOGY_MOVES`). N-candidate trajectory logging (`--nn-log-trajectories`; off ⇒ bit-identical).
- **Linear-space (Ian, 2026-07-07):** BMTR's per-candidate weight uses the SCALAR realign-marginal Forward, so
  it already routes through the O(Ly) rolling-strip (linear-MEMORY) backend across all tiers
  (`forwardLikelihoodLinearSpace`/`smide_linspace_forward_*`/`smide-linspace` WebGPU). `ts/webgpu/
  probe-batch-capacity.ts` sizes the batch `N` by that LINEAR footprint (N ~Lx× larger than a quadratic-dp
  batch would allow — the point of linear space).
- **GPU (Phase II) — batched Forward SHIPPED + GPU-validated (2026-07-07, inc 5):** the WGSL batched
  linear-space Forward computes `N` candidates' full scalar realign-marginal Forward in ONE dispatch
  (`webgpu/kernels/wgsl/smide_forward_scalar_batched.wgsl`, `ts/webgpu/dispatchers/smide-batched.ts`); one
  256-thread workgroup per candidate reusing `smide_forward_strip.wgsl`'s rolling-strip. GPU-validated on
  2× RTX 2080 Ti to maxAbs 2.5e-5 < 1e-3 (`run-smide-batched-parity.ts`, in `npm run test:webgpu`); the
  probe (inc 4) sizes N by the linear footprint (live-device `suggestedBatchN=6979` vs quad `101`).
- **M3b deferred-pendant move — SHIPPED + DB-validated (2026-07-08, `--bmtr-defer-pendant`):** the
  deferred move IS `reattachMTM` with the pendant `(m,x)` **Rao-Blackwellised** — the correctness is the
  matched-reverse **involution** (state paths on source `{(i,j),(j,k),(j,x),(l,n)}` + midpoint
  `{(l,m),(m,n)}` UNCHANGED from `reattachMTM`; only the pendant is RB'd), NOT weight-matching
  (`deferredWeight` = the pendant-MARGINAL `getLogForward`; `reattachMTM`'s `logLHPrime−logProbAlignFwd`
  is the sampled state-PATH density — they diverge ~0.4 nat for gapped/multi-path pendants under full
  envelopes). The RB is EXACT: the winner's pendant is the weight-tilted draw
  `q·W/W_marg = target/Σtarget = π(φ|c*)` = AlignNodes' Forward traceback, so select-by-`W_marg` +
  Gibbs-winner-pendant reproduces the joint exactly (firewall). `deferredWeight = logW −
  tkf92RootLengthLogProb(Lm)` (subtract m's length prior; the "state-path-augmentation offset" scare was
  an ALIGNMENT DOUBLE-COUNT — enumerate DISTINCT alignments not state paths; `Forward = Σ_align 2F1`
  exactly). **Phase A** (`mcmc.ts:pruneGraftDeferredForward` midpoint-only scoring, NO per-candidate
  AlignNodes/`logLHPrime`, placeholder pendant; `sampleDeferredWinnerPendant` Gibbs for the winner):
  `2N` Fwd+`N` traceback → `N` Fwd+1 traceback. **Phase B** (`reattach-marginal.ts:batchedDeferredWeights`,
  shared descendant + `deferredWeightPrep` + swappable `BatchForwardImpl`) wired into the batch-block
  forward loop — **BIT-IDENTICAL** to Phase A per-candidate (trajectory hash `f080dd86` verified via
  git-stash both ways ⇒ inherits Phase A's DB, no gate re-run — the clean-start de-risker is bit-identity,
  not a slow gate). `webgpu/dispatchers/batched-deferred-forward.ts:gpuBatchDeferredForward` (inc-5
  dispatch, shared descendant, length-bucketed ancestors, diagonalise-once premultiply) wired as
  `deferBatchImpl`, self-falls-back to the TS loop; GPU-vs-TS parity 1.9e-6 on 2× RTX 2080 Ti
  (`run-batched-deferred-forward-parity.ts` in `test:webgpu`). DB PASSED both flux gates both forwards:
  correctness-first 0.284/0.430, Phase A 0.333/0.341 (<0.5). LaTeX `\secref{deferredpendant}` (Appendix N).
  Design: `doc/archive/proposals/bmtr-deferred-pendant-derivation.md`.
- **Deferred (named, NOT dropped):** the candidate-batched Felsenstein combine kernel + the deep BMTR
  hot-loop INTEGRATION of the SAMPLED-pendant path (inc 6 — the deferred-pendant path IS now integrated;
  Felsenstein is already column-batched + carried-CLV-amortised so the combine's GPU-batching upside is
  small; wiring the batched kernels into the sampled-pendant `w_z` weight loop is a DB-critical refactor
  needing re-validation of every gate); Approach-A in-place unification into `reattachMTM` (Phase III,
  optional); learned `f_θ` external proposal (seam wired, training = the NN-kernel program);
  pruned-subtree `x` batching.

### F2.10 minimal envelopes for topology-change realignment — WIRED, DB-correct, but a topology-mixing LOSS ⇒ NOT the default for reattachMtm (2026-07-10; measured + reverted 2026-07-15)
- **★ reattachMtm (the DEFAULT topology mover) uses the FULL-envelope realign — minimal envelopes are NOT
  default there (2026-07-15).** Briefly enabled minimal-env on `reattachMtm`, then an **RFdist/sec A/B**
  (globins, LG, CPU-isolated) REVERSED the call: minimal-env is DB-exact + ~1.18× cheaper/move (`moves/sec`),
  but it HALVES topology acceptance (3.2%→1.5%) AND biases toward SMALLER regrafts (RF/accept 3.78→2.32) —
  the pin forbids re-aligning the persistent columns, so a topology change that needs to shift them is
  rejected. **Net RFdist/sec ≈ 0.34× — 3× WORSE topology mixing** (the moves/sec win is swamped; the naive
  ms/iter metric mis-reported a "1.14× win"). So the `reattachMtm` dispatch (`ts/moves/core-moves.ts`) reads
  `config.minimalRealignEnvelope ?? false` (CONFIGURABLE but default OFF) and does not use
  realignOnlyWhenNecessary ⇒ full-envelope realign by default. The flag was converted from the negation
  `--no-minimal-realign-envelope` (default-on) to the **opt-in `--minimal-realign-envelope` (default OFF,
  `default:"false"` declared in options-spec)**; `coerceOption` now honours an explicit boolean `default` and
  the consumers (run-analysis / cli / dispatch) READ the coerced value instead of re-deriving the default
  with `!== false`/`?? true` (Ian: a CLI arg's registration + manifest-tie + default belong in ONE place — the
  spec — with coercions downstream as guards only, never re-supplying the default). Lesson (Ian): quantify a
  move-proposal change by
  **ESS/sec or RFdist/sec** (moves/sec × ESS-or-RF/move), never moves/sec alone. `_stat_db_minimal_envelope`
  Deliverable-5 (K=4 σ-pendant + likelihood attach + both flags, 4-taxon) is RETAINED — it proves the
  reattachMtm+minimal-env path is DB-correct (maxZ 1.82, 32 flux pairs), for when the minimal env is used
  deliberately (the machinery stays available via explicit config, e.g. the discriminating-pin follow-up).
- **NEXT (Ian's idea): a more DISCRIMINATING pin** — pin only columns whose substitution log-odds ratio is
  above a threshold (high-confidence homology), releasing the AMBIGUOUS persistent columns so the realign can
  adjust them for the new topology. DB-safe by the SAME support-restriction lemma (any symmetric pin predicate
  preserves DB; the threshold is a mixing knob, not correctness), and should recover the lost acceptance while
  keeping most of the perf. Not yet built.
- **SPRA/NNIA (`pruneGraftAlign`/`nniAlign`, default weight 0):** `minimalRealignEnvelope` is now default-OFF
  for them too (the flag is a positive opt-in ⇒ config false by default ⇒ their `?? true` dispatch reads false)
  — consistent with the RFdist/sec finding; `realignOnlyWhenNecessary` (Part 1, acceptance-neutral) stays
  default-on. They are opt-in (weight 0) so the practical default chain is unaffected; folded into the
  discriminating-pin follow-up.
- **Both parts DEFAULT-ON for SPRA/NNIA** (LaTeX `\secref{minimalrealignenvelope}`), the DB-critical core-realign-path
  surgery finalised. The single-target Mode-1 realign (reattachMtm / SPRA / NNIA) now, by default: **Part 1
  `realignOnlyWhenNecessary`** — DOWNGRADES to the non-realigning PG/NNI whenever the sampled attachment's
  pendant homology is fully cross-topology-persistent (`allMatchesPersistent`, `mcmc-runner.ts`), i.e. carrying
  the alignment through reproduces the same MSA so the realign does no new work (DB-safe: PG/NNI are already
  validated); **Part 2 `minimalRealignEnvelope`** — when it DOES realign, PINS the cross-topology-persistent
  matches (`crossTopologyPersistentPinColumns`, re-resolved PER FRAME) and re-samples only the disturbed span,
  the pin set threaded IDENTICALLY into the forward `SplitAndAlign` + the reverse density + the AlignNodes
  membership guard (a pure function of the INVARIANT attachment ⇒ symmetric ⇒ DB-preserving; the
  `MinimalRealignEnvelope`/`isMinimalMSAEnvelope` multi-pin generalisation of `LocalAlignmentEnvelope`).
- **The default resolves at the `moveDescriptors` boundary** (`ts/moves/core-moves.ts`): unset `MCMCConfig`
  ⇒ `?? true`. Toggle OFF with the commander `--no-` negation flags **`--no-realign-only-when-necessary`** /
  **`--no-minimal-realign-envelope`** (option-spec keys are the POSITIVE `realignOnlyWhenNecessary`/
  `minimalRealignEnvelope`, mirroring `--no-gtr-normalize` ⇒ the manifest round-trips cleanly). Forwarded per
  rung/worker in `replica-mcmc.ts`/`replica-worker.ts`. The low-level `ReattachOpts` fields still default OFF
  (unset ⇒ direct `reattachMTM` callers, e.g. the BMTR reduction bit-checks, stay byte-identical).
- **DB gates**: `_stat_db_realign_only_when_necessary` (Part 1, flux maxDev 0.192) + `_stat_db_minimal_envelope`
  (Part 2 NNIA + PGA + the NEW **combined-both-flags NNIA** [the default config] + the NEW **PGA-specific 4-taxon
  flux fixture** — where NNIA can't move but whole-tree PGA forms flux pairs; all `maxZ<4`, committed at 60k for
  the parent to run fully). 5k-iter smoke: combined-NNIA maxZ 0.71, PGA-4-taxon maxZ 0.74 / maxDev 0.182.
- **Trajectory goldens preserved, not regenerated**: `branch-length-migration-bit-identical` +
  `attachment-proposal-bit-identical` pin UNRELATED refactor traces captured under the old flags-OFF default, so
  they now set the two flags explicitly OFF (preserving their reference) rather than re-baselining.

### F3.5 tip-dating — serial (heterochronous) coalescent SHIPPED (2026-07-01, spec-first)
- LaTeX `\secref{coalescent}` (approved amendment): the interval backbone is the merged
  sampling+coalescence timeline — `k_i` rises by one at each dated tip (going back), falls at
  each coalescence (Rodrigo-Felsenstein 1999 / Drummond et al 2002). Density
  `\eqref{eq:coalescentdensity}`, `(N-1)logNe` prefactor, and Ne-conjugacy UNCHANGED (only the
  backbone differs); contemporaneous = the Kingman special case. `\secref{bdpriors}` FBD note
  now cites Stadler2010/Heath2014 (dated tips under birth-death = sampling-through-time/FBD, a
  SEPARATE deferred increment — NOT the reconstructed crBD).
- `ts/timetree/coalescent.ts`: `coalescentIntervals` now builds the merged-timeline `S` (reads
  leaf ages, +1/−1 events); `coalescentLogDensityFromS(S,N,Ne)` is the shared density;
  `coalescentLogDensity(internalAges,N,Ne)` kept as the contemporaneous-Kingman reference.
  Bit-identical for contemporaneous (all leaf ages 0).
- CLI: `--dates <tsv>` (already loaded the `sampling.date` annotation; F3.5 WIRES it) → the
  Mode-2 seeder seeds nonzero leaf ages (most-recent tip = age 0, older positive), which
  auto-satisfies the calibration mandate via source (1). No new flag.
- Moves reused; `timesScaling`/`upDown` (scale internal ages about origin 0) gained a
  `timeOrderValid` out-of-support guard — a clean `−∞` self-reject when scaling would push an
  internal below a fixed dated leaf, instead of a negative-branch likelihood throw
  (bit-neutral for contemporaneous data).
- Tests: `coalescent-heterochronous.test.ts` (merged-S vs hand values, Kingman reduction,
  translation invariance, dated-tip-above-a-coalescence k=1) + `_stat_db_serial_coalescent`
  (node-time moves sample the serial-coalescent internal-age law, MH-vs-grid mean+TV).
- Deferred (named): **FBD** / birth-death-sampling (Stadler 2010 / Heath 2014 — SHIPPED, see
  `\secref{fbdsa}` above); sampled tip-date UNCERTAINTY (**SHIPPED 2026-07-10, see next section**);
  calendar-date string parsing (**SHIPPED 2026-07-10:** `ts/io/decimal-year.ts` `parseSamplingDate` —
  `--dates`/`--date-uncertainty` accept `YYYY-MM-DD`/`YYYY-MM`/`YYYY` [→decimal year via
  `year+(dayOfYear−1)/daysInYear`, leap-aware, Jan1→year.0; coarser forms → interval midpoint], a bare
  decimal year stays byte-identical; wired at `coerceLeafAnnotationValue('sampling.date')`. Tests
  `decimal-year.test.ts` + `dates-calendar-equivalence.test.ts`).

### F3.5 sampled tip-date uncertainty (leaf-age prior + bounded move) — SHIPPED (2026-07-10, spec-first)
- **The uncertain-date extension of the serial coalescent**: a tip's sampling date can be a RANDOM
  VARIABLE (a calendar month/year window) instead of a fixed age. LaTeX `\secref{tipdateuncertainty}`
  in `doc/tex/phylodynamics.tex` (phylodynamics standing exemption; REFERENCES the main-body
  `\secref{coalescent}` without editing main.tex), `\eqref{eq:tipdateaccept}`. OPT-IN ⇒ fixed-date runs
  BIT-IDENTICAL (the whole feature is gated behind `if (opts.dateUncertainty)`, an ADDITIVE prior term).
- `ts/timetree/tip-dates.ts` `tipDatePriorTerm({specs,windowScale,weight})`: a slot-less,
  `providesTimeCalibration` term that READS the system-owned `tree.nodeTimes` (like
  `constantCoalescentTermFixedNe`) and scores each uncertain leaf's age under a `LeafAgePriorFamily`
  (`uniform[lo,hi]` or `normal(mean,sd)`, AGE units). Its operator `TipDateSlideMove` (`tipDateSlide`)
  is a SYMMETRIC random-walk on ONE uncertain leaf age (`logHR=0`, no Jacobian) — the leaf-node analogue
  of the internal `nodeHeightSlide` (`\secref{nodeheightslide}`); the runner adds the full target ratio
  `(newLL−LL)+(newPrior−prior)` so the dated tree-prior density (recomputed via `coalescentIntervals` —
  the moved sampling event shifts the merged-timeline interval widths) AND the leaf-age prior ratio fold
  in automatically, and `newLL` rescores the re-derived pendant branch. **The one guard**: the tip must
  stay strictly younger than its parent (`tNew < tParent`) else a negative pendant length — a clean `−∞`
  self-reject, the `timeOrderValid` discipline (`\secref{timescalingmoves}`); out-of-support (bounded
  prior) rejects via the term's `−∞` logProb, no throw.
- CLI `--date-uncertainty "name:family:params|..."` (DATE units, centred on the `--dates` point date;
  `uniform:hw` OR `uniform:lo,hi` OR `normal:sd`; converted to the AGE prior via `age=dateOrigin−date`),
  `--tip-date-window <frac>` (proposal-step scale, mixing-only), `--weight-tip-date`. Requires `--dates`
  (errors otherwise), implies `--time-tree`. Term-codec `tipDatePrior` (JSON-cloneable specs).
- Tests: `tip-dates.test.ts` (prior densities + support, symmetric `logHR=0`, tip<parent self-reject,
  empty-specs opt-in no-op, non-leaf validation throw) + `tip-dates-wiring.test.ts` (OPT-IN: no
  `tipDatePrior` term when unset ⇒ fixed-date term set unchanged; ADDITIVE: only that one term added;
  requires-`--dates` error; determinism) + `_stat_db_tip_date.test.ts` (DB gate: the tip-date slide + node
  moves sample the correct (t_B,t_R) joint on a 2-leaf uniform-prior fixture vs a 2-D grid — the
  `_stat_db_serial_coalescent` methodology; meanB/meanR match, TV<0.05; SMOKE-tunable via `TIP_DATE_DB_ITERS`).
- **Deferred (named):** calendar-date string parsing (**SHIPPED 2026-07-10** — `ts/io/decimal-year.ts`,
  `--dates`/`--date-uncertainty` bounds accept `YYYY-MM-DD`/`YYYY-MM`/`YYYY`); FBD/BDSKY compose with
  uncertain ages but a leaf age crossing 0 (more recent than the reference tip) is untested there (the
  coalescent/MASCO family is the validated v1 target).

### F3.6(b) serially-sampled MASCO — SHIPPED (2026-07-01, spec-first)
- `mascot.ts` moved to `ts/phylogeo/` (a phylogeography term, next to the Lemey trait-CTMC).
- LaTeX `\secref{masco}` (approved amendment): the backward walk consumes the merged
  sampling+coalescence timeline — a dated leaf enters as a one-hot `p` in its deme at its
  sampling age (the `\secref{coalescent}` serial timeline, structured per deme); migration /
  no-coalescence penalty / coalescence contributions UNCHANGED. Skyline `Ne(t)` still deferred.
- `ts/phylogeo/mascot.ts` `mascotLogDensity`: merged event timeline (samplings add a lineage,
  coalescences merge; a lone extant lineage just migrates, no penalty). Contemporaneous is
  BIT-IDENTICAL. `--masco` + `--dates` compose (F3.5 seeder seeds dated leaf ages; the F3.5
  tip-date move guard protects the scale moves). Tests `mascot-serial.test.ts`: **K=1 reduction
  to the serial coalescent on DATED fixtures** (load-bearing) + contemporaneous Kingman
  reduction + a 2-deme dated deme-sensitivity check.

### F3.6 Mode-2 (time-tree) under `--replica` (MC³) — SERIAL (task #37) + PARALLEL rung path (task #69) SHIPPED
- **All eleven Mode-2 tree priors** (yule/bd/fbd/bdsky/bdsir/phydyn/seir-phydyn/epiinf/growth-exp/
  growth-logistic/bdmm/masco) now run under `--replica` on the **SERIAL rung path** (`--rung-concurrency 1`,
  the default). **The seam** = `ReplicaMCMCAsyncConfig.initialExtra` (`ts/replica-mcmc.ts`): the CLI threads
  the warm-start-derived Mode-2 tree-state (the SAME `resumeExtra` the single-chain path builds in
  `run-analysis.ts` — `tree.nodeTimes`/`tree.clockRates`/`tree.root`) into `runReplicaMCMC`, which seeds each
  rung's initial `chainExtras` with an INDEPENDENT deep clone (`deserializeExtra(serializeExtra(initialExtra))`
  — clones the inner RealMap/IntegerArray slot values, NOT just the outer Map, so a node-age move on one rung
  never aliases another's), folded with each term's `sampleInitial` PARAM slots by the runner's partial-resume
  path (present tree slots never overwritten). The old `run-analysis.ts` refusal + the MASCO-specific
  `cli/evolmoves.ts` refusal are relaxed to fire ONLY for `--rung-concurrency > 1`.
- **Target preservation is exact**: the cold rung (rung 0, β=1) sets T_sub=T_indel=T_coup=1 ⇒ its
  `buildRungSubConfig(c=0, totalIterDone=0)` IS the single-chain config (seed = config.seed, one block), so a
  1-rung single-block replica cold chain is **bit-identical** (`Object.is`) to a single-chain `runMCMC` with
  the same `resumeExtra`. Tempering only reshapes hot rungs; the swap criterion (untempered logSub+logIndel of
  each rung's history, whose Mode-2 branch lengths are re-derived from its extra) already scores each rung
  against its actual state, and history+extra swap together.
- Gates: `replica-mode2.test.ts` — (1) bit-identical target preservation; (2) no-aliasing (unit deep-clone
  independence + integration: `finalChainExtras` per-rung distinct); (3) multi-rung constant-coalescent×UCLN
  run completes, stays finite, proposes swaps.
- **PARALLEL rung path (`--rung-concurrency > 1`) SHIPPED (task #69, 2 increments):** every Mode-2 tree
  prior now crosses the worker boundary. **Inc 1 (non-structured):** the `initialExtra` channel
  (`ReplicaWorkerPoolConfig.initialExtra` → `ReplicaWorkerData.initialExtraSnap`, structuredCloned per
  worker; the worker seeds `myExtra` BEFORE block 0 so the Mode-2 tree state reaches `resumeExtra`; swaps
  need no change — each worker owns its (history, extra) particle across the position relabel; the stale
  Mode-1 `tree.branchLengths` mirror is stripped on carry) + term-codec specs for the 9 non-structured
  priors (yule/birthDeath/growth-exp/logistic/fbd/bdsky/bdsir/phydyn/epiinf) + calibration/monophyly/tipDate
  + the clock (`strict` flag now carried) via the tree-prior-registry `buildSpec` seam (build stays the
  live-term source + validator; `build == buildTerm(buildSpec)` drift-guarded). **Inc 2 (structured):** the
  STRUCTURED priors (BDMM/MASCO/SEIR-PhyDyn) + the Lemey trait-CTMC read per-leaf demes/traits from
  `history.leafAnnotations` (which the cigar boundary drops) — transported NAME-keyed
  (`ReplicaWorkerData.leafAnnotationsByName`, derived from the pool's initialHistory via `nodeToName`) and
  re-attached to the worker's decoded history via `nodeName.nameToNode` (once at init — moves preserve it
  via the existing `filter`/`unionLeafAnnotations` machinery, same as serial). Node ids are preserved by the
  cigar stored-id round-trip, so the Node-keyed `initialExtra` + `tipDatePrior.node` align worker-side.
  Gate `ts/experiments/diag-mode2-parallel-equiv.ts` (run under tsx — the worker pool needs the loader):
  **SERIAL == PARALLEL cold-chain BIT-FOR-BIT** (maxΔlogL = maxΔlogPrior = 0.00e+0, swapStats match, finite)
  across 8 cases — coalescent×UCLN, alignSubtree stale-BL carry, yule, strict-clock, monophyly+calibration+
  tipDate (name/id resolution), growth-exp (registry Gibbs+slide), **MASCO** (structured coalescent,
  leafAnnotation transport), **trait-CTMC** (leafAnnotation likelihood factor). Plus the jest drift guard
  `ts/__tests__/replica-mode2-parallel.test.ts` (build == buildTerm(buildSpec) for all 12 priors × empty
  + populated opts, clone-safety). Adversarial-review-remediated (the trait-CTMC parallel-crash door was the
  real find — first refused in Inc 1, then enabled in Inc 2 via the annotation channel). Structured priors +
  BDMM/MASCO need a rooted-binary tree (the CLI's `insertBinaryRoot` provides it). **Only refused now:**
  `--calibrate-correction` (the Heled-Drummond marginal is function-valued) + resume/coupling-axis/
  finalTarget/adaptLadder (pre-existing parallel-path limits).

### F3 strict clock (`--strict-clock`) — WIRED + DB-VALIDATED (2026-07-03)
- LaTeX `\secref{strictclock}`: ONE shared rate `ρ` across all branches (`B_n=ρ·dur_n`);
  `strictClockTerm` scores it under a lognormal(M,σ), throwing if the per-branch
  `tree.clockRates` are not all equal. The CLI collapses the warm-start per-branch rate fit to
  `exp(M)` + re-derives branch lengths (finite/positive-verified) so the initial state satisfies
  the all-rates-equal invariant; `timeTreeRateMovesTerm({strict})` drops the per-branch
  clockRateSlide/swap and keeps ONLY the global up-down.
- **Up-down Jacobian bug FIXED (the one real correctness issue):** the up-down move is the SOLE
  mover of `ρ` under strict, and it was using the UCLN κ↓=2N−2 rate-DOF count. But a strict clock
  has ONE rate scalar (the 2N−2 stored copies are a SINGLE degree of freedom), so κ↓=1 — the κ↓=1
  instance of `\eqref{eq:scalejacobian}`, exponent `s^(N−2)`. The UCLN exponent biased the
  shared-rate MARGINAL MEAN by ~0.75 nat (variance unaffected). `upDownOp({strict})` now uses
  κ↓=1; UCLN path (`strict:false`) is unchanged. Validated: `_stat_strict_clock_prior` (prior-only
  coalescent×strict recovery — meanLogR 0.204 vs M=0.2 fixed, 0.75-biased before; ages + variance
  recovered; maxRateSpread=0 invariant) + `timetree-strict-clock.test.ts` (Jacobian algebra,
  mixed-move invariant preservation, finite init).
- **Mixing / identifiability:** up-down (rate↕height, likelihood-invariant ridge move) mixes `ρ`
  well (~50–60% accept) alongside the node-time moves; NO dedicated shared-rate move needed (up-down
  IS it). Without tip dates/calibration the rate×height product is confounded — the coalescent Ne
  and lognormal-`ρ` priors pin the ridge (mandate source 3/4, `providesTimeCalibration`).
- **Fixed-topology in Mode-2 v1:** the time-valid subtree-slide resamples per-branch rates (UCLN
  marginal) ⇒ incompatible with the shared rate; the runner refuses it (no `uclnClockTerm`) and the
  CLI now refuses `--strict-clock --weight-timevalid-slide[-mtm]` upfront with a clear message.

### F1.6 (per-leaf annotation data) — foundational subset shipped (2026-06-11)
- `History.leafAnnotations?: Map<string, Map<Node, unknown>>` field.
- `LEAF_ANNOTATION_SPECS` registry (empty initially; plugins extend).
- `validateLeafAnnotations`, `loadLeafAnnotationsTSV`, `mergeLeafAnnotations`.
- **Consumer helpers SHIPPED (2026-06-30):** `--leaf-annotations feature=file` /
  `--dates` CLI flags; Stockholm `#=GS` parser; Newick `[&kind=…]` extension (via
  `stripNewickMetadata` in `parseStockholm` — bracket-free trees byte-identical);
  manifest schema (`leafAnnotationAbsPaths`, launch-reproducible). Readers in
  `ts/leaf-annotations.ts`; parse-raw-then-coerce-once (order-independent); merge
  precedence = later source wins (sidecar over `#=GS`); DB-neutral (no annotation
  input ⇒ field undefined ⇒ byte-identical).
- Still library-only, consumed by the future BEAST importer (F5.5): BEAST XML
  `<attr/>`/`<date/>` → `leafAnnotationsFromBeastTaxa`.

### F2.9 (ancestral-sequence sampling) + summed-out-MSA target — shipped (2026-06-30)
- `ancestral-sampling.ts`: the `'ancestral.sequences'` slot + the standalone Gibbs
  term (`ancestralSequencesTerm`); the exact draw is `ancestral.ts:sampleAncestralSequences`
  (Felsenstein peeling + downward stochastic traceback), with its residue-marginal
  DENSITY companion `ancestral.ts:logAncestralSequencesProb` (Felsenstein pinned − free,
  class-summed — safe for mixtures).
- **`ancestral-target.ts:withAncestralSeqs`** is the summed-out seam: it samples
  `π(H,anc) ∝ P_seq(all node seqs)·P(align|seqs)` for ANY sequence model `P_seq` (the
  neural-seq2seq target seam). A **direct mirror of `withIndelOrdering`** — owns both
  likelihood factors (MixDom pattern), upgrades `resampleAncestral` to an MH independence
  sampler, and folds the rjMCMC reconcile density into alignment moves' H-R. DB-validated
  to machine precision (identity golden `logHR ≈ 1e-15`; mixture reconcile-density
  normalizes `Σ_anc exp = 1`).
- Example consumers (`summed-out-examples.ts`): Example A = a fixed, time-independent,
  NON-TKF92 pair HMM (`makeFixedPairHMM`); Example B = the TKF92 identity (recovers
  base-TKF92). CLI: `--summed-out-msa --summed-out-model fixed-pairhmm|tkf92-identity`.
- Scope: the per-branch pairwise factorization (`P(seqs)`, `P(align|seqs)`, the identity
  golden) is EXACT for single-class reversible TKF92; under a mixture it is a per-branch
  approximation (the reconcile density stays exact). `summedOutMSATarget` (`mcmc.ts`) is
  a TESTING/REFERENCE method only — prefer `tkf92SummedOutSeqLogL` for the value, plain
  Felsenstein (`makeTKFLogLikelihood`) to sample the TKF92 posterior, `withAncestralSeqs`
  for a non-TKF92 summed-out target. NO LaTeX-spec section yet (deferred).

### F2.3 (codon models) — empirical ECM + machinery shipped (2026-06-30)
- **Multi-char prefix-code alphabet** is a general core primitive: `validatePrefixCode`/
  `tokenizePrefixCode` (`ts/sequence.ts`); model JSON may give the alphabet as an ARRAY of
  multi-char tokens (`alphabetFromModelJSON`, `ts/submat.ts`) — single-char STRING path
  byte-identical. The kernel was already integer-token (`SymIndex[]`) based, so codons/large
  alphabets run natively; only the input PARSE needed the token decode.
- `ts/substmodels/codon.ts`: 61 sense codons (KGH07 order) + standard genetic code +
  DNA→codon tokenizers. **KGH07 ECM** (`ts/__tests__/__data__/ecm-rest.json`) converted from
  Historian's authoritative `ECMrest.json`; independently verified (byte-exact, reversibility
  1.7e-18, Historian cross-check 0.042 nats). `-m ecm-rest.json` runs codon MCMC end-to-end.
- **Goldman-Yang M0 (Ka/Ks) SHIPPED** as the reference "own a factor + resample a scalar"
  plugin (`ts/substmodels/goldman-yang.ts`, `goldmanYangKaKsPrior`): owns `codon.omega`
  (+ optional `codon.kappa`) slots, overrides `'substitution-felsenstein'` by rebuilding a
  61-codon reversible GY94 `Q = π_j·(ts?κ:1)·(nonsyn?ω:1)` (unit-rate normalised) from ω/κ
  and scoring the shared `computeLogSub` (mcmc.ts, factored out of
  `makeTKFLogLikelihoodComponents`); resamples ω/κ via multiplicative log-space RW Metropolis
  slides (proposal HR `log(x'/x)`, ARR-adapted). DB-validated (grid-vs-MCMC ω posterior,
  `_stat_goldman_yang_omega_db.test.ts`) + Q-correctness unit tests. Plugin-guide worked
  exemplar. Site-specific ω (M1a/M2a/branch-site) remain future (F2.12); they reuse this
  genetic-code table. (The pre-existing 3-taxon-star `alignNode` "sequence count mismatch"
  surfaced during F2.3 was task #27 — RESOLVED: it was a root-dependent leaf-classification
  bug in `isValidHistory`/`parseTreeAndMSA`; leaf ⟺ degree 1 everywhere now.)

### Roadmap state
- `doc/plans/roadmap.md` §2 feature-status matrix reflects shipped
  items.  Latest additions: **F2.10 minimal envelopes → ✓ (WIRED + default-on, DB-gated)**,
  F1.6 (per-leaf annotations), F3.2 (time-tree
  representation, expanded), F3.6 (phylogeography: Lemey trait CTMC + MASCO
  structured coalescent with skyline-N_e), and the F5.5 extension audit.
- **⚠️ Stale-results caveat:** the M3 hyperparameter-screen results predate
  the above kernel fixes — being redone.

### Methodology rules (still in force)
- **✔ COMMIT (AND PUSH) AFTER TESTS PASS — pre-authorised (Ian, 2026-12-17).**  The agent default is
  *"commit or push only when the user asks"*; it is LIFTED for this repo, with the condition stated
  in Ian's own words: *"commit after tests pass"*.  ⛔ **"Tests" means THE GATES THAT CHANGE SURFACE
  OWES, finished and read — not the ones that happen to be quick.**  The artifact-tier rules below
  say which those are (engine source ⇒ wasm rebuild + `WASM-PROVENANCE.json` in the SAME commit; a
  change that moves EITHER leg of a differential gate ⇒ that gate; the ~91-min
  `engine-logsub-parity` backstop for an engine change).  ⚠ A gate still RUNNING is not a gate that
  passed: commit `c9f0ba8a` went out with the backstop in flight, which is the one thing this rule
  exists to prevent.
- **LaTeX (`doc/tex/main.tex`) is the definitive spec** — propose before editing
  (see the dedicated section below).  `\secref{tkfdp}` Appendix B is the F2.5b spec.
- Don't churn production code on speculation; investigate via
  `ts/__tests__/_*.test.ts` diagnostics, not production edits.
- For MCMC convergence-failure investigations, follow `doc/mcmc-diagnostic-protocol.md`.
  General debugging methodology: `doc/agent-debugging-guide.md`.
- Plugin author guide: `doc/plugin-author-guide.md` (F5.5 extension reference).
- Migration playbook: `doc/migration-playbook.md` (canonical-slot migration template).
- Footgun safety: stale code gets migrated immediately or a `throw` right before
  it — never just noted.

## Project Summary

EvolMoves implements a Markov Chain Monte Carlo (MCMC) kernel for joint Bayesian co-sampling of phylogenetic trees and multiple sequence alignments. The target distribution is the posterior over evolutionary histories implied by the Generalized Geometric Indel (GGI) model, approximated via the TKF92 model. The sampler uses HMM-based algorithms (Forward algorithm, stochastic traceback) to propose alignment changes, and Metropolis-Hastings acceptance/rejection to ensure correct sampling from the posterior.

### Key Goals
- Jointly sample phylogenetic tree topology, branch lengths, ancestral sequences, and multiple sequence alignments
- Use the TKF92 indel model (approximating GGI) for principled evolutionary modeling of insertions and deletions
- Implement subtree realignment, subtree prune-and-regraft (SPR/SPRA), and other MCMC moves
- Provide a reference implementation in TypeScript with comprehensive tests

## Implementation tier hierarchy (project-local override)

**The global "Reference Algorithm Implementation Standard" in `~/.claude/CLAUDE.md` lists JAX as the primary reference tier.  For EvolMoves specifically, that ordering is amended (2026-06-04).**  The rationale: EvolMoves's MCMC kernel does not need autodiff, our accessibility goal is best served by JS not Python, and Rust+`wgpu` lets a single WGSL kernel source run from TS-in-browser, TS-in-Node, AND Rust natively — collapsing the GPU-portability advantage that previously justified JAX-as-primary.

**EvolMoves tier hierarchy:**

| Role | Implementation | Status |
|---|---|---|
| **Definitive correctness reference** | **TypeScript** | The LaTeX-spec-faithful implementation.  The arbiter when tiers disagree.  Runs everywhere via Node / browser. |
| **Production acceleration (paired)** | **WebGPU/WGSL** + **Rust+WASM** | Together they cover all hardware/browser combinations: GPU when available, CPU fallback otherwise.  Both validated against TS.  One WGSL shader source runs from all three hosts (TS-in-browser, TS-in-Node, Rust+wgpu). |
| **Research / batch / TPU port** | **JAX** | Optional.  For users who need autograd, TPU access, or to extend the model from a Python notebook.  Not on the critical path; not the definitive reference. |
| **Native-Rust CLI** | **SHIPPED — bit-identical to the TS CLI, Phase-1 closeout in progress** | `rust/src/bin/evolmoves/main.rs` (a clap CLI, 15 subcommands — the 13 TS-facing ones plus the test-tier-independence pair `build-info` (toolchain provenance as JSON) and `golden {verify,mint,regen,mint-kernel}` (the frozen-fixture harness, T4.2 + T4.ABS); `[[bin]] evolmoves` needs `cargo build --release --features cli`) drives the Rust engine natively.  `evolmoves mcmc` runs a chain BYTE-IDENTICALLY to `ts/cli/evolmoves.ts mcmc` (gated by 66 `native-cli-*.test.ts` suite files: engine-bit-identity capstone, single-chain + the folded/mixture/owner sampled-param families, resume [11 families], `--replica` MC³ [base + folded sub/indel + +Γ/+I], tuning/adapt/rate4site/summed-out flags, import/launch/manifest + the analytics subcommands).  The remaining closeout tail (owner/Mode-2 resume + replica rungs, CAT-topology move, periodic snapshot, TS-exact manifestDigest) is deferred-by-name.  The `mcmc` FLAG SURFACE covers every TS `mcmc` flag (re-audited 2026-10-29 — the earlier claim was stale by SIX flags): `-q/--quiet`, TS's boolean `--gpu` and `--strict-input` are implemented, and the unported multi-chain/multi-family/front-door/output flags (`--families`, `--family-workers`, `--shared-tree`, `--auto`, `--chains`, `--asdsf`, `--subst-model`, `--nn-log-trajectories`, `--max-seconds`, `--ledger-tier`, `--manifest`, `--diagnostics-json`, `--trace-dashboard`) are refused BY NAME rather than aborting as clap's "unexpected argument" (exit 2).  `-m` is OPTIONAL, like TS's: omitted ⇒ the modelless path with the alphabet auto-detected from the input residues (it used to default to `jc69`, a silent wrong answer for every copied TS command line with no `-m`).  TS remains the definitive reference.  **Phase-2 perf is now landing: the binary runs FAST (ExecMode::Throughput) BY DEFAULT (INC-O2a–d: reattach edge-peel reuse 2.18×, `--fast` up-down SIMD); `--reproducible`/`--ledger` is the always-tested, bit-identical native⇔wasm Audit opt-in (the byte-identity claim above holds under `--reproducible`).** |

See `doc/plans/{rust-port.md, webgpu-port.md, jax-port.md, roadmap.md}` for the per-tier plans.  The project's correctness audit chain runs **TS → Rust (f64) → WGSL (f32 + log-rescale)**, not TS → JAX.

## LaTeX is the definitive specification — DO NOT EDIT WITHOUT EXPLICIT PERMISSION

`doc/tex/main.tex` is the **authoritative algorithmic specification** for this
project.  It is treated as definitive: if the LaTeX and the TypeScript
disagree, the LaTeX is right and the TypeScript is the bug.

You (the agent) MUST NOT edit `doc/tex/main.tex` (or any file under
`doc/tex/`) without **explicit prior permission from the human author**.
Permission is granted on a per-change basis, and only after you have
submitted a written proposal that:

1. Quotes the exact passage(s) of LaTeX you propose to change.
2. Describes the proposed amendment, with the new text in full.
3. Explains why the change is necessary (e.g. evidence of a bug in the
   algorithm, with reproducible numerical or structural diagnostics).
4. Identifies any TypeScript code, tests, or downstream documentation
   that would need to be updated to match.

Do not stage, commit, or push any LaTeX edits before you have a clear
"approved" reply.  If a fix is needed for a bug discovered in an
algorithm, the order of operations is: **propose the LaTeX amendment
first; await approval; apply the LaTeX edit; then update the TypeScript
to match the new LaTeX**.  Code-first fixes that diverge from the spec
are not acceptable, even if the code "works".

Cosmetic LaTeX cleanups (typo fixes, label-rename consistency, prose
clarifications) follow the same rule: propose first, apply after
approval.  This includes the existing `\alglabel{}` / `\algoref{}`
inconsistencies noted in the cross-reference table — they are flagged
for a future proposed cleanup, not acted on unilaterally.

**EXCEPTIONAL standing exemption — phylodynamics appendix (granted 2026-07-01).**
For the phylodynamics build-out ONLY (FBD → BDSKY → BDSIR → growth-coalescent → BDMM →
PhyDyn → EpiInf), Ian granted advance approval to add spec sections WITHOUT a per-change
proposal, ON CONDITION that every such spec lives in the separate quarantined file
`doc/tex/phylodynamics.tex` (`\input` by main.tex near the end; the `\input` line + minimal
forward-reference glue in the main body are the only main-`main.tex` touches). He reviews
the appendix at the END of the program. This exemption does NOT extend to the main-body
spec — those still require per-change proposals. When the program completes, fold the
review outcome back and treat main.tex as definitive again.

**EXCEPTIONAL standing exemption — substitution appendix (granted 2026-07-02).**
The SAME quarantine deal for the substitution-axis build-out (codon site-ω → RASER →
branch-site ω → …): Ian granted advance approval to add spec sections WITHOUT a per-change
proposal, ON CONDITION that every such spec lives in the separate quarantined file
`doc/tex/substitution.tex` (`\input` by main.tex, sibling of phylodynamics.tex). He reviews
this appendix at the END of the program too. Does NOT extend to the main body. `refs.bib`
additions are not spec edits (no proposal needed) but MUST leave the build with zero
undefined-citation warnings (`cd doc/tex && make`).

**EXCEPTIONAL standing exemption — decoding appendix (granted 2026-11-22).**
The SAME quarantine deal for `doc/tex/decoding.tex` (Ian: *"decoding.tex can have a standing
exemption like phylodynamics.tex and substitution.tex"*): advance approval to add spec sections
WITHOUT a per-change proposal, ON CONDITION that every such spec lives in that separate
quarantined file (`\input` by main.tex, sibling of the other two) and the main body is NEVER
touched. He reviews this appendix at the END of the program too. ⚠ **Unlike the two above,
this grant is scoped to the FILE, not to one build-out** — it was given as "decoding.tex can
have a standing exemption", with no programme named, so do not re-scope it to the current
MEA/warm-start/consensus work. Does NOT extend to the main body; the same
zero-undefined-citation `refs.bib` condition applies.

⇒ **THREE standing exemptions** (phylodynamics, substitution, decoding) + **ONE amendment
waiver** (`nn-kernel.tex`, Ian 2026-07-02 — the same per-topic quarantine shape, recorded in the
NN-kernel landmark above) + **per-change written proposal** for `main.tex`, `ledger.tex` and
`batch-reattach.tex`. All six are `\input` by `main.tex`.

## Build & Test

```bash
npm install
npm run build:wasm  # REBUILD WASM after any rust/src/ commit (see warning below)
npm test            # default fast suite (~45 s, excludes _stat_*)
npm run test:stat   # long-running statistical suite (~30+ min, _stat_* only)
npm run test:all    # everything
npm run doc         # builds TypeDoc documentation
cd doc/tex && make  # rebuilds LaTeX documentation PDF
```

**⚠ WASM is gitignored — rebuild after any `rust/src/` pull.** The compiled
`rust/pkg/evolmoves_bg.wasm` is excluded from git (see `rust/.gitignore`).
Any new commit touching `rust/src/` requires `npm run build:wasm` before
running tests — otherwise the WASM-backed Forward / Felsenstein paths use a
stale binary while the TS reference is current, and consistency tests like
`mcmc.test.ts` (AlignNodes/SplitAndAlign) silently disagree.  The fast suite
caught one such drift on 2026-06-10 (commit `7f156b2` "Odds-emission fix:
rust (WASM) tier" had landed but `rust/pkg/` was not rebuilt locally).  The
new `ts/__tests__/_diag_wasm_getlogf_parity.test.ts` is a tighter regression
than the shim test (which only checked `getLogForward`, not the
odds-internal `getLogF(Lx, Ly, E)` that the proposal kernels actually
subtract).

See `ts/__tests__/STAT_TESTS.md` for what's in the statistical suite and why.

## Repository Structure

```
ts/                   TypeScript source
  __tests__/          Jest test files (mirror source file names)
    __data__/         Test data (LG matrix, Stockholm alignments, Newick trees)
rust/src/             Rust port (WASM + native CLI) — module map in lib.rs
  numerics/           math, det-math libm seam, detgemm, exec_mode, rng, matexp(+Padé), gamma
  kernels/            hmm, smide(+probspace/traceback), envelope, tkf92, felsenstein(+paired/probspace), holmes_rubin, block_gibbs
  models/             submat, codon, protein_matrices, raser, mixfrag, mixdom(+d3f1 tables), dynfield
  engine/             the Rust ENGINE (was one 28k-line engine.rs): history, likelihood, indel, target,
                      submodels/, timetree/, align/, topology/, state (EngineState dispatch), run — map in engine/mod.rs
  io/                 tree/MSA parsing (mod.rs), newick, stockholm_annotations, beast_xml, decimal_year
  analysis/           trace_diag, stepping_stone, consensus(+_alignment), msa_score, model_finder, calibrate_weights, simulator
  cli/                options_spec + plugin_descriptors (+ their generated .json), manifest_builder, launch, beast_import, validate_composition
  tree.rs sequence.rs iupac.rs runner.rs fsa/ wasm_api.rs wgpu_host.rs wgpu/
  bin/evolmoves/      native `evolmoves` CLI (needs --features cli): main.rs (dispatch) + args.rs (clap) + model/util/
                      snapshot/replica.rs + commands/<subcommand>.rs (one `run(cmd)` per subcommand)
doc/tex/main.tex      LaTeX specification of all algorithms and math
doc/mathematica/      Mathematica notebooks for analytical calculations
```

## Architecture Overview

The codebase follows a layered architecture, bottom-up:

1. **Primitives**: `mathutil.ts`, `sequence.ts`, `tree.ts`, `pairalign.ts` - basic types and data structures
2. **Substitution models**: `submat.ts` - rate matrices (dense, block-diagonal), matrix exponentiation
3. **HMM framework**: `hmm.ts` - abstract Pair HMM interface, gap probabilities, state path operations
4. **SMIDE implementation**: `smide.ts` - concrete 5-state (S,M,I,D,E) Pair HMM with Forward algorithm
5. **TKF92 model**: `tkf.ts` - joint/conditional Pair HMMs, Triad HMM for branch splitting
6. **Alignment envelopes**: `envelope.ts` - constrain DP search space (full, banded, local)
7. **Felsenstein algorithm**: `felsenstein.ts` - column likelihood via pruning, root profiles (PSWMs)
8. **MSA operations**: `msa.ts` - partial-order MSA representation, column iteration
9. **History management**: `history.ts` - central data structure combining tree + alignments + sequences
10. **MCMC kernel**: `mcmc.ts` - sampling moves (AlignSubtree, PruneGraftAlign, PruneGraft)
11. **CIGAR output**: `cigartree.ts` - CIGAR string encoding for alignment visualization

## Dynamic Programming Shapes (read this before porting)

The DP algorithms in this code, with the dimensions that matter for vectorization (JAX, GPU, SIMD):

| Algorithm | Shape | Where | Recurrence axis | Notes |
|---|---|---|---|---|
| **SMIDE Forward** | 2D over `(L_x+1) × (L_y+1)`, 5 states | `smide.ts: SmideForwardMatrix` (used by joint and conditional TKF92 PairHMMs) | Outer axis: rows `i=0..L_x` (sequential). Inner axis: cols `j=0..L_y` — within a row, M and D depend only on row `i-1` (parallel across `j`); I has an affine within-row dependence `I(i,j) = α_j + β_j · I(i,j-1)` that is solvable as an associative scan. | Use `jax.lax.scan` over rows wrapping `jax.lax.associative_scan` over columns for the I-recurrence. |
| **Triad Forward** | 1D over the input mid-alphabet sequence (length = `len(statepath)`), 13 states (one is null/eliminated) | `tkf.ts: TriadForwardMatrix`. The triad HMM is *not* 3D DP — although it models 3 sequences, it is conditioned on a sampled state path through the joint pair HMM, then run as a single-sequence HMM whose output is that path's mid-alphabet symbols. See `doc/tex/main.tex` §"TKF92 triad HMM" and §"Single sequence HMM adapter". | Sequential over the input symbols, but the per-step transition update is a constant-shape matrix-vector product: solvable as a 1D associative scan with `(M, b) → (M' M, M' b)` semiring composition. | Use `jax.lax.associative_scan`. |
| **Felsenstein pruning** | Tree-postorder × 1 column; per node: vector of length `|seqalph|`. Vectorize across `M` MSA columns simultaneously: shape `(N_nodes, M_cols, |alph|)`. | `felsenstein.ts: ColumnLogProfile`, `ColumnLogProb`, `logRootProfile` | Sequential over postorder tree levels (typically `O(log N)` for balanced, `O(N)` worst case). Within a level, parallel across nodes × columns × alphabet. | Use a static postorder schedule per `History`, batched matmul per branch via `jnp.einsum`; recompile only when topology changes. |
| **BuildMSA** | `O(L_msa)` traversal; not numerically expensive | `history.ts: BuildMSA` | Sequential. | Stays on host (called once per likelihood eval); the alignment is a small integer structure. |

Bin/mask conventions for vectorized ports:
- **Pad lengths to geometric bins.** For sequence lengths `L_x, L_y` (and triad path lengths, and MSA column counts), pad up to the next bin in a fixed geometric series (e.g. `8, 16, 32, 64, 128, ...`). This keeps the number of distinct compiled JAX kernels at `O(log L_max) × O(log L_max)` (or `O(log L)` for 1D), avoiding recompilation per call.
- **Mask only when necessary.** The Forward likelihood is read at exactly `(L_x, L_y)`, not at the bin boundary, so within-bin "phantom" cells beyond the real sequence end never feed into the answer **provided emissions outside the real region are zero (log = −∞)**. For envelope-restricted DPs, confining the envelope indicator to `[1..L_x] × [1..L_y]` is sufficient; no extra masking pass is needed. For the unenveloped fast path or when reading off intermediate rows, use a fused `where(i ≤ L_x ∧ j ≤ L_y, value, −∞)` on the emission tensor.

## Cross-Reference: LaTeX Specification to TypeScript

The LaTeX document (`doc/tex/main.tex`) is the algorithmic specification. Section names are stable reference points (line numbers may shift). Below, LaTeX algorithm/equation names (from `\newcommand` macros) are mapped to their TypeScript implementations.

### Core Data Structures

| Concept (LaTeX section) | LaTeX macro | TypeScript |
|---|---|---|
| Dictionaries | `\dicts`, `\keys`, `\deletekey`, `\setkeyvalue` | Native `Map<K,V>` throughout |
| Trees | `\tree`, `\nodeset`, `\rootnode` | `tree.ts`: `Tree` (= `Set<BranchKey>`), `Node` (= `Integer`) |
| Tree navigation | `\children`, `\parentstub`, `\descendants`, `\leaves` | `tree.ts`: `Children()`, `Parent()`, `Descendants()`, `Leaves()` |
| Branch ordering | `\canonical{mn}` | `tree.ts`: `makeBranchKey(i,j)` → a **branded `number`** (`BranchKey = number & {__branchKeyBrand}`): the canonical packed integer `min·2²⁶+max` (smaller node in the high bits, so `(i,j)`/`(j,i)` collide); `parseBranch(key)` decodes it. NOT a `"min,max"` string. |
| Subtree operations | `\subtreeBranches`, `\subtreerootstub` | `tree.ts`: `SubtreeBranches()`, `SubtreeRoot()` |
| Sequences/Alphabets (sec "Sequences") | `\alphabet`, `\obsalph`, `\seqalph`, `\obsfn` | `sequence.ts`: `Alphabet`, `AlphabetMapping`, `ObservedFunction` |
| Pairwise alignments (sec "Pairwise alignments") | `\pairwise`, `\allpairwise`, `\directedpair` | `pairalign.ts`: `PairwiseAlignment` class |
| Alignment transpose | $a^T$ | `PairwiseAlignment.transpose()` |
| Alignment composition | $a \circ b$ | `PairwiseAlignment.compose()` |
| MSA (sec "Multiple alignments") | `\msa`, `\getpair`, `\alignedpos`, `\columnresidues` | `msa.ts`: `MSA` (= `MSAColumn[]`), `GetPair()`, `AlignedPos()`, `ColumnResidues()` |
| History (sec "The likelihood function") | `\history` | `history.ts`: `History` type |

### Evolutionary Model

| Concept (LaTeX section) | LaTeX macro | TypeScript |
|---|---|---|
| TKF probabilities (sec "TKF91 model transition probabilities") | `\tkfprobabilities` → $(\alpha,\beta,\gamma)$ | `tkf.ts`: `ComputeTKFProbs()` → `TKFProbs` |
| **TKF91 log-space identities** (`\secref{logspace}`, "Calculations in log space") — the `\log\gamma` / `\log(1-\gamma)` forms, cancellation-free, **no threshold and no fitted constant** (#193/#196, amended 2026-11-21) | `\expm` = `expm1`, `\expmmx` = `expm1mx`($x$)=$e^x\!-\!1\!-\!x$; $S$, $D$, $e_1$ | `ts/tkf.ts`: `tkfGammaS`, `tkfLogGammaS`, `logExpm1MinusX` (inside `ComputeTKFProbs`); `ts/mathutil.ts`: `expm1MinusX`. Rust twins `rust/src/kernels/tkf92.rs`: `tkf_gamma_s`, `tkf_log_gamma_s`, `log_exp_m1_minus_x`, `compute_tkf_indel_logs`; `rust/src/numerics/math.rs`: `exp_m1_minus_x`. The plain `\expm` is the library primitive: TS `Math.expm1`, Rust **`DetMath::dexp_m1`** (`numerics/detm.rs`) — ⛔ bare `f64::exp_m1` is clippy-banned at `rust/clippy.toml:16` and CI-gated, so one spec macro has four code spellings and a rename must move all four. All THREE tiers now carry the amended identity: `webgpu/kernels/wgsl/triad_transfer_build.wgsl` was ported 2026-11-21 (f32 `expm1mx_f` + the asymptotic `log S`; ⛔ f32 cannot use a bounded `α·S` product — it is SUBNORMAL there) |
| Root length distribution (sec "TKF92 equilibrium length distribution") | `\rootlengthprob` | Used implicitly in joint HMM normalization |
| Joint pair HMM matrix (sec "TKF92 joint pair HMM transition matrix") | `\jointpairmatrix` | `tkf.ts`: `TKF92JointPairHMM` constructor builds transition matrix |
| Joint pair HMM (sec "TKF92 joint pair HMM") | `\jointpairhmm` | `tkf.ts`: `TKF92JointPairHMM` class (extends `SmidePairHMM`) |
| **MixFrag indel model** (Appendix C, `\secref{mixfrag}`/`mixfragmatrix`/`mixfrageqmlen`; sampling `\secref{mixfragsample}`) | `\tau^{(F)}` (3F+2 pair HMM), phase-type length; fragtype-mixture SAMPLING | `substmodels/mixfrag.ts`: `mixfragPairTransLog`, `mixfragMarginalLengthLogProb`, `mixfragIndelTarget` (`'indel-pairhmm'` override; `--mixfrag`), `mixfragSamplingTarget` + `Mixfrag{Ext,Weight}SlideOperator` (`--sample-mixfrag`); Rust engine `engine.rs`: `IndelFactor::Override` + `mixfrag_indel_score` (fixed) + the mutable-mixture slides `mixfragExtSlide`(114)/`mixfragWeightSlide`(115) + `mixfrag_log_prior` — §A0-Inc2b (fixed) + §A0-MixFragSample (sampling) gates bit-identical |
| **Codon site-ω selection mixture** (Appendix K, `\secref{codonsiteomega}`, `\eqref{eq:gy94omega}`/`siteomegamix`/`siteomegagibbs`) | per-column ω-class over fixed GY94 grid (FUBAR) | `substmodels/codon-site-omega.ts`: `codonSiteOmegaPrior` (`'substitution-felsenstein'` override; `--sample-site-omega`) |
| **RASER covarion / SSRV** (Appendix K, `\secref{raser}`, `\eqref{eq:rasercompound}`/`raserreductions`) | compound `Q=ν(F−I)⊗I + I⊗diag(r_kQ)`, heterotachy | `substmodels/raser.ts`: `buildRaserCompoundQ`, `raserPrior` (`'substitution-felsenstein'` override; `--sample-raser`) |
| **RASER per-site ν** (Appendix K, `\secref{raserpersite}`, `\eqref{eq:raserpersitemix}`) | per-column ν-grid mixture (FUBAR) + shift-branch report | `substmodels/raser-persite.ts`: `raserPerSitePrior`, `raserPerSiteNuPosterior`, `accumulateRaserShiftReport` (`--sample-raser-persite`); Rust engine `engine.rs`: `SiteNuResident` / `site_nu_log_sub_h` (m·A compound peel) / `SubFactor::SiteNu` / arms 112(reassign)+113(weight) — §A0-SiteNu gate bit-identical (readouts deferred-by-name) |
| **Branch-site ω** (Appendix K, `\secref{branchmodel}`, `\eqref{eq:branchmodellik}`) | per-branch GY94 dispatch (PAML two-ratio), lineage selection | `substmodels/branch-omega.ts`: `branchOmegaPrior`, `computeLogSubBranchwise`, `foregroundBranchSet` (`--branch-omega`) |
| **Branch-SITE ω moving-alignment repair** (Appendix K, `\secref{branchsite-moving-align}`, `\eqref{eq:branchsiterepairhr}`/`branchsitemovingaccept`) | born-only column re-seat from the Cat(w) prior (the finite-mixture CAT-repair sibling; no G_0 draw) | `substmodels/branch-site-omega-repair.ts`: `branchSiteColumnChangingRepair` (`onHistoryProposed`; `--branch-site-omega-moving`) |
| **Partitioned models** (Appendix K, `\secref{partitionrate}` / `\secref{partitionunlinked}`, `\eqref{eq:partitionratelik}` / `partitionunlinkedlik`) | given-label per-column category → per-category relative rate (linked) or own GTR (unlinked) | `substmodels/partition-rate.ts`: `partitionRatePrior`, `partitionedLogSub`, `partitionedUnlinkedLogSub`, `perCategorySimplexSlideOperator` (`--partition` / `--partition-model unlinked-gtr`) |
| **Rate4Site per-site rate** (Appendix K, `\secref{rate4site}`, `\eqref{eq:rate4siteposterior}`/`rate4sitemean`) | empirical-Bayes per-site relative-rate posterior over the +Γ grid (conservation score); pure trace readout | `substmodels/rate4site.ts`: `buildRate4SiteConfig`, `rate4SitePosterior` (`--rate4site`, `site-quantity` report) |
| **MutSel codon model** (Appendix K, `\secref{mutsel}`, `\eqref{eq:mutselrate}`/`mutselstationary`) | mutation × selection: `Q_ij = μ_ij·S_ij`, HKY mutation × Halpern-Bruno fixation on per-AA fitness; π ∝ π^mut·e^F | `substmodels/mutsel.ts`: `buildMutSelRateMatrix`, `fixationTerm`, `mutSelPrior` (`'substitution-felsenstein'` override; `--sample-mutsel`) |
| **GTR block-Gibbs under a rate mixture** (Appendix K, `\secref{gtrmixgibbs}`, `\eqref{eq:gtrmixpool}`/`gtrmixexch`/`gtrmixfreq`) | shared-ρ/π GTR under +Γ/+I: pool Holmes-Rubin stats across rate classes (N summed, T̃ rate-weighted, r summed) into the freq/exch conditionals; invariant class (s=0) drops out | `substmodels/holmes-rubin.ts`: `holmesRubinGtrMixtureEStep`; `substmodels/gtr-blockgibbs.ts`: `foldedStats` (mixture-aware `freqBlockGibbs`/`exchBlockGibbs`); Rust `holmes_rubin.rs`: `holmes_rubin_mixture_estep`, `engine.rs`: `engine_holmes_rubin_estep_gtrmix`/`hr_estep_gated` |
| TKF91 joint pair HMM matrix (sec "The TKF91 joint pair HMM transition matrix") | `\tkfonejointpairmatrix` | `tkf.ts`: `buildTKF91JointMatrix(probs)` |
| TKF91 conditional WFST matrix (sec "The TKF91 conditional WFST transition matrix") | `\tkfonecondpairmatrix` | `tkf.ts`: `buildTKF91CondMatrix(probs)` |
| TKF91 triad HMM (sec "The TKF91 triad HMM") | `\tkfonetriadhmm` | `tkf.ts`: built internally by `TriadHMM` constructor at r=0 |
| TKF92 triad HMM (sec "The TKF92 triad HMM") | `\triadhmm` | `tkf.ts`: `TriadHMM` class (13 states: SS,sI,MM,mI,MD,IM,iI,ID,Ds,Dm,Di,Dd,EE; built via TKF91 base + boundary-preserving r-correction; constructor signature `new TriadHMM(params, ellY, ellZ)`) |
| Substitution matrix | `\submat`, `\eqm` | `submat.ts`: `RateMatrix` interface, `DenseRateMatrix`, `BlockyRateMatrix` |
| Model parameters | `\params = (\insrate,\delrate,\fragext,\submat,\eqm)` | `tkf.ts`: `TKF92Params = {sub: RateMatrix, indel: TKF92IndelParams}` |

### Pair HMM States & Paths

| Concept | LaTeX | TypeScript |
|---|---|---|
| SMIDE states | `\sta, \mat, \ins, \del, \fin` | `smide.ts`: `SmideStateIndex` enum (S=0, M=1, I=2, D=3, E=4) |
| State type function | `\statetype` | `hmm.ts`: `PairHMMStateType` enum, `StateTypeFunction` |
| State path | `\statepath` (= $\phi$) | `hmm.ts`: `StatePath` (= `StateIndex[]`) |
| Branch-indexed path set | `\pathset` (= $\mathcal{P}$); entry $\pathset_{lm}$ is the path on branch $(l,m)$ | `mcmc.ts`: `BranchPaths` (= `Map<BranchKey, SmideStatePath>`) |
| Matched-reverse involution | `\matchedrev` (= $\mathcal{R}$); $\sigma = \matchedrev(\pi)$ | Implicit per-iteration in `splitandalignprob` and `alignnodesprob`; no single function (the construction is embedded in the prob-version algorithms). |
| Triad states | `\triadstart, \matmat, \matins, ...` | `tkf.ts`: `TriadStateIndex` enum (SS=0..EE=12) |
| Mid-alphabet | $\{\mat,\ins,\del\}$ for triad output | `tkf.ts`: `MidAlphabetSymIndex` enum, `MidAlphabet` array |

### Algorithms

| Algorithm (LaTeX section & label) | LaTeX macro | TypeScript |
|---|---|---|
| **Felsenstein pruning** (sec "Felsenstein's discrete-state pruning algorithm") | `\columnprofile`, `\columnprob` | `felsenstein.ts`: `ColumnLogProfile()`, `ColumnLogProb()` |
| **Root profile / PSWM** (sec "Probability profile of a sequence in a MSA") | `\rootprofile` | `felsenstein.ts`: `logRootProfile()`, `logHistoryRootPSWM()` |
| **Gap probability** (sec "Gap probabilities summed over indel orderings") | `\gapprob` with $_2F_1$ hypergeometric | `hmm.ts`: `GapProb()`, `logGapProb()`; `mathutil.ts`: `hypergeom2F1()`, `logHypergeom2F1()` |
| **MixFrag gap probability** (Appendix C, `\secref{mixfraggapprob}`) | `\gapprob^{(F)}` per-gap 2D forward (mixture breaks $_2F_1$) | `substmodels/mixfrag.ts`: `logMixFragPairGapProb` (per-gap-region 2D forward + fragtype matrix-chain) |
| **Gap traceback** (Alg GapTraceback) | `\gaptraceback` | `hmm.ts`: `GapTraceback()` |
| **Alignment traceback** (Alg PairwiseTraceback) | `\aligntraceback` | `hmm.ts`: `AlignTraceback()` |
| **Path probabilities** (sec "State path probabilities") | `\pathtransprob`, `\pathemitprob`, `\pathprob` | `hmm.ts`: `logPathTransProb()`, `logPathEmitProb()`, `logPathProb()` |
| **Pairwise align probabilities** (sec "Pairwise alignment probabilities") | `\pairaligngapprob`, `\pairemitprob`, `\pairprob` | `hmm.ts`: `logPairAlignGapProb()`, `logPairAlignEmitProb()`, `logPairAlignProb()` |
| **State path ↔ alignment** (sec "State paths and pairwise alignments") | `\statepathtopairalign`, `\ancestorlength`, `\descendantlength` | `hmm.ts`: `StatePathToPairAlign()`, `AncestorLength()`, `DescendantLength()` |
| **Most probable state path** (Alg aligntostate) | `\mostprobablestatepath` | `smide.ts`: `MostProbableStatePath()` |
| **Forward algorithm** (sec "Forward algorithm with envelope") | `\forwardmatrix`, `\forwardlikelihood` | `smide.ts`: `SmideForwardMatrix` class, `.getLogForward()` |
| **Forward traceback** (Alg Traceback) | `\forwardtraceback` | `smide.ts`: `SmideForwardMatrix.traceback()` |
| **Null state elimination** (sec "Null state elimination") | `\eliminatestates` | `tkf.ts`: `TriadElim()` |
| **Null state restoration** (Alg RestoreNull) | `\restorestates` | `tkf.ts`: `TriadRestoreNullState()` |
| **Strip path** | `\strippath` | `hmm.ts`: `StripPath()` |
| **Split triad path** | `\splittriadpathtojointcondpaths` | `tkf.ts`: `SplitTriadPath()` |
| **Compose triad path** (Alg composepaths) | `\composetriadpathfromjointcondpaths` | `tkf.ts`: `ComposeTriadPath()`; also `smide.ts`: `ComposeSmideStatePaths()` |
| **Transpose state path** | (implicit in `\directedpair`) | `smide.ts`: `TransposeSmideStatePath()` |

### Alignment Envelopes

| Envelope type (LaTeX section) | LaTeX macro | TypeScript |
|---|---|---|
| Path-based envelope | `\statepathenvelope` | `envelope.ts`: `StatePathEnvelope()` |
| Coordinate-based envelope | `\envelopefor` | `envelope.ts`: `CoordEnvelope()` |
| Full envelope | `\fullenvelope` | `envelope.ts`: `FullEnvelope()` |
| Banded envelope (sec "Banded envelope around a pairwise alignment") | `\alignmentbandedenvelope` | `envelope.ts`: `AlignmentBandedEnvelope()` |
| Local envelope | `\localenvelope`, `\localalignmentenvelope` | `envelope.ts`: `LocalAlignmentEnvelope()` |
| Envelope dispatch | `\makeenvelope` | `history.ts`: `MakeEnvelope()` |

### History Manipulations

| Operation (LaTeX section) | LaTeX macro | TypeScript |
|---|---|---|
| Build MSA from history (Alg buildmsa) | `\buildmsa` | `history.ts`: `BuildMSA()` |
| Add branch (Alg addbranch) | `\addbranch` | `history.ts`: `AddBranch()` |
| Delete branch (Alg deletebranch) | `\deletebranch` | `history.ts`: `DeleteBranch()` |
| Split branch (Alg splitbranch) | `\splitbranch` | `history.ts`: `SplitBranch()` |
| Merge branches (Alg mergebranches) | `\mergebranches` | `history.ts`: `MergeBranches()` |
| Make subtree (Alg makesubtree) | `\makesubtree` | `history.ts`: `MakeSubtree()` |
| Make pair guide (Alg makepairguide) | `\makepairguide` | `history.ts`: `MakePairGuide()` |

### MCMC Components & Moves

| Move (LaTeX section) | LaTeX macro | TypeScript |
|---|---|---|
| **Sample paths** (Alg samplepaths) | `\samplepaths` | `mcmc.ts`: `SamplePaths()` |
| **Sampled paths prob** (Alg samplepathsprob) | `\sampledpathsprob` | `mcmc.ts`: `logSampledPathsProb()` |
| **Sample midpoint** (Alg samplemid) | `\samplemidpoint` | `mcmc.ts`: `SampleMidpoint()` |
| **Sampled midpoint path prob** (Alg samplemidprob) | `\samplemidpointpathprob` | `mcmc.ts`: `logSampledMidpointPathProb()` |
| **Sample subtree** (Alg samplesubtree) | `\samplesubtree` | `mcmc.ts`: `SampleSubtree()` |
| **Align nodes** (sec "Align node to node", Alg alignnodes) | `\alignnodes` | `mcmc.ts`: `AlignNodes()` |
| **Align nodes prob** (Alg alignnodesprob) | `\alignnodesprob` | `mcmc.ts`: `logAlignNodesProb()` |
| **Split and align** (sec "Align node to midpoint of branch", Alg splitalign) | `\splitandalign` | `mcmc.ts`: `SplitAndAlign()` |
| **Split and align prob** (Alg splitalignprob) | `\splitandalignprob` | `mcmc.ts`: `logSplitAndAlignProb()` |
| **Align subtree** (sec "Realign subtree", Alg alignsubtree) | `\alignsubtree` | `mcmc.ts`: `AlignSubtree()` |
| **Prune-graft-align / SPRA** (sec "Subtree prune and regraft with alignment", Alg prunegraftalign) | `\prunegraftalign` | `mcmc.ts`: `PruneGraftAlign()` |
| **Prune-graft / SPR** (sec "Subtree prune and regraft without alignment", Alg prunegraft) | `\prunegraft` | `mcmc.ts`: `PruneGraft()` |
| **Target likelihood** (sec "The likelihood function") | `\targetdistribution` | `mcmc.ts`: `makeTKFLogLikelihood()` → `TargetLogLikelihood` |
| **MEA consensus alignment** (Appendix, `\secref{mea}`) | (column-DAG decoder; TCS/SPS objectives) | `consensus.ts`: `decodeMEA(samples, objective)`, `MEAObjective` |
| **Learned attachment residual** (NN-kernel appendix, `\secref{nnresidual}`/`\secref{nnkernel}`, `\eqref{eq:nnresidualweight}`) | additive `f_θ` on the likelihood-weighted regraft selection (generalises the `\secref{pluggableattach}` filter's `{0,−∞}` mask; DB by the arbitrary-weights firewall) | `priors.ts`: `attachmentPolicy.candidateScorer` / `AttachScorerCtx`; `mcmc-runner.ts`: `likelihoodWeightedAttachmentProposal(...,candidateScorers)`; `nn-features.ts` (canonical featurizer); `nn-trajectory-logger.ts` + `--nn-log-trajectories` (P0 training-data logging) |
| **Batched multiple-try reattachment (BMTR)** (Appendix N, `\secref{batchreattach}`, `\eqref{eq:batchweight}`/`batchaccept`/`batchproposalweight`) | product-space `(branch,split,pendant,rates)` MTM trial set, all `N` realign-marginal Forward evaluated in one batched dispatch; `N=1` bit-reduces to `reattachMTM`; external proposal `g` shapes trials (mixing), MH owns correctness | `mcmc-runner.ts`: `batchReattachMTM` (reuses `reattachWeight`/`pruneGraftAlignForward`/carried-CLV verbatim); `--weight-batch-reattach` / `--bmtr-candidates` / `--bmtr-external`; batched tiers `ts/webgpu/{probe-batch-capacity,dispatchers/smide-batched}.ts` + `webgpu/kernels/wgsl/smide_forward_batched.wgsl` |
| **Sampled tip-date uncertainty** (phylodynamics appendix, `\secref{tipdateuncertainty}`, `\eqref{eq:tipdateaccept}`) | per-uncertain-leaf age prior (bounded-uniform / normal) + a symmetric bounded slide on ONE leaf age (`tip < parent` guard); tree-prior density recomputed with the moved age; OPT-IN ⇒ fixed-date runs bit-identical | `timetree/tip-dates.ts`: `tipDatePriorTerm`, `tipDateSlideOp`, `TipDateSlideMove`, `leafAgeLogDensity`; `--date-uncertainty` / `--tip-date-window` / `--weight-tip-date`; term-codec `tipDatePrior` |

### Key LaTeX Macros (Non-Obvious)

| Macro | Expansion | Meaning |
|---|---|---|
| `\insrate` | $\lambda$ | TKF insertion rate |
| `\delrate` | $\mu$ | TKF deletion rate |
| `\fragext` | $r$ | TKF92 fragment extension probability |
| `\ggi` | GGI (subscript) | Generalized Geometric Indel model |
| `\tkf` | TKF92 (subscript) | TKF92 model |
| `\smide` | $\{S,M,I,D,E\}$ | SMIDE state set |
| `\felsmx` | $E_\rho$ | Felsenstein matrix |
| `\pswm` | $W$ | Position-specific weight matrix |
| `\history` | $\mathcal{H}$ | Evolutionary history = (nodes, tree, branch lengths, seq lengths, pairwise alignments) |
| `\oneminus{x}` | $\bar{x}$ | $1-x$ shorthand |
| `\envcoords` | $\xi$ | Local envelope coordinates |
| `\guidemsa` | $\mathcal{M}^{(guide)}$ | Guide MSA for envelope construction |
| `\proposal` | $\mathcal{Q}$ | Proposal distribution |
| `\sigmainvariance` | $\sigma$-invariance | Structural identity preserved by `\samplemidpoint`: the composed output $\statepath^{(lm)}\compose\statepath^{(mn)}$ equals the input $\statepath^{(ln)}$, because `\samplemidpoint` only re-samples the $m$-attribution of indels (preserved by `\strippath`). Empirically verified by `_stat_sigma_invariance.test.ts`. NOT a density-cancellation claim — the per-iteration Hastings factor is $h_2/h_1$, not $\exp(\log h_1 + \log h_2)$. The augmented-MH detailed balance relies on the matched-reverse involution $\matchedrev$ on auxiliary trajectories, separately. |

## Implementation Status

### Complete and Tested
- All primitive data structures (trees, sequences, pairwise alignments, MSAs)
- Substitution rate matrices (dense, block-diagonal/mixture, JSON import)
- SMIDE Pair HMM (Forward algorithm, stochastic traceback)
- TKF92 model (joint pair HMM, 13-state boundary-preserving triad HMM built from TKF91 base + r-correction; the 6-state conditional pair HMM was removed in the strip-J refactor — see `doc/archive/proposals/triad-strip-J.md` for the design rationale)
- Felsenstein pruning algorithm
- Alignment envelopes (full, banded, local)
- History manipulation (add/delete/split/merge branches, build MSA)
- MCMC components: SamplePaths, SampleMidpoint, logSampledMidpointPathProb. The midpoint-prob function mirrors the SampleMidpoint construction exactly (forward DP on the eliminated triad HMM + the RestoreNull identity).
- MCMC components: AlignNodes, logAlignNodesProb, SplitAndAlign, logSplitAndAlignProb
- MCMC moves: AlignSubtree (random-subtree realignment), `alignBranch` (Holmes-Bruno single-branch Gibbs), `alignNode` (Redelings-Suchard 3-star MH), PruneGraftAlign (SPRA), PruneGraft (SPR), NNI/NNIA (topology), TreeScaling, BranchSliding. The runner (`mcmc-runner.ts`) is the production dispatcher; `alignBranch`/`alignNode` are default-on in the CLI (`--weight-branch`/`--weight-node`).
- Forward-density underflow safety: `mathutil.safeLogSub` (returns −∞ only when BOTH operands are −∞, else exact, so genuine NaN still surfaces) at the path-density sources, plus forward-only reject guards in PruneGraft/PruneGraftAlign/AlignSubtree. Prevents `(−∞)−(−∞)=NaN` H-R at extreme branch lengths.
- odds-emission PSWM fix: SMIDE Forward match emission uses profile-level odds `E_M/(E_D·E_I)`, not per-residue `E[odds]` (the old bug caused ~100% alignment-move rejection on soft CLV profiles at protein scale).
- Async likelihood/runner: `makeTKFLogLikelihood` and all proposal kernels / runners are `async`; `makeTKFLogLikelihoodComponents` is the sync `(h)→{logIndel,logSub}` companion (sum = logL at temperature 1).
- CIGAR tree encoding
- File I/O: Newick, FASTA, Stockholm formats
- Forward TKF92 simulator (`ts/simulator.ts`): root length from `\rootlengthprob`, then per-branch **exact** joint sampling of `(state path, descendant sequence)` conditional on the parent sequence — via marginal-over-residues Forward DP on the regularized TKF92 conditional pair HMM followed by stochastic traceback. M-step traversals sample `Y[j-1] ~ exp(Qℓ)[X[i-1], ·]`; I-step traversals sample `Y[j-1] ~ eqm`. The per-branch draw is exact (no myopic step-wise renormalisation); composing per-branch draws top-down over a tree yields an exact joint history draw under the TKF92 generative model. Suitable for SBC and exact-marginal comparisons. (Earlier versions of this note described an older myopic implementation that has since been replaced; the live spec is at `ts/simulator.ts:9-12`.)
- Shared seeded RNG (`ts/rng.ts`): one `seededRNG` (LCG) used everywhere instead of four copy-pasted LCGs. `mersenneTwisterRNG` is available for new statistical work.
- MCMC runner safety: `runMCMC` no longer swallows exceptions silently. `MCMCConfig.strictMoves: true` re-throws errors raised inside a proposal kernel; otherwise they are tallied per-move-type in `MCMCTrace.errorCounts`. `MCMCConfig.burnIn` actually slices the trace now (previously stored, never honoured), with `MCMCTrace.burnInRecords` reporting how many thinned records were discarded.

### Recently resolved (do NOT re-open as if open)

No open kernel-correctness issues as of 2026-06-10.  The following were real and
are fixed — listed so a stale note elsewhere doesn't send you chasing a zombie:

- **"Topology-mixing gap vs BAli-Phy"** — NOT a real acceptance or move gap; a recurring misreading of BAli-Phy's
  statistics and units. See the landmark at the top of "Current state" and
  `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`. Older findings asserting it carry a supersession
  pointer.

- **MH-acceptance convention.** The `logHastingsRatio` returned by AlignSubtree /
  PruneGraftAlign / PruneGraft is the FULL M-H log acceptance ratio (Q-ratio +
  target ratio); the runner accepts via `log(u) < logHR` and adds nothing more.
  `TreeScaling` / `BranchSliding` return only the proposal Q-ratio and the runner
  adds the target ratio for them.
- **SBC on PGA / mixed AS+PG+PGA** — was a test-setup manifold mismatch (constant-T
  simplex), not a kernel bug; fixed by `sampleBranchLengthsPerReplicate` on `SBCConfig`.
- **PruneGraft / AlignSubtree NaN H-R** — forward-density underflow; fixed by
  `safeLogSub` + forward-only guards (see "Complete and Tested" above).
- **`logGapProb` linear-product underflow (issue #48, 2026-09-26)** — at extreme branch lengths the
  transition-probability prefactors of `hmm.ts:logGapProb` underflowed to 0 in linear space, so a gap read
  −∞ against a finite path density and the SPR/SPRA H-R became NaN. Products are now assembled from logs
  when (and only when) the linear value is sub-normal — bit-identical otherwise. Gate `gap-prob-underflow.test.ts`.
  (Chains with no branch-length prior can still drift to huge lengths; that is an improper target, not a bug.)
- **displaceHistory no-op** — the recovery harness silently applied ZERO displacement
  after the async rollup (called async/tuple `PruneGraftAlign` as sync/object); fixed
  2026-06-10.  Any recovery / topology-mixing conclusion drawn from displaced-init runs
  *between the async rollup and that fix* measured exploration-from-truth and is suspect.

### Test coverage (the moves ARE tested now)
The MCMC moves have substantial coverage — do not re-add "write a test for X" for these:
- **AlignSubtree** — `_stat_alignsubtree_mh_vs_exact` (M-H chain vs exact enumerated
  alignment posterior, TV gate) + the mixed-move DB tests.
- **PruneGraft / PruneGraftAlign** — per-state DB diagnostics + `_stat_db_mixed_moves`,
  `_stat_db_mixed_labeled_{long,brlen}`, plus the PGA adjacent-ins/del targeted DB test.
- **alignBranch / alignNode** — validated via the full-envelope Gibbs invariant
  (alignBranch=100% accept) and DB-inheritance from AlignSubtree.  (A *permanent*
  isolated DB/exact test for these on a non-degenerate fixture is still a nice-to-have;
  the 3-leaf `01v10v1` fixture is too peaked to exercise them — its conditional is
  near-deterministic.)
- **makeTKFLogLikelihood** — exercised by every stat/SBC test; SBC validates the whole
  target end-to-end.

Genuinely thinner: `AlignNodes`/`SplitAndAlign` have prob-consistency coverage via the
moves that call them but no standalone unit test.

### Not Yet Implemented
- ~~Parameter-sampling MCMC moves~~ **DONE**: indel rates λ/μ/r (`--sample-indel`,
  `\secref{indelparam}`, SBC-validated `_stat_sbc_indel`); substitution params — GTR
  exchangeabilities/frequencies block-Gibbs, +Γ α, +I p_inv (`--weight-gtr-*` etc.,
  `\secref{subparam}`).  Plugin param-training also shipped (MixDom `--sample-mixdom`).
- ~~Coalescent/clock priors~~ **DONE**: constant-Ne coalescent + UCLN relaxed clock +
  Mode-2 time-tree (`--time-tree`); MASCO structured-coalescent SHIPPED
  (`ts/phylogeo/mascot.ts`, `\secref{masco}`, `--masco`; serially-sampled since F3.6(b)).
  Uniform tree prior remains the Mode-1 default.
- ~~Full MCMC kernel loop with mixing diagnostics~~ **DONE**: `runMCMC`/`mcmc-runner.ts`
  with ESS/structure-ESS diagnostics, adaptive move weighting, replica exchange (MC³).
- Performance optimizations: **largely done** (WASM + WebGPU/WGSL ports of SMIDE Forward,
  Felsenstein pruning, Viterbi, MixDom; band-compact analytic-delete Forward).  Remaining:
  dynfield field-pruning 3-tier port (LF-6, in progress).

## Conventions & Patterns

- **Log-space arithmetic**: All probability calculations use log-space (`logSumExp`, `logGapProb`, etc.) to avoid underflow
- **Canonical branch keys**: Branches stored as a branded packed-integer `BranchKey` (`min·2²⁶+max`, smaller node in the high bits — a `number`, **not** a `"min,max"` string); `makeBranchKey(i,j)` encodes (canonical, order-independent), `parseBranch(key)` decodes to `[lo,hi]`
- **Deterministic testing**: Tests use the shared `seededRNG` from `ts/rng.ts` (a Numerical-Recipes-style LCG) with fixed seeds for reproducibility. New statistical work that needs better-quality draws should use `mersenneTwisterRNG` from the same module.
- **Node indices**: Nodes are integers (`Node = Integer`); node names stored separately in `NodeNameMap`
- **0-indexed alignment positions**: `PairwiseAlignment` pairs use 0-based sequence positions (the first matched residue is `(0, 0)`). Sequence-length-aware code that walks pairs (e.g., `logPairAlignGapProb`) initialises cursors at `-1` so that the leading gap is `li - (-1) - 1 = li`.
- **State paths include S and E**: Full state paths start with SmideStateS and end with SmideStateE
- **History is immutable-ish**: Operations like `AddBranch`, `DeleteBranch` return new History objects
- **LaTeX as spec**: The LaTeX document is the definitive algorithm specification; code should match it
- **MCMC runner errors are loud, not silent**: move kernels throw on structural problems; the runner either re-throws (`MCMCConfig.strictMoves: true`) or counts (`MCMCTrace.errorCounts`). Don't add bare `try {} catch {}` blocks back; if a fault path is intentionally non-fatal, surface it through the counter.
- **Indel-factor tempering divergence (intentional — do NOT "fix")**: a `'indel-pairhmm'` **factor override** (e.g. MixFrag, `ts/substmodels/mixfrag.ts`) is tempered **result-level** (`(1/T_indel)·logP`, the power posterior `P_indel^{1/T}`); the **base TKF92** indel path instead tempers the pair-HMM **per transition** (each `τ_ij^{1/T}`). The two are **identical at T=1** (the cold/target rung) and differ only in the shape of **hot replica rungs**. Result-level is the standard power posterior the MC³ swap criterion assumes (untempered energies × Δβ), so overrides are the swap-consistent ones; base TKF92's per-transition scheme is the EvolMoves-bespoke choice (diffuses alignments hot, at the cost of the length-inflation runaway that needed length caps). Documented at the `ts/mcmc.ts` indel-override branch, the `LikelihoodFactorOverride` type doc in `ts/priors.ts`, and `mixfragIndelTarget`.

## Plans for next steps

`doc/plans/` contains three companion documents that enumerate the remaining work:
- `experimental-plan.md` — Tier 1 correctness experiments (per-move HR-consistency tests, Machine-Boss-as-oracle exact marginal-likelihood checks, ergodicity), Tier 2 effectiveness experiments (synthetic recovery, BAliBASE, posterior-predictive, burn-in characterisation), Tier 3 hyperparameter optimisation. Read this before adding more tests or experiments.
- `jax-port.md` — strongly-typed JAX port plan (jaxtyping + beartype + equinox + pydantic; geometric `LengthBin` enum; SMIDE 2D Forward as `jax.lax.scan` over rows wrapping `associative_scan` over columns; Triad 1D Forward as `associative_scan` in log-semiring; Felsenstein tree-postorder DP batched over MSA columns).
- `rust-port.md` — Cargo workspace layout, type translations from TS, hot-path performance differences, equivalence-test protocol against TS fixtures.
