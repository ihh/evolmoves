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
- **`doc/archive/landmarks.md`** — the landmark ARCHIVE (**241 entries**; this file keeps only the
  newest twelve, so GRADUATE the oldest whenever you add one — five graduated 2026-12-28 and the count
  moves with them).  ⛔ A new landmark goes in THIS file, never there; entries graduate when they age out.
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
**W6.B capability parity: 10 `C::Port` rows + 5 `C::ReferenceDefect`** (★ 11 → 10 on 2026-12-28: `--shared-topology-mtm K` PORTED, which also closes the whole `--shared-topology-*` family) (★ 18 → 15 on 2026-12-28: the multi-chain ASDSF stop — `--auto`/`--chains`/`--asdsf`, THREE rows and ONE capability — became a DECLARED DROP by owner decision, recorded as an owner exception in `DECLARED_DROPS`; and the row had gone 17 → 18 the day before for the `posterior-predictive` narrowing)**.  W12: 145 of 220 (9 declared drops).  W5: 80 of 114 (7
drops).**  ≈ **70 % by suite count** once drops are removed (225 of 318) — and that figure FLATTERS it,
because the mechanical middle is what is done.  ⛔⛔ **THE 10 CAPABILITY ROWS GATE BOTH BURN-DOWNS.**  ★★ **CORRECTED 2026-12-28, and the figure this file carried was wrong in BOTH directions:** it said *"5 are [S] and must NOT be lifted"*, and re-measuring each row's own evidence says **FOUR**, not five — `--families --gtr ×` a mixture is explicitly *"A CAPABILITY THE REFERENCE HAS, so it is a Port row under D-C"*, blocked on upstream GitHub **#73**, not a defect we must never match.  The four are now `C::ReferenceDefect`, a class added under an explicit OWNER EXCEPTION to D-C and kept CONDITIONAL by `every_reference_defect_row_names_what_would_lift_it`.  ⇒ the genuine funded remainder is **TEN**, one of which waits on a REFERENCE fix rather than on this binary.  ★★ **AND THE TEN ARE NOT TEN INDEPENDENT ITEMS — MEASURED 2026-12-28 (port-debt I-31): FIVE of them cite TKF-DP machinery, and three of those are ONE FUNCTION WITH TWO BRANCHES** (`repairBookkeeping`'s relabel branch is *"the path the S-1 pinned realign and reattachMTM use"*, which is what `--tkfdp-realign` wants; its born-only branch is what `--weight-tkfdp-topology` wants; `--tkfdp-anneal-rungs` IS the annealed variant's `nRungs`).  ⇒ the queue is nearer **six capabilities** than ten, and the TKF-DP repair is the single largest lever.  ⛔⛔ **AND IT IS THE ONE SIZING MEASURED AS UNDERSTATED**: the row claimed *"one repair hook plus its DB gate, L → M"*; the dependency surface is ~**606 lines** of DB-critical cluster code of which the port has about **20**, so it is re-sized **M → L**.  ★ The discriminator against the three OVERSTATED rows before it is concrete and worth reusing: those were **assemblies of primitives that already existed**; this needs **primitives that do not exist**.  Ask *"does the port already have the pieces?"*, never *"is the register pessimistic?"*  ⚠ Do not re-derive "≈5 terminal" from this paragraph's history: the register's own class counts are the authority.  And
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
Rust: **1053 cargo tests across 33 binaries** (`cargo test --release --features cli --no-fail-fast`;
★★ **BUT DO NOT ITERATE IN THAT LANE — MEASURED 2026-12-28, a one-line edit to a register `why` string cost
161.70 s of RELEASE rebuild to run 50 tests that execute in 0.31 s (a 520:1 build-to-test ratio), and 68.83 s
in debug.**  The source-scraping censuses need no optimisation at all.  `refusals.rs` had ZERO `crate::`
references, so it MOVED to `rust/tests/refusal_register.rs` and its lane is now:
```sh
cargo test --features cli --manifest-path rust/Cargo.toml --test refusal_register   # 0.82 s, 197x faster
```
⚠ Use the release lane as the CLOSING gate, never as the edit loop.  ★ The LIB censuses (`engine/source_census.rs`, `engine/reform_census.rs`,
`engine/deferral_census.rs`, `test_tiers.rs`) were MEASURED and deliberately NOT moved — release
**175.75 s** vs debug **27.70 s** for a one-line touch, so the flag alone buys 6.3× at zero risk, and the
move would cost restructuring three MUTUALLY coupled files (two import `source_census::census`, and an
integration test cannot see `#[cfg(test)]` lib items) plus weakening `source_census.rs:358`, which uses
ITSELF as the witness that its test-only derivation works.  Their lane is:
```sh
cargo test --features cli --manifest-path rust/Cargo.toml --lib <census_name>   # no --release
```
⛔ The register's SELF-SCRAPE guard moved with it and was RE-POINTED rather than deleted: the file still
opens with `#[cfg(test)]`, so it is still the degenerate case the production-only cut must yield NOTHING
for.  Deleting it as "no longer applicable" would have cost that cut its only real-world degenerate case.
 ✔ FULLY re-measured 2026-12-28 after the MTM port: **1054 passed / 0 failed / 73 ignored** across **33** binaries (⚠ the same day's earlier records read 1052 across 32 and 1053 across 33; the 33rd binary is the moved refusal register. Re-measure, never add — that is why this line keeps being wrong by one) (the five-bug port added 27 cells to the 1024 measured 2026-12-27) (⚠ the headline literal **959** that stood here was stale by 65; re-measure, never add) (⚠ the **959 / 70** this line carried was a 2026-12-20 figure, stale by 63 tests — the per-increment landmarks had moved past it and the headline never followed; re-measure, never add) across 32 binaries — 950 (I11) → 952 (the `--families` F-4/F-5 commits) → 959 here (+2 pooled-stats, +1 flux determinism, +4 branch-length-bin), the arithmetic even; the one new `#[ignore]`d cell takes the stat lane 69 → 70.  ★ And the full cargo STAT tier is **70 passed / 0 failed**, re-run because the flux harness's pair SELECTION changed and that reaches all 23 of its call sites.  Earlier measurement, after I11: **950 passed / 0 failed / 69 ignored** across 32 binaries — 933 (I8c) → 941 (I10's refusal census, +8) → 944 (I9's shared source census, +3) → 950 (I11's global-state census +4 and BranchKey canonicality +2) — +4 over I8a's 929, the Mode-2 slide census. ⚠ The figure this line carried was **923, stale by SIX** — the I6b landmark had already measured **926** and this headline was never moved; +3 on top of that is the phase-4 prior-fold guards, which is the whole of I8a's addition. The realign branch-pick increment had taken it 917 → 923 (+6 `BranchPick`); I7d took it 914 → 917; I7c 911 → 914 across 32 binaries (+3 = the inverse-coverage census, the capture/restore round trip, the configuration-slot refusal); I7b itself was UNCHANGED at 911, +1 coverage census −1 retired self-disposing declaration, the arithmetic even; +22 over the 889 recorded 2026-12-17 (4 spec-population census + 3 `kernel_accept` + 5 `taxon_names` + 2 slot-vocabulary + 4 slot/trace scrapers + 1 `manifest_role` wire pin + 2 cap-guard + 1 engine-walk superset); ⛔ use `--no-fail-fast` — a plain run ABORTS at the first failing binary and reads like a short suite; (the W12 burn-down had taken it 376 → 820, i.e. doubled the estate); ✔ **the `--features "cli gpu"` figure is MEASURED (2026-12-21): 1008 passed / 0 failed / 75 ignored**,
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

### ★★★ `--summed-out-msa × --sample-indel` — THE PORT HALF SHIPPED AND THE BLOCKER MOVED: a reference cache whose key omits a dependency (2026-12-28)
Taken as the next `C::Port` row after the MTM port, re-measured first.  The row's stated blocker was
ACCURATE and is now FIXED — and parity still does not follow, because the reference's target is
stale-cached.  **`C::Port` stays 10; `C::ReferenceDefect` 4 → 5.  GitHub #78 filed.**
- **★ THE STATED BLOCKER WAS AN ASSEMBLY, as the last three rows were.**  It read *"the engine's
  indel-slide arm scores via `engine_likelihood`, not `summed_out_ell`, so `new_ll − cur_ll` would mix two
  targets"*.  ✔ `chain_target` already dispatches summed-out/mixdom/base AND already takes `lambda`/`mu`/`r`
  as explicit parameters, so routing the arm through it with the PROPOSED rates is the whole change.
  ⚠ **And the GTR arm fifteen lines below already carried the identical fix, with a comment NAMING this
  refusal** (*"the exact shape the --summed-out-msa x --sample-indel refusal describes by name"*): the
  sibling was repaired while this one stayed refused, and nobody connected them.
- **⛔⛔ PARITY DID NOT FOLLOW, AND THAT IS THE RESULT.**  With the arm fixed the composition RUNS at exit 0
  and **diverges on the per-iteration TRACE in 6 of 6 cross-tier cuts, with `-o` IDENTICAL in every one** —
  the `-o`-is-blind trap, which is why the gate reads the trace.
- **✔ LOCALISED BY THE ACCEPTANCE TABLE, not guessed.**
```text
  alignBranch 4/5   alignNode 2/7   alignSubtree 7/10   branchSlide 12/12   treeScale 5/6   <- IDENTICAL
  term operators    native 17/20                        reference 12/20                     <- NOT
```
  Same proposals, different accept ratio — and the first differing trace row moves `log_likelihood` by **one
  ULP** with `alignment_length` and the tree unchanged.  ⇒ not a proposal or rng-phase divergence: the tiers
  disagree about the TARGET.  ★ That pairing is the reusable half: *identical structural counts + divergent
  term-op counts = a target disagreement reachable only by the parameter those ops move.*
- **★★ THE MECHANISM IS A REFERENCE CACHE WHOSE KEY OMITS A DEPENDENCY — two layers, each sufficient.**
```text
  ts/ancestral-target.ts:139   cacheFor(p) keys the cache MAP on `p.sub` IDENTITY.  An indel slide changes
                               `p.indel` and leaves `p.sub` the same object => the cache is REUSED.
  ts/alignment-auxiliary.ts    AlignmentAuxiliaryForwardCache FREEZES `this.params` in its constructor and
    :143 :185 :194             keys entries on `(neutral, t, x, y)` -- NO params at all.
```
  ⇒ the reference scores `P(align|seqs)` at the **initial** λ/μ/r for the whole run, so its target does not
  depend on the parameter it is sampling and the move accepts on the prior alone.  `logServiceA` is part of
  the TARGET, not a proposal density, so this moves the stationary law.  The
  [[alignment-blind-column-cache-class]] shape, one layer up.
- **⇒ REFUSED BY NAME rather than matched** — the `--beta-power × --summed-out-msa` precedent: reproducing a
  stale-cache target would mean sampling a law the reference does not intend.  ⛔ But the **target-aware arm
  is KEPT**: ✔ MEASURED byte-neutral across **12 of 12** `--sample-indel` configurations (20–87 distinct logL
  each, so the arm ran) plus the 44-config shared-tree sweep — every output, stdout, stderr and exit code.
- **★★ THE CAPABILITY BIT WAS SPLIT BEFORE THE LIFT, not during it.**  `owns_indel` was doing double duty
  (*"this owner computes the indel factor"* AND *"therefore refuse `--sample-indel`"*) and **cannot** be
  flipped: `owner_caps_match_plugin_registry` asserts it equals the TypeScript registry's value, and
  `cli/manifest_builder.rs` reads it to declare factor ownership.  The composition question moved to its own
  `composes_with_indel_rate_sampling` with a `CAPABILITY_MIRRORS` row.  ★ That is the `owns_both_factors`
  lesson applied IN ADVANCE rather than after a census quietly emptied.
- **⚠⚠ AND MY OWN ASSERTION ABOUT MIXDOM WAS WRONG, refuted by measuring it.**  I reasoned that MixDom's
  per-domain TKF91 could not take a base-rate slide; ✔ the reference RUNS `--mixdom --sample-indel` (protein
  fixture, exit 0, `indelRSlide 1/1`).  What is true is narrower: `mixdom_target` takes `md.sampled.params`
  and never reads λ/μ/r at all, so a MixDom indel slide would score `new_ll == cur_ll`.  ⇒ refused by name
  with THAT reason, as a real gap needing its own increment — not with mine.
- **⛔ AND THE D-9 CENSUS CAUGHT A REFUSAL CONTRADICTING ITSELF.**  This file's marker count fell 39 → 38 when
  the reason stopped being a deferral; explaining the drop found that the shared template still appended
  *"IS funded work under D-C"* to what is now a REFERENCE DEFECT — a refusal whose last clause denied its own
  first clause.  ⇒ pulled out of the templated loop into its own `die()`, which is why `STATED_SITES` moved
  370 → 371 and `STATED_ROWS` 318 → 319 deliberately.
- **⚠ A NOT-TO-CONTAIN GUARD ON THE RETIRED WORDING IS UNUSABLE, and the suite already said so.**  This
  estate's refusals QUOTE what they retire, so such a guard fires on the correction itself.  The new cell's
  needles are POSITIVE and name the measured mechanism plus the issue number.
- **★★★ AND #78 TURNED OUT TO BE THE SAME DEFECT AS #76 — ONE LINE, TWO REFUSALS.**  Traced after filing:
  `logTkf92AlignmentAux` divides a **live-params numerator** by a **frozen-params normaliser**, and the two
  open issues are simply the two ways the live params can move — #76 tempers the numerator and leaves the
  normaliser untempered (`log q = +103.80`, where a log-conditional must be ≤ 0); #78 moves λ/μ/r in the
  numerator only.  ★ The UNCACHED branch one line below passes the live params and is CORRECT, so the cache
  alone introduces it.  ⇒ **one upstream fix lifts TWO native refusals** (`--replica × --summed-out-msa`
  under #76 and this one), and keying `cacheFor` on the whole `params` rather than `params.sub` does both.
  ⚠ Both issues are cross-referenced with the analysis, and #78 is flagged as the cheaper reproduction — it
  needs no tempered rung.
- **GATES:** cargo **1054 passed / 0 failed / 73 ignored across 33 binaries** · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy seam-gates **0** · typecheck **0** ·
  `native-cli-summed-out-claimants` **16/16** · the register census 11/11 (`C::ReferenceDefect` 4 → 5) · the
  D-9 deferral census after its literals moved · the 6-cut cross-tier sweep, the 12-config and 44-config
  byte-neutrality A/Bs above.  ⛔ **ENGINE SOURCE MOVED** (`engine/state.rs`, `engine/move_classes.rs`) ⇒ wasm
  rebuilt + `WASM-PROVENANCE.json` regenerated in the SAME commit, chained with `&&`; `test:wasm-tier`
  verified **4 of 7** mcmc cells, 0 failures.

### ★★★ `--shared-topology-mtm K` PORTED — the THIRD consecutive row whose "new machinery" was an assembly, and the gate its own spec named was too weak (2026-12-28)
Written up hours earlier as port-debt **I-28** with a step-by-step transcription and an explicit
prediction that the **M** sizing was overstated.  ✔ Both held, and I-28 closed the same day it opened.
**`C::Port` 11 → 10, and the whole `--shared-topology-*` family is now shipped.**
- **✔ MEASURED: 9 of 9 cross-tier cells BYTE-IDENTICAL** on both family outputs with matching acceptance
  tallies — K ∈ {1, 2, 3, 4, 5} × β ∈ {0, 0.2, 0.5}, five seeds, two move counts, on the 8-taxon corpus
  fixture.  **β COMPOSES WITH MTM for free**, because the attachment is drawn once per move OUTSIDE the
  try loop, so the selection ratio is the same object under both movers.
- **⛔⛔ THE GATE I-28 SPECIFIED WAS RUN AND ONE OF ITS LEGS WAS MEASURABLY TOO WEAK — the most useful
  thing here.**  The row said to *"check the reference's acceptance table shows the move actually
  firing"*.  ✔ There is no such table: the shared-tree banner's `moves: a/b` **POOLS the rate, sweep and
  topology movers**, on BOTH tiers.  ⛔ And the obvious substitute is worse than useless — *"the output
  changes with K"* proves nothing, because **K tries consume K rng draws**, so an MTM path that only
  burned draws and never accepted would separate exactly the same way.
  ★ The instrument that does work: the **OUTPUT TOPOLOGY**, branch lengths and internal labels stripped,
  compared to the input's — only an ACCEPTED topology move can change it.  ✔ **9 of 9 runs reached a
  different topology**, and K=3 reached a different one from K=1 *on the same seed*.
  ⇒ [[check-the-move-actually-fired]] has a sharper form: *when the readout POOLS movers, find a state
  the move alone can change, not a number it contributes to.*
- **★★ THE K=1 REDUCTION IS NOW MEASURED, AND THE MECHANISM I-28 RECORDED WAS THE WRONG ONE.**  The row
  said K=1 selects deterministically with no rng draw, so the single-try path is the K=1 corner — and
  flagged that I had verified it by READING.  ✔ Run: the reference's `--shared-topology-mtm 1` is
  byte-identical to its own no-flag run, and the native's no-flag run matches both.  ⛔ But that
  in-function branch is **UNREACHABLE from the CLI**: `ts/multifamily-sharedtree.ts:401` dispatches
  `topologyMtmK > 1 ? MTM : Step`, so **the DISPATCHER carries the reduction**.
- **⛔⛔ AND THERE IS A SECOND REASON NOT TO UNIFY THE MOVERS THAT I-28 DID NOT NAME: the fold
  ASSOCIATION differs.**  MTM pools per-family pga-**LAW** weights (`lhPrime − split − paths` forward,
  `lhHistory − splitPrime − pathsPrime` home); the single-try sums the pga **HASTINGS RATIO**.
  `forward − home` is that HR **analytically** — and the two sum the same addends in a DIFFERENT ORDER,
  which is this estate's **Class-E** shape (a shared addend moves the fold seed), paid for six times.
  ⇒ unifying would re-phase K=1 *and* re-associate its float fold, moving every shipped `--shared-tree`
  run twice over.  A cell now pins K=1 ≡ no-flag on BOTH tiers so a future "simplification" goes red.
- **★ THE SHARED SPELLING IS A STRUCT, NOT A SECOND COPY.**  The mixture + observation-table derivation
  is now `FamilyCfg`, read by both movers.  ⛔ Duplicating it into the new function would have been the
  estate's own highest-severity measured class — nine sites hand-spelled a likelihood factor in one
  increment, every one inert until a flag made the two spellings differ.  ✔ The refactor is **BYTE-NEUTRAL
  BY MEASUREMENT, not by argument: 44 of 44 configurations** identical to the pre-change binary on every
  family output, `-o`, stdout, stderr AND exit code.
- **⛔⛔ MY OWN A/B HARNESS REPORTED 44 OF 44 *DIFFER* FIRST, AND BOTH CAUSES WERE IN THE HARNESS.**
  stderr **echoes the output path**, which carried the `a-`/`b-` tag; and a multi-family run writes no
  `-o` file, so `cmp` on two missing files exits 2, which `||` reads as a difference.  ⇒ it reported a
  run that does not touch the changed code at all (`nostree`) as DIFFER, which is what exposed it.
  ★ The guard I *had* written covered the family files and neither of these — *an existence guard on one
  compare is not an existence guard on the probe.*
- **⛔ AND THE REVERSE ORIENTATION CANNOT USE THE REFERENCE'S ORDER, so it uses a PROOF instead.**  The
  reference builds `neighboursR` by an inline scan of its tree's own iteration order; Rust's `Tree` is an
  `FxHashSet`, whose order is arbitrary and is not the reference's — relying on it is the
  canonical-enumeration hazard this project bans by name.  ✔ The orders give the same answer, and it is
  provable rather than hopeful: `PruneGraftAlign` reuses `j` as the new midpoint, so in the proposed tree
  `j`'s neighbours are exactly `{l, n, x}` — degree 3 — and `orient_gibbs_target` then picks `i` by
  subtree containment (unique) and `k` as the one neighbour left.  An `assert_eq!(…, 3)` keeps that proof
  honest if a future graft ever changes the midpoint's degree.
- **⛔ THE TWO SEED FORMULAS ARE TRANSCRIBED, NOT DERIVED:** forward `t·(N+1) + (f+1)` — the `(N+1)`
  stride, not `N` — and reverse `(aRngBase ^ 0x5a5a5a5a) + (tr·(N+1) + (f+1))·STRIDE`, the XOR separator
  that keeps a reverse trial's per-family stream off a forward try's.  ⚠ Getting either wrong gives a move
  that proposes the right number of times with CORRELATED tries: a biased selection no single-try byte
  gate can see.
- **⚠ THE REVERSE HALF IS ASYMMETRIC WITH THE FORWARD ON PURPOSE, twice.**  Its `l_lm` is **NOT** `r`-scaled
  (the selected try's histories already carry effective lengths, so scaling again scales twice), and it
  checks `valid` only — **no `isValidHistory`** — because a reverse trial's history is never adopted and
  only its WEIGHT is read.
- **⬜ AND THE PORT FOUND A GAP IN THE SHIPPED SINGLE-TRY MOVER — recorded as port-debt I-29, not fixed
  here and not silent.**  The reference's forward loop reads
  `if (!isValidHistory(proposed) || !Number.isFinite(pgaLogHR)) return reject;`; the native checks only
  the finiteness half, so a structurally invalid proposal is **accepted natively and rejected by the
  reference**.  ★ Not a missing function: `topology/moves.rs` applies it at the analogous point with the
  comment *"TS checks `isValidHistory(hPrime)` on BOTH paths at this point"* — the same guard, present in
  one mover and skipped in its sibling.  ⚠ Adding it to a byte-gated mover is byte-neutral **iff it never
  fires**, which has to be measured rather than argued, so it is its own increment.
- **⚠⚠ AND A `head` ON A COMPLETENESS GREP NEARLY HID THE EVIDENCE FOR I-29.**
  `grep -rn "is_valid_history(" rust/src/ | head -10` shows **only test call sites** — `history.rs` sorts
  first and has more than ten matches, so `head` truncated both production sites away, and I briefly
  concluded the function was test-only.  ⇒ *never `head` a grep whose COMPLETENESS is the question.*
- **⛔⛔ THE BANNER WAS STALE FOR β TOO, AND NO PARITY CELL WAS WATCHING IT.**  The reference emits
  `` (MTM K=${mtmK}${beta > 0 ? `, data-guided β=${beta}` : ''}) ``; the native hardcoded `" (MTM K=1)"`.
  ✔ MEASURED cross-tier: native `… moves/round 2 (MTM K=1).` against the reference's
  `… moves/round 2 (MTM K=1, data-guided β=0.5).`  ⇒ once β shipped, the native silently stopped reporting
  a mode the reference announces, and a K=3 run announced itself as K=1.  ★ It survived because every
  parity cell compares the family FILES and the acceptance TALLY SUBSTRING — never the banner.  **The same
  class as the proposal counter the β port exposed: a readout nothing was watching.**  β is rendered
  through `js_number_to_string`, the reference's own number formatting, because Rust's `{}` never uses
  exponential notation and JS does below 1e-6.
- **★★ AND THE DEBT CI CAUGHT ME ON WAS PAID THE OTHER WAY THIS TIME.**  The first fully-completed
  `native-cli` run on `main` went red in exactly one place — `native-cli-shared-topology` still pinned β
  as refused, because the β commit re-baselined ONE of the three suites that name the flag.  ⇒ this
  increment started by **grepping `ts/__tests__/` for the flag** and found the sibling pin in
  `native-cli-shared-tree` BEFORE running anything.  *The three-second grep is the whole fix.*
- **GATES:** cargo **1054 passed / 0 failed / 73 ignored across 33 binaries** · `golden verify` exit 0
  `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy seam-gates **0** · `native-cli-shared-topology` +
  `native-cli-shared-tree` **29/29** (24 → 29: four `test.each` MTM cells + the K=1 reduction cell + the
  separation cell, minus the retired refusal cell — the arithmetic even) · the register census 11/11
  (`C::Port` 11 → 10, `STATED_ROWS` 319 → 318, `STATED_SITES` 371 → 370) · the D-9 deferral census, which
  fired on its own (`args.rs` 7 → 6, `commands/mcmc.rs` 40 → 39, `STATED_TOTAL` 101 → 99) · the 9-cell
  cross-tier sweep, **RUN TWICE — before and after the canonical-order sort, 18 of 18 family outputs
  byte-identical across it**, which turns the degree-3 order-independence argument into a measurement ·
  the 9-of-9 topology-moved proof · the 44-config byte-neutrality A/B · typecheck 0.
  ⛔ **ENGINE SOURCE MOVED** (`engine/topology/shared_topology.rs`) ⇒ wasm rebuilt + `WASM-PROVENANCE.json`
  regenerated in the SAME commit, chained with `&&`.  ★ The ~93-min backstop is **NOT** owed, as a property
  of the surface rather than a skipped step: the refactor is measured byte-neutral across 44 configs and
  adds no float operation, and the MTM function is NEW code reachable only through
  `--shared-topology-mtm > 1`, which no backstop case passes.

### ★★★ `--shared-topology-beta` PORTED — the row's own re-measurement predicted the size, and the port exposed a readout bug only β could reach (2026-12-28)
Written up 24 hours earlier as port-debt **I-27** with a 12-step transcription and an explicit prediction:
the stated blocker was OVERSTATED and the work was an **assembly**, not new machinery.  ✔ Both held.
**`C::Port` 11 rows, with this one NARROWED to the MTM half rather than closed.**
- **✔ MEASURED: BYTE-IDENTICAL cross-tier at β = 0, 0.1, 0.2 and 0.3**, on BOTH family outputs, with all
  four acceptance tables matching exactly — and the **β = 0 surface UNMOVED across five independent
  cuts** (moves 0/1/2/3/5, three seeds, n = 20…60), `--shared-topology-moves 0` included.
- **★ THE PREDICTION WAS THE USEFUL PART.**  The row had said *"owes the pooled importance ratio, which
  this port does not compute"*.  ✔ `pooledCarriedEdgeScores` is literally **Σ_f over a per-family score
  Rust already had** (`CarriedClvScorer::score_edge`, the β-less twin), and the forward/reverse selection
  ratio was already assembled at `attach.rs:324`/`:335` and again at `moves.rs:905`.  ⇒ the port was one
  **hoist** plus a loop: **S-to-M, as re-measured, not the L the row implied.**
- **⛔⛔ THE RNG-PHASE TRAP WAS IMPLEMENTED FROM THE NOTE, NOT REDISCOVERED.**  The uniform branch is
  `nnAttachmentProposal.sample(forkRng(tRng), …)` — ONE draw from the parent, the rest from a child — and
  the β branch draws **THREE times from `tRng` DIRECTLY and does not fork**.  ⚠ Reusing the existing
  `t_rng.fork()` would have matched proposal COUNTS while diverging on accepts, this estate's recorded
  signature for a one-draw phase error.  ★ *That is what a written transcription buys: the trap cost
  nothing the second time.*
- **⛔⛔ AND THE PORT EXPOSED A READOUT BUG THAT ONLY β COULD REACH.**  The native counted only **SCORED**
  steps as proposed; the reference's `tProposed++` (`ts/multifamily-sharedtree.ts:410`) sits **OUTSIDE
  every conditional**.  ✔ MEASURED at β = 0.1: native **19/35** against the reference's **19/40** — the
  ACCEPTS identical, the DENOMINATOR wrong.
- **★★ THE SIGNATURE IS WHAT CLASSIFIED IT, and it is the reusable half.**  A self-reject SKIPS the
  accept draw while a scored reject CONSUMES it.  ⇒ had the native been self-rejecting where the
  reference scored, the rng streams would have diverged and the family outputs would differ — and they
  were **byte-identical**.  So the chains took identical paths and only the readout moved.  *When accepts
  agree and the denominator does not, the defect is downstream of the chain.*
- **⚠ THE COMMENT AT THAT SITE ASSERTED THE OPPOSITE AND WAS MEASURABLY WRONG:** *"Only scored steps are
  counted as proposed, so the rate the gate reads is the rate the reference reports."*  It had been TRUE
  only while the UNIFORM path existed, which self-rejects on almost nothing; β adds reject arms (an empty
  candidate set, a non-finite selection, a reverse target outside the candidate set) and the divergence
  appeared at once.  ⇒ `scored` still governs the RNG story — it is why the accept draw is conditional —
  but it must not govern the COUNT.
- **★★ THE GATE ASSERTS THE ACCEPTANCE TABLE, because an output-only gate was MEASURED blind to this.**
  Both family outputs were byte-identical for the whole time the denominator was wrong.
- **⛔ AND THE GATE USES THE 8-TAXON CORPUS FIXTURE, NOT THE SUITE'S 5-TAXON ONE — load-bearing.**
  ✔ MEASURED: on 4 taxa, β = 0.2 and β = 0.3 are **byte-identical to each other** (too few candidate
  edges for the selection to land differently), so **a constant-factor error in the β scaling would PASS
  a gate built there**.  ★ The cell additionally asserts **β = 0 DIFFERS from β = 0.2** on this fixture —
  without it, a port that parsed the flag and ignored it would reproduce the reference's UNIFORM run and
  pass the parity leg.
- **★ THE FIXTURE CORPUS PAID FOR ITSELF INSIDE AN HOUR, TWICE.**  Member 1 was built because this row
  needed it; the same corpus discipline then closed port-debt **I-25** (whose recorded blocker — *"every
  TS oracle run on this fixture crashed"* — was FIXTURE-SPECIFIC: TS `--resume --trace` completes at
  exit 0 on a 4-taxon fixture already in the repo).
- **★ THE REFUSAL PIN WAS RE-BASELINED IN THE SAME COMMIT THAT INVALIDATED IT.**  `native-cli-shared-tree`
  asserted *"only the beta / MTM halves are refused"*; it now asserts the MTM half alone AND that the
  message names both working halves AND that the RETIRED wording is GONE.  ⇒ the debt named by *a commit
  that lifts a refusal owes the tier that pins it* was paid at the moment it was incurred, rather than
  left for a later run — which is exactly how the five stale pins found earlier the same day accumulated.
- **GATES:** `native-cli-shared-tree` **11/11** (including both new cells) · the register census **11/11**
  after narrowing the row to the MTM half · the 4-β cross-tier sweep and the 5-cut β = 0 neutrality sweep
  above · typecheck 0.  ⛔ **ENGINE SOURCE MOVED** (`engine/topology/shared_topology.rs`) ⇒ wasm rebuilt
  + `WASM-PROVENANCE.json` regenerated in the SAME commit, chained with `&&` because
  `write-provenance.mjs` is on record for stamping a STALE artifact when the build failed.

### ★★★ A 197× ITERATION SPEEDUP, A CI TIER THAT CAN FINISH, AND ONE DECLARED DROP — the owner asked why the last mile stalled (2026-12-28)
*"After a promising start, the last mile seems to have ground almost to a halt."*  Three measured causes,
three fixes.  ⛔ Nothing here is a guess about why it is slow: each number was measured before acting.
- **⛔⛔ THE ITERATION LOOP WAS 520:1 BUILD-TO-TEST, AND THAT IS THE WHOLE STORY.**  ✔ MEASURED: a
  **one-line edit to a register `why` string cost 161.70 s of release rebuild to run 50 tests that
  execute in 0.31 s.**  In debug, 68.83 s — so `--release` alone was **93 of those seconds**, spent
  optimising code that does nothing but read files and compare strings.  ⚠ I paid that cost about EIGHT
  times in one day, on a change that was comments.
```text
  before   161.70 s build -> 0.31 s of tests   release, as part of the [[bin]] target
  debug     68.83 s build -> 0.31 s of tests   --release was 93 s of pure waste
  after      0.82 s build -> 0.14 s of tests   its own integration test     ==> 197x
```
- **★ WHY IT WAS POSSIBLE: `refusals.rs` had ZERO `crate::` REFERENCES.**  4,900 lines of pure
  source-scraping, compiled into the `[[bin]]` target, so every edit relinked the whole binary.  It is now
  `rust/tests/refusal_register.rs`.  ⇒ **the cost was structural, not inherent**, and nothing about the
  register needed the binary at all.
- **✔ PROVEN LIVE, NOT MERELY FAST — a 0.82 s lane invites exactly the suspicion that it skipped the
  work.**  Perturbing `STATED_ROWS` 319 → 318 turns it **RED in 1.01 s**, naming the assertion; the file
  was then restored **byte-exact** (`sha256sum -c` OK).  *A fast gate that cannot fail is worse than a
  slow one.*
- **⛔ THE SELF-SCRAPE GUARD MOVED WITH IT AND WAS RE-POINTED, NOT DELETED.**  That guard reads its own
  file and asserts the production-only cut yields nothing — `refusals.rs` is the DEGENERATE case, a file
  whose first item is `#[cfg(test)]`.  Deleting it as *"no longer applicable"* would have cost the cut its
  only real-world degenerate case; the moved file still opens with `#[cfg(test)]`, so **only the path
  changed**.  ⚠ This is the shape to watch when moving any guard: relocation can make an assertion
  vacuous without making it fail.
- **⬜ FOUR MORE MODULES ARE IN THE SAME SHAPE, named so the next pass is mechanical:**
  `engine/source_census.rs`, `engine/reform_census.rs`, `engine/deferral_census.rs`, `test_tiers.rs` —
  **19 tests, zero `crate::` coupling between them**.  ⚠ `source_census.rs` reads ITSELF too, so it needs
  the same re-point rather than a straight move.
- **⛔⛔ AND THE `native-cli` CI TIER HAD NEVER COMPLETED ON MAIN.**  240 minutes serial over 125 suites,
  against `concurrency.cancel-in-progress: true` — so every push discarded it.  ✔ OBSERVED: today's merge
  run was **cancelled at ~2 h with `native-cli` still `in_progress`**.  ⇒ *a gate that cannot finish is not
  a gate*, and this one had been reporting nothing for as long as main was active.
- **★ SHARDED 5 WAYS, AND VERIFIED AS A PARTITION RATHER THAN ASSUMED:** `25 + 25 + 25 + 25 + 25 = 125` =
  the unsharded `--listTests` total, with `uniq -d` finding **no overlap** — the same compare-in-both-
  directions discipline the censuses use.  ⛔ A `--shard` flag that silently matched nothing would make CI
  green while testing nothing, which is the exact class this estate keeps finding.
  ★ Sharding across SEPARATE RUNNERS **preserves `--runInBand`**, which is load-bearing: these suites spawn
  the native binary and contend for it, and `native-cli-tkfdp` is on record as passing in band and TIMING
  OUT under full jest parallelism.  Each shard is one VM running its slice in band.
  ⚠ `fail-fast: false` is NOT optional — with it true, one red shard cancels the other four and you learn
  about one failure instead of all of them: the same information loss, one level down.
- **★★ MULTI-CHAIN ASDSF IS A DECLARED DROP (owner decision).**  `--auto`/`--chains`/`--asdsf` are THREE
  rows and ONE capability, and were the largest single **L** among the genuine remaining rows.
  ★ The justification is this register's OWN measurement rather than a fresh argument: the driver is cheap
  (a thin block-wise orchestrator that maps onto the replica driver already here), but **bit-identity of
  the STOP is not** — `averageStdDevSplitFrequencies` sums `sqrt(variance)` over **THREE NESTED
  INSERTION-ORDERED JS Sets**, i.e. the canonical-enumeration hazard **IN THE REFERENCE**, on the very
  quantity that decides when the chain stops.  A canonically-sorted native sum would fire at the SAME
  block except on a measure-zero boundary.  ⇒ a faithful port means reproducing three
  build-history-dependent iteration orders to make a *stopping criterion* byte-identical.
  ⚠ NOT a silent narrowing: `--target-ess` and `--auto-burn-in` remain, each refusal still names what is
  missing and what to use instead, and the L sizing plus the measurement trail are KEPT so the decision
  can be revisited on evidence rather than from memory.
- **★★ AND THE GUARD MADE ME DECLARE IT, which is the property D-C exists for.**  Re-classing the rows was
  not enough: `the_only_dropped_because_rows_are_the_declared_ones` went red in **0.72 s** with *"Under
  D-C a new entry needs an OWNER EXCEPTION, not a row edit"*.  ⇒ the three keys are now in
  `DECLARED_DROPS` with the decision recorded **at the point the census checks it**, not only in a commit
  message.  **`C::Port` 18 → 15, `C::DroppedBecause` 3 → 6** — and with the 5 reference-defect rows that
  must never be lifted, the genuine remainder is about **TEN** capabilities.
- **⚠ THE CANDID READ ON THE SLOWDOWN, since it was asked for:** a real share of it is that
  **instrumentation work was being treated as free**.  Two censuses and four classes of stale
  documentation were fixed today — each individually justified, and each DISCOVERED while doing something
  else, so the cost landed on the critical path instead of being scheduled.  ⇒ the two items that would
  stop that pattern are a **batch-built fixture corpus** (today proved the port is GATE-bound: `--shared-
  topology-beta` stalled on a fixture that then took ten minutes to build) and **self-invalidating
  blockers** (so "re-measure the row" stops being step one of every increment).
- **GATES:** cargo **1053 passed / 0 failed / 73 ignored across 33 binaries** (32 → 33 because the register
  became its own target; the TOTAL is unchanged, so nothing was lost or duplicated in the move) ·
  `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved** · both clippy seam-gates **0** · the register
  lane **10/10** · the shard partition and the bite proof above · `yaml.safe_load` on all four workflows.
  ⚠ The two `unused doc comment` warnings are PRE-EXISTING (`engine/align/kernels.rs:659`,
  `engine/align/moves.rs:79`) — checked, not inherited as an assumption.  ⛔ No `rust/src/` **lib** change
  ⇒ no wasm rebuild and no backstop are owed: the moved file never reached the artifact (it was
  `#[cfg(test)]`), and `main.rs` lost only that declaration and a doc comment.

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

---

## ⛔ THE LANDMARK ARCHIVE LIVES IN `doc/archive/landmarks.md` — GREP IT BEFORE RE-OPENING ANYTHING

The **239 older landmarks** that used to sit here live in **`doc/archive/landmarks.md`** — 234 moved on
2026-12-27 and **five more graduated on 2026-12-28** (the 2026-12-26 batch), because five landmarks were
added that day and this file had drifted back to **17**.  Only the newest 12 remain above.

⚠ **GRADUATING IS PART OF ADDING.**  The newest-twelve rule is not self-enforcing: adding a landmark
without moving one out is how this file grew to 401k tokens in the first place.  After the 2026-12-28
graduation it is ~134k chars ≈ 36k tokens.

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
