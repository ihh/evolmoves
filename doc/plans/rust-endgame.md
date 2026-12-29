# EvolMoves: the Rust endgame

**Status: ACTIVE (opened 2026-11-21). SUPERSEDES `doc/plans/rust-port-ts-retirement.md`** — that plan's
tranches, its R1–R9 enumeration and its risk register are all carried forward here (§7 maps every label),
but its counts, several of its statuses and three of its stated mechanisms have drifted and are corrected
rather than inherited. This document is the authoritative map from `4dc8533c` to the all-Rust version.
⚠ `4dc8533c` is **HEAD~1**, not HEAD: HEAD is `9b9a5235`, the DOCS-ONLY commit that added this file
(✔ `git show --stat 9b9a5235` ⇒ **this file only, 1 file changed**), so **every `✔` figure below still
holds at HEAD**. Re-check with `git log --oneline -2` before trusting that sentence again.
**DONE = the TypeScript MCMC kernel and the TypeScript CLI are deleted from the repo, every correctness
claim they used to witness is witnessed by a Rust-hosted instrument instead, and the web UI (which stays
TypeScript by directive) runs against the wasm engine.**

★ **THE SCOPE PRINCIPLE, in the owner's words (2026-11-22): "the goal here is Rust-native for everything
below the web layer, so let's embrace that."** Every decision in this document is now read against that
sentence. Three consequences were decided on the same day and they are the largest scope statements in the
plan: **all 114** `_stat_`/`_ultrastat_` suites get a Rust home (D-A, §3 W5), **all 299** pure-TS
kernel/plugin unit suites get a Rust home (D-B, §3 W12), and **W6.B is FUNDED — no capability losses**
(D-C, §3 W6.B). ⛔ **The programme is correspondingly larger than the pre-decision draft assumed, and §6
states the new sizes in plain words rather than absorbing them silently.** The owner accepted the cost
explicitly — *"I realize it's a mammoth task"*, *"Yes it's a big task but we need to do it"* — so the
plan's job is to state it accurately, not to shrink it.

---

## 0. What "done" means

Acceptance conditions. Each is checkable by a command, not by reading prose.

| # | Condition | How it is checked |
|---|---|---|
| D1 | ★ **AMENDED (D-M, owner 2026-11-25): the TS kernel is QUARANTINED, not deleted.** `ts/mcmc.ts`, `ts/mcmc-runner.ts`, `ts/tkf.ts`, `ts/smide.ts`, `ts/felsenstein*.ts`, `ts/hmm.ts`, `ts/history.ts`, `ts/msa.ts`, `ts/submat.ts`, `ts/priors.ts`, `ts/substmodels/`, `ts/cluster/`, `ts/timetree/`, `ts/phylogeo/` are no longer REACHED by anything live — they move to the attic (see D-M), and their actual removal from the repo is a separate, LAST step | the live tree imports nothing from the attic (the W10-5 import guard), and nothing outside the attic runs it |
| D2 | ★ **AMENDED (D-M): the TS CLI is QUARANTINED, not deleted.** `ts/cli/`, `ts/run-analysis.ts`, `ts/replica-mcmc.ts`, `ts/multichain-mcmc.ts`, `ts/multifamily-*.ts`, `ts/*-worker*.ts` are unreachable from the live tree | same shape |
| D3 | `npm test` runs **no kernel or CLI correctness test**. What remains in jest is: the ledger/infra suites, and whatever TS survives in §0's "does not change" list | ⚠ **the command is `ls ts/__tests__/*.test.ts \| wc -l`** (⇒ **547**); the bare `ls ts/__tests__/ \| wc -l` returns **551** because it counts `__data__`, `__snapshots__` and `STAT_TESTS.md`. Also: no file imports a deleted module. ⛔ **state the COMMAND, never a quoted number** — every count in this plan is a `grep`/`ls` away and a quoted one drifts (T-6 applied to this document)  ★ **Unchanged by D-M, but by a different mechanism:** the suites are MOVED to the attic with their subject, not deleted, so the check is *jest collects none of them* rather than *they do not exist*. |
| D4 | Every former TS-oracle assertion has a named Rust-hosted successor, or a written "dropped, because …" | §7 mapping table has no empty cell; the `golden verify` + cargo tiers are green |
| D5 | `cargo test --release --features cli` is the primary correctness gate and it passes | one command |
| D6 | `evolmoves golden verify` passes, with `single-oracle` count **0** for the **`kernel` family only** | ⚠ **SCOPED, deliberately.** For `mcmc`/`cli`/`engine` the oracle being deleted IS TypeScript, so after retirement they have no independent oracle BY CONSTRUCTION and an unscoped D6 is either unachievable or satisfiable tautologically — R-A re-entering through the acceptance condition designed to stop it. ⛔ **native==wasm (W2-2) is a TARGET witness, not an INDEPENDENCE witness**: same Rust source, two compile targets, so it cannot say the frozen VALUE is right (the plan says so itself in W11-1). The honest condition for those three families is: *every cell carries a TS-certified `gate_at_mint` recorded BEFORE deletion, plus a native==wasm target cross-check counted separately.* ⇒ `cross_checks[]` entries gain a `witness_kind: "independent" \| "target"` so the count cannot be read as independence  ★ **D-M (2026-11-25) MITIGATES this condition's honest limitation**: *"a wrong certification makes the bug immortal"* holds only while the oracle is unrecoverable.  The attic keeps it recoverable, so a wrongly-frozen `mcmc`/`cli`/`engine` value becomes REPAIRABLE — which is why W10-8 (the actual deletion) is gated on W5+W12 rather than on Phase E. |
| D7 | The wasm tier has an oracle that is not TypeScript (W2) and it is in CI | a CI job name |
| D8 | The web UI builds and runs with **no `ts/` KERNEL import**: `web/src` imports only generated descriptor data + the wasm engine + the named app-layer survivors | `grep -rhoE "from '(\.\./)+ts/" web/src` returns only modules in W9's **bucket (b)** or **bucket (c)** table. ⚠ **D8 is UNSATISFIABLE against the old "§0 exemption list" reading** — measured, `web/src` value-imports **45** `ts/` modules of which only **10** are on that list (§1.4) |
| D9 | CI actually runs the three heavy tiers and can pass | §9 W10-3: the current `ci.yml` cannot (evidence below) |
| D10 | `doc/tex/` has no section contradicted by live code, and the "what is the executable spec" question (§5) is answered in writing | §5's checklist — ★ **ANSWERED by owner decision, 2026-11-21: Rust becomes the executable spec** (§5.5) |
| **D11** | ★ **DECIDED (D-C, owner 2026-11-22): NO CAPABILITY LOSSES. Every capability reachable from the TS CLI at HEAD is reachable NATIVELY.** *"Again, same answer. Yes it's a big task but we need to do it. No capability losses."* ⇒ W6.B is FUNDED and hard-blocks W10 | the three-disposition register (W10-5, §3 W6.B) still exists and still covers every one of `commands/mcmc.rs`'s ~45 by-name refusals — but ⛔ **its PERMANENT NARROWING and DROPPED-BECAUSE columns are now EMPTY BY DIRECTIVE**, with exactly one standing exception: `--sample-dynfield` and its 26-flag family, which is a PRE-EXISTING owner directive (§0's "Stays" table), not a loss incurred here. So the register's job changes from *classify* to *enumerate the PORT work and prove nothing was missed*: every refusal maps to **PORT**, or to a DROPPED-BECAUSE whose premise is demonstrably gone (e.g. a `__data__`-only TS path), and a proposed PERMANENT NARROWING now requires an explicit owner exception against this decision. ⇒ `--families`/`--family-workers`/`--shared-tree` (**XL, 0% ported**) is now ON the critical path |
| **D12** | ★ **DECIDED (D-A, owner 2026-11-22): all 114 `_stat_`/`_ultrastat_` suites have a Rust home.** *"I'd say all of them."* | §3 W5: the Rust-native DB/SBC/flux tier covers every suite the TS tier covered; nothing is written off. The register of per-suite successors has no empty cell and no "dropped" row |
| **D13** | ★ **DECIDED (D-B, owner 2026-11-22): all 299 pure-TS kernel/plugin unit suites (~2292 blocks) have a Rust home.** *"Again: all of them. I realize it's a mammoth task, but the goal here is Rust-native for everything below the web layer, so let's embrace that."* | §3 **W12** (its own workstream, with a sub-tranching rule — it is the largest single item in the plan). Checked the same way as D4: the per-suite successor table has no empty cell |

### ★ OWNER DECISION (2026-11-25) — D-M: ATTIC IT, DO NOT DELETE IT (until the very end)

> *"I personally wouldn't **delete** the TypeScript version until the very end; I'd just make sure
> nothing calls it. In the interim, it could be useful to have it on hand if something goes wrong. You
> might want to look at the code for some reason, or dig it out and re-run it if some frozen value is
> corrupted, etc."*

⇒ **The retirement step becomes a MOVE, not a `git rm`.** At the point the plan previously deleted a
TS batch, it instead moves it to an attic and proves nothing live reaches it. Deletion from the repo
is a separate final step, after W5/W12 have given every stat and unit suite a Rust home.

**Why this is strictly better, and it is not only a safety blanket.** The golden tier's own stated
dominant risk (T-2) is **freezing a WRONG value**, where *"a wrong certification makes the bug immortal
and PROTECTS it"*. That is true only while the oracle is unrecoverable. With a recoverable reference a
wrong freeze becomes **repairable**, which is a real strengthening of D6 — whose honest form is already
*"for `mcmc`/`cli`/`engine` the oracle being deleted IS TypeScript, so after retirement they have no
independent oracle BY CONSTRUCTION"*. ⇒ record the attic as the stated mitigation of that condition.

**What it costs, named rather than absorbed:**

| | |
|---|---|
| ⛔ **"Nothing calls it" must be ENFORCED, not intended** | an attic that something still imports is not an attic, and the import would be invisible — the live tree would simply keep working. ⇒ **W10-6**, a guard that no live file imports from the attic (the shape the `golden_*.rs` TS-independence scanner already uses) |
| ⚠ **The differential suites go WITH it** | the 53 TS-reaching `native-cli-*` suites + the 17 `cli-*` + `cli.test.ts` TEST the attic's contents. They move together, or the attic is still being executed by the merge gate — and a suite separated from its subject cannot be "dug out and re-run" later |
| ⚠ **An unbuilt, unrun attic ROTS** | and the owner's stated use — *"dig it out and re-run it if some frozen value is corrupted"* — needs it to still RUN, not merely to still be readable. A dependency bump or a Node version change is enough. ⇒ **W10-7**, below, and it is the one part of this decision that needs a choice rather than an implementation |
| ⚠ **The deps it needs must survive** | `package.json` carries packages only the TS kernel uses (`mathjs`, `mersennetwister`, …). Removing them at retirement makes the attic unrunnable on the spot |

★ **W10-7 — DECIDED (owner, 2026-11-25): KEEP IT WARM.**

> *"do the nightly TS-CLI invocation. It's worth a small cost to keep the attic warm. I don't expect
> it to be inhabited for long."*

⇒ the attic is **runnable, cheaply proven**, not readable-only.  The rejected alternative — exclude it
from every gate and accept that `npx tsx` may stop working — is recorded because it is what happens by
DEFAULT if W10-7 is ever quietly dropped: rot is the no-op outcome, which is why this is a job rather
than an intention.

⚠ **Two things the invocation's SHAPE has to get right, or it proves the wrong thing:**
- ⛔ **It must run the KERNEL, not just the argument parser.** The stated use is *"dig it out and
  re-run it if some frozen value is corrupted"*, which needs a chain to execute.  `--version` would
  stay green with the engine completely broken — the T-3 shape (a check that cannot fail about the
  thing it is named for).  ⇒ a few-iteration `mcmc` run on a tiny fixture, asserting exit 0.
- ⛔ **The attic must carry its own fixture.** `ts/__tests__/__data__/` moves to the attic with
  everything else (W10-2), so a liveness check pointing at the live tree would break on the move and
  be "fixed" by re-pointing it at something that no longer exercises TypeScript.  ⇒ ONE self-contained
  smoke script INSIDE the attic, which is also what a human digging it out would reach for first.

★ **SCOPE, in the owner's own words: *"I don't expect it to be inhabited for long."*** One job, one
fixture, no elaboration — and the attic's expected lifetime is bounded by **W10-8**, which is gated on
W5+W12 rather than on Phase E.  ⇒ do not grow this into a second test tier.

**What explicitly does NOT change.****What explicitly does NOT change.**

| Stays | Evidence / directive |
|---|---|
| The web UI is TypeScript | CLAUDE.md directive; `web/src` (React/Vite) is not ported |
| `ts/ledger/` server + Lambda + `StoragePort`/`dispatch`/`rank`/`antispam` | kernel-free: `ts/ledger/lambda.ts` closure = 10 ts/ files, `server.ts` = 15 (LENS-4 measurement) |
| `ts/options-spec.ts` and `ts/plugin-registry*.ts` as **GENERATED, DESCRIPTOR-ONLY** artifacts | they feed the web config page; W8 reverses their authorship, not their existence. ⚠ **"descriptor-only" is a REQUIREMENT, not a description**: MEASURED, `ts/plugin-registry.ts`'s eager closure is **1** file but `ts/plugin-registry-index.ts`'s is **29**, and those 29 include **9 D1 deletion targets** — `priors`, `history`, `msa`, `submat`, `felsenstein`, `felsenstein-probspace`, `smide`, `hmm`, `envelope`, `desym` — because it eagerly imports `ts/timetree/tree-prior-registry.ts` (27 eager) whose `build:` closures reach `ts/priors.ts`. ⇒ **W8-9** |
| cap>2 dynfield (`--sample-dynfield`, the 26-flag family) | OMITTED BY DIRECTIVE. ⛔ not a gap, do not re-add |
| `--trace-dashboard` HTML (the standalone post-run readout) | the old plan's "NOT gaps" list: post-run tooling, deliberately not ported. ⛔ it appears in W6.B's flag list only as a *refused flag*, not as a capability loss |
| `renderBeastLog` / the MrBayes writer / `historyToNewick` | same list: TS-test + web-only writers, never CLI sinks ⇒ nothing to port |
| `web/src/__tests__/*` vitest (17 files) + the Playwright suites | they test the UI, not the kernel — but 14 of 17 vitest files and the determinism gate currently import `ts/` (W9) |
| ⚠ **`npm run test:webgpu` does NOT survive as written** — correcting this row | ⛔ **MEASURED: 18 of the 21 `ts/webgpu/scripts/run-*.ts` import the TS KERNEL as their ORACLE** (`run-bmtr-batched-weights-parity.ts` → `../../mcmc`, `../../reattach-marginal`, `../../mcmc-runner`, `../../history`; `run-smide-parity.ts` → `../../smide`; `run-fsa-viterbi-parity.ts` → `../../fsa/*`), **13** are wired into `test:webgpu`, plus `test:replica-parallel` / `test:linspace-proposal`. So a whole correctness tier declared a survivor DIES with the kernel. And the breakage is SILENT: `ts/webgpu` is excluded from `tsconfig.typecheck.json:40` AND from jest (`jest.config.mjs:47`), and `test:webgpu` needs a GPU so it is not in CI. ⇒ **W2-8** |
| `doc/tex/main.tex` governance | per-change written proposal + approval, except under the named standing exemptions |

---

## 1. Where we are today

Evidence-backed status only. No history.

### 1.1 Test tiers

★ **PROVENANCE KEY, applied to every status figure in this document.** `✔` = VERIFIED-AT-HEAD (re-measured
at `4dc8533c`, with the command or `file:line` shown). `≈` = INHERITED-UNVERIFIED (copied from CLAUDE.md or
the superseded plan and NOT re-measured here). Leaving a row `≈` is a legitimate choice; silently presenting
it as checked is not — that is exactly the drift this document replaces (the old R1 went stale by four).

| Tier | Size | Runtime | Command | Note |
|---|---|---|---|---|
| tier-1 fast jest | ✔ **364 suites / 3204 tests, 0 skips** | ~4.5 min | `npx jest` with the **TWELVE** config ignore patterns **plus** `engine-logsub-parity native-cli-` | ⚠ **it is TWELVE, not eleven** (`jest.config.mjs:46-53`): `node_modules`, `/_stat_`, `/_ultrastat_`, `/.claude/`, `/__test_helpers__/`, `/ts/webgpu/`, `/web/`, `benchmarks/spec.ts`, `benchmarks.test.ts`, `ledger-sqlite-store`, **`ledger-dynamodb-store`**, `mcp-server`. Omitting the dynamodb one breaks the 0-skip property. ⚠ passing `--testPathIgnorePatterns` on the CLI **REPLACES** the config list. ★ The 0-skip property is NEW: `_diag_reattach_forward_breakdown.test.ts` was DELETED at HEAD (it gated on an `engine_reattach_forward_probe` wasm export that never existed) and `ledger-dynamodb-store` moved to the `test:env` tier (`package.json`). ⚠ **Re-measured 2026-11-21: 364/3204/0-skips in 272.5 s with ONE failure** — `ts/wasm/__test__/smide-forward-shim.test.ts:363`, the `create-without-free grows process memory` RSS-delta assertion CLAUDE.md names as timing-flaky under full parallelism. Re-run it ALONE before treating it as a regression; it is not a count discrepancy |
| `engine-logsub-parity` | ✔ 1 file, **21,781 lines, 213 `describe`, 263 source `it`/`test` blocks, 1801 `expect(` calls**, expanding to **1019 jest TEST CASES** | ~95 min | `npx jest engine-logsub-parity` ALONE | ⚠ **"1019 assertions" is a MISLABEL and it changes W3.B's sizing.** 1019 is the jest CASE count (loops expand blocks); the three candidate freeze units differ by ~7× (263 / 1019 / 1801). W3.B's unit is the BLOCK (§4.0). Must be `setsid`-detached; a plain background command is killed ~65 min |
| `native-cli-*` | ✔ **73 suites**; ≈ **741 tests** | ~37 min | `npx jest native-cli- --runInBand` | ⚠ the suite count is verifiable in seconds; the 741 needs the 37-min run and is the one tier figure nobody re-measured here. Times out under full parallelism |
| cargo | ✔ **315** | ~2 min | `cargo test --release --features cli -- --list \| grep -c ': test$'` ⇒ **315** | ⛔ **the `grep -rc '#\[test\]'` derivation does NOT reproduce it** and the plan previously showed the wrong arithmetic. Full accounting: 333 grep hits − **1** doc-comment occurrence (`golden_mcmc.rs:4`) = 332 test fns; − **16** gpu-gated (12 in `rust/tests/wgpu_*.rs`, 3 in `engine/tests.rs:1165/1243/1323`, 1 in `wgpu_host.rs:156`) = **316** under a DEBUG `--features cli`; − **1** more (`engine/topology/carried_clv.rs:243` is `#[cfg(all(test, debug_assertions))]`) = **315** in RELEASE. ★ So the CI tier and the mint tier run DIFFERENT TEST SETS by one — see W10-3 / MINOR-3 |
| golden | ✔ **33 cells** (`python3 -c "import json;print(len(json.load(open('rust/tests/golden/INDEX.json'))['cells']))"` ⇒ 24 `kernel` + 5 `cli` + 4 `mcmc`); 39 `#[test]` across `golden_{mcmc,cli,kernel}.rs` | 0.5 s | `./rust/target/release/evolmoves golden verify` | ✔ ⇒ **`KNOWN DEFECT=3 OK=30`**, exit 0 (re-measured 2026-11-21). ⚠ the `6 / 27` figure is PRE-#193/#194 and must not be re-inherited |
| `_stat_` / `_ultrastat_` | ✔ **114 files** (106 + 8) / ~165 blocks | 30+ min | `npm run test:stat` | ✔ 59 of 114 import `../mcmc` or `../mcmc-runner` directly. ★ **ALL 114 get a Rust home (D12 / D-A)** — this tier is no longer a triage population. ✔ And **35–46 of them carry a TS-side REFERENCE COMPUTATION** (an exact grid enumeration, an importance sampler, a quadrature, a bilinear interpolant), so the reference needs porting too, not just the driver: `grep -lE 'importance\|logSumExp.*grid\|enumerat\|exact grid\|gridPosterior\|quadrature\|interpolant' ts/__tests__/_stat_*.test.ts ts/__tests__/_ultrastat_*.test.ts \| wc -l` ⇒ **35**; widening the needle to a bare `grid` ⇒ **46**. ⛔ Quote the command, not the number — the two needle sets differ by 11 and both are defensible |
| web vitest | ≈ 17 files (~124 tests) | fast | `cd web && npx vitest run` | **not in any R-item of the old plan**; 14 import `ts/` |
| web Playwright determinism | ✔ 1 spec | — | `cd web && npm run test:determinism` | oracle = `ts/ledger/determinism-harness`, **no Rust leg** |
| ⚠ **WGSL / WebGPU parity** (a tier §0 wrongly declared a survivor) | ✔ **21 `run-*.ts` scripts, 18 with a TS-kernel oracle, 13 wired into `test:webgpu`** | GPU-only | `npm run test:webgpu` | ⛔ **in NEITHER typecheck NOR jest NOR CI** ⇒ its death is silent. ⇒ **W2-8**, and `ts/webgpu` must be an explicit item in W10-2's per-batch gate |

### 1.2 Oracle census — the whole jest estate, by what plays oracle

⛔ **Every row is a command, not a remembered number.** The counts below were re-measured at HEAD
`4dc8533c`; re-run the command rather than quoting the cell. ★ **And the `native-cli-*` split is NOT
what either the old plan or the first draft of this one said.** Measured:

```
ALL=$(ls ts/__tests__/native-cli-*.test.ts)                                      # 73
SPAWN=$(grep -lE "tsx|evolmoves\.ts" $ALL)                                       # 53  spawn the TS CLI
IMPORT=$(grep -lE "from '(\./|\.\./)" $ALL)                                      #  8  import a ../ TS module
# overlap 2  ⇒  UNION = 59 TS-DEPENDENT, 14 TS-FREE
```

**True totals: 59 TS-dependent / 14 TS-free**, not the old plan's 48+21 and not "54/19". The 14 TS-free
are exactly `branch-site-moving`, `faithfulness-nits`, `latent-state-refusals`,
`profile-mixture-siblings` and the 10-file `resume*` family — i.e. precisely §4.2's "REHOME not freeze"
row, which is the reassuring cross-check. The 8 import-TS suites are `build-manifest`,
`invariable-zero-generator`, `loadmodel`, `move-weights`, `options-spec`, `ordered-edges`, `parity`,
`trajectory-hash` — so the four the plan re-tranches IN from R5 are real, and FOUR MORE
(`invariable-zero-generator`, `move-weights`, `parity`, `trajectory-hash`) are TS-dependent for a reason
the old plan never recorded.

| Class | Files | Blocks | Disposition |
|---|---|---|---|
| pure TS (subject IS TS code) | ~426 | ~2635 | of these, **299 kernel/plugin unit suites / ~2292 blocks** die with the kernel and are absent from the old plan's R-enumeration. ★ **ALL 299 get a Rust home (D13 / D-B) ⇒ workstream W12** — the largest single item in the programme |
| `native-cli-*` TS-DEPENDENT (spawn the TS CLI ∪ import a TS module) | **59** | **273** | FREEZE targets (W3.A). 4 of them are ALSO two-hop ⇒ see the trio note below |
| `native-cli-*` TS-FREE | **14** | — | REHOME to cargo (§4.2's last row), with the ONE exception in the rule below |
| TS-CLI e2e only | **17 `cli-*.test.ts` + `cli.test.ts` = 18** | ~191 | ⚠ `ls ts/__tests__/cli-*.test.ts \| wc -l` is **17**; the 18th is `cli.test.ts` (a real TS-CLI e2e suite, ~275 s), which the `cli-*` glob does NOT match. **Say "the 17 `cli-*.test.ts` suites plus `cli.test.ts`" everywhere** — W10-2 is a deletion-ORDER instruction and a glob that misses a 275-second suite leaves it behind. Tests the artifact being deleted, but W10-2 must classify each (some SUBJECTS survive ⇒ W10-1b) |
| TS-library vs WASM | ✔ **14 suites** (**305** blocks) **+ 5 live `_diag_*` probes** (7 blocks) | **312** | **the H-A hole** ⇒ W2. ⚠ **RECONCILED TO ONE NUMBER: it is 14 SUITES, and the earlier "16" was wrong.** The old R3 listed **19**; 5 are misclassifications (enumerated under W2) ⇒ 14, and the `_diag_*` probes are a SEPARATE population R3 also listed in scope. Measured block counts: `engine-logsub-parity` 263, `smide-forward-shim` 10 (⚠ it lives in **`ts/wasm/__test__/`**, not `ts/__tests__/`, which is why a `ts/__tests__` census misses it), `engine-io-parity` 5, `smide-local-envelope-parity` 4, `smide-probspace-enveloped` 4, `felsenstein-paired-wasm-parity` 4, `holmes-rubin-wasm-parity` 3, `expm-pade-parity` 3, `felsenstein-updown-rust-parity` 2, `rust-newick-parity` 2, `gap-prob-rust-parity` 2, `rust-decimal-year-parity` 1, `rust-stockholm-annotations-parity` 1, `engine-simulator-parity` 1. ⚠ `gap-prob-rust-parity` declares its 2 blocks through a conditional `run = (…) ? it.skip : it` alias, so an `it(`/`test(` regex reports **0** — a live T-6 instance inside the census itself |
| TS script subprocess | ~15 | ~15 | mostly `_stat_` drivers ⇒ W5 |

⛔ **THE RULE for a TS-free suite:** *no TS oracle ⇒ REHOME to cargo, **UNLESS the assertion is a
REFUSAL**, in which case it becomes a CELL with native-only layers* — a refusal assertion is native-only BY
CONSTRUCTION, and W1-1's mint policy needs `NATIVE_ONLY_LAYERS` for exactly this. ⇒ `latent-state-refusals`
is a **CELL** (the demo cell of the first increment, §6); `faithfulness-nits` and
`profile-mixture-siblings` REHOME. §4.2's rows agree.

★ **The two-hop trio is FOUR questions, not three suites.** `native-cli-{parity, move-weights,
trajectory-hash}` are two-hop (binary vs `engine_run_mcmc_native`) **and** each imports TS modules to
CONSTRUCT the config (`parity` ~20 of them; `move-weights` `parseTreeAndMSA`+`GetTreeNodes`;
`trajectory-hash` `gtrParamsFromRateMatrix`+`denseRateMatrixFromJSON`+`alphabetFromModelJSON`+
`buildBuiltInMatrix`+`loadModel`). So W2-7's split (**frozen cell** for config construction + **W2-2** for
cross-target agreement) applies to ALL THREE, and each appears in BOTH §4.2's freeze tranche and its rehome
row — not a contradiction, the split.

★ **The R3 hole is ~86% one file.** `engine-logsub-parity.test.ts` is 21,781 lines and supplies 263 of the
312 TS-library-vs-wasm blocks. Its oracle is the entire TS kernel. The accurate framing is not "~19 suites
need an oracle" but **"the repo's single largest correctness asset is a TypeScript oracle with no named
successor."**

### 1.3 Frozen data today

| Family | Cells | Oracle | Trust |
|---|---|---|---|
| `kernel` (T4.ABS, mpmath) | 24 | `high-precision` | high-precision; exactly **3** carry a SCOPED `known_defect` (MEASURED — was 6 before #193/#194 shipped) |
| `cli` | 5 | `ts-cli` | **single-oracle** |
| `mcmc` | 4 | `ts-cli` | **single-oracle** |
| `rust/tests/fixtures/*.json` | **33** | TS dump, **no provenance block at all** | ungoverned; compared at chosen `ATOL = 1e-9` / `1e-12` |

★ **All 9 non-kernel frozen cells are `single-oracle`, and that one oracle is the TS CLI being deleted.**
Re-minting any of them after retirement is impossible. 9 cells exist against **59** TS-dependent suites.

★ **A FIFTH frozen family nobody governs:** the 33 `rust/tests/fixtures/` JSON (smide_forward_full 5,
tkf92_triad 6, felsenstein_column 4, fsa_* 17, mixdom_dp 1) were generated by
`ts/experiments/rust-port/gen-{,fsa-}fixtures.ts`, carry no generator sha / no `gate_at_mint` / no bound
derivation, and are compared at `ATOL = 1e-9` (`felsenstein_parity.rs:89`, `smide_parity.rs:105`,
`fsa_parity.rs:24`, `tkf92_parity.rs:85`) on quantities this repo pins at `toBe(0)` elsewhere. They run
TS-free, so they will **silently survive Phase 4 as the least-trustworthy frozen data in the repo**.

### 1.4 Surviving-consumer reality (the measurement that reframes the programme)

Closures are **type-erased** (`import type` is compile-time-only) and dynamic `await import()` is reported
as a lazy root, because Vite code-splits it. ⚠ A naive walk that counts `import type` reports
`ts/plugin-registry.ts` at 135 ts/ files; the true runtime figure is **1**. Any sizing done without this
distinction overstates the work by ~an order of magnitude.

| Entry point | Eager `ts/` files | LOC | Why |
|---|---|---|---|
| `web/src/sampler.worker.ts` | **92** | **41,181** | `:17` imports `buildAnalysisConfig` from `ts/run-analysis`; `:35` imports `runEpoch` from `ts/ledger/epoch` → `ts/mcmc-runner.runMCMC` |
| `web/src/determinism-main.ts` | 57 | — | via `ts/ledger/epoch` |
| `web/src/agent/agent-loop.ts` | 35 | — | via `ts/agent/tools`; its RUN is injected through a `RunHost` seam, so its pull is config-layer |
| `scripts/mcp-server.ts` | 75 | — | `npm run mcp` breaks on kernel removal |
| `ts/options-spec.ts` | **1** | — | effectively pure data ⇒ W8 is decoupled from the hard web question |
| `ts/factor-registry.ts` | 2 | — | same |
| `ts/evolbrew/manifest-builder.ts` | 3 | — | same |
| `ts/ledger/lambda.ts` / `server.ts` | ✔ 10 / 12 | — | kernel-free ⇒ no plan items |
| ⚠ `ts/ledger/plugin-provenance.ts` | ✔ **32** | — | ★ **a §0 SURVIVOR that reaches 9 D1 targets.** `ts/ledger/ledger-client.ts:13` imports it, and it imports `plugin-registry-index` ⇒ the browser-side ledger chain pulls `priors`/`history`/`msa`/`submat`/`felsenstein`/`smide`/`hmm`/`envelope`/`desym`. The SERVER side does not (10/12). ⇒ **W8-9** |
| `ts/plugin-registry-index.ts` | ✔ **29** (+21 lazy) | — | ⛔ the "1 file ⇒ decoupled" claim is about `plugin-registry.ts`; the artifact the web and `scripts/emit-registry.ts` actually import is the INDEX, at 29 |

★ **"The web UI stays TS" and "retire the TS kernel" WERE in direct tension; RESOLVED IN DIRECTION by owner
decision (2026-11-21): "the web will just import Rust."** The web app stays TypeScript — React/TSX, never in
question — but it must stop importing the TS **kernel**. The old plan's R8 disposes of this in one sentence
addressing the TESTS, not the RUNTIME. What remains is SCOPE, not direction (§3 W9).

★ **The decisive measurement, reconciling two figures that looked contradictory.** `web/src` imports **50
distinct `ts/` modules**, of which **45 are VALUE imports** and 5 are type-only (`ledger/block`,
`mcmc-runner`, `options-spec`, `priors`, `tkf` — erased at build, free). The **92 eager files / 41,181 LOC**
figure is the TRANSITIVE closure of ONE entry point (`sampler.worker.ts`); the 45 is the DIRECT distinct
module set across all of `web/src`. Both are right and measure different things. ⚠ an earlier relay said
"38"; re-derive with `grep -rnE "from '(\.\./)+ts/" web/src --include=*.ts --include=*.tsx`, dropping
`import type`. ★ **The decisive single line is `web/src/sampler.worker.ts:17`** — `buildAnalysisConfig` from
`ts/run-analysis`, the TS ORCHESTRATION ROOT, pulling `ts/tkf`, `ts/mcmc` and `ts/mcmc-runner`; `:35` adds
`runEpoch` from `ts/ledger/epoch` → `runMCMC`. ⇒ **the web runs the TS kernel today**, with wasm merely
accelerating inner loops.

⚠ **MATERIAL CORRECTION to D8's old "returns only survivors from the §0 exemption list" check.** Of the 45:
**12** are on the D1/D2 DELETE lists (`run-analysis`, `history`, `msa`, `submat`, `ancestral`,
`substmodels/codon`, `moves/move-registry`, `moves/move-descriptor`, `fsa/{bionj,bionj-history,distance,fitch}`),
**10** are on §0's exemption list (the 8 `ts/ledger/*` + `plugin-registry` + `plugin-registry-index`), and
**23 are on NEITHER** — so D8 failed today for 23 modules with no stated disposition. W9's three-bucket
table is that disposition.

### 1.5 CI

⚠ **CI as configured cannot pass.** `.github/workflows/ci.yml`'s final step is bare `npm test` with
`timeout-minutes: 60`; `grep -n 'testPathIgnorePatterns\|engine-logsub\|native-cli\|runInBand'` over it
returns **nothing**, and `jest.config.mjs`'s `testPathIgnorePatterns` excludes neither the ~95-min
`engine-logsub-parity` tier nor the ~37-min `native-cli-` tier — both of which CLAUDE.md records as timing
out under full jest parallelism anyway. ⚠ This is a structural read of the config against measured suite
times; I did not observe a red build (the workflow does not fire on this branch), so the *consequence* is
UNVERIFIED and the *configuration facts* are measured. ✔ **One CI fact IS load-bearing elsewhere and is
measured: `ci.yml:57-60` installs the wasm toolchain and `:66` runs `npm run build:wasm:node` BEFORE `:84`'s
`npm run typecheck`** — which is why **D-H**'s build-step option costs nothing new (§3 W9-13b).

---

## 2. The map

```mermaid
graph TD
  W1["W1 HARNESS<br/>stderr+exit layer, path norm,<br/>outdir, import provenance"]
  W2["W2 WASM-ORACLE<br/>the R3 replacement<br/>(H-A)"]
  W3["W3 FREEZE<br/>native-cli cells, engine-logsub<br/>cells, re-provenance fixtures"]
  W4["W4 ABSOLUTE<br/>mpmath kernel oracle:<br/>new probes + domain edges"]
  W5["W5 STAT<br/>Rust-native DB/SBC/flux<br/>+ the GPU fixture (H-C)"]
  W6["W6 PARITY<br/>feature gaps +<br/>faithfulness repairs"]
  W7["W7 SPEC<br/>complete + de-stale<br/>doc/tex"]
  W8["W8 INVERT<br/>descriptor/options<br/>source-of-truth (H-F)"]
  W9["W9 REPOINT<br/>web / ledger-epoch / MCP<br/>off the TS kernel"]
  W10["W10 DELETE<br/>the deletion + CI tiers<br/>+ doc migration"]
  W11["W11 PERF<br/>the parallel tail"]
  W12["W12 UNIT<br/>the 299 pure-TS unit<br/>suites (D13 / D-B)"]

  W6N["W6.A-numerics<br/>(-9, -13)"]
  W11N["W11-numerics<br/>O5 (W11-1)<br/>D-D"]

  W1 --> W3
  W2 --> W3
  W4 -.-> W3
  W1 -.-> W5
  W3 --> W10
  W5 --> W10
  W2 --> W10
  W8 --> W10
  W9 --> W10
  W6 --> W10
  W12 --> W10
  W6N --> W3
  W11N --> W3
  W7 -.-> W10
  W11 -.-> W10
```

**Legend.** Solid arrow = hard blocker (the target cannot be completed without the source). Dotted = should
land before the deletion but does not gate it mechanically. **W7, W8, W9, W11 and W12 are mutually
parallel.** W1 is the single highest-leverage unblocker: without it a refusal cell is literally unrunnable
and the refusal halves of **51 of 73** `native-cli-*` suites have no freeze shape.

★ **TWO EDGES ADDED BY THE 2026-11-22 DECISIONS, and one node split out.** **`W12 → W10` is NEW and
SOLID**, carrying **D13** (D-B). And **`W11-numerics → W3` is NEW and SOLID**: the perf ladder was wholly
dotted because no perf item gated a freeze, but **O5 (W11-1, decided D-D) MOVES EVERY FLOAT IN EVERY
TIER** — it fixes the Audit summation order — so RULE 1 binds on it exactly as it binds on W6.A-9/-13: it
must land BEFORE the cells it moves, i.e. before W3's freeze, not in the Phase-F tail. ★ **That single
edge is the plan's largest sequencing consequence**: it moves an increment out of Phase F into Phase B,
creates the B-6b re-baseline window, and adds an ENTRY CONDITION to Phase C (§6). The rest of W11 stays
dotted and capacity-driven. ⚠ **W11-6 (O4b, drop MT19937) is NO LONGER a node here** — it is RELEGATED to
an unscheduled future cleanup (owner, 2026-11-22; §3 W11-6), so it no longer drives any edge.

⚠ **FOUR EDGES WERE CORRECTED because the graph disagreed with the prose, and a graph that disagrees with
the prose is worse than no graph.** `W4 → W3` is **DOTTED** (W4 gives a TRUSTWORTHINESS argument and Phase C
interleaves the two; a solid edge would have required all ~25 new kernel cells, incl. the L-sized W4-7, to
precede the FIRST freeze); `W1 → W5` is **DOTTED** (no W5 increment states a W1 dependency); `W6 → W3` is
**REPLACED by `W6.A-numerics → W3`** (solid) plus the per-cell RULE 1 — the blanket edge contradicted W6
sitting in Phase D; and `W6 → W10` is **SOLID**, carrying D11.

Critical path: **W1 → W2 → W3 → W10**, with **W4 interleaved** and **W5, W6, W8, W9, W12 as parallel hard
blockers of W10**. ⚠ **The LONG POLE HAS MOVED.** Before 2026-11-22 it was W9's scope cut; now there are
**three co-equal long poles on the path, all three funded by decision rather than scoped down**:
**W6.B** (D-C — `--families` alone is XL at 0% ported), **W5** (D-A — all 114 stat suites, 35–46 of them
needing their TS reference ported too) and **W12** (D-B — 299 suites / ~2292 blocks). W9-15 remains the
longest *unresolved-scope* item, but it is no longer the largest *known* one.

---

## 3. Workstreams

### W1 — HARNESS: make the golden harness able to express the questions we actually ask

**Goal.** `run_cell` can express a refusal, a path-bearing text artifact, a directory sink, and a
deterministic `import`. Today it can express none of them.

**Why it blocks.** `rust/src/cli/golden.rs:922` is `if !out.status.success() { return Err(...) }` — a
nonzero exit is reported as `EngineChanged { layer: "spawn" }`, so **a refusal cell cannot be run at all**.

⚠ **CORRECTION to H-B's size.** The old plan says "~27 error tests over 11 suites" (`:930`, `:999`).
MEASURED, by command (⛔ the assertion COUNT is regex-sensitive — 88 to 109 depending on the needle set —
so the robust, regex-independent figure is the SUITE count, and that is the one to quote):

```
grep -lE "status\)?\.toBe\((1|2|101)\)|status\)?\.not\.toBe\(0\)|status\)?\.toBeGreaterThan\(0\)" \
     ts/__tests__/native-cli-*.test.ts | wc -l       # ⇒ 51 of 73 suites
```

✔ **MEASURED: 51 of the 73 `native-cli-*` suites assert a non-zero exit, in 109 matching assertion LINES,
and not one of them is expressible today.** (Loops expand blocks into more jest cells, so any count is a
FLOOR; the SUITE count is the regex-independent figure.) Top contributors by matching line:
`tranche0-guards` **9**, `combination-matrix` **9**, `latent-state-refusals` **7**, `owner-caps` **5**,
`final-target` **4**, `zero-move-weight`/`summed-out`/`resume-cross-tier` 3 each.
So W1-1 is not a batch-3 increment — it is the programme's first increment.

★ **W1-1 + W1-2 are SHIPPED (2026-11-23), as ONE commit, per §6's "The FIRST increment".** Measured
outcome and the one PLAN CORRECTION they forced:

| What | Measured |
|---|---|
| cargo | **315 → 333**, `cargo test --release --features cli` exit 0 (lib 231 → 240, `golden_mcmc.rs` 14 → 23).  ⚠ An interim **327** circulated mid-increment: the adversarial review's remediation round added 6 more tests, and its completeness critic caught the figure stale — re-measure, never inherit |
| the 33 committed cells | `golden verify` lines **byte-identical line-for-line**, stderr **identical**, only the count line moved (`KNOWN DEFECT=3 OK=30` → `… OK=32`) ⇒ `input_digest` unmoved, as designed |
| warnings | lib **27 before, 27 after** (measured by stashing the diff) |
| gates | both det-math clippy gates exit 0; `npm run typecheck` clean |
| cells frozen | **2**, one per provenance shape: `mcmc/refuse-tkfdp-gamma` (shared refusal) + `mcmc/narrow-replica-raser-persite` (declared narrowing).  ⚠ The second has been **RE-POINTED TWICE** — to `mcmc/narrow-replica-mixdom` on 2026-12-26 and then to **`mcmc/narrow-replica-time-tree`** on 2026-12-27 — each time because the W6.B `--replica` row's re-measurement lifted the member it pinned, the cell failed at its `exit-code` layer exactly as its own note predicted, and the pin MOVED to a surviving member rather than being retired. ⛔ `--time-tree` is now the SOLE FUNDED survivor (`--summed-out-msa` also still refuses, but on a MEASURED REFERENCE defect — GitHub #76 — so it is not work owed under D-C), which means the next lift re-mints this cell as a PARITY cell instead of re-pointing it again. |
| review | 6 lenses × 3 refuters + a completeness critic (70 agents).  **6 CONFIRMED / 15 refuted**, all 6 fixed; ★ and the CRITIC found the one defect no lens could — a remediation that broke all 24 `kernel` cells, because it re-measured the tree AFTER the fixes rather than before |

⚠ **PLAN CORRECTION, MEASURED — W1-1(c)'s rule is right for a SUBSET, and the plan's named demo cell is
not in it.** *"`exit-code` is TS-certified by equality of the CODE"* holds where the reference ALSO refuses
(✔ `--sample-tkfdp --gamma 4`: both tiers exit 1 with the identical sentence). But a large part of the
refusal tranche is the opposite shape: ✔ `--replica --rungs 2 --sample-raser-persite` ⇒ **native 1,
reference 0**, and so does ✔ `--replica --time-tree`. Those are **DECLARED NARROWINGS**, so the shipped
harness has a second, CHECKED provenance path (`minted.declared_narrowing`: the reference's measured code
plus a written justification, with `certified_by: "native-self"`), refused unless the reference's code was
supplied AND actually differs. ⛔ Without it a majority of §4.2's refusal cells could not be minted at all,
so this is in-scope for W1-1(c) rather than scope creep — and each such cell is TEMPORARY BY CONSTRUCTION
under D-C: when the capability is ported the exit code moves to 0 and the cell fails at its `exit-code`
layer.
⚠ **And the demo cell §6 names could not be the first one, for two measured reasons**, neither of which is
a defect in the plan's choice of SUITE: the mixture deferral's message embeds the model file's **ABSOLUTE
PATH** (⇒ it needs **W1-3**, which is in the same phase), and the reference exits 0 for it. Both frozen
cells come from suites §4.2 already names, so the tranche is unaffected.

| # | Increment | Size | Gate | Done when |
|---|---|---|---|---|
| W1-1 ✔ **DONE 2026-11-23** | **stderr / stdout / exit-code layer** (old H3), **in BOTH drivers plus a declared provenance rule for the refusal family**. (a) `RunOutput` gains `stdout`/`stderr`/`exit_code` — free from the existing `Command::output()`, which already has `out.stderr` and `out.status.code()` and discards them; `run_cell` stops requiring success (`golden.rs:922`); `CellSpec` gains `expect_exit: Option<i32>`; check order `exit-code` → `stderr.txt` → `stdout.txt`. (b) ⚠ **`scripts/golden/mint.ts` dies on a non-zero exit on BOTH legs too** (`:265` native, `:273` TS), so minting a refusal cell is blocked in the TS driver as well — the old sizing named only `golden.rs`. (c) ⛔ **the mint CERTIFICATION gate REFUSES these layers until its policy is extended**: `NATIVE_ONLY_LAYERS` is exactly `["trajectory-digest", "move-stats.tsv"]` (`golden.rs:965`), and `:1395`/`:1413` refuse any layer not in that list which has no TS reference bytes, while `:1509` stamps `certified_by = "ts-cli"` only for such layers. ⛔ **And the rule they would have to satisfy — "TS bytes must EQUAL the native bytes" — is IMPOSSIBLE for stderr**: the repo's own practice is **195** `stderr…toContain` needles vs **5** `toBe`, precisely because the two tiers' messages differ. ⇒ **the refusal family gets its OWN provenance rule**: `exit-code` is TS-certified by equality of the CODE; `stderr.txt` is declared native-only / `recorded`, with the TS-message needle recorded SEPARATELY and COUNTED, never claimed as TS-byte-certified. Without (c) the family silently falls back to exactly the uncertified stamp T4.ABS closed | **M** (not S+S) | cargo: a refusal cell runs and FAILS on a changed exit code; a perturbed needle fails; a mint that claims `ts-cli` for `stderr.txt` is REFUSED | the 33 committed cells' `input_digest` are byte-unmoved (see ⛔ below) |
| W1-2 ✔ **DONE 2026-11-23** | ★ **DECIDED (D-I, owner 2026-11-22): needle-set + exit code, as designed — build it.** **refusal identity** (the brittleness answer). A refusal cell freezes `exit-code` byte-exact plus a **declared needle set** via the existing `ContentCheck` predicates (`layer-min-occurrences` positive, `layer-absent` negative); the full stderr is stored as a RECORDED-not-compared artifact. `CellSpec.layer_policy: BTreeMap<String,String>` (`frozen` default / `recorded`); `load_cell` REFUSES a `recorded` layer with no content check, since it would assert nothing. A `recorded` layer that differs prints a counted informational line, never a verdict | S | a message copy-edit does NOT turn the tier red; a message DELETION does | `not.toContain('panicked at')` is MANDATORY on every refusal cell |
| W1-3 ✔ **DONE 2026-11-23** | **path normalisation** (old H4) by TOKEN-REVERSE SUBSTITUTION: before freezing or comparing a text layer, replace every rendered absolute path with the token that produced it, DERIVED from the render map. Declared per layer (`normalize: ["paths"]`) so a raw-byte layer says so | S | a cell frozen in one work dir verifies in another | `import` stdout and the error-stderr layers become freezable.  ✔ **SHIPPED 2026-11-23.**  `PathNormalizer` records `(rendered, token)` pairs INSIDE `run_cell`'s render loop (⛔ NOT by zipping `spec.argv` against `argv_rendered` — that is off by one because `--reproducible` is prepended; `path_normalizer_pairs_are_not_a_naive_zip` pins the trap AND asserts it is still real), only for PATH-BEARING tokens, longest-rendered-first.  `normalize: {"<layer>": ["paths"]}` is declared per layer and allow-listed to the two process TEXT streams — ⛔ a sink FILE may legitimately contain a path (`import`'s manifest does), and rewriting it would be the redaction shape §4.5 refuses by name.  Declaring it cannot LAUNDER anything: the writer refuses on RESIDUAL paths, with the backstop derived from five prefixes (work dir, golden root, system temp dir, cwd, `$HOME`) and `residual()`'s docs stating what it still cannot see (a path the BINARY transformed; a pid/hostname/timestamp — the latter is W1-5's shape, which is why W1-3 does NOT claim `import --manifest` freezable).  ★ **The payoff: the cell §6 originally named as the first to freeze is now frozen** — `mcmc/narrow-profile-mixture-no-owner`, whose stderr reads `-m '{{in:lgc10}}'` instead of an absolute path, and which exercises refusal + DECLARED NARROWING + normalisation at once.  ★ **RE-POINTED 2026-12-29** (the argv gained `--sample-cat`) when the plain chain was PORTED and the cell failed at its exit-code layer as designed; it still reads `-m '{{in:lgc10}}'`, so this row's property is unchanged. ⚠ The re-point was FORCED rather than chosen: two cargo tests read this cell BY ID as the normalisation demo, and converting it to a parity cell would have left `a_normalised_cell_verifies_from_a_different_work_dir` with no `stderr.txt` layer — **vacuous without failing**. The lifted argv is the new parity cell `mcmc/profile-mixture-fixed`.  ★ And the mint now certifies the bytes it FREEZES: the certification compared RAW native bytes while the artifact loop froze NORMALISED ones, and `mint.ts` renders the two legs into SEPARATE dirs, so a normalised `stdout.txt` cell could never have minted — exactly what this row claims to unblock (`import`'s whole stdout IS a path, measured).  `mint.ts` gained `renderWithPaths`/`normalizePaths` so each leg normalises with its OWN map |
| W1-4 ✔ **DONE 2026-11-23** | **`{{outdir}}`** — a per-run DIRECTORY sink (`import -o` is a dir, not a file or a prefix) | XS | `import-sidecars` cell mints | ✔ **SHIPPED**: `{{outdir}}` + an `outdir:<name>` layer tag deriving its path from that token (⚠ NOT pre-created — `import` calls `create_dir_all` itself, and pre-creating it would hide a subcommand that stopped doing so), mirrored in `mint.ts`.  `cli/import-sidecars` is minted: both sidecars byte-identical native == reference, ⛔ `manifest.json` deliberately NOT frozen (still §4.5/W1-5).  ★ Its `stdout.txt` is certified **in TOKEN form** — `import`'s whole stdout is a path, the two legs render into different dirs so RAW differs by construction while token forms are EQUAL, so this cell is the end-to-end gate on the certification W1-3's critic proved had none.  ★ And the stderr policy changed from *noise* to *the answer when the cell freezes it* (declared per cell, not an allowance table): `import`'s WARN lines carry the `--electric-monk` advice, which no other layer can see.  ⚠ It also forced a REFACTOR — `render_argv_with_paths` single-sources the argv render + pair map, because `golden_cli.rs`'s ExecMode test bypasses `run_cell` yet compares FROZEN (token-form) bytes and was reporting a false ExecMode-SENSITIVE.  Byte-neutral: the 33 original cells unmoved, premise re-measured at **13 frozen layers / 6 cells**, **12 COMPARED**.  ★ **Its adversarial review found a hole in the increment's own control plus two VACUOUS instruments** (6 lenses / 13 candidates): the ExecMode premise test byte-compared the `recorded` stderr layer — this cell is the FIRST NON-REFUSAL cell with one, which DECOUPLED `is_refusal()` from *"has a recorded layer"*, the proxy the `mcmc` control scopes on ⇒ a WARN copy-edit would have FAILED it as *"ExecMode-SENSITIVE"* (now skipped + COUNTED); `dates.tsv`'s `2016` needle was satisfied by the TAXON NAME `v2016` ⇒ MEASURED a names-only file with NO DATES passes both instruments ⇒ replaced by `layer-distinct-numeric-column-values-at-least` on column 1 (4 vs 0); the content-instrument floor had been left at 13 while the SIBLING layer floor moved (now 20); `status.success()` would have failed the first `cli` REFUSAL cell with the wrong diagnosis (now the cell's own `expect_exit`); and a THIRD renderer replica existed in `golden_mcmc.rs::run_without_reproducible` and had ALREADY DRIFTED (`h`/`s` vs `trajectory.hash`/`move-stats.tsv`) — now routed through the shared derivation.  TWO findings REFUSED a fix with the reason recorded IN THE CODE (the mint panic needle is covered by the exit-code check, `panic="unwind"` ⇒ 101 ≠ 0; and the `recorded-differs` report was a measurement of the verifier's own EDITED copy — live `golden verify` is `ok`).  ★★ **THE COMPLETENESS CRITIC THEN FOUND THE REAL ONE: `gate_at_mint` WAS A LIE.** The named gate runs `import … -q` — MEASURED stderr **1086 B → 0 B** — and never reads stdout, while the cell freezes BOTH streams, so `stdout.txt` (the layer this cell exists to gate) had NO pre-existing differential evidence and the cross-check *"the gate's argv IS the cell's argv (asserted, not assumed)"* was FALSE. ⇒ NEW describe **import-A2**, which RENDERS THE CELL'S OWN ARGV from `INDEX.json` so the claim is true BY CONSTRUCTION, asserts stdout token-equal (and RAW-different) and re-checks every recorded needle against BOTH tiers. ★ And the `ts_stderr_needles` REQUIREMENT was gated on `is_refusal()`, so this first non-refusal stderr-freezing cell shipped with ZERO cross-tier evidence while the reference emitted the same sentences verbatim — now keyed on FREEZING STDERR in both tiers (it turned that one row `GOLDEN UNTRUSTED` until re-minted, which is the guard working), with the re-check single-sourced.  ★ The sink-token vocabulary became DATA (`SINK_TOKENS` + a derived message; `render_sink_token` refuses the undeclared) after BOTH prose enumerations of it went stale the day W1-4 added the seventh token |
| W1-5 ✔ **DONE 2026-11-24** | **`import` provenance AT SOURCE** (old H5).  ✔ **SHIPPED, and the row's own scope was wrong in THREE measured ways.**  **(1) THREE volatile fields, not one:** `timestamp`, `gitSha` AND `evolmovesVersion` — `manifest_builder.rs` already takes all three via its config (the `__build-manifest` shape, whose hidden subcommand reads no clock at all), and only the CALL SITES stamped, one per tier.  **(2) The out-dir occurs 2-3 times, not 2** — **3 on this cell's own fixture** (`options.input`, `options.dates`, `inputs.inputAbsPath`), and the set is not fixed (`import.rs` loops over three trait-sidecar OPTION KEYS pointing at the single `trait.tsv` it writes).  **(3) ⛔ the row's claim that the out-dir half *"has no normalisation answer"* is MEASURABLY FALSE** — see §4.5's lifted row.  **THE FIX:** `--no-provenance` on BOTH tiers (same spelling, because a cell is certified by byte-equality and both tiers stamp a wall clock, so determinism had to be reachable from the CELL'S OWN ARGV on both legs) skips the three stamps so each falls through to the builder's own default (`"0.0.0"` / `null` / `""`).  ⛔ NOT a redaction list: `manifest_builder` needed no change at all; the generator simply stops fabricating provenance it was not given.  MEASURED: two native runs byte-identical in token form, native == reference byte-for-byte (327 lines, 0 differing), the three fields reading the defaults.  NEW CELL **`cli/import-manifest`** (**11** instruments — the first 8 were measured by the review to pass on THREE sibling fixtures, so three model-semantics needles were added: `"strictClock": false` positively, plus `"bdsky": true` and `"growthCoalescentExp": true` ABSENT; all three siblings are now rejected, and a cargo gate `the_import_manifest_cell_rejects_its_sibling_conversions` runs the REAL predicate over each sibling's REAL conversion so the discrimination is CHECKED rather than measured once in a `why`).  ★★ **AND ITS COMPLETENESS CRITIC FOUND THAT `golden regen` EVALUATED NO CONTENT INSTRUMENT AT ALL** — `write_cell` checked them solely for a REFUSAL cell and solely on `stderr.txt`, so a regen froze whatever the engine said and exited 0 (✔ REPRODUCED: dropping `--no-provenance` from the new cell's argv and regenerating wrote a live wall clock, exit 0), while TWO committed provenance fields and the `NonVacuity::content` doc all asserted that a degenerate re-baseline FAILS there.  Now true: instruments run for every layer of every write mode, over the bytes that get frozen; T-15 measured row by row (all 14 `mcmc`+`cli` cells regen cleanly, `golden verify` unmoved).  It also found the residual-scan widening gated by NOTHING, and `residual()` substring-matching with no path boundary (a PRISTINE regen against a golden tree at the relative root `gt` was refused because `gt` occurs inside `"gtr": true`, with a confidently wrong diagnosis attached) — both fixed and gated, both proven to bite. + the **import-B4** jest gate, which renders THE CELL'S OWN ARGV.  On ITS fixture it is stronger than the 13 pre-existing per-XML rows — those compare through a four-entry REDACTION normaliser and are therefore BLIND to a divergence in any field they rewrite (★ MEASURED, they hide `evolmovesVersion` **1.0.0 native vs 0.0.0 reference**, a live TS defect now in the W6.B register) — but WEAKER in fixture coverage (1 XML vs 13), so it does not subsume them and they stay.  ⚠ *"Strictly stronger"* was a subsumption word used for a one-dimensional improvement; an adversarial review caught it in three places including a committed provenance field.  ★ **AND THE REVIEW FOUND A CAPABILITY GAP VIA THIS ROW'S OWN HELP TEXT — bigger than the help text, and DEFERRED-BY-NAME.** `import` advertised "a runnable run-manifest"; MEASURED, the native `launch` REFUSES every imported manifest (*"manifest has no outputs.outputAbsPath"*) while the reference RUNS it, because `import` writes `outputAbsPath: null` (it converts an analysis, it does not choose where a later run writes) and `ts/cli/evolmoves.ts:2199` treats null as *"no `-o`"*.  ⛔ **Omitting `-o` in `launch` does NOT fix it:** the native `mcmc` declares `--output` REQUIRED (`args.rs:56`), so the argv then fails clap with a usage dump (exit 2) — measured by building it both ways, and strictly worse for the reader than a named refusal.  The real item is **`mcmc --output`'s ARITY**, which needs the reference's no-`-o` behaviour measured for THREE sinks (the history, `--samples`, and `--rate4site`'s report prefix) ⇒ a W6.B PORT row, not a W1-5 sub-task.  Shipped here: the refusal now NAMES which tier is narrower (gated by `a_null_output_sink_is_refused_naming_the_mcmc_arity_gap`, which also pins the `traceAbsPath` arm as the shape `output` will need), and the help text drops the over-promise.  ★ The review also found the jest renderer had become a FOURTH replica of the sink-token map (both jest copies silently passed an UNKNOWN token through as a literal, where the Rust one refuses) ⇒ ONE shared `ts/__tests__/__test_helpers__/golden-cell-argv.ts` + a TIER-1 drift guard that reads `SINK_TOKENS` and the `render_sink_token` ARMS out of the Rust source, proven to bite by re-introducing W1-4's exact `{{hash}}` → `h` drift. | S | — | ✔ shipped — see the Increment cell |
| W1-6 | **the TS reference shim** (old H8-shim). `__build-manifest` and `__parse-options` have NO TS subcommand — their oracle is an in-process library call (`buildRunManifest`, `parseOptions`) — so minting them needs a small TS shim writing the oracle bytes for `--ts-layer` | XS | those two cells mint with a TS-certified provenance | ⚠ W8 makes this shim obsolete; if W8 lands first, skip W1-6 |
| W1-7 ✔ **DONE 2026-11-24** | **the regen guardrail** (old R-B's named-but-unimplemented control). A CI check that a PR regenerating more than *k* cells without a `GOLDEN-REBASELINE:` commit line fails | XS | the check fires on a synthetic 10-cell regen | ✔ **SHIPPED.**  `scripts/golden/rebaseline-guard.ts` (pure decision, imports nothing so jest can import it) + `rebaseline-guard-cli.ts` (the git shell) + a `rebaseline-guard` CI job; `MAX_SILENT_MOVED_CELLS = 2`, deliberately not 0 (one answer moving is the ordinary consequence of a reviewed accuracy fix, and a routine attestation is not an attestation), with every moved cell REPORTED either way.  ★ **The signal is the FROZEN SHA, measured rather than assumed:** `minted.oracle == "rust-regen"` and a grown `history[]` track a `golden regen` ONLY — `cli/import-sidecars` has `history: 0` after being minted TWICE — so a RE-MINT that moves bytes is invisible to a history-based check, and a re-mint is what an author reaches for first.  ★ **Which files are CELLS is read from `INDEX.json` on both sides**, never from the filename (⛔ measured: the new cell's artifact is `import-manifest.manifest.json`, which any `.json` rule misclassifies).  ✔ **Validated against REAL history, stronger than the stated condition:** the synthetic 10-cell regen is pinned, AND against the γ batch (`42468cda`, a genuine 4-cell re-baseline) it fires with exit 1 naming each cell layer by layer — `trace.tsv` + `trajectory-digest` moved, `out.sto` UNMOVED, independently reproducing this repo's own measurement that `out.sto` is the blind layer — while filing the 8 same-commit `cli`/`kernel` edits as PROVENANCE-ONLY.  A missing base exits 2 with an explanation (T-17), and ⚠ the `rust/tests/golden/**` `paths:` entry it first added was measured a strict NO-OP (`rust/**` already matches) with a false justification, so it was removed.  ★★ **ITS OWN REVIEW THEN FOUND TWO HOLES, both measured on real history.**  **(1) STRUCTURALLY BLIND to the `kernel` family — 24 of 38 cells:** a `KernelCell` has no `artifacts` array, so every one returned an empty identity map and was filed under *"every frozen sha identical"*, a label that is unmeaning for a cell containing no sha256.  Both schemas are read now, and `known_defect` is an identity too (a kernel cell cannot be regen'd, so WIDENING the excuse is its only other re-baseline route and nothing else sees it) — ASYMMETRIC, since REMOVING a declaration is strictly stronger: measured, without that the γ batch reads as 7 moved cells rather than 4.  **(2) A `git mv` LAUNDERED a re-baseline:** path-keying put a renamed cell in the ceiling-exempt `added` bucket and `git diff --name-only` reports only a rename's DESTINATION, so two reviewers measured the γ batch flipping from exit 1 (4 cells) to exit 0 ("no frozen answer moved").  The guard is ID-KEYED now and does not consult the diff at all — it walks both `INDEX.json` revisions, putting git's rename heuristics outside the trust path; re-measured, both ranges report the same 4.  Also: the ceiling could be swept 2 → 9 with the suite green (the only test read it symbolically on both sides) ⇒ the literal is pinned |

⛔ **`expect_exit` must enter `input_digest` ONLY WHEN `Some`.** `input_digest` (`golden.rs:589-614`)
hashes a fixed byte stream — schema tag, `"argv"` + tokens, `"exec_mode"` + mode, `"inputs"` + sorted
(token, file, sha) triples — and hashes **neither `layers` nor `probe`**. Appending an `expect_exit`
section unconditionally moves all 33 committed digests at once, so every cell goes FIXTURE STALE exactly
when re-minting an `mcmc` cell still requires the TypeScript being retired. Appending only when `Some`
leaves the stream byte-identical. Side effect, correct and harmless: changing a cell from absent to an
explicit `Some(0)` DOES report FIXTURE STALE, because its declared question changed.
⚠ **This analysis is RUST-ONLY and deliberately asymmetric: `mint.ts` does not compute `input_digest` at
all.** Stated so a future reader does not "fix" `mint.ts` symmetrically.

⚠ **CORRECTION to H-E.** The old plan implies golden verification is ungated. It is gated *transitively*:
`ci.yml:76` runs `cargo test --features cli`, which executes the 39 tests in `golden_{mcmc,cli,kernel}.rs`.
`grep -rn 'golden\|GOLDEN' .github/workflows/` returns nothing, so there is no explicit `golden verify`
step — but verification happens. What was genuinely unguarded is **re-baselining** — ✔ CLOSED by W1-7 (the `rebaseline-guard` CI job, 2026-11-24).

★ **DECIDED — T-20 #11 (D-I, owner 2026-11-22): the needle-set + exit-code shape is CONFIRMED AS DESIGNED.**
A refusal cell freezes the exit code byte-exact plus a declared needle set; the full stderr is a
RECORDED-not-compared artifact. The reasoning the decision ratifies: a refusal-message copy-edit is a
frequent legitimate change across ~330 `die()` sites, and a byte freeze reports it as ENGINE CHANGED — the
wrong word — whose natural response is a regen, i.e. R-B re-entering through the most-edited surface in the
binary. ✔ The repo's live practice agrees: **195** `stderr…toContain` vs **5** `toBe(`.
⛔ **The consequences are unchanged and all three remain MANDATORY**: `load_cell` REFUSES a `recorded`
layer carrying no content check (it would assert nothing); `layer-absent: "panicked at"` is mandatory on
every refusal cell; and W1-1(c)'s separate provenance rule stands — `exit-code` is TS-certified by equality
of the CODE, `stderr.txt` is declared native-only / `recorded`, and the TS-message needle is recorded
SEPARATELY and COUNTED, never claimed as TS-byte-certified.

---

### W2 — WASM-ORACLE: the R3 replacement (H-A)

**Goal.** The wasm tier retains an oracle after the TS kernel is deleted.

**Why it blocks.** ✔ **14 suites / 305 blocks** (plus 5 `_diag_*` probes / 7 blocks) compare a TS library
function against a wasm export. Delete TS and **the wasm tier has no oracle at all**. Every other R-item has
a stated successor; this one has none. ⚠ **ONE number, by name** — the membership is the 14-row table below,
paired with the W2-6b census so it cannot go stale; "16" was an arithmetic slip and must not be re-inherited.

★ **Framing decision this workstream rests on: the wasm tier needs to lose its ORACLE, not its HOST.**
`web/src/sampler.worker.ts` loads the wasm, `web/` has 17 vitest suites, and the web UI stays TypeScript BY
DIRECTIVE — so Node plus a JS wasm loader survive Phase 4 by construction. "Retire TS" means retire the TS
KERNEL and the TS CLI; a Node-hosted wasm harness whose oracle is a frozen Rust-side value is TS-free in
substance.

⛔ **REJECT wholesale wasm goldens** (a wasm golden freezes the same possibly-wrong value as the native one
and adds a second artifact to regen) **and REJECT a `wasmtime` dev-dependency.** ⚠ The old plan's stated
reason for the latter (`BuildInfo.float_deps` asserted at exactly 4) is **WRONG** — `float_deps` is a
hardcoded four-NAME list in `rust/build.rs:76` whose versions come from `Cargo.lock`, so a dev-dep leaves
`build_info.rs:176`'s `assert_eq!(…, 4)` green. The real reason is stronger: wasm-bindgen exports take and
return **JS values** (`wasm_api.rs:318` returns a JS class handle), so a raw Rust host would reimplement the
bindgen ABI and would be testing a DIFFERENT artifact than the one shipped.

⚠ **CORRECTION to R3's membership — it is 14, not 19.** Five of the listed suites are not wasm-kernel-parity
questions:

| Suite | Blocks | Why it is not R3 | Disposition |
|---|---|---|---|
| `dynfield-history-wasm-parity` | 3 | cap>2 dynfield, OMITTED BY DIRECTIVE | **DELETE** |
| `column-memo` | 8 | asserts TS-INTERNAL cache behaviour (`setColumnMemoDisabledForTest`) with no Rust counterpart | dies with the kernel; no successor needed |
| `wasm-felsenstein-dedup-parity` | 2 | same (`setForceTsFallback`) | same |
| `gtr-pooled` | 3 | imports `runMultiFamilyMCMC` + `linkShared` — the UNPORTED `--families` feature | **R7 class** (nothing to freeze) |
| `felsenstein-order-invariance` | 2 | child-order invariance is a Rust-side PROPERTY too | **REHOME** to cargo; no oracle at all |

★ **The 14 KEPT suites, each with a named successor.** ⚠ The old plan's R1 went stale by four because it
was a by-name list with no derivation (T-6); this table is therefore paired with a cargo guard (W2-6b)
that fails on BOTH a missing and a stale row, so "it is 14, not 19" stays checkable.

| Suite | Successor | Note |
|---|---|---|
| `engine-logsub-parity` | **W3.B** `golden_engine.rs` (5 sub-tranches) | 263 of ~285 blocks; the real hole |
| `smide-forward-shim` | W2-3 probe `smide-forward` | ⚠ also carries the RSS-delta memory test, which is a HOST property ⇒ rehome that block separately |
| `smide-local-envelope-parity` | W2-3 `smide-forward` + an **ENVELOPE cell list** | ★ a FULL-envelope probe does not cover this; the probe MUST carry banded + local envelope cells |
| `smide-probspace-enveloped` | same | same — the two envelope suites are one probe dimension, not two probes |
| `felsenstein-paired-wasm-parity` | W2-3 probe `pair-column` | + the empty-sequence reduction invariant (W4-8) |
| `felsenstein-updown-rust-parity` | W2-3 probe `felsenstein-updown` | + the inside×outside invariant (W4-8) |
| `holmes-rubin-wasm-parity` | W2-3 probe `holmes-rubin-estep` | + the row/col conservation invariants (W4-8) |
| `expm-pade-parity` | W2-3 probe `expm-pade` | the cheapest probe-shape smoke |
| `gap-prob-rust-parity` | W2-3 probe `gap-prob` | an independent DP reference already exists in `gap-prob-underflow.test.ts` |
| `rust-newick-parity` | W2-4 `io` cell | text-in/text-out |
| `rust-decimal-year-parity` | W2-4 `io` cell | — |
| `rust-stockholm-annotations-parity` | W2-4 `io` cell | — |
| `engine-io-parity` | W2-4 `io` cell | — |
| `engine-simulator-parity` | W2-4 `io` cell | needs W5-1's `simulate` surface, or in-process |
| *(probe with no R3 suite)* `tkf92-triad` | W2-3 | ★ a NEW absolute probe covering a surface no parity suite ever tested, and it also retires 6 legacy `tkf92_triad__*.json` fixtures |

★ **The 5 LIVE `_diag_*` TS-vs-wasm probes get dispositions too** — the old R3 listed them in scope and
the first draft of this plan mentioned `_diag_*` only to record a deletion. (The other 6 `_diag_*` files
are TS-INTERNAL and out of scope, as R3 said.)

| Probe | Disposition |
|---|---|
| `_diag_wasm_getlogf_parity` | **KEEP UNTIL W2-3's `smide-forward` probe exists, then fold in.** ⚠ CLAUDE.md records this as the TIGHTER regression that caught a real stale-wasm drift incident — it asserts the odds-internal `getLogF(Lx,Ly,E)` the proposal kernels subtract, which the shim test does not. It is historically load-bearing; do not drop it silently |
| `_diag_wasm_degenerate_parity` | fold into `smide-forward`'s degenerate-input cell list |
| `_diag_evolved_component_ulp` | fold into W3.B (it is an engine-component ULP breakdown, not a kernel question) |
| `_diag_pswm_isolation` | fold into W2-3 `felsenstein-updown` (root-PSWM is the same peel) |
| `_diag_fbd_sa_engine_peel` | **SELF-GATED SKIP today** (its wasm export never existed) ⇒ **DROP**, like `_diag_reattach_forward_breakdown`; record the drop |

| # | Increment | Size | Gate | Done when |
|---|---|---|---|---|
| W2-1 | **`evolmoves mcmc --dump-engine-config <file>`** — write the RESOLVED engine question (history, `q_row_major`, `pi`, config) as JSON, i.e. exactly the four arguments `engine_run_mcmc_native` takes. Needs `Serialize` on `NativeRunConfig` (`run.rs:192-194` derives only `Deserialize, Default, Clone`; ✔ **68** fields) + its **✔ 21 `*Wire` sub-structs** — NOT ~12: `submodels/config.rs` **14**, `mixdom.rs` **3**, `timetree/state.rs` **3**, `submodels/tkfdp.rs` **1**. ⚠ **And one structural wrinkle: `NativeRunConfig` carries FIVE nested JSON STRING channels** — `adapt_json` (`run.rs:284`), `tkfdp_json` (`:377`), `trait_json`, `mode2_json` and the `format!`-ASSEMBLED `x5_json` — so a dumped config is JSON-inside-JSON-strings | M | cargo round-trip `from_str(to_string(x)) == x` field-for-field, **comparing the five embedded strings BYTE-WISE**, + byte-stability across two invocations of the same argv (`serde_json` `preserve_order` is already on per `BuildInfo`, so map order is stable) | ★ The no-closures HARD RULE is what makes this possible: a config of readable fields is dumpable, a config of stored closures is not. ★ **SYNERGY: W11-5 (O4a) deletes the five string channels and makes this dump clean ⇒ W2-1 is a reason to pull W11-5 FORWARD out of the perf tail, not leave it there**  ✔ **DONE 2026-11-27.**  ⚠ **TWO measured corrections to this row.**  **(1) The `Serialize` surface is 15 TYPES, not "21 `*Wire` sub-structs"** — enumerated by the COMPILER rather than by grep (add the derive, read the E0277s, repeat until clean: 13 in round 1, 2 nested in round 2), and two of them are not named `*Wire` at all (`MixFragSampleCfg`, `MixDomDomainWire`).  **(2) FOUR embedded JSON-string channels, not five** — `adapt_json`, `tkfdp_json`, `trait_json`, `mode2_json`; the row's fifth, `x5_json`, is `format!`-assembled at a CALL SITE and is not a field of `NativeRunConfig`, so it never reaches the dump.  ★★ **AND THE DUMP WAS BROKEN FOR EVERY REAL RUN UNTIL AN END-TO-END CHECK CAUGHT IT — while its own round-trip test was GREEN.**  `serde_json` writes a non-finite `f64` as `null`, and `null` is not a valid `f64` on the way back, so a config carrying `band_width: ∞` (the PRODUCTION default — the standing rule is to run the FULL envelope) dumped to something the WASM engine REFUSED with *"invalid type: null, expected f64"*.  ⛔ The test missed it because `NativeRunConfig` uses *derive*-Default (`band_width: 0.0`) while every real run carries `∞` — **the fixture exercised the one value of that field that serialises cleanly.**  FIX: `skip_serializing_if` the `+∞` fields, which is not a workaround but the EXISTING wire contract (`ts/experiments/engine-vs-ts-bench.ts:118` already states *"band_width / max_seq_length / max_branch_length are OMITTED so serde supplies +Infinity (JSON can't encode it)"*) — `--dump-engine-config` was simply the one producer not following it.  ⛔ Only `+∞` is skipped, and that is a correctness condition: absent and `+∞` mean the same thing ONLY because the field's serde default says so, whereas `-∞`/`NaN` have no absent-form and still fail LOUDLY rather than being silently turned into `+∞`.  ✔ **END-TO-END PROVEN:** the dump fed to `engine_run_mcmc_native_trajectory_hash` reproduces the native's digest `361558d6e5968af3` EXACTLY — which is precisely the comparison W2-2 is built on, so W2-2 is now unblocked with its core already measured |
| W2-2 | ★ **the wasm-tier gate as ONE number per golden cell.** A Node harness (`scripts/wasm-tier/verify.mjs`, ~150 lines, importing no `ts/` kernel module) reads `rust/tests/golden/INDEX.json` and for every `mcmc`-family cell: runs the native binary with `--reproducible --dump-engine-config`, feeds those exact bytes to `engine_run_mcmc_native_trajectory_hash` (already exists, `wasm_api.rs:1746`), asserts the digest EQUALS the cell's frozen trajectory-digest layer | M | (a) FAILS on a one-field-perturbed config; (b) FAILS on a stale `rust/pkg` — ⚠ **THE STALENESS GATE NEEDS A SUB-STEP, because the artifact it would compare against is GITIGNORED.** ✔ `npm run provenance` DOES exist (`node scripts/emit-kernel-provenance.mjs`, run by `build:wasm` after both `wasm-pack` targets) but it writes `ts/ledger/kernel-provenance.generated.ts`, which `.gitignore:38` EXCLUDES — and `rust/.gitignore` excludes `/pkg` and `/pkg-web`. So **there is no committed wasm provenance record today** ⇒ *W2-2 sub-step: commit one* (a small JSON holding the two wasm sha256s + the git commit, written by the same script). T-4 (a native-only rebuild leaves the wasm leg on old code — three incidents) is why this cannot be left to inference: it is the single most load-bearing assertion in W2; (c) asserts >0 cells ran, so an empty filter is a failure not a pass | asserts native == wasm over the WHOLE engine — every move, every kernel, the whole accept stream — in one comparison, against a value the golden tier has already provenanced  ✔ **DONE 2026-11-27.**  `scripts/wasm-tier/verify.mjs` (+ `scripts/wasm-tier/write-provenance.mjs`), `npm run test:wasm-tier`, and a `wasm-tier` CI job.  ✔ **4 of 7 mcmc cells VERIFIED native == wasm against their FROZEN digests** (`base-dna 3596ac42a66ac461`, `gtr`, `gamma4`, `gy94-codon`); the other three are REFUSAL cells with no `trajectory-digest` layer and are skipped BY NAME.  ★ **The row's three acceptance conditions, all met and all measured:** (a) `--perturb` changes one config field and MUST be detected — and under `--perturb` a PASS is the failure, because it would mean the dumped config is not reaching the engine and every green verify is vacuous; (b) **the staleness gate's sub-step SHIPPED** — `rust/tests/golden/WASM-PROVENANCE.json` is the first COMMITTED record of the built wasm (`npm run provenance` writes a `.gitignore`d file, and `rust/.gitignore` excludes `/pkg` and `/pkg-web`, so nothing about the artifact survived in git), and a mismatch REFUSES with exit 2 rather than warning, because a stale-wasm run produces a NUMBER and a number that looks like a verdict is worse than no run; (c) an empty filter is exit 2, not a pass.  ⚠ **A FOURTH non-vacuity condition the row did not name, and it was a real hole:** the first version reported *"7 cells, 0 failures"* while COMPARING only 4 — so the harness now counts `compared` separately and exits 2 if it is zero, because a family that drifted to all-refusal cells would iterate seven and assert nothing.  ⛔ **Exit 2 (cannot run) is deliberately distinct from exit 0:** "the harness could not run" must never read as "the engine agrees".  ★ And the header's claim that it imports no `ts/` kernel module is now a CHECKED FACT — `the_wasm_tier_harness_imports_no_typescript_kernel` (proven to bite), scoped to import/require STATEMENTS so the header may still discuss a `ts/` path in prose |
| W2-3 | **7 new kernel probes** for the suites whose TS half is a genuine SECOND IMPLEMENTATION of a number: `expm-pade`, `holmes-rubin-estep`, `pair-column`, `felsenstein-updown`, `smide-forward`, `gap-prob`, `tkf92-triad`. Each = a new fn in `golden_probes.rs`'s `probe_impl` registry + a `PROBE_KINDS` entry + an mpmath generator section | L | the family's existing structural non-vacuity (`Bound::Derived{formula}` must be in `bound_allowed`; non-empty `cross_checks` with ≥1 at full precision; `kernel_fixtures_contain_no_chosen_tolerance`) | see W4 — this is shared work |
| W2-4 | ★ **DECIDED (D-K, owner 2026-11-22): "in-process `golden_io.rs`."** **a new `io` golden family** for the text-in/text-out suites with no numeric oracle question. The FOUR the owner's decision names it absorbing are **`rust-newick-parity`, `rust-decimal-year-parity`, `rust-stockholm-annotations-parity`, `engine-io-parity`**; the plan's own fifth, **`engine-simulator-parity`**, joins them — the in-process choice is precisely what removes its "needs a spawnable surface" blocker, so W5-1's `evolmoves simulate` remains useful (W5-3's fixture, W3.C's provenanced generator) but is no longer a PREREQUISITE here. Driven IN-PROCESS by `rust/tests/golden_io.rs` (no spawn, no path normalisation, reusing `golden_probes.rs`'s shape) ⇒ the `__parse-{newick,date,stockholm-annotations}` debug trio is **REJECTED** — it would have added three hidden CLI surfaces to answer a question an in-process call already answers | M | `require.content`: for newick, `layer-min-occurrences` on an internal-node label + `layer-absent` on `NaN`; for the simulator, `layer-min-lines >= leaf count` AND `layer-min-occurrences` of a gap character (a gapless simulated history is the degenerate answer) | ⚠ four of the five have NO native CLI surface — the exports are wasm-only. In-process avoids inventing one |
| W2-5 | **`ordered_edges` normative-contract freeze** — the hardest R3 cell. `native-cli-ordered-edges.test.ts:31`'s oracle is `[...parseNewick(nwk).tree]`, a **JavaScript `Set` insertion order** — a language artifact, not an algorithm. After TS deletion there is nothing to compare against | S | the frozen order + a cargo test that `ordered_edges` reproduces it | ⚠ **MUST be done BEFORE TS is deleted** or the contract is unrecoverable. It is load-bearing: `SimulateHistory`'s BFS rng order depends on it  ✔ **DONE 2026-11-27 — and the row's PREMISE was wrong, which changes the deliverable.**  ⛔ This row calls the oracle *"a JavaScript `Set` insertion order — a language artifact, not an algorithm"* and concludes *"after TS deletion there is nothing to compare against"*.  ✔ MEASURED, both halves are false: `ts/tree.ts parseNewick` ends with `for (const node of nodes) { … tree.add(makeBranchKey(node.id, node.parent)) }` — a loop over an ARRAY INDEXED BY NODE ID, so the `Set` merely preserves an order that is already sorted.  ⇒ the contract is a DERIVABLE RULE and the right deliverable is the rule, not only a frozen list.  ★ **THE RULE, in two halves:** (1) the EDGE LIST is fully determined by the numbering — every non-root node appears once in ascending id order paired with its parent, and because an internal node is numbered at its CLOSING paren a parent always outranks its children, so **the i-th entry's child IS `i`**; (2) the NUMBERING is first-appearance order in the token stream (leaf at its name, internal at its `)`), which is NOT derivable from the shape and is therefore the half actually worth freezing.  ⚠ Freezing only the edge lists would have been near-vacuous.  **SHIPPED:** `rust/src/io/newick.rs::ordered_edges_contract` — 11 fixtures with `node_names` AND `ordered_edges` transcribed from the TS oracle while it still exists, plus THREE cargo tests (the frozen answer; the structural rule, which holds for every well-formed Newick and is what survives deletion; and the numbering invariant that makes half (1) a theorem rather than a coincidence).  ★ **AND IT FOUND A REFERENCE DEFECT:** `((A,B)X,(C,D)X)R;` — a duplicate internal-node name — parses to **6** nodes, not 7, silently MERGING two clades, because `getNodeId` is keyed on the name.  ✔ The native reproduces it exactly over all 11 shapes ⇒ a FAITHFUL port, not a divergence; **tracked as GitHub issue #67** and PINNED as the one `well_formed: false` fixture so it cannot drift, with the warning that fixing it is a TWO-TIER behaviour change whose re-baseline must land in the same commit |
| W2-6 | **wasm export census** — a cargo test asserting every NUMERIC `wasm_bindgen` export is named in either the harness coverage list or an in-source allow-list with a written reason. ⚠ **"167 `pub fn`" is NOT REPRODUCIBLE and must be replaced by a NAMED population + its grep**, because the census's assertion IS the hand-maintained-list defence and it has to be derivable. ✔ Measured in `rust/src/wasm_api.rs`: **181** `pub fn` (any), **134** `^pub fn` (top-level free functions), **159** `#[wasm_bindgen` attributes, **79** `^pub fn engine_`; and `rust/pkg/evolmoves.d.ts` carries **134** `export function` — which is why 134 and "167" were conflated. ⇒ **the census asserts over the 134 top-level `pub fn`** (the set that becomes a `.d.ts` export), with the 79 `engine_*` as its named subset | S | add a fake export ⇒ census fails; remove a real one ⇒ the STALE allowance fails | the hand-maintained-list-drift defence applied to the harness's own coverage claim (precedents: `the_cli_mirror_covers_every_capability_assert`, `every_golden_family_has_a_cargo_gate_file`)  ✔ **DONE 2026-11-27** — `rust/tests/wasm_export_census.rs`, 134 rows + 3 tests.  ✔ **All five of the row's measured figures VERIFY exactly** (181 / 134 / 159 / 79, and the `.d.ts`'s 134), so the census asserts over the 134 top-level `pub fn` as the row directs.  ★ **THE FINDING, derived not guessed: W2-2's four digest-bearing cells exercise base TKF92, +Γ4, GTR and GY94-codon — so 29 owner-specific numeric exports are NOT covered today.** They are not un-oracle-able; they need a CELL that turns that owner on ⇒ a concrete W3.A work-list.  Classes: `chain` **64**, `needs-cell` **29**, `needs-probe` **26**, `io` **10**, `none-needed` **5**.  ⚠ **The `needs-probe` bucket has structure worth reading, not residue:** the chain runs the FULL envelope, so the banded / local / linear-space `smide_*` variants are never on its path — alongside the FSA warm-start aligner (`init`, not a chain), stepping-stone, and the post-run readouts.  ⛔ **TWO LIMITS STATED IN THE FILE, because a census that overclaims is worse than none:** (1) it asserts every export has a DECLARED oracle, not that the oracle is PROVEN to cover it — `chain` is a reading of the call path; (2) **chain coverage covers the COMPUTATION, not the WRAPPER** — a bug in a `#[wasm_bindgen]` shim (argument order, a layout conversion) moves no trajectory digest and is invisible here, so `chain` must not be read as *"this export is tested"*.  ★ Which is also why **W2-3 is NOT made redundant by W2-2** and the census does not claim it is: a chain digest proves AGREEMENT, a probe LOCALISES a disagreement — and five of W2-3's seven named probes sit in the `chain` class here and should still be built.  Both acceptance directions proven to bite |
| W2-6b | **the R3 successor census** — a cargo test asserting that every suite matching the R3 predicate (imports BOTH a `ts/wasm/*` shim or an `engine_*` export AND a `ts/` kernel module) is named in the 14-row table above with a successor, failing on a MISSING row AND on a STALE one | S | add a fake wasm-parity suite ⇒ census fails; delete a real one ⇒ the stale row fails | ★ T-6 applied to this plan's OWN enumeration — the mechanism by which the old R1 went stale by four |
| W2-7 | **split the TWO-HOP TRIO: `native-cli-{parity, move-weights, trajectory-hash}`** — each gets a FROZEN `mcmc`/`cli` cell (the config-construction question) **and** a rehome (the cross-target question, discharged by W2-2) | L | per-row mapping recorded per suite; the frozen half mints BEFORE the rehome half lands | ⚠ see ⛔ below. `parity` is 71 tests and ~20 TS config modules; `move-weights` 2; `trajectory-hash` 5 |
| **W2-8** | ★ **the WGSL / WebGPU tier's ORACLE — a named sibling of H-A, absent from every prior plan.** ✔ **18 of 21 `ts/webgpu/scripts/run-*.ts` import the TS kernel as their oracle** (`run-bmtr-batched-weights-parity.ts:18-26` → `../../mcmc`, `../../reattach-marginal`, `../../mcmc-runner`, `../../history`, `../../submat`, `../../tkf`; `run-smide-parity.ts:23` → `../../smide`; `run-fsa-viterbi-parity.ts:15-16` → `../../fsa/*`), **13** are wired into `npm run test:webgpu`, plus `test:replica-parallel` / `test:linspace-proposal` / `profile:forward`. Delete the kernel and **the WGSL shaders lose their only per-kernel parity oracle**. ⛔ W5-4 (a statistical flux re-proof on the native wgpu lane) is a REFUTING instrument on a DIFFERENT host, not a replacement. Shape: the same as W2-2 — re-point each script's oracle at a FROZEN Rust-side value, and since WGSL is **f32** the bound must be **DERIVED, not chosen** (the `Bound::Derived{formula}` discipline, which is what makes the existing hardcoded `1e-3` tolerances suspect) | **L** | per-script: the oracle import set contains no `ts/` kernel module; a perturbed frozen value fails; the derived f32 bound is a `bound_allowed` tag with its argument in words | ⛔ **AND `ts/webgpu` must be an EXPLICIT item in W10-2's per-batch gate** — it is in neither typecheck (`tsconfig.typecheck.json:40`) nor jest (`jest.config.mjs:47`) nor CI, so its breakage is invisible to every gate the deletion walk currently runs  ⚠⚠ **PARTIALLY DONE 2026-11-28 — and the row UNDERSTATES the problem: the tier was not merely oracle-dependent, it was NOT RUNNING, while reporting green.** ✔ MEASURED: `npm run test:webgpu` invoked bare `node`, which has NO WebGPU adapter, so **8 of its 13 scripts printed `SKIP: no WebGPU adapter` and the `&&` chain still EXITED 0** — on a machine with two RTX 2080 Tis.  **SIX parity scripts ran in NEITHER working configuration** (in `test:webgpu` where they skipped, absent from `scripts/test-gpu.sh` which supplies the adapter), and **2 of the 5 native `wgpu_*_parity` test files were listed nowhere at all**.  ⛔⛔ **One of the six was FAILING:** `run-dynfield-parity` gave `max |diff| 37.88` against its `1e-3` tolerance with `gpu=0.000000` on all 120 trials, because the dynfield field-pruning pipeline binds **14 storage buffers** and `requestDevice` passed `requiredFeatures` but NO `requiredLimits` — WebGPU's default cap is 8, so the pipeline never validated on ANY adapter this host has created.  ✔ FIXED (`ts/webgpu/host.ts` now requests `maxStorageBuffersPerShaderStage` from `adapter.limits`, never a hardcoded value — asking for more than advertised makes `requestDevice` REJECT): it now passes at **3.7e-6**.  ⚠ And the combined `cargo test --test A --test B --test C` ABORTED at the first non-zero exit, which `wgpu_felsenstein_parity`/`wgpu_mixdom_parity` produce by SIGSEGV-ing in Dawn teardown AFTER passing — so later binaries never ran while the summary said PASS (measured `(1 tests)` where ten were intended); now one binary per invocation, judged by `test result: ok`.  **Tier went 15 → 21 checks, 12 wgpu tests across 5 binaries, 0 skipped.**  ⇒ `test:webgpu` now POINTS AT the real runner; `ts/webgpu` is in typecheck (it was in NO gate — not typecheck, not jest, not CI — and carried **4 real type errors, every one a `RandomNumberGenerator` passed where the BRANDED `ForkedRng` is required**, i.e. a shared master stream handed to an awaited consumer: exactly the hazard that brand exists to make a compile error); and `ts/__tests__/webgpu-runner-census.test.ts` (7 tier-1 tests) is the RECURRENCE guard. ⬜ **STILL OPEN — the row's actual subject:** 18 of 21 scripts still take their oracle from the TS kernel, and the ~19 hardcoded `1e-3`/`1e-4` tolerances are still CHOSEN, not `Bound::Derived`. |

⛔ **W2-7 MUST NOT be converted before its golden cells are minted.** ⚠ **CORRECTION to R5**, which says of
its 21 suites "Their ORACLE is Rust; only the HOST is jest" — **false for all three two-hop suites**
(measured, §1.2's trio note), most starkly `native-cli-parity`, which imports ~20 TS modules to CONSTRUCT
the engine config (`parseTreeAndMSA`, `mixtureParamsFromRateMatrix`, `gtrParamsFromRateMatrix`,
`loadMixDomD3f1`, `betaLadder`, `defaultOmegaGrid`, `nucFreqsFromCodonEqm`, `foregroundBranchSet`,
`parsePartition`, `resolveClades`, `buildClusterContext`, `blockyRateMatrixFromJSON`, …) — i.e. it
re-derives in TypeScript what `commands/mcmc.rs` derives in Rust. It answers TWO questions that split
cleanly: (1) *does the native build the right config?* → a frozen `mcmc` cell at those argv, TS-certified
while TS exists; (2) *does the engine agree across targets?* → W2-2. A plain "port the driver to cargo"
would **silently drop (1)** for every argv combination this suite covers and no other does.

★ **detgemm-fingerprint-parity has NO TS oracle at all** — five hardcoded decimal strings, identical to the
native cargo test `detgemm::detgemm_fingerprint_matches_validated_wasm`; TypeScript supplies only a host that
can EXECUTE wasm. Same for `matexp.rs::diag_133_expat_fingerprint`, whose pinned bitsum `2231312022653300164`
was deliberately "READ OFF THE WASM SIDE" per its own comment. ⚠ **So a cargo test is only HALF the
assertion**: it catches a NATIVE change and is blind to a WASM-ONLY one (wasm-pack / LLVM / `wide`-on-wasm32).
A wasm-executing reader is irreducibly required and cannot be replaced by a source scan — #134's own title
records that "a code-read audit missed it".

**Scope limit, stated loudly.** W2-2 is an **AUDIT-TIER-ONLY** oracle. The native CLI default is Throughput,
whose reassociated `dot_fast_reassoc` is gated on `!is_audit()` at RUNTIME, and the project's position is
that Throughput is deliberately not cross-tier bit-identical. So native == wasm covers Audit; Throughput and
GPU-f32 are W5's job. That division is the honest statement, not a gap.

★ **DECIDED — T-20 #13 (D-K, owner 2026-11-22): "in-process `golden_io.rs`."** The `__parse-*` debug trio
on the `__parse-options` precedent is rejected. ⛔ One obligation the choice does NOT remove: a new family
needs a `golden_<family>.rs` or `every_golden_family_has_a_cargo_gate_file` fails — so `golden_io.rs` must
land with its `INDEX.json` family row in the SAME commit (§4.1).

---

### W3 — FREEZE: build out the frozen cells

**Goal.** Every differential assertion that must survive TS deletion exists as a frozen, provenanced,
non-vacuously-gated cell — or is written down as dropped.

**Why it blocks.** D4 and D6. Nothing can be deleted until its assertion has a successor.

#### W3.A — the `mcmc`/`cli` cell build-out (the 59 TS-dependent suites, 9 already frozen ⇒ ~50 to go)

⚠ **CORRECTION: R1's by-name enumeration is incomplete by four, R5 mis-files four more, and the
resulting total is 59/14 — re-derive it, never quote it** (§1.2 carries the command).
R1's "48 TS-oracle" + R5's "21 Rust-oracle" = 69 against **73** on disk. The four never folded in — all
native-vs-TS differential, so all R1-class — are `native-cli-tranche0-guards` (53 tests),
`native-cli-zero-move-weight` (9), `native-cli-invariable-zero-generator` (15),
`native-cli-mixdom-exch-parity` (7).
Separately, **four R5 entries have an in-process TS LIBRARY oracle** and belong in the freeze, not the
rehome: `options-spec` (`parseOptions`), `build-manifest` (`buildRunManifest` **and** `allPlugins`),
`loadmodel` (`loadModel` + `DenseRateMatrix`, asserted `native-cli-loadmodel.test.ts:62-69`),
`ordered-edges` (`parseNewick`'s Set order). **MEASURED true totals: 59 TS-dependent / 14 TS-free**
(not the "54/19" an earlier draft of this plan carried — the four extra are the two-hop trio plus
`invariable-zero-generator`). The old plan also files `build-manifest`/`options-spec` in BOTH R5
(`:1044`, "do not mint goldens for them") and R1e batches 2/3 (`:967`, `:969`) — a self-contradiction.

⚠ **CORRECTION: two R1a entries have no TS oracle and should be REHOMED, not frozen** —
`faithfulness-nits` and `profile-mixture-siblings`. ⛔ **`latent-state-refusals` is the EXCEPTION and
stays a CELL**, per §1.2's rule: it is a stderr-message pin against the native binary only, and a
REFUSAL assertion is native-only by construction, so the right shape is a cell with native-only layers
(which is also what W1-1's `NATIVE_ONLY_LAYERS` mint policy requires). An earlier draft listed it as a
rehome AND as the demo cell of the first increment; the cell reading is the correct one.

| # | Increment | Size | Gate | Done when |
|---|---|---|---|---|
| W3.A-1 | **the zero-harness-cost pair** — `treeless-bionj` (stable `out.sto`/`trace.tsv`/`trajectory-hash`/`move-stats.tsv`, and its digest IS ExecMode-sensitive `89abb88f…→03edf707…` so it keeps the control honest) and `rate4site` (an `mcmc` invocation with 3 `{{out}}`-derived sidecars) | S | existing `require` works for both | ★ the cheapest cells left; do them first to shake out W1 |
| W3.A-2 | **cheap folded/owner `mcmc` cells**: the rest of `default-weights-parity`, `cmixture-moves`, `cmixture-class-weight-seed`, `mutsel-topology`, `raser-topology`, `raser-persite`, `raser-bmtr`, `cat-profile-informed`, `summed-out`, `electric-monk-mixture`, `indel-kappa-max`, `modelless-alphabet`, `model-frontdoor`, `suppress-degree2`, `multifurcation`, `owner-caps`, `combination-matrix`, `final-target`, `zero-move-weight`, `invariable-zero-generator`, `mixdom-exch-parity`, `tranche0-guards` | L | per-cell `require` + the ExecMode control (non-vacuous here, unlike the `cli` family) | `tkfdp` goes in an `#[ignore]` tranche (~1 s/iteration at C=10; 15–60 s on heavier fixtures) |
| W3.A-3 | **Mode-2 / dated cells**: `mode2-dated-parity`, `dated-bl-derive`, `timevalid-slide`, `constraint`, `calibrate-correction` | M | — | — |
| W3.A-4 | **runner / stopping / tuning cells**: `adapt-weights`, `auto-burn-in`, `auto-imply`, `target-ess`, `tuning-flags`, `move-weights`, `weights-file`, `samples`, `trajectory-hash` | M | — | — |
| W3.A-5 | **multi-chain cells**: `replica`, `replica-folded` (cold rung only) | S | — | `--rung-concurrency>1`, `--families`, `--chains`, `--asdsf` are UNPORTED ⇒ nothing to freeze (W6) |
| W3.A-6 | **remaining non-`mcmc` subcommand cells**: `calibrate-weights`, `import-sidecars`, `build-manifest`, `options-spec`, `import-manifest`, `validate-composition`, `posterior-predictive` (★ its PARITY half was probed deterministic + ExecMode-insensitive but the old survey gave it no row — name its shape here) | M | — | blocked variously by W1-1/-4/-5/-6 |
| W3.A-7 | **the refusal halves of 51 of 73 suites** become cells, as DATA | M | per cell: a positive needle naming the guard, the mandatory ABSENT `panicked at`, the exit code | ⚠ `native-cli-flag-surface`'s COMPLETE-SURFACE test is special: its oracle is the TS `OPTION_SPECS`, which **W8 reverses to Rust-owned**, after which it becomes a pure cargo census with no TS at all. **Schedule it after W8** |
| W3.A-8 | ★ **`CellSpec.steps: Vec<Invocation>` — make a TWO-INVOCATION question expressible** (H-D's real answer, not a deferral). One shared per-run working dir; each `Invocation` carries its own argv + `expect_exit`; layers are tagged by step (`step1:out.sto`, `step2:trace.tsv`) so a `--checkpoint`-then-`--resume` cell freezes BOTH legs and the harness can compare them to each other | M | a cell whose step 2 resumes step 1's checkpoint fails if either leg's bytes move, AND fails if the two legs' `out.sto` stop agreeing | ⛔ **this is what "freeze leg 1" alone cannot buy.** Leg 1 is a single straight run: it asserts nothing whatever about resume. The old plan pushed the two-invocation shape onto the R9 refuse-list as "an EXPRESSIBILITY problem"; expressibility is a harness feature, so it belongs here |
| W3.A-9 | **a cargo resume-CONTINUITY gate over the 11 shipped families** — `straight-N == N/2 + resume-N/2`, byte-for-byte, driving the native binary (⚠ zero-hop, and say so in the header per T-14) | M | each family's two legs byte-identical; the gate FAILS if a family stops being resumable | ★ this is the contract the 10-file `resume*` jest family asserts today. It is zero-hop THERE too, so rehoming loses no cross-tier power — but it must be WRITTEN DOWN, not assumed to follow from a leg-1 freeze |
| W3.A-10 | **the cross-tier-resume transitivity argument, in writing** | XS | — | `native-resume == native-straight` (W3.A-9) ∧ `native-straight == TS-straight` (the frozen leg-1 cell, TS-certified while TS exists) ∧ `TS-straight == TS-resume` (asserted TODAY by `native-cli-resume-cross-tier`'s legs 3/4, which must therefore be MEASURED AND RECORDED before deletion) ⇒ `native-resume == TS-resume`. ⛔ Legs 3/4 assert a TS BEHAVIOUR and are **never mintable** (§4.5) — so the transitivity chain's middle link must be captured as a recorded measurement, not a cell |

#### W3.B — `engine-logsub-parity` (**263 blocks / 1019 jest cases / 1801 `expect(`** — the hardest)

Not a CLI freeze: per-case SCALAR assertions (maxHRΔ, logSub/logIndel/logHR, final params/BL/MSA
bit-identity) against TS library functions. Freeze shape = per-case hex-f64 scalars + final-state digests,
verified by a new `rust/tests/golden_engine.rs` driving the engine IN-PROCESS. ⛔ **MUST be sub-tranched by
section — a single 213-describe freeze commit is unreviewable.**

⛔ **W3.B-0 IS A PREREQUISITE, AND WITHOUT IT W3.B-1 IS XL, NOT L.** The plan had no stated mechanism for
getting each case's QUESTION into Rust, and this family is the programme's bulk. `engine-logsub-parity.test.ts`
is 21,781 lines whose fixtures, params and configs are **CONSTRUCTED IN TYPESCRIPT**; freezing them in-process
in Rust requires every case's `(history_json, q, pi, config_json)` to be EXPORTED. **W2-1's
`--dump-engine-config` does not help** — these cases are not CLI-reachable, they call the wasm engine exports
directly. So:

| # | Increment | Size | Done when |
|---|---|---|---|
| **W3.B-0** | ★ **a TS-side CASE DUMPER.** For every `describe`, write the engine inputs (the four `engine_run_mcmc_native`-shaped arguments, or the per-export argument bundle) **plus the asserted scalars** into `rust/tests/golden/engine/<case>/`, driven off the SAME TS code that builds them today — i.e. generalise W2-1's "the config is readable data" argument from the CLI to the engine exports | M | every one of the 263 blocks emits a case directory; a block that cannot be dumped is named, not skipped. ⛔ **This is the increment that makes W3.B-1..5 MECHANICAL instead of a hand transcription** |

Sections, by name: **P2** (122 — the core move family: alignBranch/alignNode/alignSubtree, pruneGraft,
reattachMtm incl. D3 likelihood-attach and D5.1–D5.3, nni/nniAlign, +I/+Γ, GTR block-Gibbs, mixture ×
align/topology, BMTR); **§18.1** GY94; **§27**; **§29** (25, Mode-2 Inc 2–19); **§N7** (21) + the 13
**§N7-Mode2-{Yule,crBD,FBD,BDSKY,BDSIR,PhyDyn,SEIR,EpiInf,growth-exp,growth-logistic,BDMM,MASCO,derive}**;
**§A0** (MixDom, MixFrag fixed + sampled, SiteNu); **§A2** (CAT alignBranch/-NS, MixDom-NS,
Ancestral-OnHP, branch-site); **§A5** (trait-CTMC a–d); **§A7**; **§X1–§X5b**; **§87, §88, §89A/B/C,
§90A/D**; **C2a**; **§I1-runner-R1–R8**; **§BMTR**; and the **`P2 (+I) BLINDNESS REPAIR`** describe (7).

★ **CELL GRANULARITY for this family: one cell per `it`/`test` BLOCK, not per `describe` and not per
assertion.** A block is the unit that holds one `(fixture, flags, move set)` question and emits one set
of per-case scalars; an assertion is a FIELD of that cell (maxHRΔ, logSub, logIndel, final-params
digest), and a `describe` groups a family. So the family's target is **263 cells carrying ~1019 frozen
fields**, and each sub-tranche below is sized in BLOCKS so its commit is reviewable.

| # | Increment | Blocks | Size | Done when |
|---|---|---|---|---|
| W3.B-1 | `golden_engine.rs` + the P2 core-move sub-tranche | ~122 | **L with W3.B-0, XL without it** | frozen; the section's jest half still green (ADDITIVE) |
| W3.B-2 | §18.1 + §27 + §A0 + §A7 | ~40 | M | — |
| W3.B-3 | §29 + §N7 + the 13 Mode-2 tree-prior sections | ~59 (25 + 21 + 13) | L | — |
| W3.B-4 | §A2 + §A5 + §X1–X5b | ~25 | M | — |
| W3.B-5 | §87/§88/§89/§90 + C2a + §I1-runner + §BMTR + the `+I` repair (7) | ~17 | M | — |

⚠ The per-tranche block counts above are **derived from the section labels**, so the first increment
must re-derive them with `grep -cE "^\s*(it|test)\("` restricted to each `describe` and record the
actual split. They must sum to 263; if they do not, a section is missing from the roster.

★ **W3.B is where W4's absolute probes do real work.** For ~5 of the 7 numeric R3 suites, the kernel-oracle
probe and the engine-logsub freeze are the SAME work item: the probe gives the value an independent
authority; the freeze gives it stability.

#### W3.C — re-provenance the 33 ungoverned cargo fixtures (old R4)

★ **DECIDED (D-E, owner 2026-11-22): UPGRADE. W3.C-1 is the plan; W3.C-2 (declare legacy) is REJECTED.**
These are the cells most at risk of R-A — a TS dump with no recorded gate, no recorded toolchain, a chosen
tolerance — and the decision takes the right answer at its real price (~L, not the ~S of a declaration).
⛔ **The existing constraint is UNCHANGED and is the load-bearing half of the decision: the upgrade
RE-PROVENANCES THE EXISTING BYTES and does NOT regenerate them.** Re-generating a frozen value from the
engine it certifies is exactly what the `EngineInaccurate` / `FIXTURE STALE` discipline forbids (§4, T-2),
so "upgrade" means *attach a `Derivation` and a `Bound` to the bytes already on disk*, and the gate below
asserts the 33 artifact bodies are BYTE-UNCHANGED by the work.

| # | Increment | Size | Done when |
|---|---|---|---|
| W3.C-1 | ★ **CHOSEN (D-E).** Bring `rust/tests/fixtures/*.json` (33) under `Derivation` + `Bound{Exact\|Derived}`, fold into `INDEX.json`, replace `ATOL=1e-9`/`1e-12` with hex-exact or a DERIVED bound; also `rust/src/testdata/i5_{sequence,iupac}_fixture.json` and `rust/tests/data/o3c-prefill/{config,history,pi,q}.json`. ⛔ **The upgrade RE-PROVENANCES THE EXISTING BYTES — it does NOT re-generate them.** Record the TS generator's sha retroactively (`ts/experiments/rust-port/gen-{,fsa-}fixtures.ts`) or declare it unrecoverable; re-generating a frozen value from the engine it certifies is exactly what the `EngineInaccurate` / `FIXTURE STALE` discipline forbids (§4, T-2). ⇒ **W5-1's `evolmoves simulate` is the provenanced generator for NEW fixtures ONLY** | L | no chosen tolerance survives; every cell has a generator sha; the 33 artifact bodies are BYTE-UNCHANGED by the upgrade |
| W3.C-2 | ⛔ **REJECTED (D-E).** Would have declared them legacy BY NAME with a written reason, in one place, gating that the list cannot grow. Kept as a row so the reasoning survives: it is the ~S option, and it buys honesty without buying trust — the `ATOL = 1e-9` comparisons would have stayed, on quantities this repo pins at `toBe(0)` elsewhere | — | n/a |

★ **DECIDED — T-20 #6 (D-E): UPGRADE (W3.C-1, ~L).** The kept-but-rejected W3.C-2 row records what was
traded away. ⚠ **One sub-item the decision makes mandatory rather than optional:** the retroactive
generator sha for `ts/experiments/rust-port/gen-{,fsa-}fixtures.ts` must either be RECORDED or declared
UNRECOVERABLE IN WRITING per cell — "upgrade" cannot leave a `Derivation` with an empty provenance field,
because `trust` is DERIVED and a cell with no earning evidence would silently take the weakest level while
LOOKING governed. And ⚠ the generators live under `ts/experiments/`, inside the Phase-4 deletion target
(⇒ W8-8's relocation obligation applies to them too).

---

### W4 — ABSOLUTE: the mpmath kernel oracle

**Goal.** Grow the one tier that can see a defect the TS and Rust tiers SHARE.

**Why it unblocks.** Differential gates are blind to a shared defect *by construction*, because TS reaches
the engine over wasm — three such defects shipped under a green suite (#189's `exp(Q·t)` at `8.4e13` ⇒
`logL = +4817` at exit 0; #191's A=61 eigensolve; the `+I` zero-generator's `−1.11e-16` log diagonal). A
`mcmc` golden cannot see them either: it freezes whatever the engine said. So W4 is the only instrument
that makes W3's freezes trustworthy rather than merely stable.

★ **RE-RANKED BY OWNER DECISION (2026-11-21): W4 is LOAD-BEARING, not a nice-to-have.** The decision makes
**Rust the executable spec** (§5.5) with the mpmath oracle as the third corner of the triangle
*LaTeX = definitive spec · Rust = executable spec · mpmath = the tier that keeps Rust honest*. Today a
kernel defect that TS and Rust SHARE is visible to W4 and to nothing else; **after retirement there is no
second implementation at all**, so W4 is not merely the *best* instrument for that class — it is the *only*
one. Consequences for ordering: W4-8 (the three free invariants) and W4-1/-2/-3 move into **Phase A**;
the domain-edge cells (task **#197**) and the probe WIDENING (W4-7) are re-ranked from "interleaved with
Phase C as capacity allows" to **required before Phase E**, because every cell W3 freezes without an
absolute cross-check is a value whose correctness rests on an implementation that no longer has a peer.

**Coverage today (after W4-1/-2/-3, 2026-11-25):** **30 cells** over 5 probes — `reversible-expm` **16**,
`reversible-log-expm` 1, `rate-matrix` **5**, `gamma-rates` 6, `tkf91-joint-log` 2.  ⚠ The `t` edges are no
longer one-sided: `t ∈ {1e-17, 1e-9, 1e-5, 0.3, 0.37, 1, 10, 100}`.

⚠ **CORRECTION to task #197's framing.** It says "every current cell sits at an ordinary parameter value".
In fact `t=1e-9`, `π_min=3.3e-61` and `α=0.05` are genuine edges. The accurate statement is that **the edges
are ONE-SIDED**.

| # | Increment | Size | Gap it closes | Done when |
|---|---|---|---|---|
| W4-1 ✔ **DONE** | ★ **an expm cell at `t ≈ 1e-17` on LG08** | XS | nothing below `t=1e-9` exists, although #190 MEASURED the pre-fix eigensolve **2.1e+05** relative error at `t=1e-17` on LG08 | the regime that motivated the shipped identity-explicit `expm1` fix finally has a cell  ✔ **DONE 2026-11-25.**  ★ It landed on a KNOWN, deliberately-unfixed defect, from outside: the true `P` is `I` to 60 digits and the engine's worst entry is **exactly 2⁻⁵³ at `P[9][9]`** — one of the three LG08 states the `+I` zero-generator finding names as having a lossy `√π` round-trip.  An instrument sharing no code with either tier reproduces that signature at a branch length no cell reached.  Passes at 0.050 of bound (an observation, not a declared defect), and is now what makes the named-not-fixed round-trip repair VISIBLE when someone takes it. |
| W4-2 ✔ **DONE** | **expm cells at `t > 1`** | XS | every one of the 13 expm/log-expm cells is `t ≤ 1` (`t ∈ {1e-9, 1e-5, 0.3, 1.0, 0.37}`) — long branches are wholly unprobed | —  ✔ **DONE 2026-11-25** (`expm-lg08-t10`, `expm-lg08-t100`, `expm-gtr-dna4-t10`).  ★ MEASURED, and it confirms the stage-1 claim at the end where it was never checked: the engine's ABSOLUTE error is essentially CONSTANT — 2.665e-15 / 2.588e-15 / 2.668e-15 at t = 1 / 10 / 100, **the same entry `P[12][12]` each time** — while the derived bound grows LINEARLY in `t`, so the fraction falls 0.184 → 0.021 → 0.002.  That is the identity-explicit form's *"error becomes t-INDEPENDENT"* property, two decades of `t` from where it was first measured. |
| W4-3 ✔ **DONE** | **`rate-matrix` `gtr` + `zero` generators** | XS | the probe that BISECTS the expm pipeline exists only for lg08/ecm61/cat189 — it is missing its two simplest, exactly-known generators. A `zero` cell is `Exact` with no tolerance at all | cheapest gap in the programme  ✔ **DONE 2026-11-25.**  `rate-matrix-zero` is the family's only `rate-matrix` cell with an `Exact` bound — **420 entries, `allowed 0.000e0`, worst 0.000** — a true base case: if it fails the defect is in the construction PLUMBING, not arithmetic.  `rate-matrix-gtr-dna4` (0.185 of bound) is the generator the five `expm-gtr-dna4-*` cells exponentiate, so a DNA failure is now localisable to the generator or the exponential. |
| W4-4 | **`gamma-rates` at k ∈ {2,3,8,16} and α > 2** | XS | only k ∈ {1,4} and α ≤ 2; α is sampled by a log-RW `alphaSlide` ⇒ unbounded above | ★ **a REGRESSION-GUARD cell for a SHIPPED fix** (#194's relative stop condition, `numerics/gamma.rs:90`), not a live defect — which is a STRONGER reason for the cell than "close a defect", because the fix currently has one cargo test (`:179`) and no absolute cell at a NEW α |
| W4-5 | **`tkf91-joint-log` at more rate pairs, incl. the `λt > 709` edge** | S | frozen at ONE pair (λ=0.01, μ=0.011) × t ∈ {0.35, 1.0}; **#196** found `log γ = +∞` at `λt > 709` in BOTH tiers | ★ same: **#193/#196 are SHIPPED** (`kernels/tkf92.rs:112`, `:209-214`, pinned at `:471`), so this cell ADDS absolute coverage at the overflow edge the rewrite introduced-and-fixed. ⛔ Do not re-read it as re-opening the defect |
| W4-6 | ⛔ **DECLINED (D-J, owner 2026-11-22): "not worth 330kb."** The A=61 ECM second-`t` cell is NOT added | — | — | ⚠ **Keep the measured note so the decline is not read as "ECM is covered": the ONE existing ecm61 cell (`t = 0.3`) is the DECLARED-RED one** — #191, `\|Δ\| = 1.198e-11` at `P[15][36]`, **425.246× over bound**. So A=61 expm has exactly one absolute cell and that cell is a declared defect. The `t = 1.0` point remains reachable ad hoc via `--only ecm61` without freezing 3721 entries × three representations (~330 KB); and the row that DOES grow A=61 coverage cheaply is `rate-matrix` ecm61, which is already frozen and GREEN at 0.014 of bound |
| W4-7 | **the 7 new probes** (= W2-3): `expm-pade`, `holmes-rubin-estep`, `pair-column`, `felsenstein-updown`, `smide-forward`, `gap-prob`, `tkf92-triad` | L | ★ whole kernel surfaces have NO absolute probe: the Felsenstein column peel, SMIDE Forward, Triad Forward, `logGapProb`/2F1, the Holmes-Rubin E-step, the RK4 tree-prior ODEs, Padé expm, block-Gibbs, MEA, `det_log_sum_exp` | sub-batch by probe |
| W4-8 | ★ **three nearly-free INVARIANTS the existing `check_invariant` registry can carry with NO mpmath** | S | `updown`: inside × outside = the column probability at every node. The H-R expected-count matrix has row/column conservation identities. `pair-column` reduces to the single-sequence column probability when one sequence is empty | **land these FIRST** — they would have caught the #189 class  ⛔ **PLAN CORRECTION (2026-11-24): W4-8 CANNOT precede W4-7, so it is OUT of Phase A.**  All three named invariants attach to probes that DO NOT EXIST — `updown` is `felsenstein-updown`, the conservation identities are `holmes-rubin-estep`, the reduction is `pair-column`, and all three are **W4-7** (L).  ✔ MEASURED: the five probes that exist today are `reversible-expm` (12 cells), `reversible-log-expm` (1), `rate-matrix` (3), `gamma-rates` (6), `tkf91-joint-log` (2).  ⚠ And the obvious substitute is not free either: `detailed-balance` cannot be reused on an `expm` cell, because `check_invariant` reads π out of the FROZEN value (`truth.len() >= sq + n`) and only the `rate-matrix` probe appends it — reusing it would change what the probe freezes and force a re-mint of all 12 expm cells.  ⇒ W4-8 moves to sit WITH W4-7, and Phase A's W4 slice is W4-1/-2/-3. |

**W4-7 sub-batch order, cheapest first:** `expm-pade` (TS and Rust are authored to the same op order so it
should be bit-exact — a 1-cell smoke batch proving the probe shape), `gap-prob` (2F1; an independent DP
reference already exists in `ts/__tests__/gap-prob-underflow.test.ts` to transcribe), `tkf92-triad`,
`smide-forward`, `felsenstein-updown`, `pair-column`, `holmes-rubin-estep` (hardest: an E-step is a matrix
of expected counts, so its oracle is a Van Loan integral in mpmath).

⛔ **Carry the family's existing discipline forward verbatim — all four parts.** (1) `Bound` is a two-variant
closed enum: `Exact{why}` carries **NO NUMBER**, `Derived{formula}` is a TAG into `bound_allowed` so the
fixture holds only oracle-supplied INPUTS and every coefficient lives in Rust next to the test; EVERY entry
is compared — no threshold, no subsetting, **no relative-to-row-max** (the `rel_big` trap, T-12); `trust` is
DERIVED, never declared; `WriteMode::Regen` is REFUSED outright. (2) **`EngineInaccurate` stays a SEPARATE
verdict from `EngineChanged`**, because the correct responses are opposite: CHANGED ⇒ investigate then revert
or `regen --reason`; INACCURATE ⇒ **never regen**, fix the engine or widen the bound WITH A NEW DERIVATION
(itself a question change ⇒ FIXTURE STALE next run). (3) **The provenance rule cannot be copied from `mcmc`**:
a high-precision cell CREATES evidence no gate had, so naming a gate as its authority would be a lie — the
substitute is a mandatory `Derivation` (committed generator with its **sha256 recomputed IN RUST at mint AND
at load**; `method`+`dps`; `dps_hi` + a REQUIRED-EMPTY `dps_hi_disagreements`; MANDATORY `cross_checks[]` each
with a required-empty disagreement list and ≥1 at full digits; `bound_argument`; `invariants` asserted with
**neither the engine nor the oracle**). (4) **THE HONEST LIMIT:** for an `mcmc` cell the mint re-check is a
FULL re-verification; here it is a set of NECESSARY CONDITIONS, because Rust cannot re-derive a 60-digit
reference — which is exactly why the second, algorithmically different route is MANDATORY.

---

### W5 — STAT: a Rust-native DB/SBC/flux tier (old T4.1 / task #47)

**Goal.** The only instrument that can refute the sampler's stationary law survives TS deletion.

**Why it blocks.** `_stat_` / `_ultrastat_` is 114 files / ~165 blocks and **59 of them import `../mcmc` or
`../mcmc-runner` directly**. Per `[[reason-dont-experiment-for-db]]` these REFUTE rather than prove — but
deleting them removes the only refutation instrument the project has.

### ★ OWNER DECISION (2026-11-22) — D-A: ALL 114 GET A RUST HOME. W5 IS NO LONGER A TRIAGE EXERCISE.

> *"I'd say all of them. Rust should generally be faster than TypeScript, and never slower (if it is then
> something's wrong), so we should be able to replicate any statistical tests we did in TS."*

⇒ **T-20 #2 is answered and W5-5's scope is FIXED at 114. Nothing is written off.** The three options the
plan offered — (a) port all, (b) port a named subset and drop the rest with reasons, (c) keep `_stat_` as
the one TS exemption — resolve to **(a)**; (b) and (c) are rejected, and (c) additionally contradicted D1.
⇒ the "which of the 114 are load-bearing?" question that gated the START of Phase E is retired; what
remains is SEQUENCING, not scope.

★ **RECORD THE PERFORMANCE PREMISE AS A TESTABLE CLAIM, NOT AN ASSUMPTION — this is the decision's own
falsifiable content.** The owner's reasoning rests on *"Rust should generally be faster than TypeScript,
and never slower (if it is then something's wrong)"*. The plan therefore adopts it as an **ASSERTION UNDER
TEST**: ⛔ **if a ported stat suite runs SLOWER in Rust than its TS original, that is a DEFECT TO
INVESTIGATE, not a reason to drop the suite.** Obligations that follow:
- each ported suite records its TS wall-clock and its Rust wall-clock **in the port commit**, so the claim
  accumulates evidence instead of being re-argued per suite;
- a Rust-slower result is written up (which tier, which kernel, what shape) before any scope is touched —
  the repo's own `[[rust-port-asymptotic-check]]` and T-11 history say an allocation- or
  marshalling-shaped regression is the likely cause, and both are fixable;
- ⚠ **the premise does NOT extend to the STATISTICAL cost.** A DB/flux/SBC gate's runtime is dominated by
  the number of MCMC iterations its variance budget requires, which is a property of the QUESTION, not of
  the language. A suite that is 30 minutes in TS because it needs 10⁶ draws stays ~30 minutes' worth of
  draws in Rust divided by the speedup — faster, but not cheap. Size the tier on iterations, not on files.

★ **AND THE CONSEQUENCE FOR THE REFERENCE SIDE, which "all of them" includes.** ✔ **35–46 of the 114 carry
a TS-side REFERENCE COMPUTATION** — an exact grid enumeration, a self-normalised importance sampler, a
numerical quadrature, or a bilinear interpolant — and those references are *the oracle*, not the driver.
Porting the driver alone would leave a Rust chain compared against a TypeScript truth, i.e. the TS
dependency intact at the only point that matters. **Derive the list, never quote it:**
```
grep -lE 'importance|logSumExp.*grid|enumerat|exact grid|gridPosterior|quadrature|interpolant' \
     ts/__tests__/_stat_*.test.ts ts/__tests__/_ultrastat_*.test.ts | wc -l    # ⇒ 35
grep -lE 'importance|enumerat|quadrature|interpolant|grid' \
     ts/__tests__/_stat_*.test.ts ts/__tests__/_ultrastat_*.test.ts | wc -l    # ⇒ 46 (wider needle)
```
The two needle sets differ by 11 and both are defensible, so the figure is a RANGE with its commands. ★ The
useful sub-observation: these references are mostly SMALL, SELF-CONTAINED numerical code (a grid sum, an IS
estimator) with no kernel dependency — the easiest part of W5 to port and the part that cannot be skipped.
⚠ And some already have a Rust-side peer worth reusing rather than re-porting: the `kernel` family's
mpmath generators (`scripts/golden/reference/kernel_oracles.py`) are the precedent for a
GENERATION-TIME-ONLY reference living inside the trust machinery.

⚠ **CORRECTION: T4.1's one "already shipped" instrument is TS-kernel-hosted.** The old plan calls the
`--sample-histories` flux re-proof "the O0d-3 shape, already shipped" (`:604`) as if TS-independent. It is
not: `ts/__tests__/_stat_db_engine_reattach.test.ts:31-38` imports `../sequence`, `../history` (`History`,
`BuildMSA`, `parseStockholm`), `../tree` (`parseBranch`) and `../../experiments/oracle/boss-dp`
(`multiLeafMatchKey`). The native binary supplies the TRAJECTORY; **TypeScript supplies the state LUMPING**.
So T4.1's shipped instrument dies with TS unless the lumping is ported.

| # | Increment | Size | Gate | Done when |
|---|---|---|---|---|
| W5-1 ✔ **DONE 2026-11-27** | **`evolmoves simulate`** — a native subcommand writing a forward-simulated TKF92 history to Stockholm (`-m`/`--alphabet`, `--newick`, `-s`, `--max-seq-length`, `-o`). A thin wrapper over the EXISTING `simulate_history_capped` (`simulator.rs:383`, MT19937-seeded) plus the `ordered_edges` construction `calibrate_weights.rs:148` already performs | S | ✔ **SHIPPED** — `commands/simulate.rs` + `rust/tests/simulate_cli.rs` (5 tests, cargo 384 → **389**). The plan's gate holds (same seed byte-identical, different seeds differ, with a non-vacuity floor on the row count so an empty Stockholm cannot satisfy both).  ⛔ **It is a native-only ADDITION, not a port** — the TS CLI has no `simulate` (only `calibrate-weights --simulate`, which never writes its fixtures out) — so there is no cross-tier oracle and self-consistency IS the contract; said out loud because every sibling subcommand here is a port.  ★ Provenance travels WITH the fixture (`#=GF sim.seed/lambda/mu/r/newick`), because a generated file whose seed lives only in a shell history is as unprovenanced as the committed blobs this replaces.  ⚠ **TWO MEASURED BEHAVIOURS PINNED BECAUSE BOTH MISLEAD.** (1) `--max-seq-length` is a REJECTION SAMPLER over the whole history, not a truncation: uncapped protein leaves run ~23 residues and a cap of **12 yields length 2** — a fixture generated on the natural reading would be silently degenerate.  (2) Exhausting the 1000-redraw budget **PANICKED** — ✔ measured reachable with a high-indel model (λ=0.9, μ=0.95) on long branches at cap 1, **exit 101** with `panicked at src/analysis/simulator.rs` and a backtrace note.  Now a named refusal (exit 1) via `catch_unwind` — keeping the rejection logic single-sourced in the library and changing only how its failure is PRESENTED — ⚠ with the default panic hook SILENCED around it, because catching the unwind alone still leaves a `panicked at` line that a reader or a grep diagnoses as a crash (proven to bite). | ★ pays three ways: it generates W5-3's fixture, it gives `engine-simulator-parity` a surface, and it is the deterministic in-repo provenanced GENERATOR that W3.C's 33 fixtures lack |
| W5-2 ✔ **DONE 2026-11-28** | **port the state LUMPING** into Rust so the flux harness has no TS leg | M | ✔ **SHIPPED** — `rust/src/analysis/state_lumping.rs` (`topology_key` / `alignment_key` / `state_key` + 3 gates; cargo 392 → **396**).  ★ **The Rust port reproduced the TypeScript keys EXACTLY on the first run**, whole-string, on `test.stk` — which is the cross-tier verification this row wanted, taken while TS still exists.  ⛔ Chose the LIBRARY form over the row's "or expose it as a native subcommand/flag" alternative: the consumers are W5-5's Rust-side ports, so a CLI surface would be a hop in the wrong direction (the point is to REMOVE a TS leg, not to give TS a way to call Rust). ⚠ **A faithfulness subtlety that is load-bearing above 9 nodes:** the reference sorts STRINGIFIED node ids (JS default), so the order is LEXICOGRAPHIC — `10` before `3`.  Sorting numerically "looks more correct" and would silently re-lump every state on any tree with ≥10 nodes.  ⛔ **And the whole-key pin CANNOT see that** — ✔ measured: switching to a numeric sort leaves it GREEN, because `test.stk` has only single-digit ids where the two orders coincide.  Only the dedicated assertion catches it (the same fixture-cannot-express-the-defect shape as O5's symmetric `[0,0]` cases).  ⚠ Non-vacuity is asserted too: an empty `alignment_key`, or one containing a size-1 match, means the fixture is not exercising the lumping at all. | ★ the one shipped stat instrument becomes TS-free; W5-6's register names W5-2 in the blockers of **45 of the 114** suites, and ✔ **26 jest suites** import the key machinery today |
| W5-3 ✔ **DONE 2026-11-27** | ★ **the GPU/large-alignment fixture** (old H-C) | S | ✔ **SHIPPED** — three content-addressed files under `rust/tests/golden/inputs/` + `rust/tests/large_fixture.rs` (3 tests, cargo 389 → **392**).  ⛔⛔ **TWO MEASURED PLAN CORRECTIONS, and the first invalidates this row's own premise.  (1) `syfa-0.before.fasta` has 12 SEQUENCES, not 22** — §4.4 promotes it as *"at 22 rows it satisfies BOTH dimensions"*, but ✔ 10 of those rows (`A12`..`A21`) are internal-node rows whose residues are ENTIRELY `*`, with zero amino acids.  The same holds corpus-wide: every `syfa-*` is 22 rows / 12 sequences, every `globins-*` is 18 rows / 10.  ⇒ it clears the GPU dimension (913 cols) but **cannot serve W6.A-16 at all**, whose divergence appears only above `fullThreshold = 16` SEQUENCES — so NO fixture in the repo satisfied both dimensions, and the "promote + sanitise" plan could not have worked. **(2) A history written by THIS PROJECT'S OWN WRITER cannot BE a GPU fixture.**  The offload gate needs an IDENTITY obs table, and `history_to_stockholm` renders every internal node as the `*` placeholder. ✔ MEASURED via W2-1's `--dump-engine-config`: the full simulated history gives `extended_obs: true`; the same file with internal rows removed gives `false`.  ⇒ the fixture is LEAVES-ONLY and the engine builds the internal sequences itself.  **RESOLUTION: GENERATED by `evolmoves simulate` (W5-1), not promoted** — which is W5-1's second of three payoffs, and strictly better provenance than a blob: seed 2026, a 20-leaf balanced tree, under LG08 with `insrate` 0.00996 / `delrate` 0.01 (TKF92 equilibrium ~500), so the fixture can be regenerated FROM ITSELF via its `#=GF sim.*` lines.  **MEASURED properties:** 20 sequences × 542 columns, **528 distinct** columns, 393 gaps, residue set `-acdefghiklmnpqrstvwy` (no `*`, no IUPAC) ⇒ all four offload gates + both dimensions + not-tiled.  A companion UNALIGNED FASTA (same 20 taxa, gaps stripped) serves W6.A-16's treeless requirement, with a gate asserting the two fixtures carry the SAME taxa so the one-fixture-two-dimensions property cannot be silently lost.  ⚠ Cost measured, not feared: 1 iteration is **0.077 s**, so the `#[ignore]`d-tranche budgeting this row anticipated is not needed. | ⚠ The plan's "promote + sanitise `syfa-0`" instruction is SUPERSEDED — it rests on a sequence count that counts placeholder rows. |
| W5-4 | **a `--features cli,gpu` build lane + a GPU-f32 flux re-proof** on the W5-3 fixture | M | MANDATORY non-vacuity: (a) assert the GPU path actually OFFLOADED via a COUNTER, not an inference; (b) assert ≥1 ACCEPT FLIPPED vs the Audit run on the same seed. If either is unmet, report "job 2 has no GPU half" — **not** a GPU null | the only available statement about a tier where byte-freezing cannot apply by construction |
| W5-4b | ★ **a THROUGHPUT-tier flux re-proof** — named separately because **Throughput is the native CLI's DEFAULT** and it had no numbered instrument | S | same two non-vacuity gates in spirit, but ⚠ the accept-flip gate is **NOT guaranteed here**: `[[o0d3-rust-direct-db-reproof]]` MEASURED configs where `--fast` and `--reproducible` give IDENTICAL trajectories, so a cell must either demonstrate a flip on its fixture or declare itself a (useful) DEGENERATE-AGREEMENT cell | ⛔ W2-2 is AUDIT-ONLY by construction (`dot_fast_reassoc` is gated on `!is_audit()` at runtime), and byte-freezing cannot apply to a deliberately non-cross-tier mode ⇒ a DB/flux statement is the only instrument the default tier can have |
| W5-5 | ★ **SCOPE FIXED BY D-A: port ALL 114 `_stat_`/`_ultrastat_` suites**, in batches by move family / model family, **each batch carrying its own TS-side reference** where it has one (35–46 of them do) | **XL — and bigger than the pre-decision XL.** The pre-decision XL assumed a chosen subset; this is the full tier plus its oracles. Treat it as the programme's second-largest item after W12, and sub-tranche it the same way (§3 W12's rule) | per batch: the Rust-direct flux/SBC/DB reproduces the TS gate's VERDICT (not its bytes — a statistical gate's numbers move with the RNG; its verdict must not), the TS and Rust wall-clocks are both recorded, and a Rust-slower cell is FILED, not dropped | ⛔ **No suite is written off.** A suite whose premise is genuinely gone (e.g. it tests a `--sample-dynfield` surface omitted by directive) is a DROPPED-BECAUSE row in the successor register with its reason — which is the ONLY admissible empty cell, and `dynfield-history-wasm-parity`'s precedent (W2's table) is the shape |
| W5-6 | ★ **the per-suite SUCCESSOR REGISTER for the 114**, derived not hand-written: one row per `_stat_`/`_ultrastat_` file naming its Rust home (a cargo test, a `#[ignore]`d heavy lane, or a DROPPED-BECAUSE reason) **plus whether its reference is TS-side** | S | a cargo (or script) census that fails on BOTH a missing row and a STALE one — T-6 applied to this register exactly as W2-6b applies it to the 14-row wasm table | ⛔ **D12 is checked against this register**, so it must exist before Phase E, not after. Write it EARLY (Phase A/B): it is the artifact that turns "all of them" from a directive into a burn-down  ✔ **DONE 2026-11-25** — `ts/stat-successor-register.ts` (114 rows) + `ts/__tests__/stat-successor-register.test.ts` (4 tier-1 census tests).  ★ **The field that does the work is `referenceTier`, not `size`:** a statistical suite is portable only if its REFERENCE is, and that is what differs between suites that otherwise look like siblings — `mathematics` (closed form / exact enumeration / quadrature; Rust can compute it) **40**, `rust-already` (a quantity the engine already produces) **27**, `both` **11**, and `ts-only` (⛔ the reference ITSELF is TypeScript that must be ported first — an independent importance sampler, a TS-side grid, the flux LUMPING, the forward simulator) **36**.  ★★ **TWO HEADLINE FACTS, measured.  (1) `W5-2` — porting the flux-state LUMPING — is the single highest-leverage item in all of W5: it is named in the blockers of 45 of the 114.** Nothing else is close (`W5-1`, the forward simulator for the SBC family, unblocks 9), and **53 suites are portable TODAY with no blocker at all**, which is where the burn-down should start.  **(2) ⛔ NINE of the 114 "statistical gates" ASSERT NOTHING** — only `expect(true).toBe(true)`, or in one case no `expect` at all; they compute a real statistic and `console.log` it.  ⇒ **porting them faithfully would port a NO-OP**, and "port" there means DECIDING a threshold the TypeScript never committed to, which is new work rather than translation.  ⚠ **The count was SEVEN until the census test ran:** the ten survey agents flagged seven, and the census test found two more on its FIRST execution by COUNTING `expect(` per file rather than reading for the pattern — T-6 paying for itself immediately, against this register's own provenance.  The census fails on a MISSING row, a STALE row, a placeholder field and a drifted `ASSERT_NOTHING_TODAY` list, each proven to bite independently (a pure-stale case needs a row added for a non-existent file, since a RENAME trips the missing check first) |

⚠ **CORRECTION to H-C: the ≥500-column fixture EXISTS.** `ts/__tests__/__data__/attach-locus/syfa-0.before.fasta`
is 22 rows × **913 columns** of protein (syfa-5/-10/-15 at 837–866). The work is "promote + sanitise", not
"author". Two real caveats: (a) its residue set is `20 AA + '-' + '*'` and `*` is the wildcard placeholder,
so it exercises the EXTENDED obs-table path that "single-class non-IUPAC" was meant to exclude ⇒ strip or
re-render; (b) it lives under `ts/__tests__/__data__/`, the directory Phase 4 deletes ⇒ content-address into
`rust/tests/golden/inputs/<sha>/` first.

**The fixture must satisfy all four live offload gates simultaneously** (`engine/likelihood.rs:1336-1343`):
≥500 alignment columns after `build_msa` (`GPU_FELS_MIN_COLS = 500`, `likelihood.rs:1305`); SINGLE-CLASS
(no `--gamma`, no `--invariable`, no mixture ⇒ `params.block_size == a`); IDENTITY obs table (no IUPAC/
degenerate, not `--electric-monk` ⇒ `table.offsets.is_empty()`); ≥4 taxa.
★ **AND it must be large in BOTH dimensions (≥500 columns AND ≥17 SEQUENCES) and NOT tiled.** The two-dimension
requirement is so the one fixture also serves **W6.A-16** (FSA pair subsampling, whose divergence appears only
above `fullThreshold = 16`) — ⚠ a "≥700-column 4-TAXON" alternative clears the GPU gates and **cannot serve
W6.A-16 at all**; `syfa-0.before.fasta` (22 × 913, verified) satisfies both. The not-tiled requirement is
enforced in the cell's `require.content`: ≥400 DISTINCT columns and ≥50 gap characters — a tiled 10-column
fixture would clear the 500 gate while making every GPU lane identical, so a per-column indexing bug in the
batched dispatch would be INVISIBLE (T-3's hazard reappearing inside the instrument built to escape it).
⚠ At ~700–900 columns this is no longer a 0.1 s cell ⇒ budget it for an `#[ignore]`d tranche alongside
`--sample-tkfdp`.

★ **ANSWERED — T-20 #2 (D-A, owner 2026-11-22): option (a), port ALL of them.** (b) a named subset and
(c) a `_stat_` TS exemption are both REJECTED. ⛔ **W5 still hard-blocks W10**, but the blocker is now
EXECUTION, not an unanswered scope question: Phase E's entry condition changes from *"T-20 #2 answered"* to
*"the W5-6 successor register has no empty cell"* (§6 Phase E).

---

### W6 — PARITY: the remaining feature gaps and faithfulness repairs

**Goal.** Nothing a user can do today is lost, and nothing is silently mis-scored or silently narrowed.

**Why it blocks W3.** A cell must not freeze a narrowed or mis-scored answer. The faithfulness repairs are
upstream of the freeze for exactly the cells they touch.

#### W6.A — Tranche-0-grade (a silent wrong answer, a crash, or a declaration question)

⚠ **Numbering gap: there is no W6.A-11 or W6.A-12.** Both were the #193/#196 and #194 numerics items;
both are **SHIPPED** and have moved to W6.C with their evidence. The gap is deliberate so a reader who
remembers them does not conclude a row was lost.

⛔ **THE SEQUENCING RULE FOR EVERY NUMERICS-MOVING ITEM, stated once and binding: *no change that moves a
float may land AFTER the freeze of a cell it moves, because its certifying oracle is being deleted.*** The
`mcmc`/`cli`/`engine` families are single-oracle on the TS CLI / TS library, so a post-freeze re-baseline
must happen **while TS still exists** or it cannot be certified at all — it would be a `golden regen` on
engine authority alone, which is T-2's canonisation hazard arriving through the schedule.
⚠ **The old §6 reading lands exactly there**: it put every W6.A item in Phase D "in parallel with C", i.e.
after ~150 `mcmc` + 263 `engine` cells exist. With #193/#196/#194 now SHIPPED (W6.C), the rule binds on
**exactly two surviving items**, and each names the tranche it gates:

| Numerics-moving item | Gates | Must land before |
|---|---|---|
| **W6.A-13** (#198, `log(1−κ)` → a cancellation-free form) | every `--sample-indel` cell — it moves `logIndel` on the indel-sampling path | W3.A-2's `indel-kappa-max` cell, the `resume-cross-tier --sample-indel` two-step cell, and any `engine` block in §A0 / §I1 that samples λ/μ/r |
| **W6.A-9** (T0.1 / #101, the `trait_prior` fold) | CLI-INVISIBLE (`-o` and all 1200 trace rows byte-identical) but it **moves `maxHRΔ`, which is precisely what W3.B freezes** | **W3.B-4** (§A5 trait-CTMC a–d) — and therefore the W3.B-0 dump of those blocks |

⛔ **W6.A-2 must still land BEFORE W3.A-2** — the cell's identity depends on it. ★ But the QUESTION is now
CLOSED (D-L CONFIRMED, owner 2026-11-22: option (ii), *"Yes, (ii) is correct."*): the declaration is NOT
flipped and the SCORING is fixed, so the `--summed-out-msa --gtr` cell is a **parity** cell, not a refusal
cell. The sequencing obligation survives because the fix must land before the freeze. (T-20 tracks it as
**#7**, with its sequencing half folded into that row. ⚠ A superseded draft briefly numbered that half
"#15" — ★ **T-20 #15 is NOT this item**; it is the O4b timing row, now closed by relegation.)

### ★ W6.A-2 — DECIDED AND CONFIRMED: fix the SCORING, do NOT flip the declaration (D-L)

★ **CONFIRMED by the owner, 2026-11-22, verbatim: *"Yes, (ii) is correct."*** ⇒ **OPTION (ii).** ⛔ **Do
NOT add `ownsSubstitution` to the `summed-out` descriptor**: that would make both tiers REFUSE
`--summed-out-msa --gtr`, which is a capability loss decision **D-C** forbids. Instead **FIX THE SCORING**
so the composition AGREES across tiers and STAYS AVAILABLE, and keep the declaration as CLAUDE.md's
Batch-G analysis says it should be. This is no longer an open decision; what remains is execution.

**How the decision was reached** (the owner's first instruction was *"if adding `ownsSubstitution` to the
summed-out mode fixes this problem (which it intuitively seems like it should), then do that"* — the INTENT
was accepted, the MECHANISM was flagged as breaching the owner's own D-C, and the conflict was put back to
the owner, who confirmed (ii)). The evidence below is KEPT, because the mechanism trap is the reason the
naive fix must not be re-attempted; all four facts are citable at HEAD:

1. ✔ **The native binary ALREADY refuses `--summed-out-msa --gtr` by name**, inside the single-array
   claimant refusal block in `rust/src/bin/evolmoves/commands/mcmc.rs` (≈`:2142`), with the reason quoted
   verbatim: *"the summed-out ancestral density reads the FOLDED generator params.sub, and the composition
   is a MEASURED SILENT native-vs-TS divergence (both tiers exit 0, outputs differ at byte 31)"*. So the
   SYMPTOM is already discharged on the native side; the open item was only ever the TS DECLARATION.
2. ✔ **Flipping `ownsSubstitution` makes `checkFactorExclusivity` refuse the composition on the TS side
   TOO.** ✔ `ts/factor-registry.ts`'s `summed-out` descriptor carries `ownsIndel: true`,
   `exclusiveGroup: 'indel-factor'`, `factorComposition: 'override-single-class'` and **no
   `ownsSubstitution`**; adding it enrols the plugin in the substitution-claimant census. ⇒ the flip
   "fixes the problem" by making both tiers agree **TO REFUSE** — i.e. **by REMOVING the composition.**
3. ⛔ **That is a CAPABILITY LOSS, which decision D-C ("No capability losses", D11) forbids.** `--gtr` and
   `--summed-out-msa` compose on the TS tier today; after the flip they compose nowhere.
4. ⚠ **And CLAUDE.md's Batch-G record settles the declaration question THE OPPOSITE WAY** — *"settled the
   opposite way from its framing as drift … The declaration is correct; the missing guard was
   native-side."* Its argument is measurable and it VERIFIES: ✔ `ts/ancestral-target.ts` reads `p.sub` /
   `params.sub` at **seven** sites (`:139`, `:184`, `:185`, `:186`, `:201`, `:214`, `:215`, `:216`), so **a
   FOLDED generator composes by construction**, and TS's override-collision check
   (`validateLikelihoodOverrideOwnership`) operates on the override MAPS, not on the boolean.
   ★ **The sharpest form of the conflict: the native refusal cites "reads the FOLDED generator params.sub"
   as the REASON TO REFUSE, while the Batch-G analysis cites the same fact as the reason it COMPOSES.** One
   fact, two opposite readings, and nothing in the repo adjudicated between them — which is why this needed
   the owner and not an agent. ★ **The owner adjudicated it: Batch-G's reading stands, the refusal's does
   not — the composition is legitimate and the native refusal is the thing to retire.**

**The two options as put to the owner, both sized. ⇒ (ii) CHOSEN.**

| | Option | What it does | Cost | D-C compliant? |
|---|---|---|---|---|
| (i) | ⛔ **REJECTED — flip the declaration** | both tiers refuse `--summed-out-msa --gtr`; the native refusal becomes faithful by construction; `owner_caps_match_plugin_registry`'s `summed_out` exemption is retired | **XS** (one descriptor field + the Rust row + re-baselining `native-cli-summed-out`/`owner-caps` refusal pins) | ⛔ **NO** — it discharges the item as a LOSS, so it needs an explicit owner EXCEPTION against D-C. ⛔ **NOT GRANTED: the owner chose (ii).** Do not re-propose it |
| (ii) | ★ **fix the SCORING so the composition AGREES across tiers and stays available** | find and close the byte-31 divergence, lift the native refusal, keep the declaration as Batch-G says it should be | **M** — the work is a bisection, not a redesign: the divergence is a *measured* `-o` difference on a short run (so T-13 applies: compare `--trace --thinning 1`, assert per-iteration max\|Δ\| `=== 0`), and the suspects are enumerable — the summed-out realign arm's DECOUPLED BASE is `ProposalSpace::decoupled_base(TargetSpace)`, which B3 Phase 2 *moved* (it changed this composition "from one wrong answer to another"), plus the `summed_out_ell` target's own generator read. ⚠ It is NOT free and it is NOT XS; budget it as a Tranche-0-grade faithfulness bisection with its own gate | ✔ **YES** |

**Why (ii), in one line:** (i) satisfies the letter of *"then do that"* by deleting the capability the
owner's other decision the same day forbids deleting, while (ii) satisfies the INTENT (*fix this problem*)
and the directive (*no capability losses*) together — and it is the option the repo's own written analysis
of the declaration already points at. ★ **The owner agreed: *"Yes, (ii) is correct."***

#### ⚠ The increment is UNSIZED until the byte-31 divergence is ROOT-CAUSED

⛔ **The "M" in the table is the estimate that was offered WITH the option, not a sized plan.** A faithfulness
bisection cannot be sized before its cause is known — the suspects below span "one generator read" to "the
decoupled-base seam is wrong for this owner", which is an XS-to-L spread. ⇒ **sub-item 1 IS the sizing step,
and nothing after it may be scheduled until it reports.**

1. ★ **ROOT-CAUSE the divergence first — this is the entry condition for the rest.** Reproduce
   `--summed-out-msa --gtr` with the native refusal temporarily lifted, native `--reproducible` vs
   `npx tsx ts/cli/evolmoves.ts`. ⛔ **T-13 applies: `-o` is the WRONG INSTRUMENT** — compare
   `--trace --thinning 1` byte-for-byte AND assert per-iteration max|ΔlogL| `=== 0`, and read non-vacuity off
   the TS stderr acceptance table (the native prints nothing on success). Report the FIRST divergent iteration
   and the per-iteration Δ before proposing a fix, then SIZE the remaining sub-items against it.
   ⚠ Check wasm currency first (T-4): a native-only rebuild leaves the TS leg on old code.
2. Fix the scoring at its source. ⚠ **Enumerated suspects, not a diagnosis:** the summed-out realign arm's
   DECOUPLED BASE `ProposalSpace::decoupled_base(TargetSpace)`, which B3 Phase 2 *moved* (it took this
   composition "from one wrong answer to another", so the seam is implicated but not convicted); and the
   `summed_out_ell` target's own generator read. ⛔ Do not fix by narrowing: no clamp, no refusal, no
   mixture-restriction (CLAUDE.md's anti-clamp rule, and D-C).
3. **Lift the native refusal** in the `commands/mcmc.rs` single-array claimant block (≈`:2142`) and **keep the
   TS declaration as-is** — `ownsSubstitution` stays UNSET, and `owner_caps_match_plugin_registry`'s
   `summed_out` exemption therefore STAYS. ⚠ Both are now load-bearing choices, not oversights; annotate them
   so a future audit does not "fix" them into option (i).
4. **Gate it** as a Tranche-0-grade cell: native-vs-TS at DEFAULT move weights, `--trace --thinning 1` AND
   `-o`, non-vacuous, with the pre-fix divergence recorded in the cell's comment.
5. **Then** W3.A-2 may freeze `--summed-out-msa --gtr` as a **PARITY** cell. ⛔ Not before: a cell frozen
   while the refusal is live would freeze the wrong question.

⚠ **The sibling compositions are NOT in scope and are NOT decided by D-L.** `--summed-out-msa × {--gamma,
--invariable, --sample-indel, --sample-cmixture}` are separate refusals with their own premises (several
measured, not assumed); D-C puts them under W6.B's PORT register, not under this item. ⛔ Do not quietly widen
W6.A-2 to cover them, and do not infer from "(ii) is correct here" that each sibling refusal is also wrong.

| # | Item | Size | Evidence | Status note |
|---|---|---|---|---|
| W6.A-1 | **the TS Mode-2 wrapper-slot crash.** TS throws on `--time-tree × {--mixdom, --sample-mixdom}` (`withIndelOrdering(mixdom): the 'indel.ordering' slot is unset`) and on `--time-tree × --summed-out-msa` (`withAncestralSeqs(...): the 'ancestral.sequences' slot is unset`). A hard crash on a composition the ENGINE supports; the native refuses by name and the gate PINS the TS throw so it fails when TS is fixed | S | native refusals live at `commands/mcmc.rs:1952`, `:1955`; the re-seed loop is `ts/mcmc-runner.ts:3964-3971` | ⚠ **THE PLAN'S STATED MECHANISM IS NOT SUPPORTABLE AS WRITTEN and must be re-derived before anyone fixes it.** The plan says the wrapper-owned slot "is not covered" because it is not in a term's declared `stateSchema`. It **IS**: `ts/indel-ordering.ts:238` declares `stateSchema: [{ slotName: INDEL_ORDERING_SLOT, kind: BRANCH_PATHS_KIND }]` and `:241` supplies `sampleInitial`; `ts/ancestral-target.ts:196` likewise. The loop skips a term only when `schema.every(e => currentExtra.has(e.slotName))`, so it should seed both. The CRASH is real (pinned by a gate); its cause is elsewhere — likely an initial-likelihood / tree-mode resolution ordering |
| W6.A-2 | ★ **DECIDED + CONFIRMED (D-L, owner 2026-11-22: option (ii), *"Yes, (ii) is correct."*) — see the dedicated block ABOVE this table.** ⛔ **Do NOT flip the `summed-out` `ownsSubstitution` declaration** (it would make both tiers REFUSE `--summed-out-msa --gtr` ⇒ a capability loss D-C forbids); **FIX THE SCORING** so the composition agrees across tiers and stays available | ⚠ **UNSIZED** — the offered estimate was M, but the sizing step IS the root-cause bisection (sub-item 1); not schedulable before it reports | ✔ `ts/factor-registry.ts`'s `summed-out` descriptor (`ownsIndel: true`, `exclusiveGroup: 'indel-factor'`, no `ownsSubstitution` — and it STAYS that way); the Rust `summed_out` row is likewise exempted in `owner_caps_match_plugin_registry` (exemption STAYS); the live native refusal at `commands/mcmc.rs:~2142` (to be LIFTED); ✔ `ts/ancestral-target.ts` reads `p.sub` at **7** sites, incl. `:184-185` ⇒ a folded generator composes by construction | Batch H discharged the SYMPTOM (the claimant class is refused by name); the DECLARATION is CORRECT and untouched — CLAUDE.md's Batch-G record, *"the declaration is correct; the missing guard was native-side"*, is the reading the owner upheld. ⛔ Still must land BEFORE W3.A-2: the cell is now a **PARITY** cell, and freezing it while the refusal is live would freeze the wrong question  ✔ **DONE 2026-11-27 — the composition is byte-identical and the refusal is LIFTED.**  ★ **TWO independent native-side defects, both found by bisection, each proven to bite alone.**  **(1) THE TERM-OP PUSH ORDER, third instance of that class:** the §A7 ancestral op (108) was pooled LAST while the reference registers it FIRST (`ts/run-analysis.ts:632` pushes `summedOutAncestralTerm` before the GTR term at `:650`) — and the pool order IS the `selectMove` order, so the same RNG draw chose a DIFFERENT op.  ⛔ Its comment claimed *"the gate runs it as the SOLE term family ⇒ its pool position is exact"* — the hedge WAS the hole: a one-element pool is order-free, so the claim was unfalsifiable by its own gate.  **(2) `summed_out_ell` EVALUATED THE P_seq HALF AT THE LIVE q/pi.**  The reference freezes it at the BASE equilibrium at construction (`fixedPairHMMAncestralTarget(params, params.sub.getEqmProbs())` → `makeFixedPairHMM(pi)` ONCE) while `logServiceA` keeps the LIVE params (`ts/ancestral-target.ts:147`), so **only the AUX half may track a sampled frequency**; the native tracked both.  Its own doc already said *"model 0 = fixed-pairhmm (`pi` = base eqm)"* while the call site passed the live one.  The GTR arms' `new_ll` taking `engine_likelihood` while `cur_ll` was `summed_out_ell` is the same bug's other face (#86/#90D).  ★ **SHIPPED:** the resident carries `seq_q`/`seq_pi` frozen at construction and `summed_out_ell` takes the RESIDENT, so a call site cannot pass the live pair by accident.  ✔ **MEASURED byte-identical native == TS over 10 default-weight configs** (5 seeds × {60,150} iters, 13–68 distinct logL each) plus freq-only, exch-on and the w=1000 isolations; **byte-NEUTRAL on 12 non-summed-out configs** (`-o` AND trace, pre- vs post-fix binary).  ⛔ **The old refusal's REASON was wrong twice over** — *"NEITHER tier is provably right … the ancestral density reads the FOLDED params.sub"*: the reference was right throughout, and reading `params.sub` is exactly what makes a folded generator COMPOSE (Batch-G's analysis, which the owner upheld).  GATES: a cross-tier parity + non-vacuity test in `native-cli-summed-out.test.ts` (the distinct-logL floor is load-bearing — pre-fix the native FROZE at 4/60 distinct values, and a frozen chain vs a frozen chain is the easiest way to be green and wrong), the refusal row in `native-cli-combination-matrix.test.ts` RE-BASELINED from a refusal pin to a positive runs-and-agrees pin (its breaking is the designed signal), and TWO new cargo source-text guards pinning the pool position and the owner-target dispatch; the FULL `native-cli-*` tier **73/73 suites, 759/759**; and the FULL `engine-logsub-parity` backstop **1019/1019, every `maxHRΔ` exactly `0.00e+0`** — the certifying measurement an engine change owes |
| W6.A-3 ✔ **DONE 2026-11-25** | **`--gpu {felsenstein,both}` WITHOUT `--reproducible`, on a non-gpu build, is a SILENT NO-OP** — accepted, exit 0, EMPTY stderr, no reader of the policy, because the sole consumer is `#[cfg(feature = "gpu")]` and compiles out. A faithfulness defect by the project's own no-silent-fallback rule | XS | ⚠ **CORRECTED, narrower than the first reading.** ✔ At `main.rs:59-73`: `set_gpu_policy(gpu)` IS unconditional (`:69`), but **`set_mode(ExecMode::GpuF32)` is INSIDE `if gpu_on`** (`:70-71`), and the same block already **REFUSES `--gpu × --reproducible/--ledger` BY NAME with exit 1** (`:65-68`). So the silent-no-op claim holds ONLY without `--reproducible`. ⚠ And the resulting mode is **`GpuF32`, not `Throughput`** (`set_reproducible` is not called at all on that branch, `:73` is the `else`); "byte-identical to plain Throughput" is an **INFERENCE** from `is_audit()` being false in both, NOT a measurement — no A/B command was recorded. The only reader is `engine/likelihood.rs:1340` inside a `cfg(gpu)` block | Two siblings fall out of the same read, both ✔ verified: `gpu_smide()` has **ZERO call sites** (`exec_mode.rs:174` is only its definition — and `:31` admits it in a comment) so `--gpu both ≡ --gpu felsenstein`; and `set_gpu_fels_min_cols` (`likelihood.rs:1310`) has no caller and no flag, so the 500-column crossover cannot be lowered  ✔ **SHIPPED.**  ✔ MEASURED first, because the row flagged the key claim as an INFERENCE: `--gpu felsenstein` and `--gpu both` give `-o` output **BYTE-IDENTICAL** to a run with no flag, exit 0, **stderr 0 bytes** — and `both ≡ felsenstein` byte-for-byte, independently confirming `gpu_smide()` has no call sites.  FIX: a `gpu_compiled_in()` accessor in `exec_mode.rs` (the single source — the `[[bin]]` and the lib would otherwise each carry their own `cfg!`), and a WARN-and-continue on a build without `--features gpu`.  ⚠ **Warn, not refuse, deliberately:** the reference's own `--gpu` help says it *"falls back to CPU/WASM per-op if none is available"*, so refusing would narrow a capability D-C protects.  The run now also lands in ordinary Throughput instead of a `GpuF32` mode nothing reads (on that branch `set_reproducible` was never called at all).  ✔ Byte-neutral: the chain is identical to before, and `--gpu neither` / no-flag stderr is still 0 bytes  ★★ **AND THE OWNER'S NUDGE (*"A GPU should be available on this machine"*) FOUND THE OTHER HALF, which the first fix missed: on a build that CAN offload, `--gpu` still declined SILENTLY.**  ✔ MEASURED on 2× RTX 2080 Ti with `--features 'cli gpu'`: output BYTE-IDENTICAL to a plain run at 10 columns AND at 600, exit 0, stderr 0 bytes — while `wgpu_host_can_run_an_identity_kernel` passes, so the device was up the whole time.  FOUR preconditions can decline (non-identity obs table / mixture / below the 500-column crossover / no device) and the user was told about NONE.  ⇒ the engine RECORDS the gate's first outcome (one relaxed atomic, first-writer-wins, off the hot loop) and the CLI REPORTS it once: *"GPU: the CPU ran it: the alignment is below the column crossover"* / *"GPU: the GPU ran the Felsenstein peel"*.  ★ **And the report immediately corrected my own wrong conclusion:** I had recorded *"no offload even above the crossover"* from a byte-identical `-o`, which is this repo's own `out.sto`-is-blind trap — the TRACE differs from **iteration 1** with worst `\|ΔlogL\| = 4.26e-04`, exactly the ~1e-3 f32 perturbation the tier advertises.  The GPU path WORKS.  ⚠ `set_gpu_fels_min_cols` still has no caller and no flag, so the crossover cannot be lowered — named, unfixed |
| W6.A-4 | **`marginal-likelihood` is missing 36 TS flags and RENAMES 7**, so essentially every TS `marginal-likelihood` command line fails natively with clap exit 2, and the native stepping-stone runs **treeScale+branchSlide only** | M | python diff of `options_spec_data.json` (41 flags) vs the clap `MarginalLikelihood` variant (17): MISSING = the whole move-weight set, the pendant/attach set, the BMTR set, the envelope set, `--scale-bound`, `--json`; RENAMED = `--rungs→--mcmc-k`, `--alpha→--mcmc-alpha`, `--num-iter-per-rung→--iters-per-rung`, `--burn-in-per-rung→--burnin-per-rung`, `--bootstrap-replicates→--bootstrap`, `--prior-rate→--bl-prior-rate`, `--weight-slide→--weight-branch`. `commands/marginal_likelihood.rs:1632` wires only `w_tree_scale`/`w_branch_slide` and hardcodes `w_batch_reattach: 0.0` | ★ The old inventory called this "marginal-likelihood reduced move-set". It is much bigger: the flag NAMES diverge, so even the shared concepts are not callable |
| W6.A-5 | **`init --strict-input`** undefined in the native clap ⇒ clap exit 2 | XS | python diff: init ts=15 nat=14, MISSING `strict-input`; the `Init` variant in `args.rs` has no such field | `--strict-input` IS implemented for `mcmc` (`commands/mcmc.rs:339`), so this is one-flag wiring  ⛔ **RE-SCOPED 2026-11-25 — XS → M, and the defect is NOT the missing flag.**  ✔ MEASURED on a DNA FASTA containing `N` and `?`: the reference runs it (exit 0, tidying `?` → `N`, writing `c ACGTACNT`), and `--strict-input` makes it REJECT (exit 1); the NATIVE **rejects by default** (`Error: Symbol 'N' not in alphabet ACGT`, from `fsa/pipeline.rs encode_with_gaps` → `index_of_residue`).  So the native `init` is already STRICTER than the reference's default — a capability NARROWING (D-C) — and adding the flag alone would make it a silent no-op, the very shape W6.A-3 just repaired.  ★ The real work is TS's two-part decode, which `init.rs` names as a deferral: (1) decode against `extended_observed_alphabet` with `InputTolerance`, COLLAPSING a degenerate code to its first base for the pipeline (which indexes an A×A matrix and must never see an out-of-range symbol), and (2) keep the OBSERVED extended index per leaf and restore it before the warm start is written (TS does this for issue #41, so `N` survives into the output).  ⚠ Part (2) is what makes this M rather than S: without it the native would print the collapsed representative and silently change the user's data, which is worse than refusing.  ✔ Everything needed EXISTS natively (`iupac::{extended_observed_alphabet, decode_residue, InputTolerance, ExtendedAlphabet::expansion}`); what is missing is the threading, incl. `history_to_stockholm`'s alphabet argument  ✔ **DONE 2026-11-25.**  ★ **The row's M sizing was RIGHT and its scope was still too NARROW: the narrowing has FOUR reachable members, not one.**  Beyond degenerate/unknown codes: **`~`** (the third central gap char — `encode_with_gaps` hardcodes only `-`/`.`) and **`*`**, this project's OWN internal-node Stockholm placeholder, which means the native `init` could not re-read its own writer's output.  ✔ And the reference preserves **all six** protein codes (`BZJUOX` → `bzjuox`) and all twelve DNA ones, not just the wildcard.  ★ **SHIPPED as `encode_with_gaps_tolerant` + `InitDecode{Collapsed,Observed}` — a TAG, not the reference's `decodeChar` CALLBACK**, per the no-closures rule.  ⛔ **A NEW function, not a tolerant `encode_with_gaps`, and that is load-bearing:** its other caller (`model.rs`, the tree-less `mcmc` warm start) sits where the REFERENCE ALSO REFUSES — measured, and `alignedInputToMSA` takes no tolerance argument at all — so making it tolerant in place would have silently widened that path.  ✔ **MEASURED BYTE-IDENTICAL to the reference on 11 protein cases × 3 aligners** (all six codes, `?`/`@`/`1` → the wildcard, all three gap chars, `*`, mixed case, pre-aligned, uppercase model), and `--strict-input` agrees exit-for-exit.  ★ **THREE non-obvious rules, each measured and each gated:** (1) the collapse target is `expansion[idx][0]` in IUPAC-TABLE order, NOT the lowest base index — `B: [D,N]` → `d` (index 3), not `n` (2) — and it is **load-bearing for the TREE**, so the gate asserts a `B` input's `#=GF NH` equals a `D` input's and DIFFERS from an `N` input's (a gate checking only residue letters would pass a wrong map); (2) `*` is skipped BEFORE the tolerance check, so `--strict-input` does not reject it; (3) the codes are stored UPPERCASE and lowercased at render time iff the base alphabet is all-lowercase — hence `arnb` from `lg.json` while the strict message names `…wyvBZJUOX`; an uppercase model writes `ARNB`, and both branches are gated.  ⚠ **`--strict-input` does NOT reject a degenerate code** — `X`/`B`/`N` ARE in the extended alphabet, so `decode_residue` returns before consulting the mode.  *Strict* means *known*, not *canonical*; a flag that rejected `X` would be a different flag wearing the same name.  ⚠ **DECLARED, not matched:** the reference's strict refusal is an UNCAUGHT NODE THROW (19 stderr lines, stack trace, `Node.js vNN` footer); the native prints one clean `Error:` line.  The MESSAGE is verbatim-equal, the STREAM is not, and the native is the better tier — so the gate pins the sentence and says why it cannot pin the stream.  **NO REGRESSION, structurally:** the restore is GATED on an observed code being present (the reference's own condition), so clean input leaves both the history and the alphabet argument untouched.  ⚠ A PRE-EXISTING, SEPARATE divergence surfaced and is NOT this row's: non-protein `init` (DNA/binary/RNA) diverges native-vs-TS in the TREE on an ILL-CONDITIONED fixture even with no degenerate character — the ≤1-ULP joint-distance residual `native-cli-init.test.ts`'s own header already documents, flipping a BioNJ near-tie; protein is byte-identical even on the maximally-tied fixture, which is why the new gate is protein.  6 new jest cases, each proven to bite by perturbation (drop the restore ⇒ 4 red; `min` instead of first-expansion-base ⇒ 4 red incl. the dedicated collapse-map test; drop the `*` skip ⇒ exactly 1 red).  ★ It also retired a stale DEFERRED-BY-NAME list: `profile-nj` was called deferred in three places while being fully implemented and exiting 0, and `model.rs` carried a committed Pattern-8 claim that a collapse existed on the tree-less path — it did not; that path `die`s, faithfully. |
| W6.A-6 ✔ **DONE 2026-11-25** | **`calibrate-weights --alphabet`** undefined ⇒ clap exit 2 for the modelless calibration path | XS | python diff: ts=13 nat=12, MISSING `alphabet` | —  ✔ **IMPLEMENTED, not merely refused by name.**  `-m` becomes OPTIONAL and `--alphabet` (default `protein`) picks the built-in through the SAME `build_modelless_params` helper the `mcmc` A3 path uses, so there is one authority for *"what model do you get with no `-m`"*.  ✔ MEASURED cross-tier (modelless protein, 1 simulated 6-leaf fixture, grid 1,2, 60 iters): the winner, `topoESS`, `accept%` and `frozen%` agree at seeds 42/7/11; at seed 42 the displayed `esjd` differs by 1 in the 4th figure, which is the FORMATTING-TIE class recorded in W6.B (Rust half-to-even vs JS half-away), not a chain divergence.  ⚠ `--alphabet` is IGNORED when `-m` names a file, as on the reference, and the help says so |
| ★ **W6.A-17** ✔ **DONE 2026-11-25** | ★ **NEW, UNPLANNED, and found via W6.D-3: the native `launch` had NONE of the reference's SIX `readManifest` validations** (`ts/cli/evolmoves.ts:390-451`), because `launch.rs:132` parses the manifest as a free-form `serde_json::Value` and reads fields opportunistically.  ✔ MEASURED native-vs-`npx tsx`, same fixtures, absolute paths both sides — **five shapes the reference refuses by name RAN natively with exit 0**: `manifestVersion: 999`; `manifestVersion` absent; `command: "consensus-tree"`; `command` absent; `options: []` (an array ⇒ **every option silently ignored**, run proceeds on defaults).  Plus **an unregistered option key** — ✔ a manifest carrying `sampleIndell` (one letter wrong) ran with the sampler silently dropped, which is **precisely what TS issue #159 was filed to stop** (its comment: *"so a stale / hand-authored manifest can't silently no-op a misspelled flag"*) — and the `leafAnnotation*` sidecar arrays unvalidated.  Three more exited 1 with a **MISLEADING** message (*"manifest has no input (inputData/inputAbsPath)"* for a top-level JSON **array**, for a non-object `inputs`, and for a mistyped `inputAbsPath`) — a confidently wrong diagnosis prescribing work on a defect that does not exist | **S** | ★★ **THE `command` ROW IS WORSE THAN A MISSING CHECK, measured:** `commands/launch.rs` re-dispatches through the mcmc handler and `manifest_option_flags` does **not** exclude `checkpoint`/`resume` (both are `command: "mcmc"` spec entries), so ✔ a manifest declaring `command: "consensus-tree"` **plus** `options.checkpoint` ran an **MCMC** and wrote a **15.6 kB resumable snapshot**, exit 0, stderr empty.  An unvalidated `command` does not merely mislabel a run — it reaches the snapshot path | ✔ **SHIPPED:** `validate_manifest_envelope`, all six blocks in the reference's ORDER (object → `manifestVersion` → `command` → the three required objects → the four path fields → the inline blobs → the sidecars → unregistered keys), with the reference's messages verbatim so one needle pins both tiers.  ⛔ **The no-narrowing question was SETTLED BY MEASUREMENT, not assumed:** `inputs.inputAbsPath` is a REQUIRED string in the reference while the native's `resolve_path` accepts an inline `inputData` blob instead, so a literal port could have refused the self-contained manifests EvolBrew builds — ✔ it cannot, because the single shared builder ALWAYS emits the key (`manifest_builder.rs:474`, mirroring `manifest-builder.ts:442-459`) so an inline manifest carries `inputAbsPath: ""`, exactly as the reference's own type doc describes; **confirmed end-to-end**, that manifest launches natively and writes its output.  ✔ And a **REAL 253-key reference-written manifest still launches** (all 253 keys resolve against `specs_for("mcmc")`; the five global names are a declared permissive union, since a missing entry would REFUSE what the reference runs).  ★ **It also re-pointed a jest test that was PINNING THE GAP:** `native-cli-launch`'s *"a manifest option that is NOT an mcmc option is **skipped** and the replay still runs"* asserted the native-only permissiveness — ✔ measured, the reference refuses that EXACT manifest, and now both tiers refuse it with the **identical message**.  Two jest cases + 2 cargo tests; T-15 bit twice (two test FIXTURES had to become valid manifests before they could still be about their own subject)  ★★ **AND ITS ADVERSARIAL REVIEW (6 lenses → 57 candidates → 3 refute-by-default verifiers each → a completeness critic, 145 agents) FOUND THREE REAL DEFECTS IN THIS ROW'S OWN FIX, two of them CAPABILITY DIVERGENCES I had introduced while claiming the opposite.**  **(1) `manifestVersion: 1.0` / `1e0` was REFUSED natively and RUN by the reference** — JS has one number type so `1.0 !== 1` is FALSE, while `serde_json`'s `as_u64()` on a float is `None`.  ⇒ `as_f64() == Some(1.0)`.  ⚠ The comment asserted the predicate *"reproduces all four"* and enumerated the float **1.5** — omitting **1.0**, the only float where the two disagree — and the test was shaped around the same gap, so the suite was green with the defect in it.  **(2) an ABSENT nullable path field was ACCEPTED natively and REFUSED by the reference**: its predicate is `typeof value !== 'string' && !(nullable && value === null)`, and for a missing key `value` is `undefined`, which `=== null` is false for ⇒ it throws.  My `Some(Null) \| None => nullable` conflated the two; measured, a manifest omitting `outputs.traceAbsPath` RAN natively.  **(3) the globals allow-list was WIDER than the reference's**: measured key by key, the reference accepts only `version` and REFUSES `help`/`fast`/`reproducible`/`ledger` — each of which `manifest_option_flags` then silently DROPS, i.e. the issue-#159 defect reintroduced through the allow-list written to prevent it.  ⇒ one entry.  ★ **Plus a MESSAGE-FIDELITY fix the needles rest on:** the two ported messages interpolate the offending value, and measured, serde's `to_string()` disagreed with JS's `String(v)` on **four of five shapes** (`"1"` → `"1"` vs `1`; `[1]` → `[1]` vs `1`; `{a:1}` → `{"a":1}` vs `[object Object]`; an explicit `null` → `undefined` vs `null`) ⇒ a `js_display` helper, measured against the live reference, so one needle really does pin both tiers.  ⚠ **T-15 bit FOUR times in this row's own test fixtures** (`envelope()` twice, `with_inputs` once, the null-sink helper once) — each broadening made a fixture stop being a valid manifest; `with_inputs` is now DERIVED from `envelope()` so it cannot recur. |
| ★ **W6.A-18** | ★★ **`launch`'s replay CANNOT SEE the native's top-level GLOBAL flags — ONE root cause, THREE measured consequences, and the worst of them makes the AUDIT/LEDGER TIER UNREACHABLE through the replay path.**  `commands/launch.rs:16` derives `native_flags` from `Cli::command().find_subcommand("mcmc").get_arguments()`, which EXCLUDES the three `global = true` args on `Cli` (`--fast`, `--reproducible`/`--ledger`, `--gpu`), and then calls `dispatch(Cli::parse_from(argv))` with a synthetic argv that carries none of them. ⇒ **(a)** the nested `dispatch` re-runs `set_reproducible(cli.reproducible)` with **false**, OVERWRITING the Audit mode the outer dispatch set; **(b)** a manifest's `options.gpu` — the encoding the REFERENCE writes — is refused *"launch: manifest option --gpu not yet supported by the native binary"*, which is **FALSE** (W6.A-3 ported `--gpu` two commits earlier), i.e. a Pattern-8 refusal prescribing work already done; **(c)** a manifest carrying a native-only global is accepted and the flag silently dropped — the issue-#159 shape | **S** | ✔ **MEASURED, with a control that proves the measurement has power.** `--reproducible launch <m>` vs plain `launch <m>`: traces **BYTE-IDENTICAL** ⇒ the flag had no effect. Against the direct runs: `--reproducible launch` == **plain FAST `mcmc`** byte-for-byte and **DIFFERS from `--reproducible mcmc`** at iteration 27 (`-31.642192406489265` vs `-31.64219240648926`, ~1 ULP). The control: a DIRECT `mcmc` run DOES differ between the two modes on this fixture, so the comparison could have seen a change. ⛔ **Why no gate saw it:** `native-cli-launch`'s parity test spawns BOTH legs through a helper that prepends `--reproducible` and then compares **`out.sto` only** — the layer this repo has twice measured as BLIND to ULP-level ExecMode differences (T4.2: digest 4/4, trace 2/4, `out.sto` **0/4**). Third recorded instance of that trap | ⛔ **NOT fixed in increment 9** — it is a distinct root cause from W6.A-17 (that one was the manifest ENVELOPE; this is the replay's flag DERIVATION), and the fix touches `main.rs`'s dispatch re-entry. ★ The shape is clear: the globals are already readable from the ONE authority that holds them at runtime (`detgemm::is_reproducible()` / `exec_mode`), so `launch` can RE-EMIT them into the synthetic argv rather than a second source of truth being invented. **The gate must compare the TRACE or the trajectory digest, not `out.sto`** — otherwise it is green and vacuous, exactly as today's is  ✔ **DONE 2026-11-25.**  ★ **The fix is a SINGLE AUTHORITY, not a second source of truth:** the global preamble is extracted as `apply_globals(cli, prior_reproducible, prior_gpu) -> bool`, called by `dispatch` (from `false`/`Neither`) and by a new `dispatch_replay` (from the LIVE state, read via `detgemm::is_reproducible()` / `exec_mode::gpu_policy()` — the authorities that already hold it), so the replay MERGES rather than resets and a manifest that says nothing cannot UNDO a command-line `--reproducible`.  `native_flags` now CHAINS the top-level command's own arguments, which is a derivation rather than a list.  ✔ **MEASURED, both directions plus the control:** `--reproducible launch` trace == `--reproducible mcmc` trace (**the audit tier is now reachable through replay**), plain `launch` == plain `mcmc`, and the two DIFFER — the control that makes the first two distinguishable assertions rather than one.  `options.gpu` now replays (exit 0 + the W6.A-3 WARN on a non-gpu build) instead of the false *"not yet supported"*.  ★ **GATED ON THE TRACE, not `out.sto`**, with the exec-mode control asserted FIRST; ✔ proven to bite by reverting BOTH halves — and the decisive observation is that the **four PRE-EXISTING cases in the same file stayed GREEN**, which is the blindness measured rather than argued.  ⚠ **ONE residual, measured and NAMED:** a manifest carrying the native's 3-valued `gpu: "both"` is still dropped, because the options spec types `gpu` as a BOOLEAN and both tiers' `coerceOption` map a string through `v === 'true'` identically — the divergence is that the reference's `launch` passes the manifest's options to the mcmc action DIRECTLY (where `"both"` is truthy) while the native RECONSTRUCTS an argv from overrides-vs-defaults.  That is an architectural difference in how `launch` replays, documented in `launch.rs`'s header, not this row's root cause; `gpu: true` — the only spelling either tier's manifest WRITER emits — works |
| ★ **W6.A-19** | ★★ **`ParsedTreeMsa::uses_extended` is read by ONE of its FIVE consumers, and the other three are a SILENT WRONG ANSWER, a PANIC, and a lucky null.**  The field was introduced by the 2026-10-28 IUPAC-ingest fix for exactly this class, and only `commands/mcmc.rs:2497` (`extended_obs: parsed.uses_extended`) was taught to read it.  ✔ MEASURED on a degenerate-bearing history (one the native `init` now WRITES, post-W6.A-5, so the native toolchain is self-inconsistent with no third-party file involved): **`marginal-likelihood` prints `log p(D) = -inf ± NaN` at EXIT 0 where the reference gives `-28.6887 ± 0.0073`** — strictly worse than the refusal W6.A-5 was about, and nothing gates it; **`consensus-alignment` PANICS exit 101** where the reference exits 0.  ⚠ The control has power: on a CLEAN history both tiers are FINITE (native `-34.151306`, TS `-33.0623`). `posterior-predictive` is a strong NULL rather than luck — its statistics only compare residue indices for EQUALITY and never index the alphabet nor peel (confirmed by measuring the degenerate index reaching a reported statistic: `meanPairwiseIdentity` 1.000000 → 0.933333, tiers still agreeing) | **M** | the three ignoring sites are `consensus_alignment.rs:52`, `marginal_likelihood.rs:39`, `posterior_predictive.rs:36` | ⛔ **`consensus-alignment` is NOT a simple port, and that is why this is M not S: it is a SHARED defect with two failure modes.** The reference does not get it right — it writes the literal string `undefined` into the consensus FASTA at exit 0 (an 18-char row where 10 was correct).  So *"match the reference"* is not an available fix and the row needs an owner disposition, not a port.  `marginal-likelihood` IS a straight threading fix.  ★ **The mechanism to prefer over three more call-site edits:** `uses_extended` is a field a consumer can simply forget, which is how three of four did; the durable form is for the obs-table choice to be DERIVED from the parse result rather than re-decided per command (the `SubSpace`/`PeelSpaces` shape B3 used to make the base-A-vs-m·A crossing a compile error)  ⚠ **CORRECTED 2026-11-25 (the W6.A-5 review): FIVE, not four, and the FIFTH is the one that matters most.** `wasm_api.rs:1554` calls `parse_tree_and_msa` and then serializes **only** `parsed.history` — so `uses_extended` **cannot even cross the WASM boundary**, i.e. the web path has no way to learn it.  ⇒ that makes this row a direct input to **W9** (the web repointing), not only a native-CLI item: whatever shape the fix takes, the flag has to become part of what the boundary RETURNS. |
| ★ **W6.A-20** | **the native `mcmc` cannot read an aligned FASTA at all.** `parse_stockholm_min_opt` is Stockholm-only, so a clean FASTA with no degenerate characters dies *"tree-less input: no sequence rows found"* while the reference BioNJ-warm-starts it and exits 0 | **S** | found incidentally by W6.A-5's survey; distinct from it and from W6.A-19 — ✔ and that distinctness is now MEASURED (2026-12-25): a tree-less STOCKHOLM runs byte-identically on both tiers, with and without `--electric-monk`, so this row is the FASTA READER alone and shares no code with the tree-less ingest.  ⚠ The retired `tree-less --electric-monk` register row claimed the opposite (*"the same tree-less ingest path — so sequence them together or the port is done twice"*); following that would have bundled two unrelated jobs | ⚠ Not covered by any other row.  ⛔ Do NOT conflate with the tree-less DEGENERATE question, which is refused by BOTH tiers (only the wording differs) and is therefore NOT a narrowing — that is the second and now only remaining caller of the strict `encode_with_gaps`, and it must stay strict |
| ★ **W6.A-21** | **`mcmc --strict-input` refuses the `*` internal-node placeholder where the reference ACCEPTS it.** The reference has an explicit `/^\*+$/` short-circuit in `ts/msa.ts:158-163` whose own comment states its purpose is *"so strict-mode decoders don't throw on it"*; `parse_tree_and_msa_tol` has no such branch | **XS** | control measured: with `?` in a leaf row BOTH tiers refuse, so the divergence is specific to `*` | ⚠ `*` is a character this project's OWN Stockholm writer emits, so the effect is that `mcmc --strict-input` cannot read the writer's output.  W6.A-5 fixed the same class in `init`; this is its `mcmc` sibling |
| ★ **W6.A-22** ✔ **DONE 2026-11-25** | ★★ **A `.` OR `~` GAP CHARACTER PANICKED THE RELEASE BINARY where the reference exits 0 — and `.` is the STANDARD Stockholm/Pfam insert-gap character, so this was reachable from a plain `mcmc -i <pfam.sto>`.**  `io/mod.rs parse_tree_and_msa` used **two different gap sets four lines apart**: `is_gap_token(t, gap_char)` (a SINGLE character; every caller passes `'-'`) and then `iupac::decode_residue`, which tests the CENTRAL `DEFAULT_GAP_CHARS` (`-`, `.`, `~`) and returns **-1** for all three.  For a `.`: not a gap by the first test, -1 from the decoder, and the only thing in the way was a `debug_assert!` — ✔ MEASURED **compiled out of the shipped binary** (`build-info`: `debug_assertions: false`), the exact shape Batch C ⑨ converted two of to `assert!` *"precisely because the builds are not equivalent"*.  Then `idx as u32` = **4294967295**, truncated to **255** in the leaf fill ⇒ *"observed symbol 255 is outside the observation table"*, **exit 101** | **S** | ✔ MEASURED with a control that proves the measurement has power: a 4-taxon protein Stockholm whose only unusual character is a `.` ⇒ native **101**, reference **0**; same for `~`; the `-` control **0 on both and byte-identical**.  `--strict-input` could not help (`.`/`~` are GAPS, not unknown residues).  `marginal-likelihood` panicked identically.  ⚠ `--electric-monk` was IMMUNE — its sibling parser passes `gaps_as_missing = true`, so the decoder returns the WILDCARD rather than -1, which is why the comment above `parse_tree_and_msa` could credit that sibling with *"always doing it correctly"* while describing a broken function | ✔ **FIXED, and structurally rather than by making the two tests agree:** the gap decision is DERIVED ONCE per row into a mask that BOTH loops consume. ⛔ The second half of the defect is why that matters — the COLUMN loop had its own gap test, so a `.` was marked PRESENT for a residue the sequence did not contain, a length/column disagreement an error-free parse would never reveal.  ★ The reference's predicate, ported: `ts/msa.ts` is `const isGap = decodeChar ? (c) => !isPlaceholder(c) && decodeChar(c) === -1 : (c) => c === gapChar` plus `seq.filter(x => x !== -1)` — under a tolerant decoder the gap test IS *"the decoder says -1"*. The 2026-10-28 sweep adopted `decode_residue` and inherited its -1-for-gap return but ASSERTED the -1 unreachable instead of porting the matching predicate: a half-ported change, not a decision.  ✔ AFTER: all three gap chars exit 0 on both tiers with **byte-identical** output, and the native gives the SAME answer for all three.  2 cargo gates, both halves proven to bite (the residue half reproduces `4294967295` by name).  ⚠ NOT fixed and NOT this row's: `marginal-likelihood`'s VALUE still differs cross-tier (native `-304.830604` vs TS `-171.8375`) — but the `-` CONTROL differs identically, so that is a pre-existing `marginal-likelihood` divergence unrelated to gap characters |
| W6.A-7 | ★ **NOTHING mechanically guards that the native clap defaults equal the TS spec `default:` values.** The dump-parity test pins the committed JSON against the TS spec, not against the clap arm. One live divergence found: `--snapshot-interval` spec default **1000** vs native **0** | S | `ts/options-spec.ts` `snapshotInterval` default `"1000"` vs `args.rs` `default_value_t = 0`; `options-spec-dump-parity.test.ts` asserts only `committed == serializableSpecs()`; `cli/launch.rs:70-75` carries the live admission "a general native-vs-TS scalar-default reconciliation is deferred-by-name" | the fix is a DERIVED guard (walk the embedded spec, ask clap for each default), not a hand table. ~375 `mcmc` scalars ⇒ hand-maintained-list drift at scale, and a drift is a SILENT wrong answer for any copied TS command line that omits the flag |
| W6.A-8 | **widen the COMPLETE-SURFACE flag test to every subcommand.** `native-cli-flag-surface.test.ts` probes `command: 'mcmc'` flags only, which is why W6.A-4/-5/-6 were never seen | S | the test's own filter | ⚠ scope the CLAUDE.md "covers every TS flag" claim to `mcmc` wherever it appears. The `mcmc` diff IS clean (0 TS flags missing; `--gpu` and `-n/--iterations` are global on `Cli`) |
| **W6.A-9b** (NEW, opened by W6.A-9's completeness critic) | **§A5g — the gate for the one class the trait-prior work still cannot see: `trait × substitution-owner × a K=1 topology mover × a bl-prior`.** ⛔ Nothing measures it today: §A5e runs `treeScale+branchSlide` only and never reaches a reattach weight; §A5f reaches one but runs NO owner and NO bl-prior, so its weight prior is `0.0 + (T + 0.0)` — ONE non-zero term, with no grouping to get wrong (the same one-family blindness §A5 had, which is what W6.A-9 exists to fix); the four `native-cli` suites that DO run owner × K=1 movers run no trait; and the three `native-cli` trait × owner cells use DEFAULT weights, where all six K=1 movers are 0.0 and only `reattach_mtm_move` fires.  **What it would show:** all SIX reattach-family weight priors fold `E(bl folded IN) + (T + O)`, where the canonical accept-path order W6.A-9 established is `E(no bl) + O + bl + T` — a different GROUPING with trait before owner rather than after bl.  ✔ MEASURED: those two forms differ in **8.5%** of randomised f64 trials, worst abs(delta) **4.55e-13**.  ⛔ NOT a W6.A-9 regression — the ordering is PRE-EXISTING and already carried a DEFERRED-BY-NAME note on `reattach_mtm_move`; W6.A-9 propagated that note to the four K=1 sites it touched rather than re-ordering, because re-ordering re-baselines all six at once and is a decision of its own.  **Shape:** `runMCMC` with `priorTerms: [mutSelPrior or raserPrior, exponentialBranchLength(rate), traitCTMCTerm]` (CLI push order), `moveWeights: {treeScale:1, branchSlide:1, pruneGraft:6}`, vs `engine_move_chain`; repeat for SPRA and slideNode so all four functions are hit (§A5f reaches only two — a gap DECLARED in its header).  | M | — | ⚠ Sequencing: this is a MEASUREMENT row, not a float-mover; but if it finds a real divergence the FIX is a float-mover and RULE 1 applies to the fix, so run it before W3.B-4 freezes §A5. |
| W6.A-9 | **T0.1 / #101 — fold `trait_prior` into `engine_prior`** at the bl-prior / Mode-2 / second-family sites. `apply_score_accept` never adds `trait_prior` after `log_bl_prior`, and the 6 trait term-op arms + `log_prior_full` fold trait BEFORE bl where TS's `sumPrior` is a flat left-fold `(E+bl)+T` | L | ⛔ **THE LINE NUMBERS THIS ROW USED TO CARRY WERE ALL STALE and are replaced by NAMES** (the increment-9 rule: *cite the CHECK by name, not by line; a line number in a plan row about a file the same commit edits is stale on arrival*).  ✔ Measured against the pre-commit tree: `state.rs:2751`/`:2773` were bare `}`; the trait arms were at **5218/5220/5242/5244/5265/5267**, not `:5135…`; `log_prior_full` folded at **1522-1523**, not `:1513-1514`.  Only `align/moves.rs:156-164` (`realign_prior_delta`) resolved.  ⇒ the sites are: `apply_score_accept` and `full_prior_from_param` (by name), the four §A5 trait term-op arms (codes 104/105/106/107), `log_prior_full`, and — added by the review — the four K=1 weight priors in `topology/moves.rs` (`prune_graft_move` / `nni_move_impl` / `prune_graft_align_move` / `slide_node_move`).  The pattern to copy is `realign_prior_delta`, already at 0.00e+0 | maxHRΔ 3.553e-15, `-o` and all 1200 trace rows byte-identical at the CLI ⇒ CLI-INVISIBLE, but the canary rule says chase it. Scope: 94 call sites (90 `state.rs` + 4 `align/moves.rs`) plus a 77-site `param_prior_const`/`mode2_log_prior_onto` seed path; a DOUBLE-COUNT hazard in the 6 trait arms; 4 named DO-NOT-TOUCH sites. ⛔ the ungated attempt on `wip/t01-trait-fold-ungated` (`c8fd216b`) predates a plan correction and MUST NOT be merged. ✔ **DONE 2026-11-27.**  **SHIPPED as ONE derivation, not 94 edits:** `full_prior_from_param` gained a `trait_c` parameter folded **after `bl` and before the dated terms**, and that is now the ONLY place the CLI fold order is written.  ✔ **The position is MEASURED off the reference, not inferred:** `ts/run-analysis.ts` pushes `exponentialBranchLength` at **:1220** and `traitCTMC` at **:1240** ⇒ TS's flat `sumPrior` is `(E+owner+bl)+T`; the engine folded T **before** bl in `log_prior_full` and omitted it from the other 88 arms entirely.  ⚠ **PLAN CORRECTION 1 — the seed path is 78 sites across THREE files.** 72 in `state.rs` plus **6 the row never mentioned**, in DATED HELPERS (`timetree/densities.rs` 2, `topology/moves.rs` 4). ⚠⚠ A CORRECTION TO THIS CORRECTION (found by the increment's own review): I first wrote 79/73; a bare `grep -c` returns 73 but ONE HIT IS A COMMENT. ✔ Code count 72, cross-checked by non-comment `full_prior_from_param(` in `state.rs` going 90 → 162 = +72 exactly. ⛔ A count offered as a MEASURED correction must itself be measured. All 78 are now ROUTED THROUGH `full_prior_from_param` rather than spelling its body inline — bit-neutral (the same float ops in the same order) and it removes the second place the fold order had to be kept in step.  ⚠ **PLAN CORRECTION 2 — the row's "DOUBLE-COUNT hazard in the 6 trait arms" UNDERSTATES it, and the obvious fix is a NATS-LEVEL regression.** In those arms `trait_prior(tm)` is **the moving quantity**: it is evaluated TWICE, straddling the mutation of `tm`, and that re-evaluation IS the trait prior delta. Substituting the loop-invariant `trait_c` (the mechanical edit the other 88 arms take) **silently zeroes the delta**. The arms keep `trait_prior(tm)`, moved into the `trait_c` SLOT so only its POSITION changes.  ⚠ **PLAN CORRECTION 3 — `apply_score_accept` is a third site class**: it already RECEIVED `trait_ref` and used it only for `engine_likelihood`, exactly as T0.1 said; it now folds `trait_c` after bl on both sides.  **GATE: `engine-logsub-parity` §A5e (6 tests), which CLOSES a deferral §A5's own header declared** (*"co-active-family prior-fold … DEFERRED-BY-NAME"* — with ONE prior family the fold has no order to get wrong, so that gate was structurally unable to see this). trait × `bl-prior` and trait × `indel+bl`, 3 fixtures, **all 0.00e+0**.  ★★ **PROVEN TO BITE, BOTH HALVES, and they are NOT redundant:** the OMISSION half (`apply_score_accept` drops `trait_c`) fails **6 of 6** at 3.55e-15; the ORDER half (trait before bl) fails **only the 3 `indel+bl` cases**. ⇒ **f64 `+` is COMMUTATIVE, so a TWO-term fold `(bl,T)` cannot distinguish any ordering — detecting a mis-ORDERED term needs a THIRD term to change the GROUPING.** A two-family gate can prove a term is PRESENT but never that it is in the right PLACE. Both perturbations reproduce the Tranche-0 audit's independently measured **3.553e-15**, which is what ties the gate to the defect.  ⚠ The gate also carries a **non-vacuity control** — the identical chain with the second family switched OFF must DIFFER (90-119 of 120 rows do) — because the defect lives in the fold SEED, so a dormant second family would silently degenerate §A5e into a copy of §A5.  **BYTE-NEUTRAL for every non-trait run, MEASURED not argued:** `golden verify` exit 0 `KNOWN DEFECT=3 OK=41` **unmoved**; a pre-vs-post native A/B over **12 configs** (base / bl / indel / indel+bl / gtr / gamma4 / invariable / gtr+gamma+bl / cat / raser / time-tree / time-tree+yule) is byte-identical on `-o` **AND** the full `--trace --thinning 1`; cargo **376**/0; all three clippy seam-gates 0; typecheck 0. ★★ **THE ADVERSARIAL REVIEW ADDED A SECOND SITE CLASS:** the FOUR K=1 reattach-family WEIGHT priors (pruneGraft / nni / SPRA / slideNode) also omitted `trait_prior`, on the recorded grounds that *"the K=1 moves cancel it exactly"* — ⛔ FALSE, and it is this increment's own claim one layer out: the prior sits MID-fold in `reattach_weight`, so even a 2-state ratio moves (✔ MEASURED, 200 000 randomised f64 trials: **42.3% differ, worst 9.1e-13**).  All four fixed; NEW gate **§A5f** (6 tests, trait × pruneGraft/nni), which needs NO second family because the weight prior's `engine_prior` term is exactly 0.0 there.  ⚠ **Detection is 3 of 6, stated not assumed** — the residual is value-dependent, so a green §A5f means *no cell detected a difference*, not *every cell proved agreement*.  ★ §A5f's non-vacuity assertion caught a vacuous cell on its first run (`nni × 4-taxon DNA`: degree-2 root ⇒ 0 interchanges ⇒ 71/0 accepts), now a DECLARED structural zero. ⛔ **AND THE REVIEW REFUTED MY BYTE-NEUTRALITY WORDING:** *"`p + 0.0 == p` for every finite `p`"* is FALSE — `-0.0` is finite and is the counterexample.  The claim holds via an invariant in a DIFFERENT file (the left-adjacent addend is always `log_bl_prior`, which is `+0.0`-seeded and cannot return `-0.0`), now PINNED by `log_bl_prior_never_returns_negative_zero` and proven to bite. **MEASURED byte-neutral over 16 configs** (incl. all four K=1 movers), 0 differing; cargo **378**; ★ and the FULL `engine-logsub-parity` backstop re-run as the CERTIFYING measurement — **1031/1031, every `maxHRΔ` exactly `0.00e+0`**. |
| W6.A-10 | **T0.2 / #102 — Dirichlet boundary cleanup.** The DB question is SETTLED BY PROOF (the guards fire on a predicate over the UNORDERED pair ⇒ a symmetric support restriction ⇒ DB-preserving). What remains: (R1) one shared `dirichletProposalLogHR` helper, byte-neutral at 15/16 TS sites and all 13 Rust arms, deliberately NOT at the trait site; (R2) the symmetric clamp `alpha_i = max(kappa*x_i, 1e-300)` at the two unfloored sites (CAT, partition), closing TS's `sampleGamma: shape must be positive` abort | S | the unguarded TS site is `ts/phylogeo/trait-ctmc.ts:198` | ★ **half of this EVAPORATES at Phase 4**: the faithfulness divergence (TS aborts where Rust cleanly rejects) has no meaning once there is no TS to be faithful to. After retirement #102 reduces to (R2), a small cleanup. ⚠ Separately FLAGGED and unfixed: the conjugate `siteOmega`/`siteNu`/`mutselSites.weightGibbs` draws are `kind:'gibbs'` with `logHR: 0`, so a zero draw enters the state unchecked — unreachable at δ=1 (`P~exp(-744)`) but LIVE below δ≈0.02, which IS CLI-exposed via `--site-omega-conc` / `--raser-persite-conc` / `--mutsel-sites-conc` / `--partition-conc` |
| W6.A-13 | **#198 — `log(1−κ)` via `log1p(−κ)` is a cancelling form in BOTH f64 tiers**, reachable via the indel κ move | S | task #198 pending | ⚠ **CORRECTION:** the task's framing ("untriaged pending a measurement of the reachable κ range") presupposes the range is unknown. It is not, at the config level: ✔ **the clap default is `args.rs:527` `#[arg(long = "indel-kappa-max", default_value_t = 1.0)]`** — cite THAT, since the row's whole argument is that the κ→1⁻ support needs no special configuration. (`run.rs:614` is the wire's corroborating `<= 0.0 ⇒ 1.0` coercion for an unset field; `commands/mcmc.rs:469` is the range VALIDATOR `if sample_indel && !(indel_kappa_max > 0.0 && indel_kappa_max <= 1.0)` — neither shows the default.) So the `U(0, κ_max)` support is all of (0,1) and `κ → 1⁻` needs no special configuration. What is unmeasured is whether a real chain on real data VISITS the ill-conditioned neighbourhood — a weaker question, and the #193/#196 precedent suggests it should not block a reformulation with an exact algebraic cure. ⛔ **DO NOT CONFLATE #198 WITH the `log(1−γ)` microscopic-positivity finding** — different quantity (κ=λ/μ, an indel-move parameter, vs the TKF91 γ assembled in `kernels/tkf92.rs`), different defect, and γ's is already SHIPPED (W6.C). ★ **This item is now a NUMERICS-MOVING item under the sequencing rule above**  ✔ **DONE 2026-11-27.**  ⚠ **PLAN/TASK CORRECTION — the mechanism is NOT cancellation.**  `1 − κ` is **EXACT** for `κ ≥ ½` by Sterbenz's lemma, so no `log1p(−κ)` is called for.  The real defect is **REPRESENTABILITY IN κ ITSELF**: the f64 spacing just below 1 is `2⁻⁵³ ≈ 1.1e-16`, so a κ near 1 carries only as many significant digits of `1 − κ` as that spacing allows — and none once `1 − κ < 1.1e-16`.  ⇒ the cure is not a stabler subtraction but **never materialising `1 − κ` at all**.  ★ **SHIPPED: the HR in LOGIT space.**  With `t = logit(κ)`, `log κ = −softplus(−t)` and `log(1−κ) = −softplus(t)`, so the ratio telescopes to `(softplus(t)+softplus(−t)) − (softplus(t′)+softplus(−t′))` — exact, branch-free in κ, **no threshold and no fitted constant** (the `\secref{logspace}` #193/#196 shape).  Single-sourced per tier (`numerics::math::kappa_logit_slide_log_hr` / `mathutil.kappaLogitSlideLogHR`) and applied at **all FOUR matched sites** — 2 Rust (`engine/target.rs` base, `engine/state.rs` mixdom) and 2 TS (`indel-rates.ts`, `mixdom-train.ts`).  ✔ **MEASURED against 60-digit mpmath at the production σ=0.3:** shipped-vs-new relative error 6.5e-15→1.1e-16 at κ=0.909 (the model default λ/μ), 2.4e-13→7.5e-16 at 0.999, 1.5e-10→1.4e-15 at 1−1e-6, 4.3e-07→6.8e-15 at 1−1e-9, **2.8e-04**→2.5e-14 at 1−1e-12 — and at κ=1−1e-15 the shipped form fails OUTRIGHT (non-finite).  ★★ **AND THE BLAST RADIUS IS ZERO, MEASURED:** 4 configs × 200 iterations **with the κ move firing and accepting** (5/7 accepted, 65-74 distinct logL) are byte-identical pre-vs-post, because a ~2e-7 HR shift flips an accept only with probability ~2e-7 per proposal.  ⇒ it remains a float-mover in PRINCIPLE (so its pre-freeze sequencing stands) but it re-baselines NOTHING today.  ⚠ **The first high-κ measurement was VACUOUS and the acceptance table caught it** — `indelKappaSlide` had no row at all, because `--weight-indel-rate`/`-r` dominate the selection; forcing `--weight-indel-kappa 1 --weight-indel-rate 0 --weight-indel-r 0` is what made the cell real.  GATES: the FULL `engine-logsub-parity` backstop **1019/1019, every `maxHRΔ` exactly `0.00e+0`** (the certifying measurement for a shared-form change: had only Rust been edited, these 1019 cases are what would have gone red); cargo **376** (+3: a bit-identity pin against 9 TS-dumped values, an exact-zero identity-proposal pin, and a comparison against the shipped expression that states the DEFECT rather than a number somebody would re-baseline) |
| W6.A-14 | **Pattern-8 message corrections.** `OWNER_CAPS`'s mutsel row (`move_classes.rs:518`) and `native-cli-mutsel-topology.test.ts:20-22` both still assert a live "known native-vs-TS K=4-MTM divergence under investigation" | XS | ⚠ **the briefing's "DIRECT CONTRADICTION" RESOLVES in favour of byte-identical, and no re-measurement is needed:** `native-cli-default-weights-parity.test.ts:130-131` carries a LIVE `{ name: '--sample-mutsel (DEFAULT weights ⇒ reattachMtm live)', expect: 'parity' }` cell, and at default weights reattachMtm IS the mover. A passing differential gate outranks two prose notes | a text correction, not a measurement. ★ But it is a USER-VISIBLE `die()` message asserting a false fact — the Pattern-8 class CLAUDE.md names |
| W6.A-15 | **`--time-tree` auto-imply fired SILENTLY natively** where TS prints `impliesTimeTreeMessage` — **FIXED 2026-11-29**, unblocked by W8-7b widening the descriptor struct. ✔ MEASURED before: `--yule` / `--birth-death` / `--fbd` all exit 0 with **EMPTY native stderr** against a one-line TS note. ⛔ Not cosmetic — that note is how a user learns their run just became a DATED time-tree analysis, which changes what every output MEANS. ✔ AFTER: byte-identical to TS on `--yule`/`--fbd`/`--masco`, and `-q` still silences it (TS gates on `!quiet`). ★ The message is **DERIVED** from the registry, so the 12 wordings cannot drift; only the flag→field binding is local, which clap forces (each flag is its own named field) — so a cargo guard pins the POPULATION of priors carrying a message and fails naming the `if/else` chain as what to update | XS | ✔ native stderr == TS stderr; guard proven to bite | ★ an `if/else` chain is faithful ONLY because tree priors are mutually exclusive — TS's `selectTreePrior` refuses two at once, as does the native census |
| W6.A-16 | ★ **FSA pair subsampling: a LIVE native-vs-TS divergence in a shipped path** (= `spec-s4` / **S-S3**'s part (ii)). `fsa/pipeline.rs:719-720` passes `select_pairs(n_seqs, &mut rng, strategy, 16, 2.0)` under a comment claiming those are "defaults the pipeline leaves unset" — ⚠ **MEASURED FALSE**: the TS caller leaves `c` UNSET, so `pair_selection.ts:119` takes the AUTO arm `c = AUTO_TARGET_DEGREE / ln N` with `AUTO_TARGET_DEGREE = 22`. At N=20: TS `c = 7.34 ⇒ p = 1.10` saturates to FULL pairs; Rust `c = 2.0 ⇒ p = 0.30` | S | **needs a >16-sequence TREELESS fixture** (⇒ shares W5-3; see §4.4's two-dimension requirement) | **FIX = pass the TS auto rule and DELETE the false comment.** Reachable from `init` (`commands/init.rs:16`) **and** from the treeless `mcmc` warm start (`model.rs:291`). ⚠ **Invisible to every current gate**: the only `cli/init` cell sits on a fixture where all three `--aligner` values give the SAME sha256. ★ The TS source itself rejects the constant-c rule by name: "c=2 … **starves the annealer and collapses deep MSAs to ≈1 residue/column**" — so this is a mis-score, not a tuning preference. ⚠ Not contradicted by the old plan's "`mcmc` REFUSES unaligned input": that statement is about the `--aligner` FLAG being `init`-only; the pair SELECTION still runs on the treeless warm-start path |

#### W6.B — unported capability ⇒ ★ **FUNDED (D-C). This is now the critical path's long pole.**

### ★ OWNER DECISION (2026-11-22) — D-C: NO CAPABILITY LOSSES. W6.B IS FUNDED.

> *"Again, same answer. Yes it's a big task but we need to do it. No capability losses."*

⇒ **T-20 #14 is answered: FUND W6.B.** W6.B hard-blocks W10 (the graph edge `W6 → W10`) and carries
acceptance condition **D11**, whose wording is now "every capability reachable from the TS CLI at HEAD is
reachable NATIVELY" rather than "…or carries an approved loss entry".

⛔ **AND THE PLAIN CONSEQUENCE, stated loudly because it reorders the programme: `--families` /
`--family-workers` / `--shared-tree` / `--shared-topology-{moves,beta,mtm}` was XL at 0% ported — ★ `--families`
SHIPPED 2026-12-19/20 and `--shared-tree` 2026-12-21, so what remains is `--family-workers` (S) and the
shared-TOPOLOGY half (M).  The original framing was
ON THE CRITICAL PATH. Phase E slips by the length of this table.** The pre-decision draft could have
shipped the retirement with the whole table silently refused; it cannot now. The XL/L items the decision
funds, named so the size is not re-discovered later:

| Funded, by size | Items |
|---|---|
| **XL** | ~~`--families` / `--shared-tree`~~ (BOTH SHIPPED; what remains is `--family-workers` at S and the shared-TOPOLOGY half at M) — **and** `owner-fixed-alignment-narrowings`, the largest item in the ~28-row tail below |
| **L** | `--auto` / `--chains` / `--asdsf`; `--rung-concurrency > 1`; the 9 missing native RESUME models; the 6 missing native `--replica` models |
| **M** | `--adapt-ladder`; `--s-coup` / `--ladder-coup`; `--replica` × readouts; `--replica` × `--checkpoint`/`--resume`; periodic `--snapshot-interval`; ~~`--bmtr-defer-pendant`~~ (SHIPPED 2026-12-20); finite `--forward-memory-budget`; `--weight-cat-topology` + TKF-DP co-sampling; ★ **and the four S rows RE-SIZED here on 2026-12-07** — `--subst-model` (the fixed-matrix branch), `--nn-log-trajectories`, `--diagnostics-json`, `--manifest`; each row below carries the measurement that moved it; ★★ **and the TWO rows ADDED 2026-12-29 by the fixed-profile-mixture lift** — `-m <profile-mixture>.json` × a SECOND substitution owner (`--sample-cat` / `--sample-raser` / `--sample-raser-persite` / `--partition` / `--mixdom`; the reference's law is an OVERRIDE, the native engine asserts mutual exclusion) and `--summed-out-msa` × the same fixed mixture. ⛔ They are ADDITIONS caused by a capability SHIPPING: the blanket refusal on the plain chain had made every one of these compositions unreachable, and lifting it made six reachable at once — all six MEASURED to panic at exit 101 against a reference that exits 0. Port-debt I-37 |
| **S** | TS-exact `manifestDigest`; ★ **`mcmc --output`'s ARITY** — native REQUIRES it, the reference's is optional, so `evolmoves launch` cannot run an `import`-produced manifest at all (MEASURED 2026-11-24, found by W1-5).  Needs the reference's no-`-o` behaviour measured for three sinks: the history, `--samples`, and `--rate4site`'s report prefix |

★ **The three-disposition register (W10-5) SURVIVES THE DECISION but its job changes.** It is still the
D11 artifact and it must still cover every one of `commands/mcmc.rs`'s ~45 by-name refusals — but:

| Disposition | Status after D-C |
|---|---|
| **PORT** | ★ the DEFAULT, and now effectively the only one. Each row needs a size + a sequencing note |
| **PERMANENT NARROWING** | ⛔ **EMPTY BY DIRECTIVE.** A proposed entry here is a request for an explicit owner EXCEPTION against D-C, not a disposition an agent may take |
| **DROPPED-BECAUSE** | ⛔ **EMPTY BY DIRECTIVE except where the PREMISE IS DEMONSTRABLY GONE** — a `__data__`-only TS path, or a surface omitted by a pre-existing directive. The ONE standing exception is **`--sample-dynfield` + its 26-flag family**, which is a pre-existing owner directive (§0 "Stays"), NOT a loss incurred here. `--trace-dashboard` likewise (post-run tooling, deliberately not ported) |

★ **DIVERGENCES FOUND WHILE CERTIFYING CELLS.**  ⚠ The heading was first written as *"TS-side defects —
the NATIVE tier is correct, so these are things NOT to port"*, and an adversarial review measured that it is
true of the FIRST row only: the second is the native tier narrowing.  Each row therefore carries its own
attribution rather than inheriting one from the heading.  §4.5 already says a TS defect belongs in this register rather than in a cell; these two were
measured by W1-5 and are recorded so a later faithfulness pass does not "fix" the native tier onto them.

| TS defect (MEASURED) | Mechanism | Why no gate saw it | Disposition |
|---|---|---|---|
| **F2.10 minimal realign envelope: the reverse density is scored under the FORWARD pin set** — `pruneGraftAlignForward` builds ONE pin set from the base history and threads it into BOTH the forward `SplitAndAlign` and the reverse `logSplitAndAlignProbDecomposed`.  A transition where the realign CREATES a pendant match is accepted with positive probability against a reverse kernel that would PIN that match and therefore has `q(H'->H) = 0`.  **A detailed-balance violation.** | Pins are a subset of the EXISTING matches of `a_jx(H)` (`pendantPersistence` filters `GetPair(msa, j, x).getPairs()`), i.e. the pin set is a function of the very alignment the realign RESAMPLES — so the old path satisfies it BY CONSTRUCTION and `logAlignNodesProb`'s membership guard can never fire on it.  The commit that landed it (`95ea1dcc`) states the DB argument as *"the pin set is a pure function of the invariant attachment {i,j,k,l,n,x} — never the sampled guide"*: the second clause is true, the first is not.  Per-frame re-resolution via `MakePairGuide` makes the two FRAMES agree inside one call; it says nothing about the two KERNELS. | `_stat_db_minimal_envelope` is a FLUX gate and its fixture `makeH0` is fully matched and ungapped (its own comment says so) — ✔ MEASURED **0 of 738** moves on it create a pendant match, so the asymmetric event never occurs there.  A flux gate can hint, not prove ([[reason-dont-experiment-for-db]]). | ✔ **FIXED IN RUST (2026-12-12/13), NOT in TypeScript** (owner directive: the TS is close to retirement, so only the Rust is tested and fixed).  `engine/topology/regraft.rs` builds `pin_cols_rev = cross_topology_persistent_pin_columns(&h_prime, x, i, k, flank_erode)` — the reverse kernel's OWN pin set, over ITS target edge — and passes THAT to the reverse density.  ⛔⛔ **THE ORIGINAL ROW'S CLOSING CLAIM WAS FALSE AND IS RETRACTED:** *"The class then self-rejects (`log_prob_align_rev = -inf`, HR = 0), which is DB-safe"* holds at **K=1 ONLY**.  `reattach_weight` carries the reverse density in the home weight's DENOMINATOR, so `-inf` sends `w_home` to `+inf`; the shipped `if w_home.is_finite() { w_home } else { NEG_INF }` mapped that to weight ZERO, `log_sum_exp` DROPPED it, `log_zr` stayed finite and the move ACCEPTED against a true `q(H'->H) = 0`.  Reachable only through a K>1 reference set — i.e. `reattach_mtm_move` at its default `--pendant-tries 4`, the default topology mover and the only K>1 kernel the envelope is wired into.  ✔ MEASURED on BB12029: 721/5148 accepts vs 31/5172 full-envelope (23x) and a ~160-nat fall from a high-posterior start.  Found by adversarial review.  Fixed by preserving the sign of the infinity; gated by `a_zero_reverse_density_forces_a_reject_at_every_k` (deterministic, no chain/seed/threshold).  ⚠ **Two further corrections, same row:** the pin PREDICATE was also wrong — `{j,x,e,i,k}` with `e` the NEAR endpoint is simultaneously too strong (both of `i,k` is the INVARIANT-set condition, needed only if one declines to recompute the reverse) and too WEAK (sigma-invariance needs BOTH endpoints of the split edge, and the near one supplies one).  The correct predicate is `{x, FarEndpoint(x, l, n)}`.  And `doc/tex/main.tex` itself was wrong: it asserted both *"present in BOTH BuildMSA(H) and BuildMSA(H')"* and *"each frame re-resolves the SAME invariant columns"*, which contradict.  Spec amended 2026-12-12/13 (`\secref{minimalrealignenvelope}` + new `\algoref{pincolumns}`); record in `doc/proposals/minimal-envelope-pin-set-is-state-dependent.md`.  ✔ **TYPESCRIPT FIXED TOO, 2026-12-17 — the owner REVERSED the tier-divergence directive**: *"I'd rather be retiring typescript code (or tests) rather than fixing it in parallel, but I think in this case fixing it is probably correct just in case we need to test something else against it"*, then, on the alternative of pinning the divergence in the gate: *"asserting a divergence is mad"*.  ★ The port is all THREE defects, each already documented in the TS source as known-unfixed: the pin PREDICATE (`{j,x,NEAR,i,k}` → `{x, FAR(x,l,n)}`), the single pin set (forward from `H` over `(l,n)`, reverse from `H'` over `(i,k)`), and `wHome` (`+inf` PRESERVED ⇒ `log_zr` non-finite ⇒ REJECT, where `Number.isFinite(wHome) ? wHome : -Infinity` recorded weight ZERO and let the move accept against a true `q(H'→H) = 0`).  ✔ §X2 21 failing → **39/39**, §X1 2 → **36/36**, `_stat_db_minimal_envelope` 7/7, default-path suites 136/136.  ⚠ **AND THE §X1 HALF CORRECTS A SPLIT I HAD MADE**: I filed §X1 (`maxHRΔ` EXACTLY 0 with one accept differing) as a SEPARATE cause from §X2's 14.8-nat density gap.  It is not — the `wHome` sign bug is not pin-specific: any `-inf` reverse density sends `wHome` to `+inf`, and the membership guard fires on a FINITE BAND with no minimal envelope at all.  One fix closed both, and the fix proved it rather than the reasoning.  Gates: `minimal_envelope_reverse_pin_tests` (a CONSTRUCTED fixture, not a search: one inserted x-residue, every other column full) + a source guard proven to bite. ⬜ FOLLOW-UP (mixing, not correctness): the self-rejects sit at HR = 0; making the matches at pins OPTIONAL would raise them off zero.  DB holds either way. |
| `import`'s manifest reports **`evolmovesVersion: "0.0.0"`** for every `npx tsx` invocation (native: `1.0.0`) | `readEvolmovesVersion()` resolves `package.json` through **`__dirname`**, which does not exist under ESM — `package.json` is `"type": "module"`, so the `try` throws and the `'0.0.0'` fallback returns.  ★ Under **jest** the same function returns `1.0.0` (jest transforms to CJS), which is why `cli.test.ts` only asserts `typeof === 'string'` | the ONLY gate comparing those bytes (`native-cli-import-manifest`) **rewrites both sides to `"<V>"`** before comparing — a redaction is blind to a divergence in the field it redacts, which is the §4.5 shape in miniature | ⛔ do NOT port the fallback.  The native read is compile-time-anchored (`CARGO_MANIFEST_DIR`) and cwd-independent ⇒ it is the correct behaviour.  W1-5's `--no-provenance` DISSOLVES the divergence for the frozen cell (both tiers omit the field) but does not fix the TS bug |
| ⚠ **NOT a TS defect — RE-ATTRIBUTED.** TS `import -q` prints the **"Wrote N file(s) to …"** block + the `launch` hint; the native prints NOTHING (native stderr 0 bytes vs 7 lines) | the block sits outside the `if (!opts.quiet)` guard in `ts/cli/evolmoves.ts` — but each tier matches its OWN help: TS's `-q` says *"Suppress the warnings / unsupported-construct report on stderr"* (narrow, which is what it does), the native's says *"Suppress the stderr notes"* (broad) | no cell or suite asserted a QUIET run's stderr content — `import-A` runs `-q` and never reads stderr at all (the same blindness W1-4's critic found from the other side) | ⚠ **OPEN faithfulness divergence, direction UNDECIDED.** Under *"TypeScript is the executable spec until retirement"* the NATIVE is the tier that narrowed, so the entry belongs in the PORT column, not here as a reference bug; the first filing said *"the native tier is correct"* and an adversarial review measured the opposite |
| ★ **`ts/ledger/epoch.ts` STAMPS a checkpoint format version and NEVER VALIDATES IT.** `SerializedCheckpoint { version: 1; … }` (`:291`), written at `:312` — and `grep version` in that file returns **exactly those two lines** | the literal-`1` TYPE makes it exact at COMPILE time inside TS, which is no protection at all for a checkpoint read from disk or from DynamoDB: the value is `as`-cast on the way in | nothing reads it, so there is nothing to be wrong; the ledger's own determinism harness replays checkpoints it just wrote | ⚠ **RECORDED, not fixed.** It is the DIRECT counterpart of the native `Snapshot` and supplied W6.D-3's field name and starting value, so the native is now the stricter tier BY ADDITION (a validation the reference lacks), not by narrowing anything. Whether the ledger should validate it is a W9-16 question (the ledger-determinism harness moves onto wasm there), not a faithfulness one |
| ★ **the native `launch` accepted five manifest shapes the reference refuses by name, one of which reached the CHECKPOINT WRITER** | see **W6.A-17** | — | ✔ **FIXED 2026-11-25** (W6.A-17).  Listed here only so the register's reader is not left thinking the manifest envelope is still unvalidated |
| ★ **a DUPLICATE internal-node name silently MERGES two clades — in BOTH tiers** (`((A,B)X,(C,D)X)R;` parses to **6** nodes, not 7, with all four leaves on one `X`; exit 0, no warning) | `ts/tree.ts parseNewick`'s `getNodeId(name)` memoises `nameToId`, so the second `)X` returns the id already assigned to the first and the two internal nodes collapse into one. Leaf names have the same exposure | no gate ever parsed a duplicate-named Newick — `native-cli-ordered-edges.test.ts`'s four fixtures all have distinct names, and the suite's question was ORDER, not identity | ⛔ **NOT FIXED — tracked as issue #67.** ✔ MEASURED 2026-11-27: the native reproduces it exactly over 11 shapes, so it is a FAITHFUL port, and fixing it is a two-tier BEHAVIOUR change (every duplicate-named Newick in the wild re-parses), not a port repair. **PINNED** meanwhile as the one `well_formed: false` fixture in `rust/src/io/newick.rs::ordered_edges_contract`, so it cannot drift unnoticed |

⛔⛔ **RETRACTED IN FULL (2026-11-25, same day): "THE AUDIT TIER IS NOT CARGO-FEATURE-INDEPENDENT"
WAS FALSE.  The Audit tier IS cargo-feature-independent, measured two independent ways.  The defect
was mine, in this register.**

The retracted claim read: *"under `cargo test --release --features "cli gpu"` …  the `mcmc/base-dna`
trajectory digest reads `3596ac42a66ac461` against a frozen `3596ac42a66ac460`, i.e. ONE ULP, with
`exec_mode: Audit` … If enabling a cargo FEATURE moves an Audit float, then "reproducible" carries an
unstated qualifier, and the `wasm-f64` ledger tier's re-runnability claim inherits it."*  It was
filed as *its own investigation*, so it would have cost a bisection.

✔ **WHAT IS ACTUALLY TRUE, MEASURED.**  Two binaries built from one source, differing ONLY in the
cargo feature (identical rustc/LLVM, `target_features fxsr,sse,sse2`, `fma_enabled: false`, empty
RUSTFLAGS, identical profile knobs, identical `float_deps`):

| | `--features cli` | `--features "cli gpu"` | frozen cell |
|---|---|---|---|
| `mcmc/base-dna` trajectory digest | `3596ac42a66ac461` | `3596ac42a66ac461` | `3596ac42a66ac461` |
| `out.sto` · `trace.tsv` · `move-stats.tsv` | — | **byte-identical** | |
| `golden verify` over all 44 cells | `KNOWN DEFECT=3 OK=41` exit 0 | **identical output** | |

Deterministic over repeat runs (3× cli, 2× gpu).  Independently corroborated by disassembly:
`ReversibleExp::exp_at` is **1525 instructions, identical on both sides** modulo five RIP-relative
constant-pool addresses — `vfmadd 0`, `ymm 0`, `mulsd 9`, `addsd 15` on each.

★ **THE REAL DEFECT, now fixed:** `golden_mcmc.rs:444` asserted
`detail.contains("toolchain provenance: IDENTICAL")`.  `build_info.rs:126` compares `cargo_features`,
and `BuildInfo::current()` is evaluated **in the verifying process**, so a `cli gpu` build makes the
provenance differ and that one assertion fail.  It was **the ONE place in the repo where a provenance
field decided pass/fail**, which `rust/build.rs`'s own module docs forbid (*"diagnostic context,
EXCLUDED from the golden pass/fail comparison"*).  The assertion is now branch-aware against an
INDEPENDENT whole-struct comparison (not `differing_fields`, which would be self-referential), and the
other branch is pinned by a new constructed-difference test so it cannot go dead on a canonical build.
⚠ `exec_mode` is in that block too and is a process GLOBAL, so the old assertion was equally sensitive
to an `ExecModeGuard` leak from a concurrently-scheduled test — a second unstated premise.

⛔⛔ **HOW I GOT IT WRONG, because the mechanism is reusable and cheap to repeat.**  `…460` was never
produced by any build: it is **the control test's own synthetic perturbation** — `golden_mcmc.rs:428`
flips the last nibble of the frozen digest precisely so the harness has something to notice.  I read
the digest line out of the panic message of a **different assertion** (the provenance one) and
reported it as an engine measurement.  ⇒ **A panic message prints the whole report, not the failing
predicate.  Identify WHICH assertion failed before attributing the numbers it happens to display** —
the three control tests in this file each print a full multi-line report, and only one line of it is
the thing under test.  A second tell I had and did not use: a genuine engine divergence would have
failed `golden verify`, and it never did.

✔ **THREE REAL FINDINGS SURVIVE the retraction, all shipped or recorded:**

| | |
|---|---|
| ✔ **FIXED — a clippy coverage hole** | `src/wgpu_host.rs` + the whole `src/wgpu/` subtree are OUR source behind `#[cfg(feature = "gpu")]`, so **no clippy invocation had ever compiled them** and the det-math seam-guard had never looked at them once.  ⚠ Why it matters rather than being tidiness: MEASURED, a `gpu` build **LINKS `libm.so.6`** and imports ~12 double-precision symbols (`exp`, `log`, `pow`, …) via naga/glow/ash, where the `cli` build imports **ZERO** maths symbols — so a bare `f64::exp` escaping the lint would bind the SYSTEM libm on exactly the build the lint could not see.  CI now runs a **third** clippy invocation at `--features "cli gpu"`; it passes, i.e. the hole was real and is empty |
| ✔ **FIXED — a Pattern-8 claim inside the correctness seam** | `detm.rs` and `clippy.toml` both stated `powi` is *"IEEE-754 correctly-rounded"*.  It is not an IEEE-754 operation at all: `llvm.powi` expands to a multiplication chain whose association is an optimisation decision.  The false claim is what kept a target-dependent primitive **unbanned** while its sibling `powf` was banned all along — `x.powi(3)` would have sailed past the guard.  Now banned (proven to bite); the one call site, a `0.5·2^i` grid, is repeated doubling, which IS exact |
| ⚠ **RECORDED, not fixed — minting from a non-canonical build** | `golden.rs:3139` / `golden_probes.rs:1717,1727` stamp `BuildInfo::current()` into a cell, so minting from a `cli gpu` build would freeze `cargo_features: ["cli","gpu"]` and make the provenance differ **for everyone else, permanently**.  Same for a `wasm`-feature build (`build_info.rs` pushes that too).  Left as a register entry rather than a guard: a mint is already deliberate and `--reason`-gated, and W10-3's R-D diagnostic PRINTS the profile on every verify |
| ⛔ **CONSIDERED AND DECLINED** | hoisting the `#[cfg(feature = "gpu")]` block out of `engine/likelihood.rs:1334` into a cfg-paired `fn` so the Audit body is literally the same tokens in both builds.  It genuinely grows `log_sub_history` **568 → 1509 instructions** — but the float-bearing callees are byte-size-identical and the instruction census is unchanged (`vfmadd/ymm/mulpd/addpd` all 0 on both), and with `fma_enabled: false` + SSE2-only LLVM has no legal reassociation available anyway.  A hot-path edit plus a full backstop re-run, to make structural a property already measured to hold |
| ⚠ **Operational foot-gun, still true** | `cargo test --features "cli gpu"` writes to the SAME `rust/target/release/evolmoves` the 73 `native-cli-*` suites spawn, so running the gpu tier silently swaps the binary under every one of them. Both `--gpu` gates in `native-cli-flag-surface` are feature-AWARE for this reason and say which build they need |

★ **A THIRD DIVERGENCE CLASS, found by W6.A-6 and MEASURED: FLOAT FORMATTING AT AN EXACT TIE.**

Rust's `{:.3}` rounds **half-to-EVEN**; JavaScript's `toFixed(3)` rounds **half-AWAY-from-zero**.  At a
value that lands exactly on the .0005 boundary the two tiers print different digits from the SAME
number.  ✔ MEASURED both ways: `4.0625` → Rust `4.062`, JS `4.063` (and `4.0615`/`0.4375` agree, so it
is the tie and nothing else).  ✔ Observed in the wild: modelless `calibrate-weights` at seed 42 prints
`esjd 4.062` natively and `4.063` from the reference, while **`topoESS`, `accept%` and `frozen%` are
identical at that seed and every statistic is identical at seeds 7 and 11** — i.e. the CHAIN agrees and
only the rendering differs.

| | |
|---|---|
| **Scope** | **30** `{:.N}` sites across `analysis/{consensus,consensus_alignment,model_finder}.rs` and five `commands/*.rs` — a CLASS, not one table |
| ⛔ **Why it matters for this programme** | it is invisible to every gate TODAY (no cell freezes a rendered table), and it becomes a **false ENGINE CHANGED** the moment one does — W3.A's subcommand tranche is exactly that.  A reader meeting it will diagnose the engine, because that is what the verdict says |
| **Disposition** | **PORT-adjacent, not a capability loss.** Either freeze the native rendering as the answer (the native is the spec after retirement, so its rounding simply IS the rule) or give the renderer an explicit half-away helper.  ⚠ The CHOICE must be made BEFORE a cell freezes a rendered table, not after a red verify |

⚠ **Two rows in the ~28-item tail need re-reading under D-C, because their disposition was going to be a
narrowing:** finite **`--max-branch-length`** (a PINNED **TS** defect — TS mis-carries `logL` across a
cap reversion, so "port it" means port the CORRECT behaviour and retire the pin, which D-C makes the
required direction and which becomes FREE the day TS is gone); and the five **`summed-out ×`** narrowings
(whose own sibling, `--summed-out-msa --gtr`, is D-L — now DECIDED as *fix the scoring, keep the
composition* — so they must be sequenced after it, not before: its root-cause bisection may well explain
some of them, and ⛔ D-L does NOT itself decide them, §3 W6.A-2's closing note says so).

⚠ **THE TABLE BELOW IS THE LARGE ITEMS ONLY — it is NOT the refusal inventory.** Measured against the
2026-10-26 inventory, the native binary refuses ~45 items by name and that table carries ~17 of them.
⛔ **Every refusal needs a CAPABILITY disposition, which W3.A-7 does not supply** (W3.A-7 gives each
refusal a CELL — "it still refuses, with this message" — which says nothing about whether it SHOULD; and
under D-C, for all but the two directive exceptions, a refusal cell is a TEMPORARY freeze of a state the
programme is committed to changing, which W10-1's manifest must say per cell). The complete register is
**W10-5's re-scoped #170**.

★ **~28 items are absent from the table below with no disposition yet — the register must cover them all,
and under D-C almost every one of them is a PORT:**
`owner-fixed-alignment-narrowings` (XL, the largest), `checkpoint × adapt-weights`, finite
`--max-branch-length` (⚠ a PINNED TS defect; under D-C it is a **PORT of the CORRECT behaviour** + retire
the pin, and it becomes free the day TS is gone — NOT the "permanent narrowing while TS exists" an earlier
reading allowed), ~~`adapt-weights` with an untracked move~~ (★ **CLOSED 2026-12-25** — the last two members, the DATED pair `timeValidSlideMtm`/`timeValidSlide`, are now tracked; the table IS the reference's full REACHABLE `mwInitial`, the only absentees being `alignBranchFull`/`alignNodeFull`, MEASURED unreachable on both tiers.  ⚠ Its blocker was TRUE — the dated weights really are carried on the `mode2_json` wire — so the fix crossed that boundary rather than re-describing it), `slice-branch × owner`,
`rate4site × column owner`, the five `summed-out ×` narrowings, `owner × trait-ctmc`,
`gaps-as-missing × m·A`, `extended-obs × m·A`, `treeless-electric-monk`,
`{mutsel,cmixture} × Mode-2 dated topology`, `branch-site-omega-alignsubtree` + the `moving` wire,
`cat-alignsubtree-local-envelope`, `class-weight-param × mixdom`, `reattach-attach nn`, sparse-Q
`partition-unlinked-gtr`, `fbd-sampled-ancestor-move`, `plain-cmixture-model-path`,
`final-target × cmixture` (★ the **folded mixture** half SHIPPED 2026-12-27 — `--gamma`/`--invariable` are byte-identical on 12 cross-tier cuts; what survives is `--weight-slice-branch > 0`, refused on a REFERENCE defect, GitHub #77), `bare-codon-q-no-owner`, `leaf-annotations`, non-default
`trait-kind`, `max-seconds`, `ledger-tier`, `manifest-inline-emit`, `diagnostics-json`,
`tabulate-time-grid`, `samples-v2-per-draw-params` (★ **NARROWED 2026-12-25 from 21 flags to 5** — see its table row below).

| Item | Size | Evidence |
|---|---|---|
| ~~`--families`~~ **SHIPPED 2026-12-19/20** / `--family-workers` (**S** — parallelism only) / ~~`--shared-tree`~~ **SHIPPED 2026-12-21** (mode B: one tree, per-family rate multipliers; byte-identical on 6 configs, gate `native-cli-shared-tree.test.ts` 10 cells) / ~~`--shared-topology-{moves,beta,mtm}`~~ **ALL THREE SHIPPED 2026-12-28** (`moves` with `--shared-tree`; `beta` byte-identical cross-tier at β = 0/0.1/0.2/0.3; `mtm K` 9-of-9 byte-identical at K ∈ {1,2,3,4,5} × β ∈ {0,0.2,0.5}, with 9 of 9 reaching a different topology than the input) | ~~XL~~ → ~~**M + S**~~ **DONE except `--family-workers` (S, parallelism only)** | refusals at `commands/mcmc.rs:111/114/117/161`; TS impl = `ts/multifamily-mcmc.ts` + `multifamily-sharedtree.ts` + `family-worker-pool.ts` + `family-worker.ts`. ⚠ `roadmap.md:78` reads F2.8 as `~` with only "hierarchical/global SBC" remaining — because it IS shipped **in TS**. ⚠ The *"The Rust side is 0%"* note that stood here is RETIRED — measured, the Rust side of F2.8 is `--families` + `--shared-tree` + all three `--shared-topology-*` knobs, i.e. everything but `--family-workers` and cross-family override-SHARING |  ★★ **RE-MEASURED 2026-12-25 — the row is CONFIRMED, all THREE flags, and the refusal stays as written.**  ✔ On a 2-family DNA collection (`--shared-tree`, `-n 120 -s 42`) `--shared-topology-moves` 1 and 4 each change BOTH families' output, and at `moves 4` both `--shared-topology-beta 0.5` and `--shared-topology-mtm 3` change it again — so none of the three is decorative.  ★★ **AND THE ABSENCE HALF OF THIS PARAGRAPH IS NOW RETIRED — all three SHIPPED on 2026-12-28.**  Its first half stays because it is what PROVED the gates are non-vacuous: a flag measured to change both families' output is a flag a byte gate can certify.  ★ The useful second half: ✔ at the DEFAULT `moves = 0` the other two are measurably INERT (byte-identical to the no-flag run), so they COULD be accepted there.  ⛔ They are deliberately not: a tuning knob for a feature the user did not enable is the `--chains` / `--asdsf` case, not the `--auto` one — nothing of the user's intent is delivered either way, so refusing is the louder direction (issue #159).  ⚠ Do NOT re-derive this as a narrowing opportunity.
| `--auto` / `--chains` / `--asdsf` (multi-chain ASDSF) — ★★ **NARROWED 2026-12-25 on a measured inertness matrix.** The reference computes `useAsdsf = autoMode && !replica && targetESS === undefined`, so the unported ASDSF stop is reached ONLY by a BARE `--auto`; ✔ MEASURED on the reference, trace AND `-o`: `--auto --target-ess N` == `--target-ess N` alone, `--replica --auto` == `--replica --auto-burn-in`, and `--chains 7 --asdsf 0.001` inert on both paths. ⛔ The `--replica` leg needed a BITING cut — at `-n 120` the Geweke cut is 0 and all three legs agree, which reads as `--auto` being inert there and is FALSE; at `-n 40 -s 42` the cut is 19 of 41 and they separate. `--auto` is now ACCEPTED on both redundant paths (`auto_burn_in || target_ess.is_some() || auto`, where `|| auto` is load-bearing for `--replica --auto` alone); `--chains`/`--asdsf` stay refused UNCONDITIONALLY as a declared posture — the reference IGNORES them outside the ASDSF arm, so a user gets one chain on either tier and refusing is the louder direction (the `--shared-tree`-alone shape) | L | `commands/mcmc.rs`; TS impl `ts/multichain-mcmc.ts`; gate `native-cli-auto-hands-free.test.ts` (7 cells: 3 reference PREMISE, 2 cross-tier PARITY, 2 refusal) |
| ~~`--samples` × a sampled owner~~ ★★★ **v2 SHIPPED 2026-12-25 — the row RETIRES.**  Its two-day history is the shape worth keeping: the guard named TWENTY-ONE flags on the stated ground that a conservative over-refuse *"is safe"*, ✔ sixteen were ALREADY byte-identical (an owner whose latent is not in the reference's CLOSED twelve-slot `SAMPLED_PARAM_SLOTS` writes no param line at all), it narrowed to five, and then the five were implemented.  ⛔ THE PORT IS `capture_sampled_slots()` PER THINNED DRAW — not the existing `sampled_scalar_params` row, which speaks the TRACE COLUMN vocabulary (`indel.lambda`, `rates.pInv`) where the reference's file speaks SLOT names (`indel.rates` as one three-element slot, `rates.invariantFraction`); reusing it would have meant a second hand-maintained mapping between two vocabularies.  ⛔⛔ AND FOUR OF THE TWELVE HAVE NO RESIDENT: the first cut used the capture alone and split exactly along ownership — `--gtr` and `--sample-cmixture` byte-identical, `--sample-indel` / `--gamma` / `--invariable` emitting NO line at all — which is the I6b census read back (`indel` and `sub_mix` are among its *"genuinely-unowned"* names).  Those four are synthesised from engine state, and ⚠ the presence predicate is the STRUCTURE flag not the value: `--invariable` SEEDS `p_inv = 0`, so a `p_inv > 0` test drops the slot from every draw before the first accepted slide (the Batch-C ⑨ trap). | ~~M~~ → ~~S~~ → **DONE** | `commands/mcmc.rs` + `engine/run.rs` + `engine/slots.rs`; gate `native-cli-samples-owner-scope.test.ts`; ✔ 13 of 13 cross-tier cells byte-identical on the samples file AND `-o`, incl. two multi-slot combinations |
| `--rung-concurrency > 1` (the PARALLEL replica rung path) | L | `commands/mcmc.rs:167`; TS has it fully (`ts/replica-worker.ts` + the leafAnnotations channel, task #69) |
| `--adapt-ladder` | M | `commands/mcmc.rs:170` |
| `--s-coup` / `--ladder-coup` (the T_coup replica axis, DP-7) | M | `commands/mcmc.rs:173` |
| native resume model coverage: `--partition`, C-mixture, MixFrag, trait-CTMC, electric-monk, `--bdmm`, `--masco`, `--seir-phydyn`, Mode-2 × a substitution owner | L | `commands/mcmc.rs:2623` enumerates the supported 11; `MoveChainOut` already produces several needed values (`final_site_nu`, `final_tkfdp_*`, `final_ancestral`) — only the `Snapshot`/`resume_*` plumbing is missing for those |
| native `--replica` model coverage: Mode-2, every per-column owner, electric-monk, MixFrag, trait-CTMC rungs | L | `commands/mcmc.rs:2754-2758`; owner rungs additionally need result-level T_sub owner tempering |
| `--replica` × readouts — ★ **FOUR OF THE SEVEN ARE NOW PORTED.** `--trace`/`--samples` shipped 2026-12-21; `--target-ess` + `--auto-burn-in` shipped 2026-12-25, and ⛔⛔ **BOTH of their refusals' stated reasons were MEASURABLY FALSE.** `--target-ess`'s said *"the ESS stop has to interrupt a run mid-flight, but the replica driver advances in --swap-interval blocks"* — ✔ the reference does NOT stop mid-flight: `ts/replica-mcmc.ts` checks in the OUTER swap loop AFTER the swap attempts, its own comment reads *"Checked after each swap block"*, the CLI prints that to the user, and a measured run stops at iteration **60 = 6 × swap-interval**, a block boundary.  `--auto-burn-in`'s classed it a *"NATIVE-ONLY readout with no reference behaviour under --replica"* — ✔ the reference HONOURS it there (57 trace rows from iteration 4 against the no-flag control's 60 from 1).  ⚠ The two were NESTED: `--target-ess` IMPLIES `--auto-burn-in`, so lifting either alone would have died on the other.  ⛔ **STILL REFUSED** (3): `--sample-histories` / `--move-stats` / `--trajectory-hash` — NATIVE-ONLY, no reference behaviour to match | M → **S remaining** | `commands/mcmc.rs`; gate `native-cli-replica-target-ess.test.ts` |
| `--replica` × `--checkpoint`/`--resume` | M | `commands/mcmc.rs:2705` |
| periodic mid-run `--snapshot-interval` write (needs an engine callback; end-of-run only today) | M | `commands/mcmc.rs:2897`, note at `:2904` gated on `> 0` — ⚠ which never fires at the TS default, because of W6.A-7 |
| TS-exact `manifestDigest` (sha256) | S | `commands/mcmc.rs:3019`. Matters only for cross-tier TS↔native checkpoint interop — ★ which is exactly what cross-ENGINE resume (W9) needs |
| ~~`--bmtr-defer-pendant` (Rao-Blackwellised deferred pendant)~~ — **SHIPPED 2026-12-20**, byte-identical to the reference on 6 configurations (exhaustive + subsampled regimes, carried + uniform externals, DNA + protein, 3 seeds), gate `ts/__tests__/native-cli-bmtr-defer-pendant.test.ts` (9) | ~~M~~ — actual **M** | — |
| `--forward-memory-budget <finite>` (linear-strip realign traceback; the RNG order is not reproduced) | M | `commands/mcmc.rs:2211`; `Infinity` (the default) is byte-identical |
| `--weight-cat-topology` (the CAT `tkfdpTopology` move) — **SHIPPED 2026-12-20** · TKF-DP co-sampling still owed | M → **S for the CAT half, M for the TKF-DP half** | ★★ **THE TWO HALVES SHARE ONE MOVE AND ARE NOT ONE ROW.**  ✔ MEASURED: the CAT half's ingredients ALL existed (`cat_column_changing_repair`, `cat_realign_fold`, `enumerate_nni_moves`, `propose_nni_point`, `prune_graft_align_forward`) and only the COMPOSITE was missing, whereas the TKF-DP half additionally needs `repair_bookkeeping`/`annealed_repair`, ✔ measured ABSENT.  The CAT half is now `engine/topology/moves.rs::tkfdp_topology_move_cat` (MT = 118), gated by `native-cli-cat-topology.test.ts`.  ⛔ Two things the port had to carry that the sizing did not name: `PgaBreakdown` gained `log_prob_split`/`log_prob_split_prime` because the move is specified over the STANDALONE `PruneGraftAlign` ratio rather than `reattach_weight`'s decomposed halves (different float expressions over the same quantities), and `isValidHistory` is called with `requireBinaryTree: FALSE` — passing `true` would reject every proposal on a trifurcating-root fixture, which is exactly the shape the move needs |
| `--subst-model` — the FIXED-MATRIX branch only | **M** (re-sized S → M, 2026-12-07) | ★ **BRANCH (a), the STRUCTURE FAMILIES, IS PORTED** (`commands/mcmc.rs`, gate `native-cli-front-door-flags.test.ts`): all eight of `gtr`/`cat`/`cat-gtr`/`cmixture`/`mutsel`/`m0`/`raser`/`fubar` resolve to EXACTLY their explicit flags natively, and the three that run on a protein fixture are byte-identical to the TS CLI and non-vacuous.  ⛔ **Branch (b), a FIXED matrix name, is REFUSED and the obvious implementation is MEASURED WRONG:** the reference does not take the `-m` path at all — it calls `buildModellessParams(alphabetSpec, substModel)`, keeping the MODELLESS indel defaults and the user's alphabet and swapping only the generator — and shadowing `-m` with the name gives native ≠ TS on **wag, jc69 AND jtt**.  ⇒ the remaining work is a by-name selector in `model.rs build_modelless_params` (which today auto-picks by ALPHABET KIND), plus an empirical π for `k80`/`hky85`/`f81` |
| ~~`--nn-log-trajectories`~~ ★★★ **PORTED 2026-12-25 — the row RETIRES.**  ✔ Byte-identical to the reference on three cuts (19 / 29 / 28 recorded selections) INCLUDING the stderr count line word for word.  ★ The M sizing was RIGHT and the earlier S sizing's "pure sink" reading was right too, about different halves: the sink really does perturb nothing (✔ with and without the flag the full `--trace --thinning 1` AND `-o` are byte-identical on BOTH tiers), and the DATA really was absent, so it needed a new observability channel — `engine::topology::attach`'s thread-local recorder, mirroring W5-57's `proposal_rec_arm` shape (armed from `run.rs`, cleared on arm, disarmed by default, declared in `global_state.rs`).  ⛔⛔ **TWO DEFECTS A READING COULD NOT HAVE CAUGHT**, both now pinned: a `BranchKey` is an INTERNAL encoding and the two tiers' differ (`(3,5)` is `12884901893` natively, `201326597` on the reference) — nothing warns, since the native value is well-formed, so an offline replay would silently join on a branch that does not exist (port-debt **I-15** records the one site still emitting the native form, `full_state_key`, measured LATENT); and the `iter` field is the RAW 0-based loop index, where I inferred 1-based from the reference's first row reading `"iter":1` — a value equally consistent with the first RECORDED selection happening at index 1, which is what it was.  ⚠ Fixing that exposed a sentinel collision I had built in (`0` meant "unstamped"), and my first test of IT failed for a fixture reason rather than a stamp reason — so the chain census keeps only fixture-independent claims and the sentinel is pinned directly, proven to bite by name. | ~~S~~ → ~~M~~ → **DONE** | `engine/topology/attach.rs` + `engine/run.rs` + `commands/mcmc.rs`; gates `native-cli-nn-log-trajectories.test.ts` (9 cells) + `attach_rec_tests` + the declared-arm census |
| ~~`--diagnostics-json`~~ ★★★ **PORTED 2026-12-25 — the row RETIRES.**  ✔ FOUR cross-tier cuts with ZERO deterministic-field mismatches, strongly non-vacuous in BOTH new channels (`topoChanges` 9 / 20 / 19 / 31, `sumRfJump` 18 / 40 / 38 / 62, real `totalMs` 172-376, one cut exercising `batchReattach`).  ★★ **The sizing note below was the increment**: the two halves have DIFFERENT shapes, and the wall-clock one is a BOUNDARY callback because the engine ships as the `wasm32-unknown-unknown` cdylib where std has no monotonic clock — `run_mcmc_native_observed` calls `f(None)` before each move and `f(Some(code))` after, and the `[[bin]]` holds the clock, exactly the seam `--max-seconds` uses pointed the other way.  The RF/ESJD half stays in the engine, where the pre- and post-move trees are visible.  ⚠ FOUR fields are wall clock and are NOT compared; the gate pins their shape and compares the rest.  ⚠ `-q` SUPPRESSES the file on both tiers — matched deliberately and queued as reform row **R-8**, since the reference's write sits inside its `if (!quiet)` block and diverging would differ in a user-visible file. | ~~M~~ → **DONE** | `engine/run.rs` + `engine/state.rs` + `runner.rs` + `commands/mcmc.rs`; gate `native-cli-diagnostics-json.test.ts` (8 cells) |

> ★★ **QUEUE CHARACTER CHANGED — re-derived 2026-12-25 after `--diagnostics-json`
> (`port` 22 → 19 in one session).**  ✔ MEASURED over the live `cls: C::Port` rows: **the
> READOUT / SINK rows are EXHAUSTED.**  `--samples` v2, `--nn-log-trajectories` and
> `--diagnostics-json` were the last three that could be closed by writing a file the engine
> already had the data for; every one of the remaining **19** needs sampler, driver or model work,
> or is blocked on a REFERENCE defect.
>
> ⛔ **Do not read a small `size` as a cheap row any more.**  The two `S` rows are both blocked on
> defects in the TypeScript, not on native work: `--families × --gtr ×` a rate mixture (issue
> **#73** — ✔ RE-MEASURED 2026-12-25: `ts/substmodels/gtr-pooled.ts:43` still calls the
> SINGLE-CLASS `holmesRubinEStepAuto`, not the mixture-aware `holmesRubinGtrMixtureEStep` its
> single-family sibling uses, so the pooled conditional is built from rate class 0 alone) and
> `marginal-likelihood --bmtr-defer-pendant` (issue **#72** — the reference silently DROPS it).
> For both, refusing is the correct posture while TypeScript is the executable spec: matching
> would reproduce a known-wrong computation in the tier that is about to BECOME the spec.  They
> become `S` only once the reference is fixed, which is an owner decision, not an increment.
>
> ⚠ So the next increment is a BUILD, not a port: the cheapest genuinely-native items are the two
> `M` rows (`--s-coup`/`--ladder-coup`, blocked in turn on `--sample-tkfdp × --replica` tempering;
> and `--shared-topology-*`, which needs the shared-topology MOVE — reference increment 6c).
| `--manifest` (for `mcmc`) | **M** (re-sized S → M, 2026-12-07) | ⛔ The S sizing said `cli/manifest_builder.rs` "is already native and already emits a 310-key manifest … this wires the SAME builder to the mcmc path".  ✔ MEASURED: `mcmc --manifest` does **not** go through `buildRunManifest` at all — it uses `writeManifest` (`ts/cli/evolmoves.ts:356`) over the RAW coerced opts bag, emitting `{manifestVersion, evolmovesVersion, gitSha, timestamp, command:'mcmc', options, inputs, outputs}`.  `Cmd` is already `Serialize` (the resume fingerprint uses it), but its keys are clap field names while the reference's are the camelCase option-spec keys, so the port needs the `options_spec_table.rs` mapping — and `timestamp`/`gitSha` need the W1-5 `--no-provenance` discipline or the file is non-deterministic |
| ✔ **DONE 2026-12-07** — `--max-seconds`, `--ledger-tier`, `--trait-kind` | S | **PORTED**, gate `native-cli-front-door-flags.test.ts` (21 cells).  ⛔ `--max-seconds` is wired at the **BOUNDARY**, not in the loop as the row's sizing prescribed: a clock read inside the chain is what `ts/run-controls.ts` + `kernel-firewall-guard.test.ts` forbid, so the `[[bin]]` owns the `Instant` and `run_mcmc_native_with_stop` takes a predicate — exactly as `run-analysis.ts` converts the budget into `shouldStop`.  ⚠ `--ledger-tier` has EXACTLY ONE consumer in the reference (a stderr note under `--gpu`), so the whole of it is "accept the enum, warn where the reference warns".  ★ `--trait-kind`'s refusal claimed a measured gap; **re-measured, the flag is INERT ON BOTH TIERS** for the configuration it named and the tiers are byte-identical with it and without it — its one load-bearing use, the MASCO collision rule, was already keyed on it |
| `--trace-dashboard` | — | ⛔ **NOT a loss** — a deliberate omission, see §0's table. Listed here only because it is a refused FLAG |

> ★★★ **SHIPPED 2026-12-25 — the MOVE is ported; only `--shared-topology-beta > 0` and
> `--shared-topology-mtm > 1` remain refused.  ✔ ELEVEN cross-tier cuts BYTE-IDENTICAL on every
> family file with the acceptance tallies EQUAL (move counts 0/2/4/8, two and three families, DNA
> and protein, 40/64/120 iterations), the move MEASURED live, and all three refusal probes correct.
> The design notes below are RETAINED as the trail — two of their predictions were wrong and the
> corrections are in the landmark.**
>
> ★★ **`--shared-topology-*` SIZED BY READING BOTH TIERS (2026-12-25) — and the row is re-sized by
> LOCATION, not effort.**
>
> ⛔⛔ **The move cannot be written where the rest of the driver lives.**  ✔ MEASURED: every kernel it
> needs is `pub(crate)` in the **LIB** — `prune_graft_align_forward` (`engine/topology/regraft.rs`),
> `enumerate_nni_moves` and `propose_nni_point` (`engine/topology/moves.rs`) — and the `[[bin]]` is a
> SEPARATE crate, so `pub(crate)` is invisible to it.  Widening three kernels to `pub` to serve a
> `[[bin]]`-only consumer is the move this repo has already declined once by name (W5-32: *"widening
> them would grow a production surface for a test's convenience"*).  ⇒ the move belongs IN THE LIB
> behind ONE `pub` entry point, the shape `run_mcmc_native` already has, and the increment therefore
> OWES a wasm rebuild + `WASM-PROVENANCE.json` — it is an engine increment, not a driver edit.
>
> **The reference's move, read off `ts/multifamily-sharedtree.ts:459-566`:** draw ONE shared
> attachment + ONE shared offset fraction `u`; apply the SAME interchange to every family via the
> validated `PruneGraftAlign` with `l_lm = u·r_f·b_e[l,n]` and `l_mx = r_f·b_e[j,x]` (deterministic
> lengths ⇒ the tree stays SYNCED; only the realignment is stochastic, each family on its own rng
> sub-stream `aRngBase + (f+1)·SEED_STRIDE`); accept over
> `Σ_f pgaLogHR_f + logLengthCorrection + dPriorBE + dTopoPrior + selHR`.
>
> ★ **THREE terms are counted ONCE, and that is the whole correctness content.**
> `logLengthCorrection = log(l_ln) − log(l_ij + l_jk)` is in SHARED coords (every `r_f` cancels), and
> both prior differences are read off FAMILY 0 — sound only because `r_0 ≡ 1` is the identifiability
> anchor the native already pins BITWISE.  Counting any of the three per family would target
> `prior^F`, the silent-wrong-answer class the whole `GLOBAL_SLOTS_*` programme exists to prevent.
>
> ★ **A SYNC INVARIANT the port must keep:** after the per-family PGA loop, every family's proposed
> tree must have a BYTE-IDENTICAL BranchKey set, and the reference rejects outright if not — it
> guards re-key collisions, i.e. exactly the node-renumbering hazard that made the tree-less
> `--electric-monk` port walk a different chain.
>
> ★ **v1 SCOPE = uniform NNI at K=1**, which is BOTH reference defaults (`--shared-topology-beta`
> defaults to 0, `--shared-topology-mtm` to 1) ⇒ `selHR = 0` and no `pooledCarriedEdgeScores`.  The
> data-guided β pick and the offset-only MTM are SEPARATE increments and must stay refused by name
> until they land, or the flag would be accepted and silently ignored.
>
> ⛔⛔ **DO NOT ROUTE IT THROUGH `engine_prune_graft_align_forward` — that `pub` entry is a TRAP, and
> it is the first thing a porter will find.**  ✔ READ (`engine/topology/regraft.rs:960`): it is a
> wasm/TEST twin that hardcodes `MixtureCfg::trivial()` and `ObsTable::default()`.  ⇒ under `--gamma`
> or `--invariable` it SILENTLY DROPS the mixture, and the empty table means LEGACY `obs + c·bs`
> replication with no IUPAC expansion — one of the ~48 empty-table back-doors its own comment flags.
> It also returns JSON, so it would round-trip per family per move.  The production kernel takes
> `PeelSpaces` + `CarriedClvScorer` + `CapCfg`, none of which the `[[bin]]` can construct, which is
> the same fact from the other side: **the move is lib work, and the only `pub` shortcut into it
> produces a plausible wrong answer.**
>
> ★ **THE PER-FAMILY RATIO IS ASSEMBLABLE DIRECTLY — verified, not assumed.**  ✔ TS's top-level
> `PruneGraftAlign` (`ts/mcmc.ts:2983`) returns EXACTLY
> `(logProbSplitPrime − logProbSplit) + (logProbSampledPathsPrime − logProbSampledPaths) +
> (logLHPrime − logLHistory)` — **no length Jacobian and no priors**, which is precisely WHY the
> shared move adds those three ONCE.  ✔ All six fields already exist on the Rust `PgaBreakdown`
> (`engine/topology/regraft.rs:107-125`), so the port re-derives nothing: it reads the same six and
> forms the same three differences.  ⚠ And TS calls the forward with NO scorer and NO edge peel
> ⇒ the Rust call takes `scorer: None, use_edge_peel: false`; passing either would score a
> DIFFERENT weight than the reference.
>
> ★ **ARCHITECTURE:** the lib function builds its per-family peel context the way `EngineState::new`
> does (so the obs table is DERIVED, never `ObsTable::default()` — that is the back-door above), and
> the `[[bin]]` calls ONE `pub fn` passing `&[HistoryData]`, `b_e`, `rate`, the config and a
> `&mut MersenneTwister` for the persistent `t_rng`.  ⚠ The reference's streams are THREE:
> `gRng = MT(seed^0x9e3779b9)` and `bRng = MT(seed^0x55555555)` — both already matched natively —
> plus `tRng = MT(seed^0x6c6c6c6c)`, and the per-move realignment seeds are
> `aRngBase = seed ^ 0x6c6c6c6c ^ ((round·topoMoves + m + 1)·SEED_STRIDE)` with family `f` on
> `aRngBase + (f+1)·SEED_STRIDE`.  ⛔ The move runs LAST in the round (alignment blocks → rate
> moves → global sweep → topology), and that ORDER IS THE RNG ORDER.

#### W6.C — stale-done items the old plan still lists as open

⚠ Each verified against code at HEAD `4dc8533c`. **Do not re-open these.**

| Old claim | Correction |
|---|---|
| "the `tkfdp` capability-row gap is NOT fixed" (`:34-38`), listed as a never-folded Tranche-0-grade item | **CLOSED.** A `tkfdp` row was added in Batch B2-d: `engine/move_classes.rs:717-733` (`tag:"tkfdp"`, `flag:"--sample-tkfdp"`, with `msg`, `mix_msg` and both latent-state carry bits); `move_classes.rs:25` records "a `tkfdp` row ADDED — it had none". So **two**, not three, Tranche-0-grade items remain (W6.A-1 and W6.A-2) |
| T1.3 `--strict-input` "DEFERRED (correctness, not wiring)" | **SHIPPED for `mcmc`**: `commands/mcmc.rs:17` destructures `strict_input`, `:339` uses it. ★ But MISSING on `init` (W6.A-5), which no document mentions |
| "modelless-init trio (model.rs:183/232/239 — codon/custom-protein/other)" | **CLOSED.** `build_modelless_params` (`model.rs:241-271`) handles all four alphabet kinds — HKY85 dna/rna, LG08 protein, GY94 codon, GTR warm-init 'other' — with no `Err` path |
| T2.6 RASER-global × topology | **STALE-DONE.** The `raser` row is `allows_topology: TopoSet::ALL` with `msg: NO_MSG` (`move_classes.rs:464-469`) |
| T2.7 "+I+Γ deferred" | **STALE-DONE.** No `--electric-monk` +I+Γ guard survives in `mcmc.rs` (only the lifting note at `:936-944`) |
| task #164 "refuse/warn `--summed-out-msa` under a rate mixture" (pending) | **SHIPPED**, superseded by the Batch-G single-array claimant refusal at `commands/mcmc.rs:2065-2110`, whose evidence table covers `--gamma 4` and `--invariable` by name. **Close the task** |
| `launch.rs`'s "`iterations` has a native-vs-TS clap-default mismatch (native 100 / TS 1000)" | **STALE.** Both are 1000 (`args.rs:58`, `ts/options-spec.ts:104`). The GENERAL admission in the same comment is still true ⇒ W6.A-7 |
| T2.3 `--weight-cat-profile-informed` (#146), listed open at `:497` AND as unported at R7 `:1058` | **SHIPPED**: wired at `commands/mcmc.rs:1201`, gated by `ts/__tests__/native-cli-cat-profile-informed.test.ts` |
| `--indel-kappa-max` marked SHIPPED at `:440` and "still open" at `:458` in the same bullet | SHIPPED |
| `_diag_reattach_forward_breakdown` listed at `:1029` and `:1081` | **DELETED** at HEAD (it gated on an `engine_reattach_forward_probe` wasm export that never existed) |
| CLAUDE.md F4.6 "the pendant-multiplier amendment is PROPOSED … awaiting approval" | **APPLIED.** `doc/archive/proposals/pendant-multiplier-proposal-latex-amendment.md:3` reads "Status: APPLIED (Ian approved 2026-07-14; … build clean)" |
| ★ **#193/#196 TKF91 `log γ` reformulation** — an earlier draft of THIS plan listed it as an open W6.A item needing an owner decision on the re-baseline | **SHIPPED.** `kernels/tkf92.rs:112` `tkf_log_gamma_s` evaluates `log S` DIRECTLY in log space and `:209-214` assembles `log_gamma` with no cancelling subtraction; `:471` `log_gamma_is_a_log_probability_across_the_whole_t_spectrum` pins `log_gamma <= 0` across the whole `t` spectrum; `doc/findings/tkf91-gamma-reformulation-2026-11-20.md` records the re-baseline as **zero accept flips** (`out.sto` + `move-stats.tsv` UNCHANGED on all four `mcmc` cells; only the reported `log_likelihood` moved ≤ 2.81e-11). ⛔ **The owner decision is already made and discharged — do not re-raise it** |
| ★ **#194 `yang_gamma_rates` relative stop condition** — same: listed open in an earlier draft | **SHIPPED.** `numerics/gamma.rs:90` "The stop condition is relative — `hi − lo < 1e-14·lo`"; `:179` `inv_reg_lower_inc_gamma_is_relatively_accurate_at_small_a` asserts `rel < 1e-11` and its own message names what an ABSOLUTE bracket returns instead. ⚠ Also corrects a claim the draft carried: **there is NO `--gamma-alpha` flag on either tier** (only `--weight-gamma-alpha`); α is ALWAYS sampled (`Exp(1)` at `sampleInitial`, then slid), which makes the small-α regime MORE reachable than "settable", since `P(α < 0.05) ≈ 4.9%` from the prior alone |
| `golden verify` reported as `KNOWN DEFECT=6 OK=27` | **STALE** — the #193/#194 fixes CLEARED three declarations and the red-on-arrival mechanism completed its cycle (the first post-fix run exited **6, KNOWN DEFECT RESOLVED**, naming the three cells whose declaration had become the lie). MEASURED now: **3** cells carry a non-empty `known_defect` ⇒ `KNOWN DEFECT=3 OK=30` |

#### W6.D — three items with no home in any tranche (two READOUT/TRIAGE + the snapshot format version)

⚠ **W6.D is the catch-all its header names: items that are real, small, and belong to no tranche.**
**W6.D-3 is NOT a capability port** (it has no TS counterpart), so it does not belong in W6.B, whose
register admits only PORT / DROPPED-BECAUSE / NARROWING dispositions under D-C.

| # | Item | Size | Disposition needed |
|---|---|---|---|
| W6.D-1 | ★ **the `MCMCTrace.errorCounts` / `MCMCConfig.strictMoves` fault channel has NO native equivalent** — a per-move-type counter of errors raised inside a proposal kernel, plus a strict mode that re-throws instead of counting. MEASURED: `grep -rn 'errorCounts\|strictMoves' rust/src/` ⇒ **1** hit; the live TS consumers are `ts/experiments/*` diagnostics. It is a DIAGNOSTIC readout that disappears silently at deletion | S | **PORT** (a `--move-errors <file>` sibling of `--move-stats`, which exists precisely because the native binary prints nothing on success) **or DECLARE DROPPED with the user-visible consequence** — today a kernel fault is tallied and surfaced; natively there is no channel for it at all |
| W6.D-2 | **burn-in adaptation residue** — the old `burnIn>0` multi-boundary σ/K/S adaptation was shipped at CO-4, but whether any residue survives is UNMEASURED | S | **TRIAGE FIRST**: re-measure a `burnIn>0` chain native-vs-TS at `--trace --thinning 1` (T-13) before sizing anything. It is listed so the unknown is tracked rather than forgotten |
| ★ **W6.D-3** | ★ **a `Snapshot` FORMAT-VERSION field, refused BY NAME on mismatch — the groundwork the owner asked for when relegating O4b** (*"perhaps adding a snapshot field into the plan to lay the ground for doing it more safely later"*, 2026-11-22). ✔ MEASURED: `Snapshot` has **no version field** and **no `deny_unknown_fields`**; the resume path (`commands/mcmc.rs:2630-2639`) checks, in order, struct shape → **`fingerprint` equality (`:2633`)** → **`rng_hex` word count (`:2637`)** — so a future format change surfaces either as the misleading *"written for a different model/seed/weights"* (if the clap surface also moved, since the fingerprint is the canonicalised deny-filtered `Cmd::Mcmc`) or as the internal *"MTState hex has N words, expected 624"*. ⛔ **Neither says the format changed.** ⇒ add `version: u32` (`#[serde(default)]`, so an un-versioned legacy checkpoint deserializes and can then be refused with a WRITTEN message rather than serde's generic `missing field`), and refuse a mismatch BEFORE the fingerprint comparison | **XS** | ⇒ **DO IT.** ★ **Not conditional on O4b** — it is a prerequisite of EVERY snapshot-format change, and the plan already schedules two: **W9-6** (record the exec mode in the checkpoint; `snapshot.rs` has no exec-mode field) and **W9-7** (keep the snapshot engine-agnostic for cross-ENGINE resume). ⛔ **Done condition, all three parts:** (1) a version field is present and written; (2) a mismatched version is refused BY NAME with a message that says *the format changed*; (3) a test proves the version refusal fires **BEFORE** the `fingerprint` check — because the measured order is what makes today's diagnostic misleading, so an untested ordering reintroduces the defect. ★ **No re-baseline, and that is a checked property not a hope:** the field is additive and every committed cell's `input_digest` covers `argv ‖ exec_mode ‖ inputs`, not snapshot contents; the two-step resume cells (W3.A-8) compare LEGS to each other, so a new key in both legs' snapshots moves no frozen byte. ⚠ **Schedule it EARLY (Phase A)** — before W9-6/-7 touch `snapshot.rs`, and before the resume cells freeze, so the version is in the format the cells freeze rather than added under them  ✔ **DONE 2026-11-25.**  All three done conditions met, each gated in `rust/tests/resume_snapshot_version.rs` (5 tests, spawning the native binary so the ORDER is asserted on the real control flow rather than a replica) + 2 unit tests in `snapshot.rs`.  ⛔ **THE ROW'S LITERAL READING WOULD HAVE CAUSED A CAPABILITY LOSS, and that is the correction worth carrying:** `#[serde(default)]` makes an absent `version` read as **0**, and refusing 0 — the obvious implementation of "refuse a mismatch" — **breaks every checkpoint already on disk**, whose CONTENT is unchanged because adding the field is the only change and it is additive.  ⇒ `normalise_snapshot_version` maps 0 → **the literal 1** (a pre-versioning file IS format 1), and the comparison is exact against `SNAPSHOT_VERSION`.  Today both 0 and 1 pass ⇒ zero regression; when **W9-6** bumps to 2 a v0/v1 file is refused by name.  ⛔ And it must grandfather to the LITERAL 1, never to `SNAPSHOT_VERSION`, or an un-versioned file silently claims to be format 2 the day the constant moves — the silent acceptance the field exists to prevent, reintroduced through its own back-compat path.  ⚠ **The row's LINE NUMBERS were stale by 11 and named the WRONG CHECK:** `:2633` is the `is_resumable` composition refusal, which runs BEFORE the file is opened, so a version check inserted there could not see the snapshot at all; the fingerprint is at `:2644` and `from_hex` at `:2648` (the relative ORDER the row states is correct).  ★ **The name, the starting value and the exact comparison are taken from live precedent, because the repo has THREE disagreeing shapes:** `ts/ledger/epoch.ts:291` `SerializedCheckpoint { version: 1 }` — the direct counterpart (*"the checkpoint IS the manifest's resumable tail"*), which supplies the field name and the value ⚠ but is **stamped at `:312` and never validated**; `ts/cli/evolmoves.ts:400` `manifestVersion !== 1`, EXACT, whose message shape is copied; and `web/src/registry.ts:33` `schemaVersion > SUPPORTED`, which accepts an older file silently — ⛔ deliberately NOT followed, since a registry is a capability LIST where an older file merely offers less, while a checkpoint is a demand for bit-identical continuation.  ✔ Byte-neutral as predicted (`golden verify` unmoved at `KNOWN DEFECT=3 OK=41`); the resume-continuity contract (straight-10 == 5 + resume-5) is re-asserted in the new file because this increment edited the resume path's control flow, which a refusal-only test cannot see. |

---

### W7 — SPEC: complete and de-stale `doc/tex`

See §5 for the full inventory, the proposal/exemption split, and the executable-spec question. Summary of
the workstream: 10 under-specced capabilities, 7 staleness items (one of which is also a LIVE tier
divergence), 0 broken cross-references, 11 orphan algorithm labels.

★ **UPDATED BY D-F (owner 2026-11-22): `decoding.tex` now has a STANDING EXEMPTION**, like
`phylodynamics.tex` and `substitution.tex` — *"decoding.tex can have a standing exemption like
phylodynamics.tex and substitution.tex."* So the proposal/exemption split is now **THREE standing
exemptions + one waiver + per-change proposal for `main.tex` / `ledger.tex` / `batch-reattach.tex`**, and
**decoding-related spec work needs NO per-change proposal** provided it stays in the quarantined
`doc/tex/decoding.tex` and never touches the main body (§5.1). ⇒ the under-specced tally re-reads as
**2 free under a standing exemption** (S-U1 substitution, S-U10 phylodynamics) **plus every decoding item
free**, 7 needing main-body proposals, 1 (S-U6) needing a waiver decision. ✔ **The grant IS recorded in
CLAUDE.md** (a concurrent change the same day) ⇒ §9.1 item 1 discharged; what remains owed is the one-line
note in `doc/plans/decoding-warm-start-and-consensus.md` (§9.1 item 3), and ⚠ that note must say the
exemption frees the APPENDIX, not the main-body items that plan still needs a proposal for.

**Why it is dotted, not solid.** No spec item mechanically blocks a deletion. But D10 is an acceptance
condition, and one spec item (`spec-s4` = **S-S3**, FSA pair subsampling) is a live port defect found *by*
the spec audit, so it is ALSO **W6.A-16** — the only W6.A item blocked on a fixture (W5-3's).

★ **NEW, PROMOTED BY OWNER DECISION 1 (§5.5): spec→code TRACEABILITY is a FIRST-CLASS WORK ITEM, not an
observation.** With **Rust as the executable spec**, Rust is the artifact the spec must be traceable TO —
and ✔ the skew is **861 `\secref{…}` sites across 254 files in `ts/` vs 44 across 19 files in `rust/src/`**
(~20×), with CLAUDE.md's cross-reference table at 117 rows of which **83 cite a `.ts` file and 4 cite Rust**.

| # | Increment | Size | Done when |
|---|---|---|---|
| **W7-1** | **port the `\secref` annotations onto the Rust side**, for the subset that names a spec section for a FUNCTION that has a Rust counterpart; accept losing the rest, in writing, per file | **M** | the Rust `\secref` count rises from 44 toward the ported subset; every DROPPED annotation is listed once with its reason |
| **W7-2** | **CLAUDE.md's "Cross-Reference: LaTeX Specification to TypeScript" table becomes a LaTeX↔**RUST** table** — title changed, all 117 rows re-pointed (83 of them off a `.ts` path) | M | no row cites a deleted file. ★ This is the W10-4(a) item, and W7-1 is its prerequisite |
| **W7-3** | ★ **task #175 ("audit Rust fn/struct names against the LaTeX spec macros") is now ON THIS PATH**, not parked as independent quality — it is what makes W7-2 WRITABLE at all, and §5.4's N2/N3 hazards (`\pgamtm` vs `reattachMtm`; no spec name for the `alignBranch` MOVE) are the rows that cannot be written without it | S | §5.4's three divergences each have a decision recorded |

⛔ **AND THE LIMIT, stated so nobody over-reads Decision 1: the LaTeX does NOT lose authority, and the
amendment rule is UNCHANGED.** `doc/tex/main.tex` stays the DEFINITIVE specification; the main body still
requires a written proposal + explicit approval per change; the four quarantined appendices keep their
standing exemptions and waivers exactly as §5.1 records them. "Rust is the executable spec" means *Rust is
the implementation the spec is read against* — it does **NOT** mean Rust may diverge from the spec. If Rust
and the LaTeX disagree, **the LaTeX is still right and Rust is the bug.**

---

### W8 — INVERT: descriptor / options-spec source-of-truth TS → Rust (old T4.3 / #165)

**Goal.** Rust authors the descriptor and options data; TS and the web generate FROM Rust.

**Why it blocks W10.** `ts/options-spec.ts` and `ts/plugin-registry*.ts` SURVIVE Phase 4 (they feed the web
config page and `validateComposition`), so their authorship must move before the TS kernel goes, or the
surviving artifacts have no author.

★ **PARTLY decoupled from the hard web-kernel question — and the earlier "1 file ⇒ decoupled" sentence
rested on the WRONG MODULE.** ✔ Measured runtime closures: `ts/options-spec.ts` **1**,
`ts/plugin-registry.ts` **1**, `ts/factor-registry.ts` **2**, `ts/evolbrew/manifest-builder.ts` **3** — those
four ARE effectively pure data and can ship early. ⛔ **But the artifact the web and the registry generator
actually import is `ts/plugin-registry-index.ts`, at 29 eager `ts/` files (+21 lazy)**, because it eagerly
imports `ts/timetree/tree-prior-registry.ts` (27 eager) which reaches **`ts/priors.ts` — a D1 DELETION
TARGET** — along with `history`, `msa`, `submat`, `felsenstein`, `felsenstein-probspace`, `smide`, `hmm`,
`envelope`, `desym`. ✔ Its consumers: `scripts/emit-registry.ts:24` (the web `prebuild`),
`web/src/agent/worker-run-host.ts:33`, 3 web vitest suites (`config-flags`, `manifest-options`,
`interface-inputs`), `ts/agent/tools.ts:38`, `ts/mcp/run-host.ts:31`, `ts/io/beast-import.ts:37`, and
★ **`ts/ledger/plugin-provenance.ts:19` — a §0 SURVIVOR, reached from `ts/ledger/ledger-client.ts:13`**.
⇒ **W8-4 fixes only the FILE (`registry.json`), not the CHAIN**; the chain is **W8-9**.

⚠ **CORRECTION: H-F is THREE generated artifacts, not two, and the missing one breaks the web BUILD.**

| Artifact | Generator today | Consumers |
|---|---|---|
| `rust/src/cli/options_spec_table.rs` (**AUTHORED since 2026-11-29**) + `cli/plugin_descriptors.json` | ⚠ **the two now differ.** The option spec is AUTHORED in Rust and EMITS `ts/options-spec.generated.ts` (`npm run gen:options-spec`); the plugin registry is still dumped FROM TypeScript by `ts/experiments/rust-port/dump-plugin-descriptors.ts` ⇒ `include_str!` at `cli/plugin_descriptors.rs:70` | the native binary; drift guards at `engine/move_classes.rs:1368/1378/1431` + `native-cli-options-spec-generated.test.ts` |
| `ts/options-spec.ts` (479 specs; 375 with `command==='mcmc'`) | hand-authored | 3 web files (`OptionField.tsx`, `panels/ui.tsx`, `panels/model-helpers.ts`) + 8 non-test `ts/` consumers |
| ★ **`web/public/registry.json`** | `scripts/emit-registry.ts` from `ts/plugin-registry-index`, wired as web's `predev`/`prebuild` (`web/package.json:8`: `cd .. && npx tsx scripts/emit-registry.ts web/public/registry.json`) | `web/src/registry.ts:26` `fetch(registry.json)` with a `schemaVersion` gate at `:35` |
| (a fourth, build-time only) `ts/ledger/kernel-provenance.generated.ts` | `scripts/emit-kernel-provenance.mjs`, baked at `npm run build:wasm`; gitignored | a LEDGER BLOCK attests the wasm sha + git commit/dirty |

⚠ **CORRECTION:** `web/src` never imports `ts/factor-registry` directly (`grep -rn 'ts/factor-registry' web/src`
is empty) — it reaches it transitively through `ts/plugin-registry-index`. And factor-registry is not what
drags the kernel into the config layer: that is `ts/timetree/tree-prior-registry.ts`, whose 14+ `build:`
entries `await import('./yule')` etc. — **dynamic**, so Vite lazy-chunks them (plugin-registry-index = 29
eager + 21 lazy).

⛔ **W8-1 AND W8-2 AS ORIGINALLY WRITTEN DO NOT DO WHAT THEY CLAIM — W8 is RE-CUT below.** Three measured
problems. **(1) W8-2 is a no-op as a MECHANISM**: ✔ the live assertion is
`options-spec-dump-parity.test.ts:16` `expect(committed).toEqual(serializableSpecs())` (and `:20`
`expect(committed).toEqual(live)`), and **`toEqual` is SYMMETRIC** — "flipping the direction" changes only
the diff labelling, it cannot make either side authoritative. **(2) W8-1's dump would be LOSSY**: ✔
`rust/src/cli/options_spec.rs:16-26` derives only `Deserialize` and deserializes **6 of the 10 keys**
(`command`, `key`, `cliFlag`, `kind`, `default`, `choices`), **DISCARDING `group`, `help`, `mandatory`,
`manifestRole`** — so a dump of `all_specs()` cannot regenerate `ts/options-spec.ts` (whose `help:` strings
are the CLAUDE.md-governed surface W8-3 must emit), and the stated gate "the dumped bytes equal the committed
JSON" is a **TAUTOLOGY OVER A SUBSET**. ✔ The committed `options_spec_data.json` holds **479** specs with the
full 10-key union. **(3) no increment said where the Rust-side AUTHORED representation lives** — ✔ **ANSWERED 2026-11-29 (owner): `rust/src/cli/options_spec_table.rs`**, and `options_spec_data.json` is deleted. The hazard below was real while the JSON existed and is now closed for the option spec; it still stands for `plugin_descriptors.json`, which has not flipped. ⛔ **Mid-flip the repo would hold TWO hand-edited artifacts behind a symmetric equality
test: strictly WORSE than today, where one is generated.**

| # | Increment | Size | Gate | Done when |
|---|---|---|---|---|
| W8-1 | **widen `OptionSpec` to all TEN keys + `Serialize` with a PINNED field order**, and add the public dump surface. Today the binary's only options/manifest entries are HIDDEN debug harnesses `__parse-options` / `__build-manifest` (`args.rs:1671-1673`, `:1684-1686`, both `hide = true`); there is no subcommand that dumps the options-spec table or the plugin-descriptor registry as JSON | S | a round-trip that compares **all ten keys**, not the 6 the struct reads today | ⛔ the old "dumped bytes == committed JSON" gate is retained only as a smoke check; it proves nothing about the 4 discarded keys  ✔ **DONE 2026-11-28** — `OptionSpec` now carries all ten with a PINNED order; `PluginDescriptor` gained `Serialize`; NEW public subcommand **`evolmoves capabilities`** (`--what all\|options\|plugins`, `--command`, `--pretty`) emits the options table and the 42-entry plugin registry as JSON.  ✔ MEASURED: 375 `mcmc` entries, all ten keys present.  ⛔ The four previously DISCARDED keys are the ones that mattered — `manifestRole` decides whether an option BINDS a run's identity (fingerprint, manifest), `mandatory` is a validation fact, and `group`/`help` are the entire user-facing surface; a six-key struct could not have been the source of truth W8-2 needs.  **3 cargo gates**, the round-trip proven to bite (dropping `group` on write fails naming the key per entry).  ⚠ **AND A MEASURED CORRECTION TO THE GATE SHAPE: byte-identity is NOT available and a byte gate could never pass.** The committed JSON is generated from TypeScript object literals, so key order follows each literal — over 479 entries there are **7 distinct orders** (474 canonical, 3 put `default` before `group`, 2 move `choices`).  A fixed Rust struct cannot reproduce a per-entry order, so the gate asserts SEMANTIC equality over all ten keys — which is what this row asks for — and that non-uniformity is itself pinned as a CHECKED fact, with the instruction to add a byte gate rather than delete the test if it ever becomes uniform.  ⚠ A `--command` matching nothing REFUSES naming the valid set, rather than printing an empty array a generator would silently consume as "this subcommand takes no options". |
| W8-1b | ★ **THE AUTHORED ARTIFACT — DECIDED AND MOVED (owner, 2026-11-29: *"authorship moved to Rust now"*).** **DONE.** ⛔ The row's proposal — DERIVE the spec from the clap definitions — is **NOT what shipped, and measurably could not be**: three keys have NO clap representation (`manifestRole`, which decides whether an option binds a run's identity; `group`, 11 UI headings, with `args.rs` using `help_heading` **zero** times; and the camelCase `key`), so deriving from clap means inventing attributes for them first. ⇒ the authored source is **`rust/src/cli/options_spec_table.rs`** — a Rust table where those three keys have a first-class home — and `options_spec_data.json` is DELETED (it existed only to carry TS's answer into the crate). ★ **W6.A-7 was discharged separately and better**, by a cargo gate reading clap's OWN defaults through `CommandFactory` and comparing them to `specs_for("mcmc")`: that holds the two places in agreement by a CHECK rather than collapsing them, at a fraction of the cost — and it found **FIVE** live divergences, not the row's one. ⚠ Field types stay `&'static str`, so the move was provably behaviour-neutral; giving `kind` / `manifestRole` / `command` real Rust enums (a typo ⇒ compile error, the one thing a JSON blob could never offer) is a REAL follow-up, named rather than smuggled in | M | the table projects all ten keys; `--help` order preserved | ⛔ the derivation this row proposed would have had to invent three clap attributes before it could start |
| W8-2 | **emit `ts/options-spec.generated.ts`, REPLACE the symmetric parity test with a REGENERATE-AND-DIFF check, delete `dump-options-spec.ts`.** **DONE 2026-11-29.** `npm run gen:options-spec` (`scripts/gen-options-spec.mjs`) projects the authored Rust table through `evolmoves capabilities --what options`; the emitted file is **COMMITTED**, because the web build must not depend on a cargo binary existing — the coupling W8-4 flags. ★ **PLAN CORRECTION: the 3 web + 8 `ts/` consumers needed NO re-pointing.** `ts/options-spec.ts` keeps its `OPTION_SPECS` export and becomes a thin wrapper (663 → 200 lines), so every consumer is untouched — ✔ measured by typecheck + tier-1. ⚠ `parseArg` **cannot** be generated (it is a FUNCTION, which is why the old dump always said *"minus parseArg"*); the 2 specs that carry one get it reattached by `command:key`, with a module-load check that fails loudly if a renamed option would silently lose its parser | M | ✔ regenerating is byte-identical; editing the table without regenerating goes red naming the line | ★ the flip is pinned as SEMANTICALLY IDENTICAL: all 479 entries × 10 keys compared pre- vs post-flip, **0 discrepancies, order identical, both `parseArg`s intact** |
| W8-3 | **generate `ts/options-spec.ts` from Rust** — **SUBSUMED BY W8-2 and DONE.** The row anticipated re-authoring the user-facing `help:` surface; that was never needed, since all 479 specs' help strings moved verbatim into the authored Rust table. What remains of this row is the part W8-2 did not do: the wrapper (`optionSpecsFor` / `parseOptions` / `isNegationBoolean` / the types) is still hand-written TypeScript. ⚠ That is CORRECT for now — it is ~90 lines of coercion logic with no Rust consumer — but it is the file W10 must carry out of the attic, so it is named here rather than assumed gone | M | ✔ `npm run typecheck` clean, consumers compile unchanged | ★ the hard part (479 non-empty `help` strings) travelled with the data |
| W8-4 | **generate `web/public/registry.json` from the native binary** — **DONE 2026-11-29.** `evolmoves registry` replaces `scripts/emit-registry.ts`, which imports `ts/plugin-registry-index` and therefore **cannot outlive the retirement**: the day `ts/` moves, the web build loses the file it cannot start without. ⚠ **THREE of the registry's six fields had no Rust home** and are now ported as data in `cli/web_registry.rs` — `REGISTRY_SCHEMA_VERSION`, the closed 9-row `outputTypeTable`, and `baseModels` — which is why this was more than dumping `all_plugins()`. ⛔ **The artifact is COMMITTED and the web build NO LONGER regenerates it** (`predev`/`prebuild` dropped): pointing them at the binary would make `npm run build` require cargo, the very coupling this row flags. ⚠ `gitSha` is `null` by design — `App.tsx` SHOWS it in the footer, so a sha frozen at the last regeneration would name a build you are not running; absent is honest, stale lies. `--git-sha` remains available for a live regeneration. ⛔ **Byte-identity across tiers is unavailable**: the reference carries **32 distinct key orders across 42 plugins** (not even all subsequences of one), so the gate compares semantically and the committed file adopts the uniform Rust order — better for a version-controlled artifact | S | ✔ `cd web && npm run build` needs no `ts/` registry and no cargo | ★ the root `.gitignore`'s bare `registry.json` matched at ANY depth; anchored to `/`, and its stated reason (*"carries a churning gitSha"*) is exactly the property the design removed |
| W8-5 | ⛔ **CORRECTED 2026-11-29 — the row's premise is MEASURABLY FALSE and there is nothing to do.** It says `evolmoves build-info` *"already emits exactly this class of fact"*. ✔ Measured: `build-info` has **NONE** of kernel-provenance's three fields (`hash` / `commit` / `dirty`) — its nine keys are rustc / target / profile / features / exec-mode / float-deps — and it **structurally cannot** know the WASM hash, since it describes the NATIVE binary's own compile. ⇒ re-sourcing from it would LOSE the attestation, not move it. ★ And the stated motive does not apply: `scripts/emit-kernel-provenance.mjs` imports **only Node builtins** (`fs`/`path`/`crypto`/`child_process`/`url`), so it has no TypeScript dependency and SURVIVES the retirement unchanged; its consumer `ts/ledger/` is a declared survivor (§0). ⚠ The one real observation: **W2-2's committed `rust/tests/golden/WASM-PROVENANCE.json` already records the same three facts** (both wasm sha256s + git commit + dirty), so two scripts now compute them for different consumers (ledger RUNTIME vs test-tier STALENESS). Overlap worth knowing, not a defect — and NOT what this row proposed | XS | n/a — no change | ⇒ **CLOSED as a no-op.** Re-opening needs a new premise, since the named source does not carry the facts |
| W8-6 | **expose `impliesTimeTreeMessage` on the Rust descriptor struct** (unblocks W6.A-15) — **DONE 2026-11-29, as a side effect of W8-7b**, which widened `PluginDescriptor` from 18 keys to all 40 because the registry could not otherwise round-trip. ⇒ the field is carried; **W6.A-15 is unblocked** | XS | the field round-trips (gated by the per-entry registry census) | ⚠ CARRYING the key is not USING it — the native still auto-implied silently until W6.A-15 consumed it |
| W8-7 | ★ **the FLIP ORDER, written down — and the second artifact made flippable** (hf-3). **DONE 2026-11-29 (W8-7 + W8-7b).** ⛔ **The row's premise that the two dumps flip alike was FALSE:** `PluginDescriptor` held **18 of 40** keys, and — measured PER ENTRY — the dump also **dropped 394 and INVENTED 404** (`None`→`null`, `false`→`false`, where the registry omits them). ⇒ **the type is now widened to all 40 with `skip_serializing_if` throughout, and the registry round-trips losslessly**, so step (2) is UNBLOCKED rather than merely documented. ★ **TWO instrument lessons, both paid for here:** a key-UNION census was green over all 798 discrepancies (compare registries ENTRY BY ENTRY, both directions — the sibling `options_spec.rs` gate had it right); and a Python cross-check reported deep-equal where the Rust gate reported 42, because `10 == 10.0` is True in Python and false for `serde_json::Value` — `priority` was `f64` against an integer field, a PRE-EXISTING lossiness no previous check could see. **ORDER:** (1) `options_spec_data.json` (lossless since W8-1); (2) `plugin_descriptors.json` (lossless since W8-7b); (3) `web/public/registry.json` LAST — it breaks the web BUILD. ⚠ **Carrying a key is not DERIVING behaviour from it:** four keys (`requiresLeafAnnotations`, `requiresBinaryTree`, `ingestGapsAsMissing`, `impliesTimeTreeMessage`) encode facts the native still reimplements by hand — each measured to agree today, each now a drift site, and that is W8-8's business | S | the per-entry round trip passes and bites both ways | ★ the both-directions *jest* window the row asked for is the wrong instrument: `committed == serializableSpecs()` dies with TS, so the durable half belongs in cargo, where it now is |
| **W8-9** | ★ **re-cut `ts/plugin-registry-index.ts` + `ts/factor-registry.ts` + `ts/timetree/tree-prior-registry.ts` as GENERATED, DESCRIPTOR-ONLY data with NO EDGE INTO THE KERNEL.** ⛔ **W8-4 fixes the FILE, not the CHAIN**: `web/src` and `web/src/__tests__` import `plugin-registry-index` DIRECTLY (`worker-run-host.ts:33` + 3 vitest suites), and so does the §0 survivor `ts/ledger/plugin-provenance.ts:19` (via `ledger-client.ts:13`). The Rust `plugin_descriptors.json` ALREADY holds the descriptors; what drags the kernel in is the `build:` / `buildSpec:` CLOSURES in `tree-prior-registry.ts` (reaching `ts/priors.ts`), and **nothing that survives Phase 4 needs them** — they exist to construct live terms for a TS runner that is being deleted | M | ✔ the closure of `plugin-registry-index` contains ZERO D1/D2 modules (`node closure-runtime.mjs ts/plugin-registry-index.ts` ⇒ no `priors`/`history`/`msa`/`submat`/`felsenstein*`/`smide`/`hmm`/`envelope`/`desym`); `cd web && npm run build && npx vitest run` green | ⛔ **this is the increment that makes §0's "`ts/plugin-registry*.ts` stays" row self-consistent with D1.** Without it, D1 and §0 contradict each other |
| W8-8 | **re-point the FOUR drift guards + relocate the generators** (hf-4). The guards that will be asserting against a reversed oracle are `engine/move_classes.rs:1368`, `:1378`, `:1431` and `web/src/registry.ts:35`'s `schemaVersion` gate; the generators `ts/experiments/rust-port/dump-*.ts` live INSIDE the Phase-4 deletion target and must move out (or be replaced by W8-1's subcommand + a thin wrapper) | S | each guard names the post-flip oracle in its own message; `grep -rn 'experiments/rust-port' package.json web/package.json` is empty | ⚠ W8-2's own note records the generator-location problem and stops there; this is the increment |

★ **Two surfaces ALREADY have Rust implementations, so they need re-pointing not porting:**
`rust/src/cli/manifest_builder.rs` (567 lines vs `ts/evolbrew/manifest-builder.ts` 472) and
`rust/src/cli/launch.rs`. ⚠ `launch.rs:81` still carries `"launch: manifest option --{long} not yet
supported by the native binary"` — a named narrowing that belongs in W6.B's refusal inventory.

---

### W9 — REPOINT: the surviving consumers

**Goal.** Every runtime that is not the native CLI runs against the Rust engine (over wasm where
applicable), not the TS kernel.

**Why it blocks W10.** D8. Deleting the TS kernel without this breaks evolbrew.org, the crowdsourcing
ledger's block producer, and the MCP server.

★ **This is the largest unnamed hole in the superseded plan.** Its R8 says only "the web UI stays TS by
directive, so its suites stay", which addresses the TESTS and not the RUNTIME.

### ★ OWNER DECISION (2026-11-21): "the web will just import Rust."

**The web app STAYS TypeScript** — it is React/TSX and that was never in question — **but it stops importing
the TS KERNEL.** So option **(a)** below is CHOSEN; (b) is refused (it contradicts
`[[all-rust-engine-public-protocol]]` and D1, and leaves a second implementation with no differential gate,
because the gates are what is being deleted); **(c) survives only as the SEQUENCING of (a)**, not as an
alternative end state.

| Option | What it means | Status |
|---|---|---|
| **(a) repoint the web worker at the wasm engine** | `web/src/sampler.worker.ts` calls `engine_run_mcmc_native` (or a resident handle) instead of `runMCMC`; the UI keeps its React/TS layer | ★ **CHOSEN.** Feasible — see W9-0 — but the streaming/epoch model has to be redesigned |
| (b) a named carve-out: the TS kernel survives for the browser only | — | ⛔ **REFUSED** |
| (c) port the UI compute piecemeal | consensus/live-snapshot/classEss move one at a time behind `sampler-protocol` | ★ **retained as the SEQUENCING of (a)** — lowest risk, and the long tail is why W9 is on the critical path |

★ **AND THE DECISION RE-FRAMES THE WORK: this is an INTERFACE problem, not a PORTING problem.** Nearly all of
bucket (a) below ALREADY EXISTS in Rust — ✔ `rust/src/runner.rs`, `fsa/{bionj,distance,fitch,pair_selection}.rs`,
`analysis/{consensus,consensus_alignment,trace_diag,simulator}.rs` (with `trace_diag.rs:302/306` carrying
`alignment_trace_ess` / `topology_trace_ess`), `io/{mod,newick,stockholm_annotations,decimal_year}.rs`,
`tree.rs`, `sequence.rs`, `numerics/rng.rs`, `models/codon.rs`, `iupac.rs` — and `engine_run_mcmc_native` is
already one of **159** `#[wasm_bindgen]` exports (`wasm_api.rs:1726`). What is missing is **COARSE-GRAINED
wasm ENTRY POINTS + MARSHALLING**, where the web today calls fine-grained TS functions.
⚠ **Three bucket-(a) modules have NO wasm-reachable counterpart today** and are the real porting residue:
`ts/proposal-models.ts` (`autoPickProposalModel` / `proposalModelByName`, used by `sampler-inputs.ts:23`,
`data-input.ts:34` and 3 panels), `ts/tree-consensus.ts` (`maxCladeCredibilityTree` — the capability exists
behind `commands/consensus_tree.rs`, i.e. the native CLI, not an export), and `ts/io/writers.ts`'s
`historyToNewick` (`data-input.ts:29`) — ⚠ which §0's "Stays" table calls "web-only ⇒ nothing to port",
true of the FILE but not of the fact that it consumes a D1 `History` VALUE.

### The three-bucket split — the per-module assignment for all 45 value imports

✔ Derived from §1.4's measurement. **(a) 23 modules · (b) 5 · (c) 16 · plus 1 test fixture.**

| Bucket | Modules | Disposition |
|---|---|---|
| **(a) KERNEL / COMPUTE ⇒ must come from wasm** (23) | `run-analysis`*, `history`*, `msa`*, `submat`*, `ancestral`*, `substmodels/codon`*, `fsa/bionj`*, `fsa/bionj-history`*, `fsa/distance`*, `fsa/fitch`*, `tree`, `sequence`, `rng`, `diagnostics`, `alphabet-detect`, `consensus`, `tree-consensus`, `proposal-models`, `leaf-annotations`, `io/newick-meta`, `io/stockholm-annotations`, `io/taxon-names`, `io/writers` | **W9-2/-3/-4** + the wasm-interface increment **W9-15**. (`*` = also on the D1/D2 delete lists, so these 12 have no choice) |
| **(b) DESCRIPTOR / SPEC DATA ⇒ becomes Rust-generated** (5) | `plugin-registry`, `plugin-registry-index`, `moves/move-registry`, `moves/move-descriptor`, `evolbrew/manifest-builder` (+ `options-spec`, type-only) | **W8** — the web becomes a CONSUMER of Rust-generated artifacts. ⚠ **`ts/moves/` is a D1 DELETE GLOB**, so `move-registry`/`move-descriptor` must be explicitly CARVED OUT of D1 and re-homed as generated descriptor data, or the web Moves panel loses its source |
| **(c) APP-LAYER TS THAT LEGITIMATELY STAYS** (16) | the **8** `ts/ledger/*` (`determinism-harness`, `epoch`, `identity`, `ledger-client`, `ledger-handlers`, `ledger-safe`, `server`, `storage`) ✔ — **there is NO Rust ledger** (`ls rust/src/ledger*` is empty; it is an AWS/web concern, not kernel) — plus `agent/tools`, `run-controls`, `tier-usage`, `gpu-policy`, `perf-counters`, `gap-config`, `webgpu/host`, `wasm/wasm-loader` | STAYS. ⚠ not 7 ledger modules: **8** value-imported (+`ledger/block` type-only) |
| *(a test fixture, not a module)* | `ts/__tests__/__data__/lg.json` ← `web/src/__tests__/interface-inputs.test.ts:8` | content-address it (§4.4) |

⛔ **ONE CONSEQUENCE THE BUCKETS DO NOT RESOLVE BY THEMSELVES — the (c)→(a) dependency.**
`ts/ledger/{determinism-harness, epoch, block}` sit in bucket (c), but their PREMISE is that a ledger block
is a pure function of `(manifest, checkpoint)` — i.e. **they assert KERNEL reproducibility**. Move the
kernel entirely behind wasm and **the determinism harness must call wasm too**. This is the single place
where "app-layer TS stays" and "no TS kernel" rub against each other, and it is why W9-8 and W9-10 are not
optional tail items. ⇒ **W9-16.**

★ **CAPABILITY ALREADY EXISTS, which is the strongest argument for (a).** `engine_run_mcmc_native(history_json,
q_row_major, pi, config_json)` (`wasm_api.rs:1726`) takes the full `NativeRunConfig`, accepts
`resume_rng_hex` to restore the exact MT stream position (`engine/run.rs:438`, `:787-788`), and returns
`final_rng_state`. So "run N iterations from {state, rngState}, return the new rngState" — the web ledger-epoch
contract — maps onto it **directly** (W9-0).

| # | Increment | Size | Gate | Done when |
|---|---|---|---|---|
| W9-0 | **record the epoch/resume feasibility** as a measured premise (it is, today) | XS | — | a one-paragraph note in this plan's eventual follow-up |
| W9-1 | **generate `web/src/sampler-protocol.ts` FROM Rust types** (serde + ts-rs/typeshare/schemars) instead of hand-maintaining two copies of a 9-variant discriminated union across a process boundary | M | a Rust-side field rename breaks the TS build | `[[hand-maintained-list-drift-class]]` applied to the engine's public API: drift shows up as a silently blank dashboard panel, not a compile error. ★ `web/src/sampler-protocol.ts` (141 lines, `ToWorker`/`FromWorker`) is already a narrow serialisable boundary — hold it fixed and swap what implements the worker side |
| W9-2 | **mid-run streaming.** The engine entry is a BLOCKING whole-run call with **no callback**; the web worker today yields to the event loop every 8 iterations (`sampler.worker.ts:52` `YIELD_EVERY = 8`, with the comment block at `:44-51` explaining that a Stop message would otherwise sit undelivered for a whole epoch) and streams per-sample scalars + periodic MSA snapshots | L | Stop latency measured; the dashboard still streams | ⚠ **non-obvious coupling: epoch size is simultaneously a UX parameter (Stop latency), a streaming parameter (the dashboard) and a LEDGER parameter (one signed block per epoch).** Any of the three constrains the others |
| W9-3 | **re-cut `EngineHandle` over `NativeRunConfig`.** The resident-stepping API that would solve W9-2 exists (`step()`, `current_log_target()`, `branch_lengths_json()`, `indel_rates()`) but its constructor `engine_handle_new` (`wasm_api.rs:3028`) is a **~40-POSITIONAL-ARGUMENT** legacy signature covering only base TKF92 + GTR + the +I/+Γ mixture — no substitution owners, no Mode-2, no trait-CTMC, no BMTR, no CAT/cmixture | M | a real config runs through the handle | ★ 40 positionals is the same anti-pattern the no-closures rule targets, read the other way |
| W9-4 | **the engine emits the full `FromWorker` set**, including the three payloads the TS worker currently COMPUTES: `LiveSnapshot` (ladderized leaf+ancestral rows, per-row tree x-coords, parent indices, the K-draw ancestral boil), `RunSummary.classEss` (per-move-class ESS + wall-clock), `ResultsMsg` (MEA consensus alignment, MCC tree plain + clade-annotated, MEA/MCC scores, per-column reliabilities) | L | the dashboard renders identically | ⚠ the native binary prints NOTHING on a successful run today; `--move-stats` was the first machine-readable counter output. Threading progress emission through the run loop afterwards is invasive |
| W9-5 | **`evolmoves capabilities --json`** — the supported plugin set, version, build fingerprint, available exec modes, AND the detected GPU adapter + which optional wgpu capabilities are actually enabled (f64, push constants, timestamp queries, subgroups, buffer limits) | S | the web stops hardcoding a drifting support list | `build-info` (`commands/build_info.rs`, 28 lines) is the seam; it carries no plugin set, no exec-mode list, no GPU query |
| W9-6 | **record the exec mode IN the output artifact AND in the checkpoint**, so audit-tier eligibility is a checkable property of the artifact rather than an assumption in UI code | S | — | ⚠ changes output/snapshot CONTENTS, which the desktop requirements flag as "the expensive kind to revisit". `snapshot.rs` has no exec-mode field (⚠ it is no longer 82 lines — W6.D-3 grew it). The golden tier already refuses a non-Audit cell at load, so the harness wants this too. ★ **Sequence AFTER W6.D-3** — it is a snapshot-format change, and W6.D-3 is what makes such a change diagnosable |
| W9-7 | **keep `MCMCSnapshot` engine-agnostic** ⇒ cross-ENGINE resume (start in the browser on wasm, finish natively) | M | a browser-written checkpoint resumes natively byte-identically | UNVERIFIED whether any cross-engine resume test exists; the whole resume family is native-vs-native. "Free to preserve, expensive to remove once present." Entangled with the TS-exact `manifestDigest` (W6.B). ★ **Also sequence AFTER W6.D-3**: a second snapshot-format consumer is exactly the case a format version exists for |
| W9-8 | **`ts/ledger/epoch.ts`** — the block PRODUCER (`:193` `await runMCMC(...)`) must carry the epoch contract (genesis checkpoint, bit-exact resume from {state, rngState}, one block per epoch) across to Rust | L | a signed block is produced with no `ts/mcmc-runner` import | the resume PRIMITIVE exists engine-side; what is missing is the checkpoint/block assembly above it |
| W9-9 | **`scripts/mcp-server.ts` / `ts/agent/tools.ts`** (75 eager `ts/` files) — re-point at the native binary or the wasm engine via the existing `RunHost` injection seam (`ts/agent/tools.ts:363` `export interface RunHost`, `:379` `setRunHost`) | M | `npm run mcp` works with no kernel import | ★ the RunHost seam is the pattern to generalise; one Rust-backed run host serves both the MCP server and the web agent path |
| W9-10 | **the web Playwright determinism gate** (`web/playwright/determinism-gate.spec.ts`) has NO Rust leg (`grep -n 'native\|rust\|engine_'` returns nothing) — its oracle is `ts/ledger/determinism-harness.runDeterminismHashVector`. Successor: compare the browser hash vector against the native `--trajectory-hash`, already gated native-vs-wasm | S | the gate passes with a Rust oracle | turns a TS-oracle gate into a cross-tier one |
| W9-11 | **the 17 web vitest suites** — 14 import into `ts/` (run-analysis, agent/tools, plugin-registry-index, manifest-builder, diagnostics, history, tree, sequence, fsa/*, ledger/*). A **fifth oracle tier absent from R1–R9** | M | `cd web && npx vitest run` green with no deleted import | fold this tier into the suite inventory alongside tier-1 / engine-logsub / native-cli / cargo |
| W9-12 | **`ts/browser.ts` — delete or make load-bearing.** Nothing imports it (only `package.json`'s `exports['.'].browser` points at it); `web/src` imports `../../ts/*` directly. Worse, its header at `:24-26` asserts `ts/mcmc-runner.ts` is "kept excluded for the v1 in-browser surface", which is false in effect — the worker reaches mcmc-runner via `run-analysis` (`ts/run-analysis.ts:45`) and `ledger/epoch` | XS | — | ⚠ a stale claimed invariant with no enforcing consumer is `[[hand-maintained-list-drift-class]]` in doc form |
| W9-13 | ★ **DECIDED (D-H, owner 2026-11-22): "adopt the generated wasm `.d.ts` instead of handwritten types. Build step or committed copy, whichever is cleaner." ⇒ BUILD STEP (chosen on the merits below).** wasm-pack generates `rust/pkg/evolmoves.d.ts` (79 KB, ✔ **134** typed exports) and `rust/pkg-web/evolmoves.d.ts` (108 KB) on every build, and **no `ts/` file imports those types**. Typing is instead carried by hand: ✔ **TEN module-shaped interfaces across NINE files** in `ts/wasm/` (`dynfield`/`felsenstein`/`mixdom`/`smide` `WasmModule`, `felsenstein-paired` `PairWasmModule`, `holmes-rubin` `WasmModule` **and** `WasmMixModule`, `fsa` `FsaWasmModule`, `submat` `SubmatWasmModule`, `symeig` `SymEigWasmModule`) over a loader typed `Record<string, unknown>` (`ts/wasm/wasm-loader.ts:60`) — **all TEN are retired by this decision** | M | a Rust signature change is a TS compile error — the whole point: today a `wasm_bindgen` signature change needs BOTH the Rust sig AND a hand-written interface edited, and the second is silently optional (`[[wasm-api-handwritten-interface]]`) | ⚠ the claimed "NINE hand-written `WasmModule` interfaces / 167 `pub fn`" figures were loose: it is **10 interfaces across 9 FILES**, and the export surface that becomes a `.d.ts` is the **134** top-level `pub fn` (W2-6 already corrected the 167) |
| **W9-15** | ★ **the WASM INTERFACE increment — coarse-grained entry points + marshalling for all of bucket (a).** This is the scope the decision leaves open, and it is **L, not M**, justified: it is not porting (the Rust side exists — see above) but it must (i) design the coarse entry shape for ~23 fine-grained call sites across 2 worker files + `data-input.ts` + 6 panels, (ii) marshal `History` / `MSA` / tree structures across the boundary where the web today holds TS objects and calls methods on them, (iii) carry the THREE modules with no wasm counterpart (`proposal-models`, `tree-consensus`, `io/writers::historyToNewick`), and (iv) do it without a differential gate, because the TS halves are what is being deleted. It subsumes W9-2/-3/-4 as its sub-increments rather than replacing them | **L** | `grep -rhoE "from '(\.\./)+ts/" web/src` returns only buckets (b) and (c) (= D8); the dashboard renders identically; `cd web && npx vitest run` green | ⚠ if this is sized S or M by a future reader, they have mistaken "the Rust function exists" for "the interface exists" |
| **W9-16** | ★ **the (c)→(a) dependency: `ts/ledger/determinism-harness` must call WASM.** Its premise is that a block is a pure function of `(manifest, checkpoint)`, i.e. a KERNEL-reproducibility assertion; with the kernel behind wasm it must assert about wasm. Bundles with W9-10 (the Playwright gate) and W9-8 (the block producer) | M | a signed block is produced and its hash vector verified with NO `ts/mcmc-runner` import, on both legs | ⛔ the ONE place "app-layer TS stays" and "no TS kernel" conflict. Leaving it implicit is how bucket (c) silently becomes a kernel carve-out |
| W9-13b | ★ **the BUILD-STEP justification, recorded because D-H left the mechanism to me — and the premise the plan called a BLOCKER is NOT one.** ⚠ **MEASURED: CI ALREADY BUILDS THE WASM, BEFORE IT TYPECHECKS.** `.github/workflows/ci.yml:57-60` installs the wasm32 target + wasm-pack, `:66` runs **`npm run build:wasm:node`**, and `:84` runs `npm run typecheck` — in that order. So `rust/pkg/evolmoves.d.ts` is ALREADY ON DISK at typecheck time in CI and in any local `npm run build:wasm`, and "`/pkg` is gitignored ⇒ needs a build step or a committed copy" costs **nothing new**: the build step exists. ⇒ **BUILD STEP, in one sentence: a committed copy would be a second artifact asserting a fact about a first, which can go stale silently and would need its own parity test to not — i.e. `[[hand-maintained-list-drift-class]]` re-introduced to escape ten hand-written interfaces.** Three supporting notes: (a) `rust/.gitignore` excludes `/target`, `/pkg`, `/pkg-web`, `/pkg-node` — committing one `.d.ts` out of a gitignored tree is an exception future readers will not expect; (b) the generated file is 79 KB and churns on every signature change, so a committed copy is review noise with no review value; (c) ⚠ **ONE real obligation the build step carries and the committed copy would not: any consumer that typechecks WITHOUT a wasm build breaks.** `tsconfig.typecheck.json` must therefore keep the import resolvable — the clean shape is a path alias to `rust/pkg/evolmoves.d.ts` plus a **loud, named failure** if it is absent (`[[no-env-gating-no-silent-fallback]]`), never a `declare module` stub that would silently restore today's untyped surface | S | `npm run typecheck` fails with a NAMED message when `rust/pkg/` is absent, and passes after `npm run build:wasm`; deleting any one of the ten hand-written interfaces does not break the build (because nothing reads them any more) | ⚠ **the two `.d.ts` files are NOT identical** (79 KB node vs 108 KB web) ⇒ decide which the `ts/` types resolve against, or type against the node one and gate the web one separately; the web app imports the `pkg-web` build |
| W9-14 | **`ts/mcmc-engine-driver.ts` (`runMCMCViaEngine`, 103 lines) has exactly ONE consumer: its own test.** It is the TS-side prototype of the web replacement — it drives a chain through `engine_run_mcmc_native` and reconstructs real `History` objects plus the readouts a harness consumes | S | a second, production consumer exists | ★ its header already documents the governing constraint: `MCMCConfig.priorTerms` are opaque closures that cannot be marshalled back into the engine's typed owner config, which is why the direct-config shape is mandatory |

★ **FOUR snapshot-format facts measured during W6.D-3 and left UNFIXED, because each is a format change in its own right and now has a version to be diagnosable under. The next person to open `snapshot.rs` should read these first.**

| fact (MEASURED 2026-11-25) | why it was not fixed here |
|---|---|
| **`num_iterations`, `alphabet` and `model` are WRITTEN BUT NEVER READ** — `grep snap.<field>` over the resume path returns **0** for each, against 1-2 for every other field; `num_iterations` is additionally redundant (the writer sets it and `iter` to the same `total_iter`) | removing a written field IS a format change ⇒ it would need a `SNAPSHOT_VERSION` bump for no functional gain, and the fields are useful to a human reading a checkpoint. ⚠ The struct's doc comment described two of them as being there *"for a self-contained reload"* — aspirational, not live (the resume rebuilds both from its own argv, and the `fingerprint` is what makes that safe). **Corrected in place**, because a comment claiming a field is load-bearing is how a later reader builds on one that is not |
| ⛔ **RETRACTED — this row's original claim was FALSE, and I propagated it from an unverified survey-agent report.** It read: *"`CatResumeState.rho: Option<Vec<f64>>` has NO `#[serde(default)]` … ⇒ a `cat` block lacking the key is a HARD deserialize error surfacing as the generic 'corrupt snapshot'"*. ✔ MEASURED on a real `--sample-cat` checkpoint: **deleting `cat.rho` resumes fine, exit 0.** serde_derive special-cases `Option<T>` — a missing field deserializes to `None` with no attribute needed — so `#[serde(default)]` is REDUNDANT on every one of `Snapshot`'s thirteen `Option` fields, and the ONE place it is load-bearing is the new `version: u32`, which is not an `Option`. What IS a generic *"corrupt snapshot"* is a **TYPE** error: `cat.rho: "not-a-list"` ⇒ *"corrupt snapshot (invalid type: string \"not-a-list\", expected a sequence)"* | ⇒ **nothing to fix, and a REAL rule falls out instead:** for the version field to own the diagnosis, every FUTURE field must be an `Option` or carry `#[serde(default)]`, and no existing field's TYPE may change — serde runs first and a type change is outside what any version field can diagnose. That rule is now in `SNAPSHOT_VERSION`'s doc comment. ⚠ The process failure is the durable part: an agent's measured-sounding claim is a CANDIDATE, not a finding, and this one reached the plan, CLAUDE.md and a commit message unverified — in the same session that wrote that lesson down |
| **the snapshot format is SPLIT ACROSS TWO CRATES.** `Snapshot` is `pub(crate)` to the `[[bin]]`, while FIVE of its SIX nested types are `pub` in the LIB (`evolmoves::engine::{GtrResumeState, CatResumeState, MixDomResumeState, Mode2ResumeState}`, `HistoryData`) | ⇒ **a direct input to W9-7.** A cross-ENGINE resume (browser-written, natively finished) needs the type — or at minimum `SNAPSHOT_VERSION` and `snapshot_format_error` — HOISTED into the lib, since a wasm build cannot see the binary crate. Named now so W9-7 does not discover it as a refactor |
| **the file is `serde_json::to_string`, one line, no trailing newline**, and `#[serde(default)]` without `skip_serializing_if` means all 22 top-level keys are ALWAYS present — 12-13 of them as explicit `null` | not a defect; recorded because two plausible pieces of future work (diffing checkpoints; treating an absent key as meaningful) both rest on assumptions this measurement contradicts |


---

### W10 — RETIRE: the quarantine (★ D-M: a MOVE, not a deletion), the CI tiers, and the doc migration

**Goal.** D1–D3, D9, D10.

| # | Increment | Size | Gate | Done when |
|---|---|---|---|---|
| W10-1 | **a RETIREMENT manifest** (★ D-M: it was a *deletion* manifest; the step is now a MOVE to the attic and the manifest's job is unchanged). One table: every `ts/` file to be deleted, and for each, the successor instrument (a cell id, a cargo test name, or "dropped, because …"). Derived mechanically from §7 plus the oracle census. ★ **It must classify each `cli-*` suite as (a) SUBJECT DELETED ⇒ drop, or (b) SUBJECT SURVIVES ⇒ name the successor** | M | the manifest has no empty successor cell; no `cli-*` suite is unclassified | this is the artifact that makes the deletion reviewable instead of a bulk `git rm` |
| W10-1b | ★ **re-home `cli-wasm-load`'s no-silent-fallback assertion BEFORE deleting it.** It is the ONLY gate asserting the wasm loader does not silently fall back to pure TS — and `ts/wasm/` is **NOT** in D1's or D2's deletion lists (the ledger, MCP and web paths all need it), so its SUBJECT survives. Deleting the suite removes the enforcement of T-17 for every surviving Node entry point | S | a `scripts/wasm-tier` check (or a web vitest) fails when the loader falls back, and fails when `process.getBuiltinModule` is deleted — the exact two conditions the suite tests today | ⚠ same class, same obligation: `cli-path-collisions`, `cli-manifest-drift`, `cli-resume-trace-continuity` (the last overlaps W3.A-9) |
| W10-2 | ★ **MOVE TO THE ATTIC, in dependency order (D-M, owner 2026-11-25 — this row said *delete* until then).** ⚠ **FIRST BATCH, CORRECTED: `ts/cli/` + ALL 53 TS-CLI-DEPENDENT `native-cli-*` SUITES + the 17 `cli-*.test.ts` + `cli.test.ts`, IN ONE COMMIT.** ✔ Measured: of the 73 `native-cli-*` suites, **53 reach the TS CLI** (24 by a literal `ts/cli/evolmoves.ts` path, the rest via an `npx tsx` argv), so moving `ts/cli/` alone turns **53 suites RED** — they must go ATOMICALLY with it, INTO THE ATTIC rather than away, because a suite separated from its subject cannot be dug out and re-run later (D-M). The old batch-1 named only the 18 `cli-*`. Then: the runner + orchestration, then the kernel, then the plugins, then `ts/__tests__/__data__/` | L | ⚠ **after each batch the gate must be able to SEE the breakage, and the old one could not — it contained NO `npx jest` at all**: `cargo test --release --features cli`, `golden verify`, `cd web && npm run build && npx vitest run`, `npm run typecheck`, **PLUS `npx jest` (the tier-1 recipe with all TWELVE ignore patterns re-stated)**, **PLUS an explicit `ts/webgpu` + `ts/experiments` check** — `npm run typecheck`'s `include` is `ts/**/*.ts` (so it does cover `ts/__tests__`) but its `exclude` is `["node_modules","ts/experiments","ts/webgpu","ts/mcp",…]` (`tsconfig.typecheck.json:40`), and jest ignores `ts/webgpu` too (W2-8) | ⛔ **MECHANICAL PRE-CONDITION on the final batch**, not a per-tranche habit: `golden verify` must report ZERO cells whose `inputs` resolve outside `rust/tests/golden/inputs/`. See §4.4 — **21 of the 73 `native-cli-*` suites read from `__data__` today and only 12 content-addressed inputs exist**  ⛔ **AND the move is only half the step**: the batch is not done until the live tree imports nothing from the attic (W10-6) — an attic something still reaches is not an attic, and the live tree would simply keep working, so the breakage would be invisible. |
| W10-3 ✔ **DONE 2026-11-23** | ★ **encode the three tiers in CI** (fixes §1.5). Three jobs: tier-1 fast; `native-cli-*` `--runInBand`; and `engine-logsub-parity` alone, nightly/dispatch only. ⚠ **TWELVE ignore patterns, not eleven** — and better: ⛔ **have the CI job READ the patterns from `jest.config.mjs` rather than re-state them**, since a re-stated list IS a hand-maintained list (this plan's own T-6) and `ledger-dynamodb-store` is exactly the entry whose omission breaks the 0-skip property. (Passing `--testPathIgnorePatterns` on the CLI **REPLACES** the config list, which is why the list has to appear at all.) ★ **PIN THE CARGO PROFILE for the golden jobs: `--release --features cli`, matching the mint provenance.** ✔ `ci.yml:76` runs a DEBUG `cargo test --manifest-path rust/Cargo.toml --features cli`, so `golden_{mcmc,cli,kernel}.rs` spawn the DEBUG `CARGO_BIN_EXE_evolmoves` against cells minted from a RELEASE binary — while `BuildInfo` records the release-profile knobs incl. `debug_assertions` (CLAUDE.md records that one as load-bearing, Batch C ⑨) and is deliberately EXCLUDED from pass/fail. ✔ **And the two profiles do not even run the same test SET**: 316 in debug vs **315** in release, because `engine/topology/carried_clv.rs:243` is `#[cfg(all(test, debug_assertions))]`. The tier is green today ⇒ the profile is EMPIRICALLY neutral, but any future profile sensitivity would be silent by design. ⇒ add a cargo test asserting the running binary's `BuildInfo` profile block matches the cells' recorded one, **reported as a NAMED DIAGNOSTIC (R-D), not folded into pass/fail** | S | CI goes green on a no-op PR | ⚠ do this EARLY, not at the end: an un-passable CI means none of the programme's guards actually gate a merge, which is the stated reason `ci.yml` exists.  ✔ **SHIPPED 2026-11-23:** FOUR jobs (`rust` / `tier1` / `native-cli` / `backstop`, the last `schedule`+`dispatch` only, plus a nightly cron); the patterns are DERIVED by `jest.config.tier1.mjs` SPREADING the base array, with `test:tier1` / `test:native-cli` / `test:backstop` in `package.json` so CI and a human run the identical command; `ts/__tests__/test-tier-partition.test.ts` (4) asserts the three tiers EXACTLY PARTITION the estate (✔ **364 + 73 + 1 = 438, empty diff**) and that the derived config RESTATES no base pattern (a SOURCE-TEXT check, the stronger form); the cargo profile is pinned `--release --features cli`; and R-D ships as `the_golden_cells_were_minted_under_this_profile`, a NAMED DIAGNOSTIC that prints and PASSES (⇒ *all 11 artifact cells, release, debug_assertions false*) |
| **W10-6** | ★ **the ATTIC IMPORT GUARD** (new, D-M). A check that no LIVE file imports from the attic — the shape `golden_*.rs`'s TS-independence scanner already uses, applied the other way round | XS | it fails on a planted `import … from '../attic/ts/mcmc'`, and it names the file | ⛔ **Without it D-M is unenforced and unenforceable by reading.** An attic something still reaches is not an attic, and the symptom is NOTHING — the live tree keeps working. This is the whole mechanical content of *"just make sure nothing calls it"* |
| **W10-7** | ★ **the ATTIC LIVENESS CHECK — ✔ DECIDED (owner 2026-11-25): keep it warm.** One nightly job that runs ONE *few-iteration `mcmc`* invocation from a self-contained smoke script INSIDE the attic, asserting exit 0 | XS | the nightly fails the day the attic stops running | ⛔ **NOT `--version`**: the stated use needs the KERNEL to execute, and a parser smoke test would stay green with the engine broken (T-3).  ⛔ **The fixture lives in the attic**, because `ts/__tests__/__data__/` moves there too — a check pointing at the live tree would break on the move and be "fixed" by re-pointing it at something that no longer exercises TypeScript.  ★ It also keeps the attic's `package.json` deps (`mathjs`, `mersennetwister`, …) honest: removing them at retirement makes the attic unrunnable on the spot.  ⚠ ONE job, no elaboration — the owner expects the attic *"not to be inhabited for long"*, and W10-8 is its end date |
| **W10-8** | ★ **the actual DELETION — LAST, and a separate change** (D-M). `git rm` the attic | XS | — | ⛔ **Entry condition: W5 and W12 are DONE** (every stat and unit suite has a Rust home, D12/D13), not merely Phase E.  Until then the attic is the recovery path for a wrongly-frozen value, which is T-2's only mitigation (see D-M).  ⚠ Deliberately its own row so the deletion is a decision someone takes, not a consequence of finishing something else |
| W10-4 | **doc migration — the FULL ⚑ "update these together" checklist**, not just CLAUDE.md. (a) **CLAUDE.md**: the "Cross-Reference: LaTeX Specification to TypeScript" table is 117 rows, of which **83 cite a `.ts` file and 4 cite Rust** ⇒ title changed + every row re-pointed; plus de-stale its "Remaining P2" line (which still lists the dropped item-20 degenerate-peel repair) and its "66 native-cli suites" / `KNOWN DEFECT=6` figures. (b) **README.md** Capabilities + Usage — the user-facing "what the tool does + how to run it", which currently documents the TS CLI. (c) **`doc/plans/roadmap.md` §2** — see W10-4b. (d) **`doc/plugin-author-guide.md`** — it is the plugin/extension REFERENCE and every example is a TS closure-term; post-retirement a plugin is a Rust tag + a registry entry. (e) **agent memory** — the index plus the topic files naming TS as the reference tier. (f) **CLI `help:` strings** — W8-3 moves their AUTHORSHIP, so the CLAUDE.md rule governing them (user-facing only; no `F2.x`, no `\secref`, no file paths) must be re-stated against the new owner. The 861 `\secref{…}` annotations across 254 `ts/` files need a stated disposition (port the subset naming a spec section for a ported function, or accept losing it); Rust has **44** across 19 files | M–L | no CLAUDE.md row cites a deleted file; `grep -rn 'ts/' README.md doc/plugin-author-guide.md` has no kernel path | ★ the `\secref` skew is measurable and burn-down-able: the 44 Rust sites are the already-traceable ones |
| W10-4b | ★ **the roadmap F2.8 row, as a standalone item** (this plan has now recorded the problem TWICE — in W6.B and §7.1 — with no owner). `roadmap.md:78` reads F2.8 as `~` with only "hierarchical/global SBC" remaining; that is true **in TS** and the Rust side is **0%**. A reader planning work off the roadmap would conclude multi-family is nearly done | XS | the row states the tier split explicitly | ⚠ audit the WHOLE of §2 the same way: any `✓`/`~` whose evidence is a TS implementation must say so |
| W10-4c | **archive the superseded plan + annotate the stale pointer.** `git mv doc/plans/rust-port-ts-retirement.md doc/archive/` (the doc-hierarchy policy: a plan graduates when its work ships or is superseded) and fix its in-repo path references; and annotate `doc/proposals/incremental-subst-clv.md`, whose "headline win" framing is DISPROVEN (O3d) yet still reachable from a live plan | XS | `grep -rn 'rust-port-ts-retirement' doc/ CLAUDE.md` resolves only to the archive path | ⛔ ALSO applies to `doc/plans/rust-port-optimization-phase.md`'s two stale pointers (infra-prereq #4 and ladder O0d still name the retired `EVOLMOVES_ENGINE` switch) |
| W10-5 | **task-list hygiene**: close #164 (W6.C), **re-scope #170 into W6.B's complete three-disposition refusal register** rather than re-running it (the 2026-10-26 inventory has known-stale entries — incl. a written retraction of its `--calibrate` entry — and predates three fix batches), and convert #174 from a finite task into a per-increment review criterion. Also close #197's superseded framing and #193/#194/#196 if still open in the tracker | XS | every W6.B-absent refusal has a disposition | —  ✔ **FIRST DRAFT DONE 2026-11-26** — `ts/refusal-register.ts` (222 rows) + `ts/__tests__/refusal-register.test.ts` (5 tier-1 guards) + a `die()`-site extractor.  ★ **The population is DERIVED FROM THE RUST SOURCE** and compared to the rows as SETS both directions, because a hand-written list cannot discharge D11: the failure mode is a refusal added LATER with no disposition.  ⛔ **UNFILTERED, for a measured reason:** a first pass filtered by keyword, found 72, and MISSED the `--sample-dynfield` refusal — the one standing owner-approved omission — whose wording contains none of the words a filter reaches for.  All **246 sites / 222 distinct messages** classified into NINE classes; five are disposed of by their class alone, four owe a per-row `why` + `w6b`.  ⛔ There is **no `permanent-narrowing` member on the union type**, so a proposed entry is a visible edit in a reviewed diff rather than a row in a data file.  ★ **THE FINDING: 24 PORT refusals are ABSENT from the sized table above** — i.e. the ~28-item prose list immediately preceding it now has per-row dispositions.  **ELEVEN were MEASURED against the reference** (fixture `test.stk`, `-n 3`); NINE RUN on the TS CLI ⇒ real gaps (`--max-seconds`, `--ledger-tier`, `--manifest`, `--diagnostics-json`, `--leaf-annotations`, `--tabulate-time-grid`, `--trait-kind`, `--reattach-attach nn`, finite `--max-branch-length`).  ⛔⛔ **AND ONE CORRECTION TO THIS SECTION'S OWN LIST: `fbd-sampled-ancestor-move` is NOT a gap** — ✔ MEASURED, the TS CLI REFUSES `--weight-fbd-sa` with the IDENTICAL message word for word, so it is MIRRORED and there is nothing to port (lifting it needs a `\secref{fbdsa}` amendment, a SPEC item).  One item comes OFF the funded list.  ⚠ **Three rows record a QUESTION rather than an answer** (`--calibrate-correction` × a non-coalescent prior, `--sample-tkfdp × --gamma/--invariable`, `--checkpoint × --adapt-weights`): plausible MIRRORED readings, not measured, and each `why` says so.  ★★ **SUPERSEDED AS TO ITS ARTIFACT, 2026-12-19:** the register has MOVED to `rust/src/bin/evolmoves/refusals.rs` (I10, `rust-abstraction-parity.md` §13) and the TypeScript trio is DELETED — it was TypeScript describing Rust, so D-C's only instrument died with the reference. The figures above are the reference's and are superseded: **343 sites / 301 rows** over TWO idioms, not 246/222 over one. ⚠ Read the counts here as history. ⚠ **STILL OPEN in this row:** the TASK-LIST half — closing #164, re-pointing #170/#174, and #197/#193/#194/#196 — which needs the tracker, not the source |
| **W10-5b** (NEW, found while shipping W5-1) | ✔ **CLOSED 2026-12-19 by I10** (`doc/plans/rust-abstraction-parity.md` §13), and the row's prediction was RIGHT AND UNDER-COUNTED. The register no longer lives in TypeScript at all: it is `rust/src/bin/evolmoves/refusals.rs` — a code-aware TWO-IDIOM extractor (`die()` **and** `eprintln!(…); exit(1)`), **343 sites / 301 dispositioned rows**, and an 8-test census in the crate it describes, so D-C's only instrument now outlives the reference. ⛔ **The hidden narrowing this row named is REAL, and there are TWO of them, both MEASURED against the reference 2026-12-19:** `init -i <codon.fa> -m ecm-rest.json` and `calibrate-weights -m ecm-rest.json --input codon-x4.stk` both RUN on the reference (exit 0; the former reports *"Multi-character-token (codon) alphabet detected (61 tokens)"* and writes a tree + MSA, the latter reports `topoESS=9.4`) and both exit 1 natively ⇒ two PORT rows, sized **M** and **S**, that the `die()`-only population could not see. ★ The blocker is the warm-start INGEST, not the DP — `encode_with_gaps_tolerant` walks CHARACTERS while the aligners index `a = pi.len()`, already 61 — and `sequence::tokenize_fixed_width` plus `model::load_codon_model_file` are ALREADY ported, so it is threading a width through the decode rather than new machinery. ✔ **And the row's count of 94 is EXACTLY right, reconciled two ways:** the final population is 343 sites of which **249 `die()` and 94 `eprintln!; exit(1)`**, and a raw `grep -c 'exit(1)'` gives 95 minus `die`'s own definition. Its expectation that they would be *"mostly error-propagation"* held too: the 94 sites are **75 new KEYS**, and across the whole register the split is 75 error-propagation / 60 argument-validation / 56 precondition / 41 port / 33 native-only-tooling / 23 mirrored-refusal / 8 composition-guard / 3 dropped-because / 2 internal-invariant, with exactly three of the new rows owing prose. ⛔⛔ **Plus a defect in the OLD extractor this row did not anticipate: it was scraping PROSE.** Reading raw source with no code-awareness, four of its 253 "refusals" were the word `die()` inside an explanatory COMMENT, and a fifth real message had a comment spliced into its middle. One phantom was the sole site of its key, so the register carried a row for a refusal the binary cannot emit. | M | every refusal in BOTH idioms has a disposition, checked in-crate | ✔ **DONE** — §13 carries the measurements, the five proven-to-bite perturbations, and the field-by-field certification that the 226 transcribed rows kept their `cls`/`w6b`/`size`/`why` before the reference copy was deleted. |

---

### W11 — PERF: the parallel tail

**Goal.** Finish or formally close the Phase-2 optimisation ladder.

⚠ **CORRECTION: the briefing's list of unshipped O-items is wrong on two of six, and the "mined out" claim
is substantially RIGHT for a reason the briefing does not give.**

| Item | Briefing says | Measured |
|---|---|---|
| O2c | unshipped | **SHIPPED** (`87b73226`/`c1d12bb3`, the `--fast`-only `wide::f64x4` dot). What is unshipped is the ORIGINAL **item-17** content, because the O2c LABEL was repurposed between the ladder text (`:103`) and the shipped note (`:106`). Item 17 == task #32 |
| O3b | unshipped | **SHIPPED**, and the plan says so: `:189` "**O3b is COMPLETE: the entire realign + carried-CLV sweep→consumer boundary is probspace-throughout on both tiers**", across three sub-increments plus tasks #156/#157 |
| O6 | unshipped | **MEASURED DEAD at three independent levels** — O6a whole-tree 0.85–0.92×, O6b batched 0.87–1.05× across taxa 4/8/16, and the O6g resident-CEILING probe where `resident_gpu` (GPU compute MINUS upload) still loses at 8 and 16 taxa |
| O5 | unshipped perf | **not a perf item at all** — it CHANGES numerics and COSTS perf. It belongs in the retirement plan (see below) |

★ **Accurate restatement of "mined out":** the CPU bit-safe lane and the GPU lane are mined out *by
measurement*. What remains is (a) #32 constant-factor hygiene, which is the same shape as FOUR
measured-neutral-or-worse attempts in this repo, (b) O4a, which is maintainability with no measured perf
claim attached (⚠ **O4b is RELEGATED — off the schedule entirely**, W11-6 below), and (c) O5, which is a
reproducibility item.

| # | Increment | Size | Status / note |
|---|---|---|---|
| W11-1 | ★ **O5 / item 25 — a fixed shared summation order for the Audit tier, MOVED OUT of the perf plan and INTO this one** | **S-M — RE-SIZED from XL by measurement, 2026-11-27; CORE ✔ DONE same day** | ⛔⛔ **RE-SIZED XL → S-M BY MEASUREMENT (2026-11-27). The row's central premise — *"changes-numerics BY DEFINITION (fixes the order) → re-baseline every audit/golden fixture"* — is FALSE on this tree, so the ACCEPTED COST it enumerates (cross-tier re-baseline, `build:wasm`, a 95-minute certifying backstop, re-minting 9 cells, re-verifying the kernel family) IS NOT REQUIRED.** ✔ All four named properties ALREADY HOLD in `ExecMode::Audit`, and no non-canonical order was found on the Audit likelihood path: **libm-only** is the `detm` seam + `clippy.toml` CI-denied at THREE feature sets (TS-independent); **reassociation** is already Throughput-only — all 5 `dot_fast_reassoc` sites are `if throughput`, and `dot_fast_reassoc` holds the crate's ONLY `mul_add`, unreachable in Audit; **left-to-right `log_sum_exp`** is uniform and documented, with **ZERO** hash-order float sums on the Audit path (every candidate materialises to a `Vec` and `sort_unstable()`s first, each with a comment); **fixed thread-reduction order** holds — `rayon` appears ONCE as an order-preserving `par_iter().map().collect()`, there are NO `par_iter().sum()/reduce()/fold()` anywhere, no `std::thread`, and `engine/tests.rs::edge_peel_parallel_bit_identical_to_sequential` already pins parallel == sequential by trajectory digest.  ⇒ **deleting TS changes no bit.** ⚠ **AND A CORRECTION TO THE ROW'S OWN WORDING: Audit is NOT "no reassociation".** `detgemm` IS a `wide::f64x4` lane kernel with a deliberately non-sequential (but FIXED, explicitly-written) horizontal tree, and it is selected **in Audit** — the polarity is inverted from every other gate (Audit = SIMD, Throughput = nalgebra BLAS).  The real property is *a FIXED order*, not *no reassociation*. ⚠ **A SECOND CORRECTION, in the plan's favour:** the row says the native⇔wasm hash "CANNOT see a source-level reassociation" and concludes TS is the only instrument.  True of that hash — but the **7 `mcmc` golden cells are cargo-side and DO detect a fold-order change** (measured discriminating 4/4 on the trajectory digest, 2/4 on `trace.tsv`), and `rebaseline-guard` fires above 2 moved cells.  So a successor instrument already exists; it is narrower than the 1019 jest cases, not absent. ✔✔ **CORE SHIPPED 2026-11-27 — `rust/src/numerics/audit_order.rs`** (module doc = the normative statement N1-N6; 6 gates; cargo 378 → **384**).  **(1) the SPEC** is written self-standing — N1 the L→R `log_sum_exp` fold from a `+0.0` seed after an L→R max scan, N2 `log_add_exp`'s symmetric form, N3 canonical-order-not-hash-order, N4 no parallel reduction, N5 no FMA, N6 the `detm` seam.  **(2) the GATE** is **BIT PINS** on `log_sum_exp`/`log_add_exp`, transcribed from `ts/mathutil.ts` WHILE TS EXISTS (8 + 6 cases, IEEE-754 hex) — ★ and the pre-existing `math.rs` tests were MEASURED unable to see a fold-order change: reversing the accumulation moves `ordered_spread` by ONE ULP (`…cb` vs `…cc`) and `log_sum_exp_basic` **stays green**, because its fixtures are symmetric (`[0,0]`, `[1000,1000]`) and its tolerance is ~45 bits of slack.  Plus an ORDER-SENSITIVITY gate (reversing the input MUST move a bit, so a future tidy cannot sort the input and keep the pins green).  **(3) FMA-absence is now a CHECKED precondition** (`cfg!(target_feature = "fma")`), not a provenance field.  ★ **(4) a `neighbours_of` canonicalisation census** — 14 consumers, 8 sort and 6 are DECLARED order-free with a per-site reason (set-valued result / singleton-by-guard / unique-under-degree-3).  ⚠ **That gate took two corrections, both found by perturbing it:** keyed on FILE it let one declared site exempt every other site in the same file (deleting the real sort left it GREEN), and a 22-line sort window let an UNRELATED `tp_nodes.sort_unstable()` vouch for an unsorted binding.  Now keyed on (file, CALL-LINE NEEDLE) and on the BINDING NAME, and it names the perturbed site exactly.  ⚠ **A measured divergence DECLARED, not fixed:** TS `Math.max(...)` propagates NaN while the port's `if x > max` scan SKIPS it, so an ALL-NaN input gives `−∞` natively and NaN in the reference (the mixed case agrees).  Scope: a faithfulness question, not an order one.  ⬜ **TAILS:** the **82 TS-referential order comments** still cite `ts/…` by name — the spec now exists for them to point AT, but repointing them is a bulk edit that belongs with the retirement (W10), not here; and `fsa/amap.rs:99-101,162-170` (warm-start only, off the Audit target path) is still uncanonicalised.  ⇒ **ORIGINALLY: a SPECIFICATION + GATING exercise.** (1) write the Audit fold order down as a SELF-STANDING normative spec — today it is defined by reference to TypeScript in **82 order comments**, e.g. `engine/state.rs:1507-1528` cites `ts/run-analysis.ts:1220/1240` BY LINE; this is the only part genuinely blocked on TS still existing, because you transcribe FROM it; (2) build a Rust-side fold-order gate — `numerics/math.rs` tests are tolerance-based (`< 1e-15`), not bit pins, so the 1019 jest cases have no successor with any reach; (3) promote FMA-absence from a RECORDED provenance field to a CHECKED Audit precondition (`fma_enabled` is read at exactly one place, inside `differing_fields`, and `golden_mcmc.rs` explicitly pins that a provenance mismatch must NOT change the verdict); (4) optional — canonicalise `fsa/amap.rs:99-101,162-170`, the crate's only remaining uncanonicalised float-over-hash-map sums (warm-start only, off the Audit target path).  ★ item 25's `prior-sum order` component has ALREADY shipped incrementally, most recently by **W6.A-9**.  ⚠ The "changes-numerics by definition" wording predates O2c/O3c: it was written when it was UNKNOWN whether throughput reorderings would leak into Audit.  They did not. ★ **DECIDED (D-D) — and with O4b relegated this is the plan's LARGEST SEQUENCING CONSEQUENCE: the only item whose placement adds a graph edge (§2 `W11-numerics → W3`), creates a phase slot (B-6b) and adds an entry condition to Phase C.** It was also not in the perf plan's natural home. `exec_mode.rs:5-16` gives Audit TWO justifications: (a) "every numeric path reproduces the TS expression tree bit-for-bit" and (b) "native⇔wasm bit-identical, ledger-safe". **(a) DIES with TS. (b) SURVIVES and is load-bearing** — the web UI stays JS by directive, so wasm remains a production engine, and the ledger audit tier is evolbrew's reproducibility firewall. ★ **The consequence nobody has written down:** what PINS the audit summation order TODAY is `engine-logsub-parity` — **1019 jest cases over 263 blocks** against the TS reference, spanning every model family. The native⇔wasm trajectory hash **CANNOT see a source-level reassociation**, because native and wasm are the SAME Rust source compiled to two targets (a reassociation moves both); it only catches TARGET divergence (FMA, BLAS dispatch, libm), which `detgemm` + `detm` already close by construction. So deleting TS removes the only broad instrument over the audit fold order. ⚠ **CORRECTION — the "4 `mcmc` cells + 24 kernel cells" successor count is computed against TODAY's estate, not the post-Phase-C one, and the "cheaper after Phase 4" reasoning INVERTS the instrument dependency.** By Phase F the estate is **~150+ `mcmc`/`cli` cells + 263 `engine` cells + ~49 `kernel` cells** (§4.0's granularity rule), so a post-deletion fold-order change is a **regen of ~460 cells with no certifying oracle** — and the `kernel` family **REFUSES `WriteMode::Regen` outright**. So the Phase-F placement buys MECHANICAL cheapness at the price of making the change UNVERIFIABLE, which is the opposite of O5's stated purpose. ★ **DECIDED — T-20 #5 (D-D, owner 2026-11-22): OPTION (a) — LAND O5 BEFORE DELETION.** *"if 'land O5 before deletion' solves this issue, then just do that."* ⇒ **O5 MOVES OUT OF PHASE F and into the pre-deletion phases** (§6: Phase B/C, under RULE 1 — the new `W11-numerics → W3` graph edge), landing while the **1019 `engine-logsub-parity` jest cases over 263 blocks** still pin the audit fold order against an independent implementation. ⛔ **Option (b) is now REJECTED**: regenerating ~460 cells on engine authority alone is T-2's canonisation hazard, and the `kernel` family REFUSES `WriteMode::Regen` outright, so (b) was not even uniformly available. **THE ACCEPTED COST, stated so nobody re-discovers it as a surprise: a CROSS-TIER RE-BASELINE — TS + wasm + native + every parity family move together.** Concretely: `npm run build:wasm` in the same change (T-4 — a native-only rebuild leaves the TS leg on old code, three incidents); the `engine-logsub-parity` backstop re-run in full (~95 min) as the CERTIFYING measurement, not a formality; the 4 committed `mcmc` cells + 5 `cli` cells re-minted with TS still present; and the `kernel` family re-verified (⛔ NOT regenerated — a fold-order change that moves a `kernel` cell's value is an `EngineInaccurate` signal to investigate, since mpmath did not move). ★ **And the ORDERING WITHIN the pre-deletion window matters: O5 must land BEFORE W3's freeze, not merely before deletion** — a cell frozen pre-O5 and re-baselined post-O5 is the same unverifiable regen one phase earlier |
| W11-2 | **#32 / items 17 + 11 — constant-factor hygiene** (4 traceback front-inserts at `align/kernels.rs:537,883` + `align/triad.rs:203,240`; a per-call `Vec::with_capacity` in `numerics/math.rs:113` `log_hypergeom_2f1`; ~28 per-call `vec!`s in `kernels/holmes_rubin.rs:39-128,171-346,371-417`; the per-candidate `FelsensteinUpDownScratch::new` in `score_edge`) | M | ⚠ **MEASURE-FIRST with a pre-registered abandon criterion and an explicit expect-neutral prior.** This is the SAME SHAPE as three items this repo has already measured neutral and reverted: history-overlay B1 (−0.4% to −3.2%, mostly noise), B2b (change `[-0.89%, +0.52%, +2.03%]`, p=0.50, reverted), and the #192 `exp_at` result memo (achievable 1.029× at A=20, declined). All three were allocation/indirection-shaped |
| W11-3 | **item 12 — the `TreeLayout` half** (the double-compute half is done: `tree.rs:117-120` `postorder_from_dir` exists with 51 call sites; plain `postorder(` still at 25, `directed_topology(` at 109, `canonical_root(` at 80; `grep -rn 'TreeLayout\|struct Layout' rust/src/` returns NOTHING) | S | bit-neutral, low value |
| W11-4 | **item 18 — 5 Mode-2 RK4 integrators → one generic `rk4_step`** (`grep -rn 'fn rk4\|rk4_generic'` returns nothing; k1/k2/k3/k4 still inlined at `densities.rs:1112, 1231, 1888`) | S | ~60 lines, no perf. The §29 Mode-2 parity re-run is the whole price |
| W11-5 | **O4a / item 15 — finish the one-serde-struct config.** `NativeRunConfig` exists, but **5 JSON STRING CHANNELS survive inside the native path**: `adapt_json` (`run.rs:284`), `tkfdp_json` (`:377`), `trait_json` (`:384`), `mode2_json` (`:390`) and an ASSEMBLED `format!`-concatenated `x5_json` (`:620-694`); `grep -c '_json' rust/src/engine/run.rs` = 32; `grep -rn 'fn parse_.*_json' rust/src/ \| wc -l` = 20; and `EngineState::new` is still called with ~50 positional args (`run.rs:1091`) | L | half-done, and the remaining half is a maintainability + Phase-4-codegen prerequisite, **not** a perf win. No measured perf claim was ever attached to it |
| W11-6 | ⛔ **NOT AN INCREMENT. RELEGATED (owner, 2026-11-22) — O4b / item 26, drop the MT19937 byte-compat RNG + the per-move fork** | — | ⛔ **OFF THE SCHEDULE, in no phase, and NOT a decision point.** *"we can relegate it to a possible future low-benefit cleanup operation and take it off the plan, perhaps adding a snapshot field into the plan to lay the ground for doing it more safely later."* ⇒ see the block below for the measured benefit/cost, the reason it has no deadline, and the safe route if it is ever revived. The one piece that IS being done is the `Snapshot` format-version field (**W6.D-3**) |
| W11-7 | **commit a criterion baseline.** The benches exist (`rust/benches/{engine_chain,engine_external}.rs`, wired at `Cargo.toml:96-110`) but there is **no committed baseline**: `git check-ignore -v rust/target/criterion/engine_chain_dna4_len20_n100/p2-pre/estimates.json` resolves to `rust/.gitignore:1:/target`, and `engine_chain.rs:14` says "NOT a CI gate". ⚠ Additionally the quoted `p2-pre` figures (dna4 54 ms / protein8 840 ms) in CLAUDE.md and the bench header are **STALE BY ~2×** — re-measured 40.25 / 416.80 ms | S | if a perf lane survives at all, this is its cheapest prerequisite. Any future A/B against "p2-pre" on a fresh checkout silently has no baseline |
| W11-9 | ★ **the n=400 TKF-DP PAIR PEEL — where the runtime actually is, and the one unclosed perf question** | L | #192 MEASURED it at **≥68.5% of an n=400 chain, 31 ms/call**, and cache-hostile in BOTH layers (hit rate EXACTLY 0 below C=512 = 655 MB; `felsenstein_paired.rs:222` calls `ReversibleExp::new` directly with ~100 distinct generators over ~100 calls, so a decomposition cache misses too). ⛔ Its own finding's conclusion is "it needs a different algorithmic idea, not a cache" ⇒ this is NOT a W11-2-shaped item and the T-11 expect-neutral prior does not apply. Listed so the perf ladder's CLOSURE is complete rather than appearing mined out while its largest measured hot spot has no row |
| W11-8 | **#49 — unify the align-proposal emission on sampled params** (`override → proposalSub` hook) | L | ⚠ **its blocker IS TS.** Today it is a cross-tier behaviour change: both tiers must move together or every override-owner parity gate reds, so it costs a coordinated TS+Rust edit plus a re-baseline of ~10 owner families. After Phase 4 it is a Rust-only change plus a golden re-freeze. **Sequence it AFTER retirement.** It is a mixing INEFFICIENCY, not a correctness bug (the proposal is a free choice) |

### W11-6 / O4b — ⛔ RELEGATED: a future low-benefit cleanup, NOT SCHEDULED

★ **Owner, 2026-11-22, settling it:** *"we can relegate it to a possible future low-benefit cleanup
operation and take it off the plan, perhaps adding a snapshot field into the plan to lay the ground for
doing it more safely later."* ⇒ **O4b is in NO phase, is NOT a decision point, and is NOT an open
question.** The groundwork the owner asked for is **W6.D-3** (the `Snapshot` format-version field), which
IS scheduled.

⛔ **RETRACTION, because leaving it would misdirect the next reader.** An earlier draft of this block
called O4b *"the largest sequencing consequence in the plan"*. **That claim is WITHDRAWN** — an item off
the schedule cannot be the plan's largest sequencing consequence, and leaving the superlative here would
point attention at a non-item. ★ **The largest sequencing consequence is now W11-1 (O5), moved pre-freeze
by D-D**: it alone adds the `W11-numerics → W3` edge (§2), creates the B-6b re-baseline window, moves an
increment out of Phase F, and adds an entry condition to Phase C (§6).

**WHY RELEGATED — benefit and cost, both measured.**

| | Measured |
|---|---|
| **Benefit** | **189 lines** of compatibility code (`rust/src/numerics/rng.rs`), whose own header states its ONLY purpose: *"so the Rust engine draws the IDENTICAL f64 stream as the TS reference for a given integer seed"* ⇒ the justification **evaporates** at retirement. Plus **~2.5 KB of checkpoint state** per snapshot (`rng_hex` = 5000 hex chars = `mti` + 624 words), and marginally better generator quality |
| **Cost** | a **re-baseline of ~460 frozen cells** — ~150+ `mcmc`/`cli` + 263 `engine` — because an RNG change moves the **DRAW STREAM**, hence every trajectory from iteration 1. Not a ULP that might flip a late accept: a different move sequence. (A `kernel` cell is NOT affected — a probe is a pure `(generator, t)` → matrix question with no draws.) |
| **Deadline** | **none.** Keeping MT19937 costs nothing but the 189 lines; the engine stays deterministic and reproducible either way ⇒ nothing forces a date, which is what makes relegation available at all |

★ **THE INSIGHT THAT MUST SURVIVE THE RELEGATION, because it generalises beyond this item.** *Neither
bit-identity nor a golden fixture can certify a draw-stream change, by construction:* cross-tier parity
compares draw streams, which differ **by definition** after the change; and a golden freezes exactly one
stream, so it reports "changed" and can say nothing about whether the new stream is right. ⇒ **The only
instrument that can certify it is the STATISTICAL tier (DB / flux / SBC)**, which validates that the
sampler targets the correct distribution *regardless of which stream it walks*. ⛔ **So an RNG swap's real
dependency is W5 — the Rust-native stat tier, funded by D-A — NOT TS's presence.** The earlier reading
("its only certifiable window is pre-freeze, shared with O5") named the wrong instrument and therefore the
wrong window. Recorded as **§8 T-22**, because it applies to ANY future change that moves a draw stream.

★ **THE SAFE ROUTE, if it is ever revived.** (1) **Freeze the estate with MT19937 still in place** — i.e.
Phase C proceeds unchanged, which is what relegation buys. (2) **Port the stat tier (W5)**, so a
distributional instrument exists. (3) **Swap the generator.** (4) **Re-validate STATISTICALLY** — the
DB/flux/SBC suites must pass on the new stream; that is the certification. (5) **Re-mint the chain-bearing
cells as a DECLARED re-baseline**, whose `--reason` names the stat tier as its authority — ⛔ *not*
cross-tier agreement, which is unavailable by construction (T-22), and *not* engine authority alone, which
is T-2's canonisation hazard. ⚠ Steps 3-5 are still **XL**, and still a flag-day; relegation does not make
them cheap, it makes them optional and un-deadlined.

★ **WHAT A REPLACEMENT WOULD HAVE TO PRESERVE — measured at HEAD, kept so a revival starts from facts.**

| Property | Measured fact | Obligation on the replacement |
|---|---|---|
| byte-compat with npm `mersennetwister` | ✔ `rust/src/numerics/rng.rs:1-12` states it explicitly; `:35-47`'s JS 16×16 split multiply ("avoids the JS 32-bit float-mult overflow") is the mechanism; `N = 624`, `M = 397` | ⇒ **the one property a revival would release** — it is the entire point of O4b, and the only reason the 189 lines exist |
| determinism + reproducibility | the Audit tier's whole premise | ⇒ **PRESERVED, non-negotiable** — same seed ⇒ same stream, native == wasm. ⚠ note the replacement must be bit-identical ACROSS TARGETS too (the `detgemm`/`detm` discipline), so a `rand` crate default that compiles differently on wasm32 is not automatically acceptable |
| ★ **the CHECKPOINT FORMAT** | ✔ `Snapshot.rng_hex: String` holds the FULL MT state as **5000 hex chars** = `mti` (8) + 624 words × 8 (`rng.rs save_state_hex`/`from_hex`, `:69-97`; the length is asserted in-tree at `rng.rs:175`) | ⇒ ★ **A REPLACEMENT CHANGES THE CHECKPOINT FORMAT.** Resume compatibility across the change is the reason **W6.D-3** exists and is scheduled independently of this relegated item |
| ⛔ **snapshot versioning** | ⚠ **SUPERSEDED — `Snapshot` NOW HAS a `version` field (W6.D-3, shipped 2026-11-25); what follows is the measurement that MOTIVATED it.** At the time: ✔ **`Snapshot` had no version field.** Measured: `grep -n 'version' rust/src/bin/evolmoves/snapshot.rs` ⇒ **nothing**; the 21 fields are `iter`, `num_iterations`, `history`, `node_names`, `rng_hex`, `fingerprint`, `alphabet`, `model` + 13 `Option` owner blocks (each `#[serde(default)]`), and the derive carries **no `deny_unknown_fields`** ⇒ unknown JSON keys are SILENTLY IGNORED | ⇒ ★ **DONE SEPARATELY, AS W6.D-3** — it is groundwork for every snapshot-format change, not just this one, so it does not wait on a relegated item. ✔ **MEASURED resume check ORDER** (`commands/mcmc.rs:2630-2639`): read file → `serde_json::from_str` (**struct shape only** — `rng_hex` is typed `String`, so serde validates nothing about its length) → **`fingerprint` equality (`:2633`)** → **`from_hex` word-count validation (`:2637`)**, whose comment says it exists only to pre-empt the engine's `from_state` panic. ⇒ the diagnostic is skewed **both** ways and neither is the right message: if the change also touches the clap surface the fingerprint moves (it is the canonicalised JSON of the deny-filtered `Cmd::Mcmc`, `:3020-3031`) and `:2633` fires FIRST with the misleading *"written for a different model/seed/weights"*; if it does not, control reaches `:2637` and the user gets the accurate-but-internal *"MTState hex has N words, expected 624"*. **Neither says "this checkpoint predates a format change."** |

⛔ **O3d / realign-winner-only is DISPROVEN and DROPPED (Ian, 2026-10-23)** and has been re-proposed at
least twice. ⚠ The optimization plan's row 23 and §(4) still point at
`doc/proposals/incremental-subst-clv.md §4.3/4.4/8b` for a "headline win" that `:182` flags as MISLEADING;
the proposal document has not been annotated, so the stale framing is still reachable from a live plan.
⛔ **Item 10's B2b (the WEIGHT-path history overlay) must never be re-attempted** — fully implemented,
bit-identical, measured perf-neutral at every size including L=160, reverted.
⛔ **Do not re-open O6c/O6d on the "reattach is the real target" theory** — the resident-ceiling probe
already excludes a resident GPU architecture for this engine's shapes. WHY it loses is reusable: the
postorder peel is ~2·taxa SEQUENTIAL dependent dispatches, each column's op is a tiny 20×20 matvec, and the
CPU probspace peel is already `f64x4` SIMD + cache-resident.
⚠ **Two stale pointers in the optimization plan**: infra-prereq #4 and ladder O0d still name the
`EVOLMOVES_ENGINE=ts|rust` backend switch, a mechanism its own `:64` records as PIVOTED (2026-10-22) to the
direct-config driver because `MCMCConfig.priorTerms` are opaque closures.

---

### W12 — UNIT: a Rust home for the 299 pure-TS kernel/plugin unit suites (**the largest single item**)

**Goal.** Every assertion the pure-TS unit estate makes about the kernel and the plugins is re-established
against Rust. **✔ 299 suites / ~2292 `it`/`test` blocks** — measured in §1.2, and absent from the old
plan's entire R1–R9 enumeration.

### ★ OWNER DECISION (2026-11-22) — D-B: ALL 299 GET A RUST HOME.

> *"Again: all of them. I realize it's a mammoth task, but the goal here is Rust-native for everything
> below the web layer, so let's embrace that."*

⇒ **T-20 #4 is answered, and the answer creates this workstream.** It was previously an open question in
§7.5 with no home, no size and no increments — the single largest population in the test estate carried as
a footnote. **Its own acceptance condition is D13.**

**Why it is its own workstream and not a W3 or W5 tranche.** The estate splits into three assertion kinds
and only two had homes: the DIFFERENTIAL ones (native-vs-TS ⇒ W3's freeze) and the STATISTICAL ones
(DB/SBC/flux ⇒ W5). The third — **per-plugin / per-kernel SPEC-FAITHFULNESS unit assertions** — is the
bulk: a reduction identity (`K=1` collapses to the base model, `ν=0` gives +Γ, flat fitness gives the pure
mutation process), a reversibility check (`π_i Q_ij = π_j Q_ji`), a closed-form pin, a wiring/registration
check, an input-validation refusal. ⛔ **These are not differential and not statistical: they assert that
the implementation satisfies the SPEC, and under Decision 1 (§5.5, Rust = the executable spec) they are
precisely the assertions the executable spec must carry.** A freeze cannot replace them — freezing what
the engine currently says is the opposite of checking it against the spec (T-2).

**Why it is honestly the biggest item in the plan.** ~2292 blocks against W3.A's ~273 and W3.B's 263. It
is larger than W3.A + W3.B + W5's block count combined, and unlike W3 it has **no mechanical dumper**
(W3.B-0's trick does not apply — a reduction identity is not a frozen value, it is a computation to be
re-expressed). ⚠ Any future reader who sizes this below **XL** has mistaken "the Rust function exists" for
"the assertion exists", which is the same error §3 W9-15 warns about.

⛔ **THE SUB-TRANCHING RULE, binding — this must not be one commit, and it must not be 299 either.**
Batch **BY SUBJECT MODULE**, in dependency order, each batch being one reviewable commit:

| # | Increment | Size | Rule / gate |
|---|---|---|---|
| W12-0 | ★ **the per-suite CENSUS + classification, derived not hand-written.** One row per pure-TS suite: its SUBJECT module, its assertion kinds (reduction identity / invariant / closed-form pin / wiring / refusal / differential / statistical), whether its subject has a Rust counterpart, and its destination (a cargo test module, a W3 cell, a W5 batch, or a DROPPED-BECAUSE reason). ⛔ With a census test that fails on BOTH a missing and a STALE row (T-6) | M | **do this FIRST.** It is what turns "all of them" into a burn-down, and it is how the three assertion kinds get routed instead of being re-litigated per suite. **D13 is checked against it**  ✔ **DONE 2026-11-25** — `ts/unit-census.ts` (335 rows) + `ts/__tests__/unit-census.test.ts` (5 tier-1 census tests).  ⛔⛔ **THE HEADLINE IS A CORRECTION TO THIS WORKSTREAM'S OWN BASIS: the D13 population is 220, not 299.**  Derived by reading all **335** candidate suites (every `ts/__tests__/*.test.ts` that is not `_stat_`/`_ultrastat_`, `native-cli-*`, `engine-logsub-*`, `_diag_*`, `cli-*` or `cli.test.ts`) and classifying each with a written reason.  The other 115 are `tooling-or-io` **89** (a parser, writer, registry, manifest builder, CLI helper, benchmark harness, ledger or agent tool — real code, but not an assertion the executable spec carries), `wasm-parity` **15** (the W2 population), `golden-or-fixture` **7**, `other` **3**, `web-or-app` **1**.  ⚠ Stated as a MEASUREMENT: the 299 is not reproducible from any classification derivable here, and it matters because **D13 is checked against this file** — a register counting 220 against an acceptance condition quoting 299 reads as 79 missing rows.  ⛔ **And it is NOT simply good news: the 89 `tooling-or-io` suites are classified OUT of D13, NOT written off** — many of their subjects already HAVE Rust counterparts, so their assertions still have to be re-established; they are just not the population D-B's sentence was about.  Reading *"220"* as *"114 suites we get to skip"* is the misreading the register's docs exist to prevent.  ★ **The routing pays off exactly where the plan said it would:** `assertKinds` is an ARRAY, and over all 335 the estate is dominated by `invariant` **268** and `reduction-identity` **126** against `golden-byte-pin` **28** — i.e. the measured confirmation of this section's claim that a FREEZE cannot replace W12 (freezing what the engine currently says is the opposite of checking it against the spec, T-2).  ★ Within the 220: `rustCounterpart` exists **109** / partial **70** / absent **41** — the field that separates *re-express the assertion* from *port the subject first* — and **142 of the 220 are portable TODAY**.  ⚠ **NINE rows inside the 220 carry a DROPPED-BECAUSE and all nine check out, but SEVEN of them are ONE standing exception rather than seven decisions** (the cap>2 dynfield family, plan §0 "Stays"); the other two are `geometric-gap-target` (a reference plugin for the TS closure-term architecture the no-closures HARD RULE forbids in Rust; library-only, no CLI flag, no `doc/tex/` section) and `warm-init` (dead TypeScript — both exported functions have zero production call sites).  A TENTH needs an owner exception, and the census test REFUSES one added quietly, in both directions.  ★ The census includes ITSELF: its first run reported `unit-census.test.ts` MISSING, and the fix was to add an honest row (*"stays in jest until W12 completes; ⛔ must NOT travel to the attic — it is the artifact D13 is checked against"*) rather than an exclusion, because a register that excludes itself has a hole exactly where nobody looks.  ⛔⛔ **AND ITS MANDATED REVIEW FOUND A DEFECT IN THE SHAPE OF THE ARTIFACT, reported by ~10 INDEPENDENT LENS AGENTS: an emit step had TRUNCATED 662 of the census's 1008 prose fields** (and 343 of 456 in W5-6's register) mid-sentence at a ~340-char cap with a literal `…` — cutting away exactly the routing instruction (`destination`) and the blocker reasoning a porter reads, while leaving every row looking complete.  ✔ **765 of 1005 RESTORED from the authoring agents' journals** (median `destination` 869 chars vs the 340 the cap left); W5-6 is FULLY restored.  **240 fields across 117 rows have no surviving source** and are declared in `TRUNCATED_PROSE_UNRECOVERABLE` as a DEBT, guarded both directions (a NEW truncation fails; a listed row that now reads in full fails as stale).  ⚠ Every truncated row is still correctly CLASSIFIED — `population`/`size`/`assertKinds` are structured fields the cap never touched, so every count stands; what is missing is the briefing, so read such a row as *"classified, not yet briefed"*.  ★★ **And that self-row immediately proved the HEADER PROSE was unguarded:** it moved `tooling-or-io` 88 → 89 and the total 334 → 335 when both figures were already written into three documents (T-6, in the register built to prevent T-6) ⇒ `STATED_COUNTS` is now a hand-written literal block with a fifth test re-deriving EVERY entry exactly, and ⛔ deliberately NOT computed at load time, because a derived constant always agrees with itself — a row reclassified out of the D13 population would move the number with no diff and no failure.  ✔ Proven to bite on exactly that: one `kp` row reclassified as tooling fails with the ±1 |
| W12-1 | **primitives**: `mathutil`, `sequence`, `tree`, `pairalign`, `iupac`, `gap-config`, `rng` | M | the cheapest batch and the one that shakes out the shape. ★ several already have Rust peers (`numerics/math.rs`, `sequence.rs`, `tree.rs`, `iupac.rs`, `numerics/rng.rs`) ⇒ re-express, do not re-derive |
| W12-2 | **models**: `submat`, `substmodels/*` (codon, GY94, MutSel, RASER ×2, branch-ω, branch-site-ω, partition ×2, rate4site, mixfrag, mixdom, electric-monk, holmes-rubin, gtr-blockgibbs) | **XL** — the largest batch; sub-batch **one plugin per commit** | ★ this is where the REDUCTION IDENTITIES live and they are the highest-value assertions in the estate (`K=1`→base, `ν=0`→+Γ, flat fitness→mutation-only, `G=1`→M0, degenerate 2-class→M0, `C=1`→codon-site-ω). Each is a spec claim with an exact answer ⇒ an `Exact`-bound cargo test, no chosen tolerance |
| W12-3 | **kernels**: `hmm`, `smide`, `tkf`, `felsenstein*`, `envelope`, `desym` | L | ⚠ overlaps W2-3/W4-7's probes — where an absolute probe exists, the unit assertion becomes an `invariants` entry on the probe rather than a second test (§3 W4-8's shape) |
| W12-4 | **state + moves**: `history`, `msa`, `cigartree`, `moves/*`, `ancestral*`, `priors` | L | ⚠ the `priors.ts` suites are the ones whose SUBJECT is the closure-term architecture the Rust side deliberately does not have (the no-closures HARD RULE) ⇒ expect the highest DROPPED-BECAUSE density here, and require a written reason per drop |
| W12-5 | **clusters + time-tree + phylogeo**: `cluster/*` (CAT, column-crp, dynfield), `timetree/*`, `phylogeo/*` | L | ⚠ the `dynfield` suites are the one population where DROPPED-BECAUSE is the DEFAULT, by the pre-existing `--sample-dynfield` directive — record it once, not per suite |
| W12-6 | **io + analysis**: `io/*`, `consensus*`, `tree-consensus`, `model-finder`, `msa-score`, `diagnostics`, `trace-*`, `simulator`, `calibrate-weights` | M | ★ most have a Rust peer under `io/` or `analysis/` already ⇒ re-express. Several belong in the `io` golden family (W2-4) instead of as cargo unit tests — route via W12-0 |
| W12-7 | **the residue**: everything W12-0 could not classify | S | ⛔ a NON-EMPTY residue at the end of W12 is a FAILURE of W12-0, not a new increment — it means the census let a suite through unclassified |

★ **Three honest notes.** (1) **Not every block becomes a Rust test**: a suite asserting a TS-internal
mechanism (a cache-disable hook, a module-absent fallback) has no Rust counterpart and is a
DROPPED-BECAUSE with its reason — W2's table already sets that precedent for `column-memo` and
`wasm-felsenstein-dedup-parity`. So the 2292 is an upper bound on the WORK, not a target count of tests.
(2) **Overlap is real and should be exploited, not duplicated**: an assertion already discharged by a W3
cell, a W4 probe invariant or a W5 batch is DISCHARGED — W12-0's census routes it there and records the
pointer, which is also how W12 avoids becoming a third copy of the same checks. (3) ⚠ **The suites' own
fixtures live under `ts/__tests__/__data__/`**, the directory W10-2 deletes ⇒ §4.4's content-addressing
rule applies to W12 too, and W10-2's mechanical pre-condition (`grep -rn '__tests__/__data__'` empty)
cannot pass until W12's batches have travelled their fixtures.

---

## 4. Fixture layout

What gets frozen, where, and with what oracle. **Five golden families (two new) plus one legacy set.**

### 4.0 What a CELL is — the granularity rule, stated before any count

⛔ **ONE CELL PER DISTINCT ARGV / QUESTION, not one per SUITE.** A suite is a FILE; the question a cell
freezes is `(argv, exec_mode, inputs) → layers`. `native-cli-combination-matrix` alone holds 16 parity
blocks + 19 refusals, so "one cell per suite" would silently drop most argv configurations — and the
dropped ones are exactly the compositions the owner-composition sweep showed an owner's own gate cannot
see. The practical rule per family:

| Family | A cell is | Consequence for counts |
|---|---|---|
| `mcmc` / `cli` | one distinct **argv** (a parity `it` block, or a `.each` row) | the ~59 TS-dependent suites hold **273** `it/test` blocks, of which ~90–110 are refusal assertions ⇒ **~170 parity cells + the refusal cells**, NOT ~45 |
| `engine` | one `it`/`test` BLOCK; the ~1019 jest CASES it expands to are FIELDS of the cell | **263 cells**, ~1019 frozen fields (see W3.B) |
| `io` | one input/output pair per parser surface | 5 suites ⇒ several cells each |
| `kernel` | one `(probe, params)` point | 24 today; W4 adds ~25 |

⚠ So §4.1's "cells planned" column is **a lower bound written per suite**; the planning number to use is
the BLOCK count, re-derived with
`grep -cE "^\s*(it|test)(\.each)?\(" <suite>`. A tranche that freezes one cell per suite has not
discharged the suite.

★ **The per-cell DETERMINISM-HAZARD CHECKLIST** (carried forward from the old plan's R1 table, which was
built explicitly so it would not be re-surveyed per tranche). Six of its classes are absorbed elsewhere
(wall-clock timestamp ⇒ W1-5; absolute path ⇒ W1-3; nonzero exit ⇒ W1-1; two-invocation ⇒ W3.A-8;
easy-fixture vacuity ⇒ T-3; ExecMode ⇒ §4.1). **These four have no other home and are mandatory at mint:**

| Hazard | Obligation at mint |
|---|---|
| version / git-sha in an artifact | DECLARE the layer `recorded` (W1-2), or pin the field in the cell's INPUT config as `__build-manifest` already does |
| map/set ITERATION ORDER | if the order is a language artifact, the cell is a **normative freeze** (W2-5) and must say so; if it is a genuinely non-comparable column, use the `ColumnPolicy.ts_comparable: false` precedent and record the DECLARED WIDENING |
| RNG inertness | ⚠ `init -s 42` is inert **only because** `select_pairs` draws nothing at ≤16 sequences. **W6.A-16 and the W5-3 fixture both invalidate that premise** — any `init` cell on a >16-sequence fixture must re-check seed sensitivity, not inherit it |
| flag-AXIS collapse | when N flag values give the SAME bytes, freeze ONE cell and **RECORD the collapse** (the `init --aligner` three-way sha256 collapse is the live example — and W6.A-16 shows a collapse can be a DEFECT, not a saving) |

### 4.1 Families

| Family | Gate file | Driver | Oracle | Cells now | Cells planned | Notes |
|---|---|---|---|---|---|---|
| `kernel` | `rust/tests/golden_kernel.rs` | in-process (`golden_probes.rs`) | **mpmath, high-precision** | 24 | +~25 (W4) | the only tier that sees a SHARED defect. `WriteMode::Regen` refused outright |
| `mcmc` | `rust/tests/golden_mcmc.rs` | spawn the native binary | TS CLI (while it exists) | ✔ **6** (4 chain + the 2 first REFUSAL cells, W1-1/-2) | ⚠ **≥38 SUITES ⇒ ~150+ CELLS** per §4.0 (one per argv, not one per suite) | chain layers: `trajectory-digest`, `trace.tsv`, `out.sto`, `move-stats.tsv`; refusal layers `exit-code`, `stderr.txt` (W1-1). ★ the ExecMode control is NON-VACUOUS here — and SCOPED to the chain cells, with the scope pinned (a refusal has no digest) |
| `cli` | `rust/tests/golden_cli.rs` | spawn the native binary | TS CLI | 5 | ⚠ ≥7 suites ⇒ more cells (W3.A-6) | sink tokens `{{outprefix}}`, `{{file:<tag>}}`, and (W1-4) `{{outdir}}`. ⛔ the ExecMode control is deliberately ABSENT, with the premise PINNED |
| `engine` | **NEW** `rust/tests/golden_engine.rs` | in-process, no CLI | TS library fns (while they exist) | 0 | **263 cells / ~1019 fields** in 5 sub-tranches (W3.B) | per-case hex-f64 scalars + final-state digests |
| `io` | **NEW** `rust/tests/golden_io.rs` | in-process | TS library fns | 0 | 5 (W2-4) | text-in/text-out; the cheapest freeze shape |
| *(legacy)* `rust/tests/fixtures/*.json` | `felsenstein_parity.rs`, `smide_parity.rs`, `tkf92_parity.rs`, `fsa_parity.rs`, `felsenstein_h_abcdefg_repro.rs` | in-process | **TS dump, no provenance** | 33 | upgrade or declare (W3.C) | ⚠ `ATOL = 1e-9` / `ATOL_NR = 1e-12`, chosen not derived |

⚠ A new family needs a `golden_<family>.rs` or `every_golden_family_has_a_cargo_gate_file` fails — that
two-directional set-equality guard was added precisely because a new family would otherwise have no
cargo-side assertion at all.

### 4.2 `mcmc` + `cli` cells to add (W3.A), by tranche

| Tranche | Cells | Blocked by | Note |
|---|---|---|---|
| zero-cost | `treeless-bionj`, `rate4site` | — | ★ do first; `treeless-bionj`'s digest IS ExecMode-sensitive (`89abb88f…→03edf707…`), `rate4site`'s too (`1b6fa236…→040d160a…`) |
| folded/owner | the rest of `default-weights-parity`, `cmixture-moves`, `cmixture-class-weight-seed`, `mutsel-topology`, `raser-topology`, `raser-persite`, `raser-bmtr`, `cat-profile-informed`, `summed-out`, `electric-monk-mixture`, `indel-kappa-max`, `modelless-alphabet`, `model-frontdoor`, `suppress-degree2`, `multifurcation`, `owner-caps`, `combination-matrix`, `final-target` | — | plus the FOUR never-folded: `zero-move-weight`, `invariable-zero-generator`, `mixdom-exch-parity`, `tranche0-guards` |
| heavy | `tkfdp` | — | `#[ignore]` tranche (~1 s/iteration at C=10; 15–60 s on heavier fixtures) |
| Mode-2 | `mode2-dated-parity`, `dated-bl-derive`, `timevalid-slide`, `constraint`, `calibrate-correction` | — | |
| runner | `adapt-weights`, `auto-burn-in`, `auto-imply`, `target-ess`, `tuning-flags`, `move-weights`, `weights-file`, `samples`, `trajectory-hash` | — | |
| multi-chain | `replica`, `replica-folded` (cold rung only) | — | |
| resume (BOTH legs) | `resume-cross-tier` `--sample-indel`, `--sample-cat`, `--mixdom`, `--sample-raser` as **two-step cells** (W3.A-8) | W3.A-8 | 3 of 7 leg-1 questions already exist as `mcmc/{base-dna,gtr,gamma4}`. ⛔ **a leg-1-only freeze asserts NOTHING about resume** — the continuity contract needs W3.A-8 + the W3.A-9 cargo gate + the W3.A-10 transitivity note. ⛔ legs 3/4 assert a TS BEHAVIOUR ⇒ never mintable (§4.5) |
| subcommand | `calibrate-weights`, ~~`import-sidecars`~~ ✔ **FROZEN 2026-11-23**, `posterior-predictive` | ~~W1-3, W1-4~~ ✔ **both SHIPPED** | ★ `posterior-predictive`'s PARITY half was never assigned a shape |
| library-oracle | `build-manifest`, `options-spec`, `loadmodel` | W1-6 (or W8) | re-tranched IN from R5 — their oracle is an in-process TS LIBRARY call |
| normative | `ordered-edges` | — | ⚠ **must precede TS deletion** (W2-5) |
| provenance | ~~`import-manifest`~~ ✔ **FROZEN 2026-11-24** | ~~W1-5~~ ✔ **SHIPPED** | the FIRST non-stream layer to declare path normalisation; see §4.5's lifted row for the plan correction that allows it |
| refusals (**51 of 73 suites** carry one) — ✔ **UNBLOCKED; the first 2 cells are FROZEN** | incl. `flag-surface`, **`latent-state-refusals` (the WHOLE suite — it is refusal-only ⇒ a native-only-layer CELL, not a rehome)**, `validate-composition` + the error halves of `score-msa` (5), `consensus-tree` (3), `posterior-predictive` (4), `model-finder` (1), `consensus-alignment` (1), `init` (1), `import` (1), `calibrate-weights` (1), `treeless-bionj` (1), `rate4site` (1) | ~~W1-1, W1-2, W1-3~~ ✔ **all three SHIPPED 2026-11-23**, and the first THREE cells are frozen — including the mixture deferral, whose message embeds an absolute path and which W1-3 made freezable (its stderr now reads `-m '{{in:lgc10}}'`) | ⚠ `flag-surface`'s COMPLETE-SURFACE test becomes a pure cargo census after W8 — schedule it there |
| config-construction halves of the TWO-HOP TRIO | `parity`, `move-weights`, `trajectory-hash` | W2-7 | ★ each ALSO appears in the rehome row below — that is the W2-7 split, not a contradiction |
| REHOME not freeze | `faithfulness-nits`, `profile-mixture-siblings`, `launch` (3 cells), `branch-site-moving`, the 10-file resume family (⚠ zero-hop BOTH before and after ⇒ W3.A-9 must WRITE DOWN the continuity contract), `felsenstein-order-invariance`, `engine-history-roundtrip`, `detgemm-fingerprint-parity` (⚠ the wasm-EXECUTING half cannot rehome — W2-2), + the CROSS-TARGET halves of the two-hop trio | — | their oracle is already Rust. ⛔ `latent-state-refusals` is NOT here — see §1.2's rule |

### 4.3 `kernel` (mpmath) cells — current and planned

| Probe | Frozen now | Planned additions | Why |
|---|---|---|---|
| `reversible-expm` | gtr-dna4 t∈{1e-9,1e-5,0.3,1.0}; lg08 t∈{1e-9,1e-5,0.3,1.0}; cat189-degenerate t∈{0.3,1}; ecm61 t=0.3 **(declared red, #191, 425× over bound)**; zero-generator (Exact) | ★ **lg08 t=1e-17** (W4-1); **t>1** cells (W4-2). ⛔ **ecm61 t=1.0 DECLINED (D-J, "not worth 330kb")** — so A=61 expm keeps exactly ONE absolute cell and it is the declared-red one | nothing below 1e-9 and nothing above 1.0 exists, although #190 measured the pre-fix form **2.1e+05** wrong at 1e-17 on LG08 |
| `reversible-log-expm` | zero-generator (Exact) **(declared red at `P[9][9]`, `P[10][10]`, `P[16][16]` — the three `+I` states)** | match W4-1/-2 | — |
| `rate-matrix` | lg08, ecm61, cat189 | ★ **`gtr` and `zero`** (W4-3) | this probe BISECTS the expm pipeline and is missing its two simplest generators; `zero` is `Exact` with no tolerance at all |
| `gamma-rates` | k=1 (Exact); k=4 × α∈{0.05, 0.1, 0.5, 1, 2} — ⚠ **α=0.05's declaration was CLEARED when #194 shipped; it is GREEN now** | k∈{2,3,8,16}; α>2 (W4-4) | α is **always sampled** (`Exp(1)` then slid) ⇒ unbounded above, and `P(α<0.05) ≈ 4.9%` from the prior alone. ⚠ there is no `--gamma-alpha` flag |
| `tkf91-joint-log` | λ=0.01, μ=0.011 × t∈{0.35, 1.0} — ⚠ **both declarations CLEARED when #193/#196 shipped; GREEN now** | more rate pairs; the `λt > 709` edge (W4-5) | frozen at ONE rate pair. ★ `λt > 709` is now PINNED by a cargo test (`tkf92.rs:471`), so a W4-5 cell ADDS absolute coverage rather than re-opening the defect |
| **`expm-pade`** | — | NEW (W4-7) | TS and Rust authored to the same op order ⇒ should be bit-exact ⇒ the cheapest probe-shape smoke test |
| **`gap-prob`** | — | NEW (W4-7) | `logGapProb`/2F1 has no absolute probe AND is an R3 suite; an independent DP reference already exists in `gap-prob-underflow.test.ts` |
| **`tkf92-triad`** | — | NEW (W4-7) | also replaces 6 legacy `tkf92_triad__*.json` fixtures |
| **`smide-forward`** | — | NEW (W4-7) | also replaces 5 legacy `smide_forward_full__*.json` |
| **`felsenstein-updown`** | — | NEW (W4-7) + the inside×outside INVARIANT (W4-8) | ★ the invariant needs no mpmath at all |
| **`pair-column`** | — | NEW (W4-7) + the empty-sequence reduction INVARIANT (W4-8) | — |
| **`holmes-rubin-estep`** | — | NEW (W4-7) + the row/column conservation INVARIANTS (W4-8) | hardest: the oracle is a Van Loan integral in mpmath |

**Declared-red inventory, so nobody re-discovers it as a regression. ✔ MEASURED AT HEAD (`golden verify` ⇒
`KNOWN DEFECT=3 OK=30`, exit 0): THREE declarations across TWO tracked items — not the six across four an
earlier draft carried.** They are `expm-ecm61` t=0.3 (#191, |Δ|=1.198e-11 at `P[15][36]`, 425.246× over
bound) and the `expm`/`log-expm` zero-generator pair at exactly `P[9][9]`, `P[10][10]`, `P[16][16]` (the
lossy `√π` round-trip, NAMED-NOT-FIXED because the cure shifts `exp(Q·t)` by ≤1 ULP for every model on BOTH
tiers). None is silently green and none is red forever: each fails loudly with `KNOWN DEFECT RESOLVED`
(exit 6) the day it is fixed. ★ **The mechanism has completed a full cycle and that IS the evidence it
works** — the #193/#194 fixes made three declarations into lies, the first post-fix run exited **6** and
NAMED them, and the three survivors stayed at their `at_mint` values, so the fix did not leak.
⛔ **Derive this list, never quote it:**
`python3 -c "import json,glob;print([f for f in glob.glob('rust/tests/golden/cells/kernel/*.json') if json.load(open(f)).get('known_defect')])"`.

### 4.4 Fixtures (input data) to content-address

⚠ **The rule is wider than golden cells: EVERY CONSUMER OUTSIDE `ts/__tests__/` must be re-pointed before
W10-2 deletes `ts/__tests__/__data__/`.** A cell pointing into that directory silently changes question if
the file is edited, and loses its question entirely when the directory goes — and so do the non-cell
consumers. ✔ Measured, outside `ts/__tests__/`: **`web/src/__tests__/interface-inputs.test.ts:8`** imports
`../../../ts/__tests__/__data__/lg.json` (so W10-2's final batch breaks the web vitest gate — caught by
`npx vitest run`, so a COST not a silent break, but an UNLISTED prerequisite in a table whose purpose is to
list them), plus **8 `scripts/` files** (`kernel-move-screen.sh:11`, `mixdom-oracle-dump.py:23`,
`aws/launch-balibase-campaign.sh:43`, `aws/balibase/baliphy-bench.sh:30`, `aws/balibase/run-campaign.sh:42`,
`balibase-2x2-consensus.sh:31`, `generate-ecm-rest.ts:9`). ⇒ **W10-1's deletion manifest carries a one-line
check**: `grep -rn '__tests__/__data__' web/ scripts/ rust/` must be empty before the final batch.

★ **The promotion work, COUNTED rather than hand-waved.** MEASURED:
`grep -l "__data__" ts/__tests__/native-cli-*.test.ts | wc -l` ⇒ **21 of 73** suites read from the
directory W10-2 deletes, while `ls rust/tests/golden/inputs/ | wc -l` ⇒ **12** content-addressed inputs
exist. The 21 are: `branch-site-moving`, `cmixture-class-weight-seed`, `cmixture-moves`,
`combination-matrix`, `default-weights-parity`, `final-target`, `flag-surface`,
`latent-state-refusals`, `mutsel-topology`, `owner-caps`, `parity`, `profile-mixture-siblings`,
`replica-folded`, `resume-cross-tier`, `resume-gy94`, `resume-percolumn`, `resume-scalar`, `tkfdp`,
`trajectory-hash`, `tranche0-guards`, `zero-move-weight`.
⛔ **This is W10-2's MECHANICAL pre-condition, not a per-tranche habit** — T-18 names exactly this as the
irrecoverable-loss class. (⚠ 4 of the 21 are REHOME targets whose fixture travels with the cargo test
instead; that is fine, but it must be stated per suite in W10-1's manifest.)

| Fixture | For | Action |
|---|---|---|
| the 4-taxon 10-column DNA set (`native-cli-resume-cross-tier`'s) | the 4 existing `mcmc` cells | already copied |
| the `__data__` files of the 21 suites above | W3.A / rehome | content-address during each tranche; **verified by W10-2's pre-condition**, not by habit |
| `attach-locus/syfa-0.before.fasta` (22 × **913** protein) | W5-3 (GPU/large-alignment) **AND W6.A-16 (FSA, needs >16 seqs)** | ★ promote + **sanitise**: its residue set is `20 AA + '-' + '*'`, and `*` is the wildcard placeholder, so it exercises the EXTENDED obs-table path that "single-class non-IUPAC" must exclude. ★ at 22 rows it satisfies BOTH dimensions |
| a simulated **≥500-column AND ≥17-sequence** single-class alignment | W5-3 alternative | generate with `evolmoves simulate` (W5-1) ⇒ deterministic, in-repo, provenanced. ⛔ **a 4-TAXON alternative is NOT a substitute**: it clears the GPU gates and cannot exercise W6.A-16 at all |
| `rust/src/testdata/i5_{sequence,iupac}_fixture.json` | legacy cargo | W3.C |
| `rust/tests/data/o3c-prefill/{config,history,pi,q}.json` | legacy cargo | W3.C |

### 4.5 The REFUSAL REGISTER — cells that must NOT be minted, by name (old R9)

⚠ **§7.2 claimed R9 was "carried forward verbatim into §8"; §8 is the TRAP list and contains no such
register.** This is it. ⛔ **A minter consults this BEFORE freezing.** Two refusal reasons, kept
distinct because the follow-up differs: **KNOWN-WRONG** (one side is wrong, so a freeze would canonise
it — T-2) vs **NON-FREEZABLE** (the question cannot be posed, so the fix is a harness feature).

| Cell | Reason | Successor / unblocker |
|---|---|---|
| ~~`import × manifest.json`~~ ✔ **LIFTED 2026-11-24 (W1-5)** | Was: NON-FREEZABLE — a wall-clock `timestamp` + the absolute out-dir twice (re-measured: **2-3 times**, 3 on the cell's fixture).  **The provenance half** is fixed AT SOURCE by `--no-provenance` on both tiers, exactly as this row demanded (⛔ not a `volatile_fields` list — `manifest_builder.rs` was already parameterised).  **★ The out-dir half: this row's own claim that it *"has no normalisation answer"* is MEASURABLY FALSE, and that is a PLAN CORRECTION.**  W1-3's token-reverse substitution covers it completely (measured: 327 lines, **0 residual absolute paths**), and it is NOT the redaction shape this section refuses, on three checkable counts: it rewrites ONLY strings the HARNESS supplied (every pair comes from the render map, so a value the tool computed cannot match); it is LOSSLESS (`{{in:lg}}` / `{{in:lgc10}}` stay distinct where `<path>` would collapse them); and the properties worth asserting SURVIVE — the reference tier writes its file list RELATIVE while the native writes ABSOLUTE, and that difference does NOT match the map, so normalisation cannot hide it.  The layer allow-list it was keyed on is gone, replaced by the property of the BYTES the list was actually protecting (a normalised layer must be valid UTF-8, since `apply` round-trips through a lossy decode); see `PROCESS_TEXT_LAYERS`. | ✔ `cli/import-manifest` is FROZEN |
| `resume-cross-tier` as resume cells | NON-FREEZABLE — a two-invocation question `run_cell` cannot express | **W3.A-8** (`steps: Vec<Invocation>`) ⇒ the refusal LIFTS |
| `resume-cross-tier --summed-out-msa` | ★ **KNOWN-WRONG — NEVER MINTABLE.** It pins a KNOWN TS DEFECT by design (TS writes an unresumable checkpoint, then dies `unknown StateSlot kind: 'AncestralSeqs'`) | no successor. It is a TS-defect pin and it DIES with TS. Record the defect in the W6.B register, not as a cell |
| `resume-cross-tier` legs 3 and 4 | **KNOWN-WRONG-ADJACENT — they assert a TS BEHAVIOUR**, which a golden cannot freeze without making TS immortal | capture as a RECORDED MEASUREMENT before deletion — the middle link of W3.A-10's transitivity chain |
| `launch` (3 cells) | the oracle is NATIVE ⇒ not a differential question at all | **REHOME** to cargo (§4.2) |
| the error halves of 7 suites | ~~NON-FREEZABLE today — no stderr/exit-code layer~~ ✔ **LIFTED 2026-11-23**: W1-1 + W1-2 shipped the `exit-code`/`stderr.txt` layers and W1-3 the path normalisation a path-bearing message needs ⇒ these are now ordinary **W3.A-7** work | ~~**W1-1 + W1-2**~~ ⇒ **W3.A-7** |
| `validate-composition` | same | same |
| `init --aligner {fsa, profile-nj}` as SEPARATE cells | **MEASURED VACUOUS** — all three `--aligner` values give the SAME sha256 on the bundled fixture | ONE cell + a RECORDED flag-axis collapse (§4.0). ⚠ **W6.A-16 shows this collapse is itself a DEFECT SYMPTOM**: once the fixture exceeds 16 sequences the axis stops collapsing, so the collapse note must be re-checked, not inherited |
| `--gtr --invariable --gamma 4` 1-ULP residual | ⚠ **RE-CHECK, then decide**: task **#184** is recorded CLOSED ("establish *no known cross-tier residual* with evidence"). If the close holds, this is a **normal cell**; if the residual survives, it stays KNOWN-WRONG | measure first — do not inherit either answer |
| `ledger-dynamodb-store` (needs DynamoDB) | SELF-GATED SKIP ⇒ an infra suite, out of scope | survives Phase 4 as a `ts/ledger/` test (§0) |
| `_diag_fbd_sa_engine_peel` | SELF-GATED SKIP on a wasm export that never existed | **DROP** (W2's `_diag_` table), like `_diag_reattach_forward_breakdown` |

---

## 5. Spec completion

### 5.1 Governance — ⚠ a correction, and it changes cost

The briefing describes "the four quarantined appendices (phylodynamics.tex, substitution.tex,
decoding.tex, nn-kernel.tex — each quarantined, approval-as-read)". **Not supported for `decoding.tex`,
and the set is `main.tex` + the SIX files it `\input`s, under three regimes — with an EIGHTH `.tex` on
disk that is outside the spec build entirely.** `grep -n 'EXCEPTIONAL standing exemption' CLAUDE.md`
returns exactly TWO hits; `grep -n 'decoding.tex\|nn-kernel.tex\|ledger.tex\|batch-reattach.tex' CLAUDE.md`
returns THREE and **`decoding.tex` is not among them**.
⚠ **The grep scope for every audit below is "`main.tex` + the 6 files it `\input`s" — a DECLARED choice,
not an omission.** ✔ `wc -l doc/tex/*.tex` shows **EIGHT** files; `grep -n '\\input{' doc/tex/main.tex`
shows SIX (`phylodynamics`, `substitution`, `nn-kernel`, `ledger`, `batch-reattach`, `decoding`).

| File | Lines | Regime | Evidence |
|---|---|---|---|
| `phylodynamics.tex` | 764 | **STANDING EXEMPTION** (2026-07-01) | CLAUDE.md:4270 |
| `substitution.tex` | 818 | **STANDING EXEMPTION** (2026-07-02) | CLAUDE.md:4280 |
| `nn-kernel.tex` | 138 | **AMENDMENT WAIVER** | CLAUDE.md:3811, waiver at :3809 |
| `main.tex` | 8680 | **PER-CHANGE PROPOSAL** | the governing rule |
| `ledger.tex` | 150 | **PER-CHANGE PROPOSAL** | — |
| `batch-reattach.tex` | 110 | **PER-CHANGE PROPOSAL** | CLAUDE.md:3864-3865, explicitly "a per-change-approved amendment" |
| `decoding.tex` | 369 (8 labels) | ★ **STANDING EXEMPTION — GRANTED (D-F, owner 2026-11-22)** | *"decoding.tex can have a standing exemption like phylodynamics.tex and substitution.tex."* ⇒ the same regime as those two: spec work lands WITHOUT a per-change proposal, **provided it stays in the quarantined `doc/tex/decoding.tex` and never touches the main body**, with an owner review of the appendix at the end of the programme. ✔ **RECORDED IN CLAUDE.md** (the governing record) by a concurrent change the same day — verified: `grep -c 'EXCEPTIONAL standing exemption' CLAUDE.md` ⇒ **3** ⇒ **§9.1 item 1 is DISCHARGED**, so this row is no longer "unrecorded" |
| ⚠ `tkfdp-reversibility-note.tex` | **782** (14 `section`/`seclabel` hits) | ⚠ **OUTSIDE THE SPEC BUILD** | ✔ **`main.tex` does NOT `\input` it** ⇒ excluding it from the build is DEFENSIBLE, but §5.1 is presented as the governance inventory of `doc/tex/` and a SECOND, LARGER file with the identical "no recorded status" problem was simply absent. ⛔ **The "all 7 `.tex`" grep scope also means the staleness / under-spec audit below never READ it** — so any claim of the form "0 hits across every `.tex`" is scoped to the build set, not the directory |

- ★ **ANSWERED — T-20 #8 (D-F, owner 2026-11-22): `decoding.tex` gets a STANDING EXEMPTION, like
  `phylodynamics.tex` and `substitution.tex`.** The MEA / progressive-decoding family that W3.A's `cli`
  cells (`consensus-tree`, `consensus-alignment`) freeze against — and that
  `doc/plans/decoding-warm-start-and-consensus.md` is actively working in — is now spec-editable without a
  per-change proposal, **on the same two conditions the other two exemptions carry: the spec stays in the
  quarantined file, and the main body is NEVER touched.** ⇒ there are now **THREE standing exemptions**
  (phylodynamics, substitution, decoding) + ONE amendment waiver (`nn-kernel.tex`) + per-change proposal
  for `main.tex`, `ledger.tex` and `batch-reattach.tex`. ★ **Consequence for the plan: every `decoding.tex`
  item in §5 is now proposal-FREE**, the same relief S-U1 and S-U10 already enjoy — which makes the
  decoding/warm-start work and W7's spec items cheaper, not just unblocked.
  ⚠ **STILL OPEN, and NOT covered by this grant: `tkfdp-reversibility-note.tex` (782 lines, standalone).**
  ✔ `main.tex` does not `\input` it, so it is outside the spec build entirely. ⇒ **the honest resolution is
  "standalone working document, outside the spec build", stated once in §5.1 so the exclusion is a CHOICE**
  — recorded here as a one-line doc fix, not an owner decision, since a file the build never reads cannot
  contradict the spec.

### 5.2 Under-specced (the code does something the spec does not describe)

| # | Item | Needs | Size | Evidence |
|---|---|---|---|---|
| S-U1 | **how `exp(Q·t)` is computed on the likelihood path** — the reversible symmetrised eigensolve + de-symmetrisation, the identity-explicit `I + U diag(expm1(λt)) Uᵀ` form (#190 stage 1), the π-conditioning guard, the shared scaling-and-squaring Padé-13 fallback | ★ **substitution.tex — NO PROPOSAL** (standing exemption) | **L** | `grep` over all 7 `.tex` for `squaring\|higham\|desym\|PI_COND\|eigensolve` → **0 hits**. The only place the spec defines `S = D^½ Q D^{−½} = UΛUᵀ` is INSIDE the Holmes-Rubin E-step (`main.tex:3882-3884`). Code: `numerics/matexp.rs`, `numerics/desym.rs`, `numerics/matexp_pade.rs` |
| S-U2 | **the class×move product weight model** `w_i = C_class·m_i`, the four `--class-weight-*` levers, their **non-unit DEFAULT**, and the §X4a/b/c adaptation | main body ⇒ **PROPOSAL** | M | `grep` for `move weight\|C_\{?(class\|topology)` over main+substitution → **0 hits**. `\secref{fullMCMCkernel}` says only "the kernel hyperparameters include mixture weights over the above components", which cannot express a cross-class multiplier. ★ **`DEFAULT_CLASS_WEIGHT_TOPOLOGY = 3` in BOTH tiers** (`ts/run-analysis.ts:64` used at `:1631`; `commands/mcmc.rs:247` `unwrap_or(3.0)`). Design lives only in `doc/archive/proposals/sampler-intent-redesign.md`, an ARCHIVED proposal |
| S-U3 | **the checkpoint/resume contract** — what must be captured for bit-identical continuation, and the `[[checkpoint-resume-safety-class]]` requirement that a move depend only on current-state CONTENT, never on how the state was built | main body ⇒ **PROPOSAL** | M | the only spec mention is a passing claim at `main.tex:3586` ("so a checkpoint/resume continuation is bit-identical"); the `\fbcheckpoint` hits are the Forward-Backward MEMORY checkpoint, a different mechanism; `grep 'checkpoint\|resume'` over the other 6 `.tex` → 0. ★ Highest value per word: it is a stated INVARIANT whose violation produced two real bug mechanisms, and the native fingerprint has since become DERIVED from the clap field set while its spec stayed at zero |
| S-U4 | **IUPAC / degenerate-code / gaps-as-missing leaf observation** | main body ⇒ **PROPOSAL** | M | `\obsfn` is specced (9 occurrences, §Sequences + `\secref{felsenstein}`), but `grep 'missing data\|missing-data\|treated as missing'` → 0, `'degenerate (code\|symbol\|residue)'` → 0, `'IUPAC'` → **0 in every `.tex`**. Load-bearing three ways: it is the mechanism behind `--electric-monk`, it is what B3's `ObsTable` `aug` invariant protects, and the two 2026-10-28 ingest defects were both failures to implement an unwritten rule |
| S-U5 | **convergence diagnostics** — ESS, the Vats–Knudson R-hat, `--auto-burn-in`, the `--target-ess` stopping rule | main body ⇒ **PROPOSAL**, or a written decision that run control is out of spec | M | `grep` over all 7 `.tex`: `'Vats'` 0, `'R-hat\|Rhat'` 0, `'effective sample'` 0, `'Gelman'` 0, `'information criter\|BIC\|AIC'` 0. `\secref{posterior-summary}` covers only the MCC tree |
| S-U6 | **the summed-out-MSA target** (`withAncestralSeqs` / `ancestral_target`) | a quarantined appendix ⇒ **per-change amendment or a new waiver** | M | no `\seclabel`; "summed-out" appears once in any `.tex`, incidentally at `phylodynamics.tex:159`. CLAUDE.md's own F2.9 entry states "NO LaTeX-spec section yet (deferred)". ★ Worth doing: the exactness caveat ("EXACT for single-class reversible TKF92; a per-branch approximation under a mixture") is a MODELLING claim living only in a code comment, and the native refuses six of its compositions by name |
| S-U7 | **the stepping-stone marginal-likelihood estimator** | main body ⇒ **PROPOSAL** (or fold into S-U5's) | S | `grep 'stepping'` over main.tex → only `:3725` (Neal's slice StepOut) and `:8503` (ODE sub-stepping); `'marginal likelihood'` appears only in the realign-marginal sense. `\secref{tempering}` already specs the β ladder it rides on |
| S-U8 | **`--electric-monk`** | a rider on S-U4 | S | no `\seclabel`; `grep 'electric\|monk'` over all 7 `.tex` → 0. ⚠ CLAUDE.md's "No new LaTeX (the missing-data / Felsenstein math is already specced)" is HALF TRUE — the Felsenstein math is specced, the missing-data math is not |
| S-U9 | **ledger `computeRanks`** (`rank = reputation × verifiedWork × burnPenalty^#burns`) and the hashcash PoW-lite anti-spam | `ledger.tex` ⇒ **PROPOSAL** | M | `ledger.tex` specs only the EigenTrust eigenvector (`eq:ledgereigen`, :64-100) and the tier transfer; its six "proof-of-work" occurrences all mean proof-of-COMPUTATION. Code: `ts/ledger/rank.ts`, `antispam.ts`. ⚠ **LOWEST priority** — server-side TS outside the retirement scope; say so explicitly so it is not costed onto the critical path |
| S-U10 | **SEIR-PhyDyn** is fully shipped in both tiers with 16 CLI flags but `phylodynamics.tex:504-505` still calls it "a named increment" | ★ **phylodynamics.tex — NO PROPOSAL** (standing exemption) | M | shipped: `ts/timetree/seir-phydyn.ts`; `engine/timetree/densities.rs:2213`, `:2227` `seir_sir_substeps`, `:2238`; registry row `tree-prior-registry.ts:278-299`; flags `options-spec.ts:248-263`; tasks #98/#99 completed. ★ **THE CHEAPEST VISIBLE WIN — do it first**: both ingredients are already specced (`\secref{phydyn}` for the ODE-pinned Ne, `\secref{masco}` for per-deme lineage bookkeeping), so it is largely composition + the K=1 reduction, and it retires a sentence that actively misleads |

### 5.3 Stale (the spec says something the code contradicts)

| # | Item | Needs | Size | Evidence |
|---|---|---|---|---|
| S-S1 | ★ **`\secref{logspace}` is contradicted by the live expm path, in BOTH of its absolute claims** — "Computing those entries via log(real form) loses all precision; they must be computed directly from log-space identities" and "none selects between expressions on an accuracy threshold" | main body ⇒ **PROPOSAL** | M | `numerics/matexp.rs:277` `log_exp_at` = `exp_at(t)` then per-entry `if *v > 0.0 { v.dln() } else { NEG_INFINITY }` — i.e. log(real form) plus a 0-clamp; `numerics/desym.rs:80` `PI_COND_FLOOR = 1e-14` with `pi_ill_conditioned` (`:90`) SELECTING eigensolve vs Padé. ⚠ **The briefing offers this as a FINISHED repair; it is a PARTIAL one.** The γ-identity amendment IS applied (`doc/archive/proposals/tkf-gamma-expm1-latex-amendment.md` is archived) and made the expm contradiction SHARPER. The honest amendment SCOPES the two absolute claims (true of the TKF91 α/β/γ identities the section derives, false of the transition matrix) rather than weakening them. ⚠ Anti-clamp tension, stated: `PI_COND_FLOOR` is a measured, load-bearing threshold whose removal restores a `+4817` silent wrong answer (`desym.rs:76-79`), and the symmetrised-basis alternative is REFUTED — so the spec must describe a threshold it cannot reformulate away |
| S-S2 | **`\secref{fullMCMCkernel}`'s 7-move roster** — the one paragraph a reader consults for "what is the kernel" — lists SPRA, SPR, NNIA, NNI, subtree-realignment, tree-scaling, branch-sliding and says "Substitution-model parameters remain fixed inputs" | main body ⇒ **PROPOSAL** (bundle with S-U2) | S | 19 `MoveType` variants + `termOperator` at `ts/mcmc-runner.ts:1064-1090`; substitution parameters ARE sampled. Each MISSING component is specced elsewhere (`sliceBranch` = `\secref{slicesample}`; the reattachMtm family = `\secref{attachpolicy}`/`{timingwrapper}`/`{spraPendantMTM}`; `batchReattach` = batch-reattach.tex; `timeValidSlide*` = `\secref{timevalidreattach}`/`{timevalidspr}`; nni/slideNode are POLICY instances of `\pgmtm`/`\pgamtm` per `\secref{attachpolicy}:3631-3636`) ⇒ a roster/cross-reference repair, not new math. Cheap text, highest readership |
| S-S3 | ★ **FSA pair subsampling — the spec is wrong AND the two tiers disagree with each other.** Spec: subsample above N≥50 with `p = c·log N / N`, `c ≈ 4`. TS: threshold **16** and a constant-DEGREE rule `c = 22/ln N`. Rust: threshold 16 and a FIXED `c = 2.0` | (i) main body ⇒ **PROPOSAL** (XS); (ii) a port fix ⇒ **W6.A-16** (S); (iii) a fixture ⇒ **W5-3**, which §4.4 now requires to be ≥17 sequences for exactly this reason | M | SPEC `main.tex:5293` and `:5718`. TS `ts/fsa/pair_selection.ts:106` `fullThreshold ?? 16`, `:118` `D = targetDegree ?? AUTO_TARGET_DEGREE` with `:33` `= 22`, `:119` `selectPairsErdosRenyi(nSeqs, rng, D / log(nSeqs))`, and `:114-115` explicitly rejects constant-c: "Connectivity-only (c=2 ⇒ degree ≈ 2·ln N ≈ 6–10) **starves the annealer and collapses deep MSAs to ≈1 residue/column**". RUST `fsa/pipeline.rs:719-720` passes `select_pairs(n_seqs, &mut rng, strategy, 16, 2.0)` under the comment "TS selectPairs: fullThreshold=16, c=2.0 (defaults the pipeline leaves unset)" — **that comment is false**, because the TS caller leaves `c` UNSET and takes the auto arm. Arithmetic at N=20: TS `c = 22/ln20 = 7.34 ⇒ p = 1.10` saturates to full pairs; Rust `c = 2.0 ⇒ p = 0.30`. Reachable from `init` (`commands/init.rs:16`) and from the treeless `mcmc` warm start (`model.rs:291`). ⚠ **Invisible to every current gate**: the only `cli/init` golden cell is on a fixture small enough that all three `--aligner` values give the SAME sha256. ⚠ Needs a **>16-sequence TREELESS fixture, which does not exist** — overlaps W5-3, so one fixture increment can serve both if it is large in BOTH dimensions |
| S-S4 | **`ledger.tex`'s `\secref{ledgertiers}` describes a TWO-tier model discriminated by f32-vs-f64**, while the engine has three `ExecMode`s and the native CLI's DEFAULT (Throughput) is a reassociated CPU-**f64** mode projected into the tier literally named `gpu-f32` | `ledger.tex` ⇒ **PROPOSAL** | S | `ledger.tex:115-117`; the unverifiability argument (`eq:ledgerbranching`) is framed on f32 perturbation; `grep 'reassociat'` over ledger.tex → 0. Code `numerics/exec_mode.rs` (Audit/Throughput/GpuF32, with `:13-16` stating Throughput IS the native default since #154 and `:19-22` that it differs from Audit in `log_hr` bits); the binary projection is `ts/ledger/exec-mode.ts:120-121` `return k === 'audit' ? 'wasm-f64' : 'gpu-f32'`. ★ the trust CLASSES are correct (`exec_mode.rs:40-42` argues the map is many-to-one, not a widening) ⇒ a two-sentence repair: the discriminator is cross-engine REPRODUCIBILITY, not precision |
| S-S5 | **CLAUDE.md's pendant-multiplier "awaiting approval"** | doc fix only | XS | the amendment is APPLIED (W6.C) |
| S-S6 | **11 orphan `\alglabel`s** — ⚠ **CORRECTION: an order of magnitude smaller than CLAUDE.md's wording implies.** `comm` over 46 unique `\alglabel` vs 35 unique `\algoref`: referenced-but-undefined = **EMPTY**; multiply-defined = **none**; `main.log` (a current 206-page build) carries **zero** Reference warnings. What exists is 11 defined-but-never-referenced labels: `bionj`, `distancesfrommsa`, `fbcheckpoint`, `fitchpresence`, `forwardbackwarddense`, `initialalignmentpipeline`, `newtonontau`, `pairposteriors`, `prunegraft`, `reattachweight`, `viterbisinglelinkage` | main body ⇒ **PROPOSAL**, cosmetic | XS | 9 of the 11 are the FSA/warm-start + Forward-Backward families, where the prose cites sections rather than algorithm numbers ⇒ the cheapest fix is to ADD `\algoref` citations where the prose already discusses them, not to delete labels. Bundle with S-S2 |

### 5.4 Notation divergence

Three distinct kinds, with no mechanism to detect drift (task #175 is the open placeholder):

| # | Divergence | Assessment |
|---|---|---|
| N1 | four spellings of `e^x−1−x`: spec macro `\expmmx` rendering `{\tt expm1mx}` (`main.tex:162`); TS `expm1MinusX` (`mathutil.ts:91`) + `logExpm1MinusX` (`tkf.ts:743`); Rust `exp_m1_minus_x` + `log_exp_m1_minus_x` (`kernels/tkf92.rs:89`) — **the spec's identifier matches NEITHER tier** | a mechanical case-convention difference ⇒ a cross-reference table suffices |
| N2 | ★ **the DEFAULT topology mover has disjoint names**: spec `\pgamtm` = `{\tt PGAMTM}` (`main.tex:235`, section at `:3434`) vs code `reattachMtm` / `reattach_mtm_move`. `grep -i reattachmtm doc/tex/main.tex` → **0 hits**, so neither name finds the other | a REAL hazard ⇒ worth fixing **by renaming in the SPEC direction** (the code names are the ones in daily use, and the 169-label spec is the smaller surface) |
| N3 | ★ **one spec token, two code concepts**: the spec has no name for the MOVE `alignBranch` (CLI default-on); its nearest macro `\alignnodes` / `AlignNodes` (`main.tex:218`) names the KERNEL that alignBranch calls | a REAL hazard ⇒ same treatment |

### 5.5 ★ ANSWERED — OWNER DECISION (2026-11-21): "Rust is the new executable spec."

Today CLAUDE.md's governing rule is that `doc/tex/` is the **DEFINITIVE SPECIFICATION** and TypeScript is
the **EXECUTABLE** spec — "if the LaTeX and the TypeScript disagree, the LaTeX is right and the TypeScript
is the bug". TS plays that role well because it is an independent implementation with no performance
pressure. After retirement there is no such implementation, so the triangle becomes:

> **LaTeX = definitive specification · Rust = executable spec · the mpmath ABSOLUTE oracle = the third
> corner that keeps Rust honest.**

This is option **(A)** below, chosen with its cost acknowledged. **Five consequences, now stated rather
than asked:**
1. ★ **W4 (ABSOLUTE/mpmath) becomes LOAD-BEARING, not a nice-to-have** — re-ranked in §3 W4 and in §6: it
   is the only tier that can see a defect the engine shares with itself, and once TS is gone there is no
   second implementation AT ALL. This strengthens the case for the domain-edge cells (**#197**) and for
   widening probe coverage (**W4-7**).
2. ★ **Spec→code traceability becomes a FIRST-CLASS work item** — the measured **861 `\secref` sites in
   `ts/` vs 44 in `rust/src/`** asymmetry is now **W7-1/-2/-3**, with sizes. CLAUDE.md's LaTeX↔TS
   cross-reference table becomes a **LaTeX↔Rust** table, and task **#175** (audit Rust fn/struct names
   against the spec macros), previously parked as independent quality, is **ON this path**.
3. ⛔ **The LaTeX does NOT lose authority and the amendment rule is UNCHANGED** — main body = written
   proposal + explicit approval; the four quarantined appendices keep their standing exemptions. "Rust is
   the executable spec" does **not** license Rust to diverge from the spec. Stated at the end of W7 too,
   because that is the misreading to pre-empt.
4. ★ **RE-BASELINING loses its instrument, and §8 gains a trap for it (T-21).** With no TS leg, a numerics
   change can no longer be validated by cross-tier agreement. What validates it instead: **the absolute
   oracle** (does the new value agree with arithmetic that is not the engine's?), **the goldens** (did
   anything else move?), and **the native⇔wasm bit-identity contract** (did the two targets stay equal?).
   ⛔ Those three are NOT interchangeable — the goldens cannot say the new value is RIGHT, and native⇔wasm
   cannot either (same source). Only the first can.
5. ★ Option **(B)**'s obligation is inherited anyway: the spec's **four appeals to an implementation**
   (`main.tex:3561` NAMED TS; `main.tex:3373`, `substitution.tex:668`, `:680` UNNAMED) must each be
   rewritten, since one of them names the tier being deleted.

**The analysis that led here, compressed — the options' COSTS are what make the decision legible.**
✔ **861 `\secref{…}` sites across 254 files in `ts/` vs 44 across 19 in `rust/src/`** (~20× denser in TS);
CLAUDE.md's cross-reference table is 117 rows of which **83 cite a `.ts` file and 4 cite Rust** ⇒ **~95% of
spec→code traceability is a TypeScript artifact** (⇒ W7-1/-2). The spec already appeals to an implementation
in SIX places, inconsistently: NAMED TS at `main.tex:3561`; NAMED JAX at `:8090`; UNNAMED "the reference
implementation" at `:3373`, `substitution.tex:668`, `:680`; plus `decoding.tex:24` naming an external Python
reference in a comment. The three options and what each cost:
**★ (A) Rust becomes the executable spec**, doctrine unchanged — **CHOSEN**, cheapest conceptually, and
⚠ the cost is real and accepted: Rust is the PRODUCTION engine, so the role that made TS safe (an
independent implementation with no perf pressure) disappears, every future numerics optimisation becomes a
change to the executable spec, and the T4.ABS oracle becomes the ONLY thing between spec and engine
(⇒ consequences 1 and 4). **(B) the spec becomes self-contained** — no appeal to any implementation, the
frozen goldens + mpmath as the executable artifacts; precedent at `main.tex:8090`; *recommended had (A) not
been chosen*, and ★ its obligation (rewrite the 3 unnamed appeals + the 1 named-TS evidence claim as FACTS
with provenance) is **inherited by (A) anyway** (consequence 5). **(C) a third independent tier** — really
"revive JAX", since the wasm build is the same Rust source; CLAUDE.md's tier table already demotes JAX to
"not on the critical path" ⇒ a large standing cost for a preserved differential instrument.

⛔ **Two things are mechanical and are now INCREMENTS, not observations** (the decision made them so):
(i) the 861 TS `\secref` annotations are the spec's traceability and need a stated disposition ⇒ **W7-1**;
(ii) CLAUDE.md's cross-reference table must be re-pointed row by row and its own title ("to TypeScript")
changed ⇒ **W7-2**, with **W7-3** (#175) as its prerequisite. ★ The plan can USE the skew
constructively: the 44 Rust sites are the already-traceable ones, so the gap is measurable and
burn-down-able rather than open-ended.

---

## 6. Ordering, with reasoning

Sizes are **estimates**. XS ≈ <1 day, S ≈ 1–3 days, M ≈ 1 week, L ≈ 2–4 weeks, XL ≈ >1 month.

### ★ THE PROGRAMME IS NOW SUBSTANTIALLY LARGER THAN THE PRE-DECISION DRAFT ASSUMED. Said plainly.

The 2026-11-22 decisions **D-A** (all 114 stat suites), **D-B** (all 299 unit suites) and **D-C** (no
capability losses) each converted the plan's largest *open scope question* into *committed work*. Before
them, the plan's own sizing rested on three implicit triages — a chosen subset of `_stat_`, a footnote for
the 299, and a loss register that could absorb the unported capability. **All three are gone.** The owner
accepted the cost in terms — *"I realize it's a mammoth task"*, *"Yes it's a big task but we need to do
it"* — so the plan's obligation is to state the new size accurately, not to hide it in per-item rows.

| Phase | Pre-decision | Now | What changed |
|---|---|---|---|
| A unblock | ≈ M | ≈ M **+ S** | + **W5-6** and **W12-0**, the two successor registers that turn "all of them" into burn-downs; + **W6.D-3** (XS, the snapshot format version) |
| B long poles | ≈ L each | ≈ **L–XL** each | + **W11-1 (O5)** moved IN from Phase F by D-D, with the B-6b re-baseline window it needs |
| C freeze | ≈ XL | ≈ XL (unchanged) | W3's own size is untouched; what changed is that O5 must land *inside or before* it |
| D parity + spec | ≈ L–XL | ★ **≈ XL+, and it is now CO-CRITICAL with C** | **W6.B FUNDED** (D-C) ⇒ `--families` XL at 0% ported is on the path; **W5-5 FIXED at 114** (D-A) ⇒ bigger than the pre-decision XL, because 35–46 TS-side references port too |
| ★ **(new) W12** | — | **XL, the largest single item** | **D-B**: 299 suites / ~2292 blocks, no mechanical dumper. Larger in blocks than W3.A + W3.B + W5 combined |
| E delete | ≈ L | ≈ L (unchanged) | its ENTRY CONDITIONS changed (below), not its size |
| F after | ≈ M–XL | ≈ **M** | **O5 LEAVES Phase F by schedule** (D-D) and **O4b leaves the plan altogether** (RELEGATED) — the two items that made it expensive. ⇒ what remains is **W11-8 + W6.A-10's faithfulness half**, genuinely **M** |

⇒ **The honest summary: the critical path gained three funded long poles (W6.B, W5, W12) and lost its two
cheapest get-out clauses.** Phase E is now gated on *execution* of all three, where before it was gated on
*answers* about them.

⛔ **RULE 1 — THE NUMERICS RULE, binding on the whole schedule: *no change that moves a float — or a DRAW
STREAM — may land AFTER the freeze of a cell it moves, because its certifying oracle is being deleted.***
★ **The binding list GREW from two to THREE on 2026-11-22**, and the new entry is the biggest:

| Item | What it moves | Must land before |
|---|---|---|
| **W6.A-13** (#198, `log(1−κ)`) | `logIndel` on the indel-sampling path | every `--sample-indel` cell (§3 W6.A) |
| ✔ **W6.A-9** (T0.1/#101, trait prior fold) **DONE 2026-11-27** | `maxHRΔ` — exactly what W3.B freezes | **W3.B-4** (§A5), hence its W3.B-0 dump — **now UNBLOCKED** (measured byte-neutral, but it had to land first) |
| ★ **W11-1 (O5)** — NEW, by **D-D** | the Audit SUMMATION ORDER ⇒ every float in every tier | **W3's freeze.** Certified by the 1019 `engine-logsub-parity` cases while TS exists |

⚠ **KEEP the rule's "or a DRAW STREAM" clause — it is correct and generally applicable — but note that
NOTHING CURRENTLY SCHEDULED TRIGGERS THAT HALF.** The only stream-moving item the plan ever carried was
W11-6 (O4b), now RELEGATED (§3 W11-6). ⛔ The clause stays because the next stream-moving proposal must
meet it, not because an instance is live — and ★ for a stream the certifying instrument is the STAT tier,
not cross-tier parity, which is the correction §3 W11-6 and **T-22** record. ⛔ Do not delete a correct
general rule because its only instance left the plan.

⇒ RULE 1 moves W6.A-13 / W6.A-9 out of "Phase D, in parallel with C" into Phase B, and moves
**W11-1 out of Phase F** into the same window. ★ **That is the single largest schedule change the
decisions caused — and, with O4b relegated, W11-1 is the plan's largest SEQUENCING consequence outright**:
it alone is why §2 gained a `W11-numerics → W3` solid edge, why B-6b exists, and why Phase C acquired an
entry condition.

⛔ **RULE 2 — EVERY INCREMENT IS PLACED OR EXPLICITLY DEFERRED.** An earlier draft left eleven increments in
no phase at all, two of them hard blockers of the deletion (W8-4, whose absence "breaks the web BUILD"; and
W5-5). The placements below are exhaustive, and **W11-2/-3/-4/-7/-9 are the only increments deliberately
left unplaced** — W11 is dotted, so they are capacity-driven, said rather than implied.

### Phase A — unblock the harness and CI (≈ M)

| What | Why now |
|---|---|
| **W1-1, W1-2** (stderr/exit layer + refusal identity) | ★ **51 of 73 suites assert a non-zero exit, and not one of those assertions is expressible today.** The old plan sized this at "~27 tests over 11 suites" and filed it in batch 3; measured, it is the largest single blocked population in the programme |
| **W10-3** (encode the three tiers in CI) | ⚠ An un-passable CI means none of this programme's guards gates a merge, which is the stated reason `ci.yml` exists. Cheap, and everything after it is better protected |
| ~~**W1-3, W1-4, W1-5, W1-7**~~ ✔ **ALL DONE 2026-11-23/24** | small, and each unblocked a named tranche. ⚠ W1-5 was in NO phase when this row was written, and it is what LIFTED §4.5's `import × manifest.json` refusal |
| **W4-8** (the three no-mpmath invariants) + **W4-1, W4-2, W4-3** (the XS domain-edge cells) | ★ free or XS, they would have caught the #189 class, and W4 is now load-bearing (Decision 1) |
| **W6.A-3, W6.A-5, W6.A-6** (the `--gpu` silent no-op; two one-flag gaps) | XS faithfulness repairs; `--gpu` violates a standing rule today |
| **W10-5's loss register, FIRST DRAFT** | ⛔ it is D11's artifact and it gates Phase E. ★ **Its JOB CHANGED with D-C**: no longer "decide what to lose" but "enumerate the PORT work and prove nothing was missed", with PERMANENT NARROWING and DROPPED-BECAUSE empty by directive |
| ★ **W5-6** (the 114-suite successor register) and ★ **W12-0** (the 299-suite census + classification) | **NEW, and they belong HERE.** D-A and D-C and D-B each committed to "all of them"; a commitment without a derived register is a commitment nobody can burn down or check. These two ARE how D12 and D13 are checked, and each needs a census test that fails on BOTH a missing and a STALE row (T-6) |
| ★ **W6.D-3** (the `Snapshot` FORMAT-VERSION field, refused by name before the fingerprint check) | **NEW — the groundwork the owner asked for when relegating O4b** (§3 W11-6), and it belongs HERE for two reasons of its own: it must land **before W9-6/-7 touch `snapshot.rs`** and **before the resume cells freeze** (W3.A-8), so the version is in the format those cells freeze rather than bolted on under them. **XS, no re-baseline** (additive; `input_digest` covers `argv ‖ exec_mode ‖ inputs`, not snapshot contents), and independent of every other row |

**Buys:** a harness that can express a refusal; a CI that can pass; the cheapest absolute checks; two
derived registers that make the three "all of them" commitments checkable; and a checkpoint format that can
say *the format changed* before anything else changes it.

★ **Phase A now blocks on NO owner question** — T-20's register is EMPTY (§8). ⚠ **Do the W6.A-2 byte-31 bisection here too** —
not because it is a decision (it is DECIDED, D-L option (ii)) but because **that bisection IS its sizing
step** (§8 #7), it is the plan's one UNSIZED funded increment, and it must land before W3.A-2 freezes a
PARITY cell. Phase C's ordering cannot be committed with an unsized blocker inside it.

### Phase B — the two long poles start, in parallel (≈ L each)

| Track | What | Why now |
|---|---|---|
| B-1 **wasm oracle** | **W2-1** (`--dump-engine-config`) → **W2-2** (the one-number wasm-tier gate) → **W2-6** (the export census) | ★ Until this exists, deleting TS removes the wasm tier's only oracle. It also discharges the old R6 (the trajectory digest's missing second witness) and replaces `detgemm-fingerprint-parity`'s unique contribution |
| B-2 **repointing** | **W9-0** (record the epoch/resume premise) → **W9-1** (generated protocol) → **W9-5** (`capabilities --json`) → **W9-6** (exec mode in artifacts) → **W9-15** (the wasm interface, subsuming W9-2/-3/-4) → **W9-16** (the ledger determinism harness onto wasm) → **W9-7/-8/-9/-10/-11/-12/-13/-14** | ⚠ **CORRECTED, in the direction that UNDER-stated risk.** The old note said "starting the small, decision-free pieces now keeps the decision from being on the critical path" — **it does not.** W9 is a HARD BLOCKER of W10, so the W9 scope decision **IS on the critical path**: the chosen option (a) requires **W9-15 (L)** on top of W9-2 (L) / W9-3 (M) / W9-4 (L), the longest unresolved chain in the plan. Starting W9-1/-5/-6 only keeps the SMALL pieces from waiting. ★ With Decision 2 the DIRECTION is settled; what remains on the path is SCOPE. **Decide W9-15's cut by the START of Phase C**, or Phase E slips by its length. ★ **WHO decides it: the EXECUTOR, inside an already-decided boundary** — the floor is the **bucket-(a) list of 23 modules** (§3's three-bucket split), **12 of which have no choice at all** because they are also on the D1/D2 delete lists. So the "cut" is a sequencing/granularity call over the other 11, not a scope reduction. ⛔ **The one escalation trigger:** if a proposed cut would leave a bucket-(a) module unreachable from the web, that is a CAPABILITY LOSS ⇒ **D-C forbids it** ⇒ it becomes an owner question, not an executor cut |
| B-3 **in parallel, decision-free** | **W2-5** (`ordered_edges` normative freeze) | ⚠ **MUST precede TS deletion or the contract is unrecoverable.** Do it early so it cannot be forgotten |
| B-4 **in parallel** | **W8-1 → W8-1b → W8-2** (widen `OptionSpec`, decide the authored artifact, the atomic flip) → **W8-7** (the flip ORDER) → **W8-3, W8-4, W8-8, W8-9** | ⚠ **W8-3/-4 are the ACTUAL web-build prerequisites and were in no phase**; W8-4 breaks `cd web && npm run build`, so it goes LAST within W8 per W8-7. **W8-9** (the `plugin-registry-index` chain) is what makes §0 self-consistent with D1. Makes W1-6 unnecessary and turns `flag-surface` into a cargo census. **W8-5, W8-6** are XS riders |
| B-5 **in parallel** | **W5-1** (`evolmoves simulate`) → **W5-3** (the GPU / large-alignment fixture) → **W5-2** (port the flux state LUMPING) | ★ W5-1 pays three ways at size S and **GENERATES W5-3** (which is S, and was referenced in Phase D without ever being placed). ⚠ **W5-2 was in no phase** and it is what makes T4.1's one shipped stat instrument TS-free |
| B-6 **numerics, by RULE 1** | ✔ **W6.A-13** (#198) **DONE 2026-11-27** · ✔ **W6.A-9** (the trait prior fold) **DONE 2026-11-27** | ⛔ both MOVE A FLOAT, so both had to land BEFORE the tranches they re-baseline (§3 W6.A's table). ★ **Both re-baselined NOTHING in the end** — each is byte-neutral on every config measured (W6.A-13: 4 configs with the κ move firing; W6.A-9: 12 configs + `golden verify` unmoved) — but that is a MEASURED outcome, not a reason to have deferred them: the sequencing rule binds on whether a change CAN move a float, which neither could have been known to not do in advance. ⇒ **B-6 is CLOSED and W3.A-2 / W3.B-4 are unblocked on the numerics axis.** |
| ★ B-6b **THE RE-BASELINE WINDOW** — NEW, by D-D | **W11-1 (O5)** — the fixed shared Audit summation order. ★ **ONE occupant.** (An earlier draft held a slot for W11-6/O4b here; it is RELEGATED, §3 W11-6, so the window still exists and is still pre-freeze — it just has nothing else in it) | ⛔ **MOVED IN FROM PHASE F.** D-D: *"if 'land O5 before deletion' solves this issue, then just do that."* O5 must land while the **1019 `engine-logsub-parity` cases** still pin the fold order against an independent implementation; after W3's freeze it is a regen of ~460 cells on engine authority alone. **The window's cost, paid once:** `npm run build:wasm` in the same change (T-4), the full ~95-min backstop as the CERTIFYING measurement, the 9 committed `mcmc`/`cli` cells re-minted with TS present, and the `kernel` family **re-VERIFIED not regenerated** (mpmath did not move ⇒ a moved kernel value is `EngineInaccurate`, a signal, not a rebase) |
| B-7 **in parallel** | **W2-8** (the WGSL tier's oracle) | ★ a whole correctness tier that §0 wrongly declared a survivor; L, and invisible to every gate ⇒ it cannot be discovered later by a red build |
| ★ B-8 **in parallel, the three funded long poles START here** | **W6.B** (D-C) — begin with the XL `--families` family, since it is the longest; **W5-5** (D-A) — begin with the batches whose TS-side reference ports most cheaply; **W12-1/-2** (D-B) — primitives first to shake out the shape, then one plugin per commit | ⛔ **These three CANNOT be Phase-D-only any more.** Pre-decision they were scope questions that Phase D could absorb; post-decision they are three funded XL items on a hard-blocking path, so they must run CONCURRENTLY with B and C rather than after them. ★ Their Phase-A registers (W10-5 / W5-6 / W12-0) are what make concurrent progress reviewable |

**Buys:** the wasm tier keeps an oracle; the WGSL tier keeps one; the descriptor authorship moves; the one
irrecoverable contract is frozen; **every float-moving AND stream-moving change lands before anything
freezes it**; and the three funded long poles are under way rather than queued behind the freeze.

### Phase C — freeze (≈ XL, the bulk)

Order within the phase: **W3.A-1** (the two zero-cost cells, to shake out Phase A) → **W3.A-2** (the
folded/owner bulk) → **W3.A-7** (the refusal halves of 51 suites, now expressible) → **W3.A-8/-9/-10**
(the two-step shape + the resume-continuity gate + the transitivity note; ★ do these BEFORE the resume
tranche, not after, or the resume cells freeze leg 1 and the contract is lost) →
**W3.A-3/-4/-5/-6** → **W3.B-0** (⛔ the case dumper FIRST — without it W3.B-1 is XL) → **W3.B-1..5**
(`engine-logsub-parity`, sub-tranched; ⛔ never one commit) → **W3.C-1** (★ **DECIDED, D-E: UPGRADE** — the
33 ungoverned fixtures get `Derivation` + `Bound`, ⛔ re-provenanced NOT regenerated; W3.C-2 rejected) →
**W4-4/-5/-7** (the remaining absolute additions — ⛔ **W4-6 DECLINED by D-J, "not worth 330kb"** —
interleaved with W3.B because for ~5 probes they are the same work; ★ required before Phase E under
Decision 1, not "as capacity allows") →
**W2-3, W2-4, W2-6b, W2-7** (⚠ all four were in NO phase: W2-3 == W4-7's probes, **W2-4** is the new `io`
family, **W2-6b** is the census that stops the 14-row table going stale, **W2-7** is the two-hop-trio split
at L — and W2 is a hard blocker of W10) → **W5-4, W5-4b** (the GPU-f32 and Throughput flux lanes, on the
W5-3 fixture).

⛔ **Frozen fixtures are ADDITIVE in this phase.** Both a golden and its live differential twin must pass.
A frozen value disagreeing with a green TS gate is INFORMATION — report it, never `golden regen` it away.

⛔ **ENTRY CONDITION ADDED BY D-D: the re-baseline window (B-6b) must be CLOSED before the first
`mcmc`/`engine` cell is frozen.** O5 lands first; a cell frozen before it and re-baselined after is the
same uncertified regen one phase earlier (§3 W11-1). ⚠ **And W6.D-3 should be in before the resume cells**
(W3.A-8), so the two-step cells freeze a snapshot format that already carries its version.

⚠ **O4b (drop MT19937) is NOT an entry condition and NOT a Phase-F item** — it is RELEGATED off the
schedule (§3 W11-6). ⛔ Do not re-open it as a deadline here: the freeze is no longer its last chance,
because its certifying instrument is the STAT tier (W5), not TS (T-22).

**Buys:** D4 and D6. This is the phase that makes deletion possible.

### Phase D — parity, spec, and the three funded long poles — ★ CO-CRITICAL with C (≈ XL+)

★ **RE-SIZED: this phase is no longer "parity and spec in parallel with C". D-A, D-B and D-C put three
funded XL items in it, so it is co-critical with Phase C rather than alongside it** — and the three
started in B-8 rather than waiting for C to finish.

**W6.A-1/-2/-4/-7/-8/-14/-15** (the remaining Tranche-0-grade faithfulness; ⚠ **W6.A-13 and W6.A-9 have
MOVED to Phase B** under RULE 1 and are both ✔ **DONE 2026-11-27**, and ★ **W6.A-2 is D-L, now DECIDED + CONFIRMED (option (ii): fix the
SCORING, do NOT flip the declaration) — ⚠ UNSIZED until its root-cause bisection reports, and it must still
land before W3.A-2**) — ★ with **W6.A-16** (FSA pair subsampling)
sequenced immediately after **W5-3**, since it is the one W6.A item that is BLOCKED on a fixture, and that
fixture is W5-3's;
★ **W5-5** (ALL 114 `_stat_`/`_ultrastat_` suites — **scope FIXED by D-A**, bigger than the pre-decision
XL because 35–46 TS-side references port too) — ⛔ **Phase E's entry condition is no longer "T-20 #2 has an
answer" (it does) but "W5-6's successor register has no empty cell"**;
★ **W6.B** (unported capability) — **FUNDED by D-C, hard-blocking W10, with `--families` XL at 0% ported
on the critical path**; W10-5's register is still written first, but now to enumerate the PORT work rather
than to decide what to lose (its NARROWING / DROPPED-BECAUSE columns are empty by directive);
★ **W12-1..-7** (the 299 pure-TS unit suites — **D-B**, the largest single item; batched by subject module,
never one commit, routed by W12-0's census so it does not duplicate W3/W4/W5);
**W6.D** (the two readout/triage items) at any point;
**W7-1/-2/-3** (the traceability increments promoted by Decision 1) and **§5** starting with **S-U10**
(SEIR-PhyDyn, no proposal needed, retires a misleading sentence), then **S-S2 + S-U2 + S-S6** as one
main-body proposal, then **S-U1** (substitution.tex, no proposal) and **S-S1** (its main-body
prerequisite), then **S-U3/-U4/-U5**.

### Phase E — delete (≈ L)

⛔ **ENTRY CONDITIONS — REWRITTEN BY THE 2026-11-22 DECISIONS. They are now EXECUTION conditions, not
ANSWER conditions, which is the whole character change:**
1. **D11 / D-C:** every refused capability is PORTED, or carries a DROPPED-BECAUSE whose premise is
   demonstrably gone, or has an explicit owner EXCEPTION against D-C. ⛔ W6.B complete, `--families`
   included.
2. **D12 / D-A:** **W5-6's register has no empty cell** — all 114 `_stat_`/`_ultrastat_` suites have a
   named Rust home (the old condition, "T-20 #2 answered", is retired: it IS answered).
3. **D13 / D-B:** **W12-0's census has no unclassified row** and W12-1..-7 are complete (a non-empty
   W12-7 residue is a W12-0 failure, not a deferral).
4. **D-D:** the B-6b re-baseline window is CLOSED and recorded — **O5 landed pre-freeze**. ⛔ It may not be
   carried into Phase F. ⚠ **O4b is NOT part of this condition** — it is RELEGATED off the schedule (§3
   W11-6), so there is nothing to land or decline here.
5. **D-L:** W6.A-2 is **EXECUTED** — ★ the decision itself is now CLOSED (option (ii), confirmed
   2026-11-22), so this is no longer an ANSWER condition: the condition is that the scoring fix has LANDED,
   the native refusal is LIFTED, and the `--summed-out-msa --gtr` **parity** cell is frozen.

**W10-1** (the deletion manifest, derived from §7) → **W10-1b** (⚠ in no phase before, and the plan names
it as a prerequisite: re-home `cli-wasm-load`'s no-silent-fallback assertion, whose SUBJECT `ts/wasm/`
SURVIVES) → **W10-2** (delete in dependency order; batch 1 = `ts/cli/` + the 53 TS-CLI-dependent
`native-cli-*` + the 17 `cli-*.test.ts` + `cli.test.ts`, atomically) → **W10-4 + W10-4b + W10-4c**
(doc migration, the roadmap F2.8 row, archive the superseded plan) → **W10-5** (task hygiene).
Gate after every batch: `cargo test --release --features cli`, `golden verify`, `cd web && npm run build &&
npx vitest run`, `npm run typecheck`, **`npx jest` (tier-1, twelve patterns)**, and an explicit
`ts/webgpu` / `ts/experiments` check.

### Phase F — after retirement, because they get cheaper (≈ M) — ★ and it SHRANK

**W11-8** (#49 align-proposal emission — a Rust-only change plus a golden re-freeze instead of a
coordinated TS+Rust edit) and **W6.A-10**'s faithfulness half (it evaporates). That is all that is left.

⛔ **BOTH of the items that made this phase expensive have LEFT it, by owner decision on 2026-11-22 — but
for DIFFERENT reasons, and the difference matters:**
- ★ **W11-1 (O5) → Phase B (B-6b), by D-D — it MOVED, by schedule.** *"if 'land O5 before deletion' solves
  this issue, then just do that."* The old "cheaper after Phase 4" argument was computed against a 28-cell
  estate; post-Phase-C it is a regen of ~460 cells with no certifying oracle, and the `kernel` family
  refuses `Regen` outright. ⇒ it is still ON the plan, just earlier.
- ★ **W11-6 (O4b) → OFF THE PLAN ENTIRELY, RELEGATED.** *"we can relegate it to a possible future
  low-benefit cleanup operation and take it off the plan."* ⛔ It did not move to another phase: it is in
  **no phase**, is not a decision point, and is not an open question. Its measured benefit (189 lines,
  ~2.5 KB of checkpoint state) does not pay for a ~460-cell re-baseline, and nothing forces a date. ★ Its
  groundwork — the `Snapshot` format version — IS scheduled, as **W6.D-3** in Phase A. See §3 W11-6 for the
  safe route if it is ever revived.

**W11-2/-3/-4/-7/-9 remain deliberately unplaced** (W11 is dotted ⇒ capacity-driven), with **W11-5 pulled
FORWARD into Phase B** if W2-1's five JSON-string channels prove awkward (W2-1's note).

### Where this departs from the old plan's order, and why

| Departure | Reason |
|---|---|
| **The stderr/exit layer (old H3) moves from batch 3 to FIRST** | measured at **51 of 73 suites**, not ~11. It is the largest blocked population, not a localised increment |
| **CI repair moves from "not mentioned" to Phase A** | an un-passable CI makes every guard advisory |
| **The wasm oracle (old R3) moves from a one-line "19 suites" entry to a co-equal long pole** | it is 285 blocks, 92% of them one 21,781-line file, and it was the only R-item with no named successor |
| **Consumer repointing (old R8's one sentence) becomes a workstream with an owner decision** | the web app's COMPUTE PATH is the TS kernel: 92 eager `ts/` files / 41,181 LOC behind `sampler.worker.ts` |
| **The descriptor inversion (old T4.3) moves EARLIER and is decoupled** | measured: the config layer's runtime closure is 1–3 files, so it never needed to wait for Phase 4 |
| **O5 moves OUT of the perf plan INTO this one, and then OUT of Phase F into Phase B** | it is a reproducibility item that COSTS perf, and TS deletion removes the only broad instrument over the audit fold order ⇒ **D-D: land it before deletion**, while the 1019 `engine-logsub-parity` cases still pin the fold order |
| ★ **O4b (drop MT19937) moves from "Phase F, open question" to OFF THE PLAN — RELEGATED** | the owner relegated it to *"a possible future low-benefit cleanup operation"* (2026-11-22). Measured: 189 lines + ~2.5 KB of checkpoint state against a ~460-cell re-baseline, with no deadline either way. ★ **And the correction worth keeping:** a draw-stream change cannot be certified by bit-identity or by a golden at all — only by the STAT tier — so its real dependency was **W5**, never TS's presence (§3 W11-6, T-22). What survives on the plan is its groundwork, **W6.D-3** |
| ★ **`_stat_` (114), the pure-TS unit estate (299) and the unported capability all move from "scope question" to "funded work"** | **D-A / D-B / D-C**: three implicit triages the pre-decision sizing rested on are gone. Phase D becomes co-critical with C; `--families` (XL, 0% ported) joins the critical path; **W12** exists at all |
| **The 33 ungoverned cargo fixtures get a decision, not a to-do** | they run TS-free, so they survive deletion silently as the least-trustworthy frozen data in the repo |
| **`faithfulness-nits`, `latent-state-refusals`, `profile-mixture-siblings` move from FREEZE to REHOME; `loadmodel`, `ordered-edges`, `options-spec`, `build-manifest` move from REHOME to FREEZE** | four suites each way: the old plan's R1a/R5 split was wrong in both directions |

### ★ The FIRST increment — ✔ **SHIPPED 2026-11-23**

**W1-1 + W1-2, in one commit: the stderr / stdout / exit-code layer plus the refusal-identity policy.**

✔ **DONE.** Measured outcome, the one plan correction it forced, and the two cells it froze are in
§3 W1's banner. All four acceptance proofs below hold, each as a cargo test: a changed exit code FAILS
at the `exit-code` layer (tested at 0 AND 101), a deleted needle FAILS at `non-vacuity` naming the
needle, a message copy-edit does NOT fail but IS reported as `recorded-differs`, and `golden verify`'s
33-cell output is byte-identical but for the count line. ⇒ **W10-3 is SHIPPED TOO** (increment 2, same day — see its row in §3 W10).  The remaining
Phase-A table is: ~~**W1-3, W1-4, W1-5, W1-7**~~ ✔ **ALL DONE** · ~~**W4-1/-2/-3**~~ ✔ **DONE** · **W6.A-3/-5/-6** ·
**W10-5's first draft** · **W5-6** · **W12-0** · **W6.D-3** · and the **W6.A-2 byte-31 bisection**
(⚠ the plan's one UNSIZED funded increment — the bisection IS its sizing step, and it must land before
W3.A-2 freezes a PARITY cell).

⚠ **Why ONE commit, when §3 sizes them M and S and W3.B says "⛔ never one commit"?** Those are different
rules for different things. W3.B's is about **freezing data**, where each sub-tranche is independently
reviewable. This is **harness plumbing**, and splitting it would ship a commit that is strictly worse than
either end state: W1-1 alone makes `run_cell` stop rejecting a non-zero exit **without** the policy that
says what a refusal cell must then assert — i.e. a window in which a refusal cell is mintable with no
`layer-absent: "panicked at"` guard, which is exactly the "freezing a wrong value" risk the harness exists
to prevent. It is also ONE `input_digest` change, and `input_digest` governs all 33 committed cells: paying
that once is the whole reason for the `Some`-only conditional. ⇒ M+S together, deliberately.

Concretely: add `stdout`/`stderr`/`exit_code` to `RunOutput` (free from the existing
`Command::output()`); make `run_cell` stop returning `Err` on a nonzero exit; add
`CellSpec.expect_exit: Option<i32>` with `skip_serializing_if` **and ⛔ enter it into `input_digest` ONLY
when `Some`**; add the `stderr.txt` and `exit-code` layer tags with `stderr` checked BEFORE `stdout`; add
`CellSpec.layer_policy` with a `recorded` mode that `load_cell` REFUSES unless the layer carries a content
check; mandate the `layer-absent: "panicked at"` negative needle on every refusal cell.

Then prove it bites: freeze ONE refusal cell (`native-cli-latent-state-refusals`'s mixture deferral is a
good first — `:93-95` already asserts exactly the three-predicate shape: `not.toContain('panicked at')`
AND `toContain(MIX_MSG)` AND `toContain('Deferred-by-name')`), and show that (a) a changed exit code fails,
(b) a deleted needle fails, (c) a message copy-edit does NOT fail, (d) `golden verify`'s output on the 33
committed cells is byte-identical but for the count line.

---

## 7. Mapping from the old plan

Every label in `doc/plans/rust-port-ts-retirement.md` and `doc/plans/rust-port-optimization-phase.md`.
⚠ marks a status correction the next reader must not re-inherit.

⛔ **PROVENANCE KEY on every status row in §7.1 / §7.2 / §7.3, applied because the plan HAD a verification
standard (W6.C's table is headed "⚠ Each verified against code at HEAD `4dc8533c`", and the W11 corrections
carry commit hashes) AND THEN APPLIED IT UNEVENLY** — roughly twenty rows read `shipped | —` with no
evidence and no marker, so a reader cannot tell a status the author re-checked from one copied out of the
superseded plan. That is precisely the drift this document replaces (the old R1 went stale by four; T2.3 was
listed open AND unported; `--indel-kappa-max` was SHIPPED and "still open" in one bullet), and finding #2
above is the same mechanism landing in the opposite direction — so the risk is DEMONSTRATED, not
hypothetical.

| Token | Meaning |
|---|---|
| **✔** | **VERIFIED-AT-HEAD** — re-measured at `4dc8533c`, with the `file:line` or commit shown in the row |
| **≈** | **INHERITED-UNVERIFIED** — carried over from CLAUDE.md or the superseded plan, NOT re-checked here |

★ **Leaving a row `≈` is a legitimate choice; silently presenting it as checked is not.** The 23 bare
`shipped | —` rows below are tokened `≈`; every row that NAMES a `file:line` or a commit hash — the
`DROPPED — SHIPPED` / `DROPPED — STALE-DONE` corrections, and the whole of **W6.C** (headed "verified
against code at HEAD `4dc8533c`") — is verified BY ITS OWN CITATION and needs no separate token.
⛔ **A future revise pass must either re-measure the `≈` rows or leave the token in place — it must not
delete the token.**

### 7.1 Tranches

| Old | New | Note |
|---|---|---|
| T0.1 trait prior fold (#101) | **W6.A-9** | still open; 94 call sites + a 77-site seed path. ⛔ the `wip/t01-trait-fold-ungated` branch must not be merged |
| T0.2 Dirichlet boundary (#102) | **W6.A-10** | DB question SETTLED BY PROOF. ★ half the remaining work evaporates at Phase 4 |
| *(never folded into T0)* TS Mode-2 wrapper-slot crash | **W6.A-1** | ⚠ the plan's stated MECHANISM is not supportable as written (`indel-ordering.ts:238` DOES declare the slot) |
| *(never folded into T0)* `summed-out` `ownsSubstitution` | **W6.A-2** | ★ **DECIDED (D-L, owner 2026-11-22): the declaration STAYS; FIX THE SCORING.** No longer an open question — a faithfulness bisection, ⚠ UNSIZED until root-caused |
| *(never folded into T0)* `tkfdp` capability-row gap | **DROPPED — already CLOSED** | ⚠ a `tkfdp` row exists at `move_classes.rs:717-733`; `:25` records it was added in Batch B2-d |
| T1.1 `--weight-timevalid-slide[-mtm]` | ✔ shipped | `c81b1ee2` |
| ≈ **shipped, no open work** (grouped so every label still LOOKS UP, without a row that says only "shipped") | T1.2 `--samples` · T2.1 `--calibrate-correction` · T2.2 `--final-target` (dense single-class) · T2.8 `--rate4site` under a rate mixture | ⚠ all four `≈` INHERITED-UNVERIFIED |
| T1.3 small flags | **W6.A-5/-6** + **W6.C** | ⚠ `--strict-input` is SHIPPED for `mcmc` (`commands/mcmc.rs:339`) but MISSING on `init`; the modelless-init trio is CLOSED |
| T2.3 `--weight-cat-profile-informed` (#146) | **DROPPED — SHIPPED** | ⚠ listed open at `:497` AND unported at R7 `:1058`. Wired at `commands/mcmc.rs:1201`, gated by `native-cli-cat-profile-informed.test.ts` |
| T2.4 `--bmtr-defer-pendant` | **W6.B — CLOSED 2026-12-20** | — |
| T2.5 `--forward-memory-budget <finite>` | **W6.B** | — |
| T2.6 RASER-global × topology | **DROPPED — STALE-DONE** | ⚠ `raser` row is `TopoSet::ALL`, `msg: NO_MSG` (`move_classes.rs:464-469`) |
| T2.7 electric-monk × rate mixture (+I+Γ deferred) | **DROPPED — STALE-DONE** | ⚠ no +I+Γ guard survives in `mcmc.rs` |
| T2.9 / -b / -c MutSel + site-omega × topology | ≈ shipped; **W6.A-14** for the stale message | ⚠ the briefing's "DIRECT CONTRADICTION" resolves to byte-identical — a live `expect: 'parity'` cell at default weights outranks two prose notes. The `die()` message at `move_classes.rs:518` still asserts the retracted divergence |
| T2.9-rest CAT topology + TKF-DP co-sampling | **W6.B** | — |
| T3.1 native resume model coverage (#141) | **W6.B** | 11 families done |
| T3.2 native `--replica` model coverage | **W6.B** | — |
| T3.3 `--families` / `--shared-tree` (F2.8) | **W6.B — BOTH SHIPPED** (`--families` 2026-12-19/20, `--shared-tree` 2026-12-21) | what remains is `--family-workers` (S, parallelism) and the shared-TOPOLOGY half (M) |
| T3.4 `--auto` / `--chains` / `--asdsf` | **W6.B** | L, 0% ported |
| T4.1 Rust-native stat tier (#47) | **W5** | ⚠ its one "already shipped" instrument is TS-kernel-hosted (`_stat_db_engine_reattach.test.ts:31-38`) ⇒ **W5-2**. Its GPU half needs **W5-3** (the fixture EXISTS — `syfa-0.before.fasta`, 22×913) |
| T4.2 golden fixtures | **W3** + **W4** | the harness it built is the foundation; W1 completes it |
| T4.3 descriptor/options source-of-truth (#165) | **W8** | ⚠ THREE generated artifacts, not two — `web/public/registry.json` breaks the web BUILD |
| **T4.ABS** (T4.2 increment 2 — the `kernel` family, the ABSOLUTE oracle) | **W4** | SHIPPED (`:693`). 24 cells, 5 probes; W4 grows it. The label had no row in an earlier draft although its content did |
| T4.4 make Rust authoritative, retire TS | **W10** | plus **§5.5**'s executable-spec question |
| ⚐ **"Adjacent, deliberately NOT a tranche: the decoding / warm-start upgrade"** (`:572-592`) | **STAYS ITS OWN ACTIVE PLAN** — `doc/plans/decoding-warm-start-and-consensus.md` (Ian, 2026-11-09), cross-referenced here and NOT absorbed | ★ carry forward its MEASURED decoupling verdict: the decoding work does **not** have to wait for retirement, because `--aligner` is `command: 'init'` only and no golden cell is warm-start dependent (all 4 `mcmc` cells supply `#=GF NH`). **What IS coupled is only the DEFAULT FLIP** (it needs the new aligner in both tiers, plus that plan's §4.6 three-place default hazard). ⚠ **TWO live interactions this plan must honour:** (1) a new `init` aligner breaks `options-spec-dump-parity.test.ts` until `rust/src/cli/options_spec_data.json` is regenerated — which **collides with W8-2's direction flip**, so the two must not land concurrently (W8-7 fixes the order); (2) **S-S3 / W6.A-16 is a DEFECT in that same code path** (`fsa/pipeline.rs` pair subsampling), so the decoding plan inherits the >16-sequence fixture requirement |

### 7.2 The R-enumeration

| Old | New | Note |
|---|---|---|
| R1 "the 48 TS-oracle `native-cli-*` suites" | **W3.A** | ⚠ **MEASURED 59 TS-dependent of 73 on disk, not 48** (§1.2 carries the command). The four never folded in: `tranche0-guards`, `zero-move-weight`, `invariable-zero-generator`, `mixdom-exch-parity`; plus the four R5 mis-files; plus the two-hop trio's config-construction half |
| R1a cheap folded/owner cells | **W3.A-1/-2** | ⚠ **two** entries (`faithfulness-nits`, `profile-mixture-siblings`) have NO TS oracle ⇒ REHOME, not freeze. ⛔ `latent-state-refusals` ALSO has no TS oracle but is refusal-only ⇒ a native-only-layer CELL (§1.2's rule) |
| R1b Mode-2 / dated | **W3.A-3** | — |
| R1c runner / stopping / tuning | **W3.A-4** | — |
| R1d multi-chain | **W3.A-5** | — |
| R1e non-`mcmc` subcommands | **W3.A-6** (batch 1 of 4 shipped) | `posterior-predictive`'s PARITY half still has no shape |
| R2 `engine-logsub-parity` | **W3.B** | ⚠ **1019 is the jest TEST-CASE count, not an assertion count — and the MISLABEL changes W3.B's sizing.** ✔ Measured: 21,781 lines, 213 `describe`, **263** source `it`/`test` blocks (loop-expanded into the 1019 cases), **1801** `expect(` calls. The three candidate freeze units differ by ~7×; **W3.B's unit is the BLOCK** (§4.0), so the family's target is 263 cells carrying ~1019 frozen fields. ⛔ Do not re-inherit "1019 assertions" |
| R3 "the 19 TS-library ↔ wasm parity suites" | **W2** | ⚠ **it is 14 SUITES (305 blocks) + the 5 live `_diag_*` probes (7 blocks)** — ✔ one number, reconciled: 19 − 5 misclassifications = 14 (`dynfield-history-wasm-parity` DELETE — directive; `column-memo` + `wasm-felsenstein-dedup-parity` TS-internal ⇒ no successor; `gtr-pooled` ⇒ R7; `felsenstein-order-invariance` ⇒ REHOME), and the `_diag_*` probes are a SEPARATE population R3 listed in scope. ⛔ **"16 suites" was an arithmetic slip, now removed from both places it appeared.** ⚠ One membership subtlety worth keeping: `smide-forward-shim` lives in **`ts/wasm/__test__/`**, not `ts/__tests__/`, so a `ts/__tests__` census misses it. **Both populations are enumerated by name under W2, with a cargo census (W2-6b) so the enumeration cannot go stale.** ★ ~86% of the blocks are one file |
| R4 the 33 unprovenanced cargo fixtures | **W3.C-1** | ★ **DECIDED (D-E, 2026-11-22): UPGRADE.** `Derivation` + `Bound{Exact\|Derived}`; W3.C-2 (declare legacy) rejected; ⛔ re-provenance the bytes, never regenerate them |
| R5 "the 21 Rust-oracle suites — rehome, do not freeze" | **W2-7** + **W3.A** split | ⚠ **EIGHT mis-filed, not four**: `options-spec`, `build-manifest`, `loadmodel`, `ordered-edges` have an in-process TS LIBRARY oracle; and `parity`, `move-weights`, `trajectory-hash`, `invariable-zero-generator` are TS-dependent too ⇒ MEASURED totals **59 TS-dependent / 14 TS-free**. ⚠ All three two-hop suites' TS halves are a second IMPLEMENTATION constructing the config, so a plain rehome would silently drop the config-construction check for every argv they cover. ⚠ The old plan also files `build-manifest`/`options-spec` in BOTH R5 (`:1044`) and R1e (`:967`, `:969`) |
| R6 trajectory-digest cross-tier anchor | **W2-2** (discharged by it) | — |
| R7 nothing to freeze (unported) | **W6.B** | `gtr-pooled` joins it |
| R8 the TS-only tiers that stay | **W9-11** (web vitest), **W9-10** (determinism gate), **W5** (`_stat_`), **W10-1/-1b/-2** (the 17 `cli-*.test.ts` + `cli.test.ts`) | ⚠ MOST test the artifact being DELETED, not a tier that stays — ★ **but not all: `cli-wasm-load`'s SUBJECT (`ts/wasm/`) SURVIVES, so it needs a successor (W10-1b), and `cli-{path-collisions, manifest-drift, resume-trace-continuity}` are in the same class.** ⚠ and R8 addresses the TESTS, not the web RUNTIME. ★ 299 pure-TS kernel/plugin unit suites / ~2292 blocks appear in NO R-item |
| R9 cells refused minting, by name | ★ **§4.5, the REFUSAL REGISTER** (⚠ an earlier draft said "§8", which is the TRAP list and carries no register — the KNOWN-WRONG entries were simply LOST) | both refusal reasons kept distinct: KNOWN-WRONG vs NON-FREEZABLE, because the follow-up differs. ⛔ `resume-cross-tier --summed-out-msa` and legs 3/4 are KNOWN-WRONG and have NO successor |
| R-A freezing a wrong value | **§8 T-2** | the six mechanical defences stay |
| R-B "regen until green" | **W1-7** | the named-but-unimplemented control, now an increment. ⚠ verification itself IS gated transitively via `ci.yml:76` |
| R-C stale conflated with regressed | structural already | four disjoint verdicts; staleness checked before the binary runs |
| R-D provenance turning the tier red | structural already | provenance is DIAGNOSTIC, excluded from pass/fail on purpose |
| R-E the freeze mistaken for a replacement | **§6 Phase C** | ADDITIVE until TS is actually retired |
| ≈ **shipped, no open work** (grouped) | **H1** generic artifact layers (R1e batch 1) · **H2** `{{outprefix}}` / `{{file:<tag>}}` · **H6** content-based non-vacuity (5 pure predicate fns, each refusing a vacuous parameterisation) · **H7** `golden_cli.rs` + family census · **H8-tokens** | ⚠ all `≈` INHERITED-UNVERIFIED |
| **H3** stdout/stderr/exit layer | **W1-1 + W1-2** | ⚠ **51 of 73 suites**, not ~11 ⇒ the FIRST increment. ★ W1-2's shape is **DECIDED (D-I)**: needle-set + exit code |
| **H4** path normalisation | **W1-3** | — |
| **H5** `import` provenance at source | **W1-5** | ⛔ not a redaction list |
| **H8-shim** TS reference shim | **W1-6** | ⚠ obsolete if W8 lands first |
| H9 ExecMode control absent for `cli` | shipped, premise pinned | ⚠ R1a–R1d are `mcmc`-shaped: the control APPLIES and is non-vacuous there |
| **`{{outdir}}`** | **W1-4** | — |
| *(old plan's H-A..H-F as briefed)* | H-A ⇒ **W2**; H-B ⇒ **W1-1/-2**; H-C ⇒ **W5-3/-4/-4b**; H-D ⇒ **W3.A-8/-9/-10**; H-E ⇒ **W1-7**; H-F ⇒ **W8-1..-8** | ⚠ H-C's fixture EXISTS (and must be large in BOTH dimensions, §4.4); ⚠ **H-D is given three INCREMENTS, not a restatement** — "freeze leg 1" alone asserts nothing about resume, and rehoming the 10-file resume family keeps it zero-hop (T-14), so the continuity contract needs the two-step cell shape + a cargo gate + the written transitivity argument; H-E is partly already gated; H-F is three artifacts + a fourth |

### 7.3 The optimization ladder

| Old | New | Note |
|---|---|---|
| ≈ **shipped, no open work** (grouped so every label still LOOKS UP, without a row apiece saying only "shipped") | **INC-O0a** CI cargo + clippy (⚠ **two** clippy steps, lib + cli, not one) · **INC-O0c** ExecMode split · **INC-O0d-1/-2** direct-config driver (⚠ infra-prereq #4 and ladder O0d still name the retired `EVOLMOVES_ENGINE` switch) · **INC-O1** dedup (items 6, 7, 8, 9, 16) · **item 13** `build_msa` Vec-by-node · **item 14** · **INC-O2a** resident `ReversibleExp` (~6–7%) · **INC-O2b** reattach K-hoist (~flat) · **INC-O2d** reattach edge-peel reuse (reattach 2.18×, chain 1.76×, **bit-neutral ⇒ all tiers**) · **INC-O2e** `pull_up_prob` exp hoist (1.39×) · **INC-O3a** falsy-zero root cause + perf Parts 1/2 · **INC-O3c** rayon edge-peel (1.46× on len-400 protein reattach-only) | ⚠ all `≈` INHERITED-UNVERIFIED |
| INC-O0b trajectory-hash gate | ≈ shipped | ★ it CANNOT see a source-level audit reassociation (same source, two targets) ⇒ **W11-1**, and it is why D6 counts it as a TARGET witness only |
| INC-O0d-3 Rust-direct DB re-proof | shipped, **but TS-hosted** ⇒ **W5-2** | ⚠ the plan calls it TS-independent; it imports 4 TS modules for the state lumping |
| item 10 history overlay | A1+B1+B2a shipped; ⛔ **B2b REVERTED, never re-attempt**; B3 **W11** (measure first) | the item's premise was refuted by its own measurement |
| item 11 obs-table Rc + scratch pool | **W11-2** | deferred-by-directive with a recorded scoping verdict |
| item 12 topology dedup | **W11-3** | half done (`postorder_from_dir`, 51 sites); no `TreeLayout` exists |
| item 15 one-serde-struct config | **W11-5** | ⚠ half done: 5 JSON string channels survive; `EngineState::new` still ~50 positionals |
| **item 17** constant-factor hygiene | **W11-2** (= task #32) | ⚠ **the O2c LABEL was repurposed**; item 17 is NOT shipped |
| item 18 RK4 generic | **W11-4** | — |
| item 19 felsenstein builder trio | **DROPPED — shipped** under Batch B2 (`likelihood.rs:630` + 3 documented wrappers) | ⚠ cosmetic artifact: the two mixture wrappers carry DUPLICATED doc paragraphs (`:812-836`, `:852-864`) |
| **item 20** degree-2 invariant-block carried-CLV peel ROOT-CAUSE repair (deferred) | **DROPPED — STALE-DONE** | ⚠ MEASURED: `grep -rn 'history_is_attach_degenerate' rust/src/` ⇒ **0** hits. The selection fallback it was about was removed by **O3a Part 1** (tasks #161/#162), so there is nothing left to restore. ⇒ a **W10-4 de-stale item**: CLAUDE.md's "Remaining P2" line still lists it |
| **INC-O2c** | ⚠ **SHIPPED as the `--fast` f64x4 dot** (`87b73226`/`c1d12bb3`); the ladder text's item-17 content is **W11-2** | the briefing lists O2c as unshipped — label drift |
| **INC-O3b** probspace sweep→consumer | ⚠ **SHIPPED and COMPLETE** (`:189` says so), across 3 sub-increments + tasks #156/#157 | the briefing lists it as unshipped |
| ⛔ INC-O3d carried-scored / realign-winner-only | **DROPPED — DISPROVEN** (Ian, 2026-10-23) | re-proposed ≥2×. ⚠ `incremental-subst-clv.md`'s "headline win" framing is still unannotated |
| INC-O4a JSON-boundary deletion | **W11-5** | maintainability + a Phase-4 codegen prerequisite; no perf claim |
| INC-O4b drop MT19937 byte-compat | ⛔ **RELEGATED — the label still maps to §3 W11-6, which is now a recorded NON-ITEM, not an increment** | **RELEGATED-BECAUSE (owner, 2026-11-22):** *"a possible future low-benefit cleanup operation … take it off the plan."* Measured benefit 189 lines + ~2.5 KB of checkpoint state; measured cost a ~460-cell re-baseline (it moves the DRAW STREAM ⇒ every trajectory); no deadline either way ⇒ cost exceeds benefit and nothing forces a date. ⛔ **In NO phase; not a decision point; not an open question.** ★ Its groundwork IS scheduled: **W6.D-3**, the `Snapshot` format version. ⚠ **The stale sibling pointer is now harmless but still stale:** `rust-port-optimization-phase.md:197` says O4b is *"only legal once TS is the follower (Phase 2+)"* — that reading is no longer dangerous (nothing is scheduled to act on it) but it is wrong about the INSTRUMENT, since a stream change is certified by the stat tier, not by TS's presence (T-22) ⇒ still owed at **§9.1 item 5b**, now at ordinary priority |
| **INC-O5** fixed audit summation order | ★ **W11-1 — MOVED OUT of the perf plan, and then OUT of Phase F** | it CHANGES numerics and COSTS perf; its job is reproducibility. ★ **DECIDED (D-D, 2026-11-22): land it BEFORE deletion** ⇒ Phase B's B-6b, under RULE 1. ⛔ The old "CHEAPER after Phase 4" note is RETRACTED: cheaper mechanically, but a regen of ~460 cells on engine authority alone |
| INC-O6 / items 27–29 GPU-resident | **DROPPED — MEASURED DEAD** at three levels (O6a 0.85–0.92×, O6b 0.87–1.05× across taxa 4/8/16, O6g resident-ceiling still losing at 8 and 16 taxa) | ⛔ do not re-open O6c/O6d |
| infra-prereq #5 perf harness with committed baselines | **W11-7** | ⚠ PARTIAL: benches exist, **no committed baseline** (`/target` is gitignored), and the quoted `p2-pre` figures are **stale by ~2×** |
| infra-prereq #6 shared summation-order spec | **W11-1** | no artifact exists |
| infra-prereq #7 wasm-boundary reshape | **W9-3** + **W11-5** | — |
| row 23 / §(4) "headline win" | ⛔ dropped, see O3d | the pointer is stale and still reachable |

### 7.4 Task-list labels

| Task | New | Note |
|---|---|---|
| #32 constant-factor hygiene | **W11-2** | measure-first, expect-neutral prior |
| #47 Rust-native stat tier | **W5** | on the critical path. ★ **SCOPE FIXED (D-A, 2026-11-22): all 114 suites, nothing written off** ⇒ the task is no longer "choose a subset", and its performance premise ("Rust never slower") is recorded as a testable claim |
| *(no old label)* the 299 pure-TS unit suites | ★ **W12** | **NEW workstream (D-B, 2026-11-22)**; acceptance condition **D13** |
| straight 1:1 pointers (grouped so every label still LOOKS UP) | **#49** align-proposal emission ⇒ **W11-8** (★ sequence AFTER retirement) · **#101** trait prior fold ⇒ **W6.A-9** · **#102** Dirichlet boundary ⇒ **W6.A-10** (half evaporates at Phase 4) · **#141** CO-6 native resume ⇒ **W6.B** (★ now FUNDED by D-C) · **#148** "give Rust first-class standalone tests" ⇒ **W3 + W4 + W5 + W12** (the umbrella this plan refines; ★ **W12** added by D-B) · **#165** descriptor source-of-truth ⇒ **W8** | — |
| #164 `--summed-out-msa` under a rate mixture | **CLOSE — SHIPPED** | ⚠ superseded by `commands/mcmc.rs:2065-2110` |
| #169 TS-retirement programme | **this plan** | — |
| #170 T-REF refusal inventory | **W10-5** (re-scope, do not re-run) | ⚠ has known-stale entries and predates three fix batches (incl. a written retraction of the `--calibrate` entry). ★ **Its JOB CHANGED with D-C**: it enumerates the PORT work and proves nothing was missed, rather than classifying losses — the NARROWING and DROPPED-BECAUSE columns are empty by directive |
| #174 abstraction parity | **W10-5** (convert to a per-increment review criterion) | a standing POSTURE, not a finite task |
| #175 LaTeX ↔ Rust name audit | **§5.4** + **W10-4** | ★ it is what makes CLAUDE.md's table writable at all ⇒ do it as part of the doc migration, not as a separate "later" |
| #197 domain-edge kernel cells (opened 2026-11-21) | **W4-1..6** (W4-1/-2/-3 in Phase A, W4-4/-5/-6 in Phase C) | ⚠ its framing ("every current cell sits at an ordinary parameter value") is inaccurate: the edges are ONE-SIDED. ★ **RE-RANKED by Decision 1** — the absolute tier is now load-bearing, so these are required before Phase E, not "as capacity allows" |
| #198 `log(1−κ)` cancelling form (opened 2026-11-21) | **W6.A-13**, and now in **Phase B** under §6 RULE 1 | ⚠ its stated blocker presupposes the κ range is unknown; ✔ the clap default is `args.rs:527 default_value_t = 1.0` ⇒ `U(0,1)` support, κ→1⁻ reachable with no configuration. ⛔ **NOT the same as the `log(1−γ)` microscopic-positivity finding** — different quantity (an indel-move parameter vs the TKF91 γ), different defect, and γ's is SHIPPED (W6.C). ★ It MOVES A FLOAT ⇒ it must land before every `--sample-indel` cell |
| #193 / #196 TKF91 `log γ` | **W6.C — SHIPPED** | ⚠ an earlier draft of this plan carried it as an OPEN W6.A item with an owner re-baseline question. Both the fix and the re-baseline are DONE (zero accept flips) ⇒ **close the tracker items and do not re-raise** |
| #194 `yang_gamma_rates` relative stop | **W6.C — SHIPPED** | `numerics/gamma.rs:90`; the relative-accuracy cargo test is at `:179` |

### 7.5 Items in the inventory that no old label covers

| New item | Why it is new |
|---|---|
| ★ **W9 (the WHOLE workstream)**, incl. **W9-1/-4/-5/-6/-7** (the five `desktop-native-engine-requirements.md` requests), **W9-8** (`ts/ledger/epoch.ts`) / **W9-9** (MCP), **W9-10/-11** (the Playwright determinism gate + the 17 web vitest suites), **W9-12** (`ts/browser.ts`), **W9-13** (the generated wasm `.d.ts`) | the web app's COMPUTE PATH is the TS kernel and R8 addressed only its TESTS. The sub-items: five desktop requests in NO tranche; two kernel-bound consumers named nowhere; **a FIFTH oracle tier absent from R1–R9**; a dead module asserting a false invariant; and ✔ **134** typed exports on disk against **10** hand-written interfaces across 9 files (⇒ **D-H**: adopt the generated `.d.ts` via a build step) |
| **W10-3** (CI tiers) | CI as configured cannot pass |
| **W6.A-4/-7/-8** (`marginal-likelihood` −36 flags + 7 renamed; clap defaults vs spec defaults; widen the surface test) | the COMPLETE-SURFACE test probes `mcmc` ONLY — which is both why W6.A-4/-5/-6 were never seen and why W6.A-8 is the mechanism that would have caught them; and nothing guards ~375 clap scalars against the spec (one live divergence found) |
| **W5-1** (`evolmoves simulate`) · **W5-2** (port the flux state lumping) | W5-1 pays three ways at size S; T4.1's "already shipped" instrument has a TS leg (`_stat_db_engine_reattach.test.ts:31-38`) |
| **W2-5** (`ordered_edges` normative freeze) · **W4-8** (the three no-mpmath invariants) | ⚠ W2-5 is irrecoverable after deletion; W4-8 is free and would have caught #189 |
| **W3.A-8/-9/-10** (the two-step cell shape, the resume-continuity cargo gate, the transitivity note) | the old plan pushed the two-invocation question onto the R9 refuse-list, so the resume CONTINUITY contract over 11 shipped families had no successor at all |
| **W6.A-16** (FSA pair subsampling) | a LIVE native-vs-TS divergence found by the SPEC audit (`spec-s4`), invisible to every gate, with no increment in any tranche |
| **W6.D-1/-2** (the `errorCounts`/`strictMoves` fault channel; the burn-in adaptation residue) · **W11-9** (the n=400 TKF-DP pair peel, ≥68.5% of an n=400 chain) | a readout that disappears silently, an unmeasured residue, and the perf ladder's largest measured hot spot with no row |
| **W10-1b** (re-home `cli-wasm-load`'s no-silent-fallback assertion) · **W10-4b/-4c** (the roadmap F2.8 row; archive the superseded plan + annotate `incremental-subst-clv.md`) | ★ W10-1b's SUBJECT (`ts/wasm/`) SURVIVES Phase 4, so deleting the suite would un-enforce T-17 for every Node entry point; W10-4b/-4c are the doc-hierarchy policy and the ⚑ rule, neither covered by the old plan's doc item |
| **W2-8** (the WGSL/WebGPU tier's oracle) | ★ 18 of 21 `run-*.ts` have a TS-kernel oracle, 13 are wired into `test:webgpu`, and the tier is in NEITHER typecheck NOR jest NOR CI — so §0 declared a survivor that dies with the kernel, invisibly |
| **W8-1b** (DERIVE the options spec from clap) / **W8-9** (the `plugin-registry-index` chain) | the H-F window was undesigned: `toEqual` is symmetric so "flip the direction" is a no-op, the Rust `OptionSpec` reads 6 of 10 keys, and no increment said where the AUTHORED artifact lives |
| **W9-15** (the wasm interface) / **W9-16** (the ledger determinism harness onto wasm) | Decision 2's residue: the Rust functions exist, the INTERFACE does not — and bucket (c)'s determinism harness asserts KERNEL reproducibility, so it must call wasm |
| **W3.B-0** (the TS-side engine case dumper) | without it W3.B-1 is a hand transcription of 122 blocks whose fixtures are constructed in TypeScript, i.e. XL not L |
| **W7-1/-2/-3** (spec→code traceability onto Rust) | promoted from an observation to increments by Decision 1; #175 is now ON this path |
| **D11 / T-20 #14** (the capability LOSS REGISTER) | the deletion was not gated on feature parity at all — no D-condition, no graph edge, no open question |
| **§4.5** (the refusal register) | R9's KNOWN-WRONG entries had no destination |
| **W8-4** (`web/public/registry.json`) / **W8-5** (kernel-provenance) | two generated artifacts outside H-F |
| **§5.4 N2/N3** (notation hazards) | — |
| **the 299 pure-TS kernel/plugin unit suites (~2292 blocks)** ⇒ ★ **W12** | ★ the largest single population in the estate and absent from R1–R9. ★ **ANSWERED (D-B, 2026-11-22): ALL of them get a Rust home** ⇒ this is no longer an open question but **workstream W12** with its own acceptance condition **D13**. W3/W5 cover the differential and statistical assertions; the third category — per-plugin SPEC-FAITHFULNESS unit assertions (reduction identities, reversibility checks, closed-form pins, wiring, refusals) — is W12's bulk, and under Decision 1 (Rust = the executable spec) it is exactly what the executable spec must carry |
| **W5-6** (the 114-suite successor register) / **W12-0** (the 299-suite census) | ★ the two DERIVED registers the 2026-11-22 "all of them" decisions require: a commitment with no register is one nobody can burn down or check, and **D12/D13 are checked against them**. Each needs a census test failing on BOTH a missing and a STALE row (T-6) |

---

## 8. Risks and the known traps

Each line is actionable advice the repo has already paid for once.

**T-1 — THREE tiers of blindness, not two.** DIFFERENTIAL (native vs `npx tsx`) is blind to any defect the
tiers SHARE, because TS reaches the engine over wasm. GOLDEN is blind to a wrong-but-stable answer. ABSOLUTE
(mpmath) is the only one that sees a shared defect, and is blind at every parameter value it does not
freeze. ⇒ **Never claim a defect class is closed on one tier's evidence; name which tier could have seen it.**

**T-2 — freezing a wrong value canonises a bug permanently and invisibly.** A golden has zero statistical
power about correctness. ⇒ **Keep all six mechanical defences**: `gate_at_mint` must name a live green
differential test; the mint re-reads the TS bytes IN RUST and refuses unless they equal the native bytes;
`cross_checks[]` non-empty with `single-oracle` COUNTED every run; Audit only; `--reason`-mandatory regen
with append-only `history[]`; the sha256 tamper gate.

**T-3 — a vacuous gate passes forever.** This repo has been bitten at least four times (BMTR at weight 1;
MutSel × reattachMtm at default weights; `max-branch-length` with a cap that never bound; a `stdout.length > 0`
assertion on a gapless decode). ⇒ **Every cell carries a CONTENT instrument, every instrument is a number
read off a real run, and every one is proven to BITE by perturbation.** On an easy fixture the primary
artifact can be the identity answer while a sidecar still proves the algorithm ran.

**T-4 — "both tiers" undercounts.** There are four: native, wasm, TS-over-wasm, and GPU-f32. ⚠ **A change
under `rust/src/` that TS reaches over wasm cannot be A/B'd by rebuilding the native binary alone** — three
incidents, including a bogus "the patch breaks `--gtr --gamma 4`". ⇒ `npm run build:wasm` in the same change;
check wasm currency BEFORE believing any cross-tier divergence.

**T-5 — a null measurement proves less than it looks.** Three MEASURED blind modes for a `0.00e+0`: a
WINDOW artefact (0 differing rows at 200 iterations, 17 at 400 — shipped twice); a fixture π that cannot
EXPRESS the defect (every backstop generator has a π for which the lossy `√π` round-trip is exact); and
sub-1-ULP-of-the-aggregate in a direct-value compare (~1e-16 in one `logSumExp` term is 100× below 1 ULP of
a logL of ~70). ⇒ **Report "0 at N iterations on fixture F", never "closed".**

**T-6 — hand-maintained lists drift, and a by-name enumeration is one.** All 7 active bugs in the Batch-C
audit were a drifted list or a per-call-site human choice. The superseded plan's own R1 enumeration went
stale by four. ⇒ **DERIVE the list, or add a cargo test that fails on both a MISSING and a STALE entry.**
Applies to: the clap-defaults guard (W6.A-7), the wasm export census (W2-6), the deletion manifest (W10-1).

**T-7 — a gate asserting a limit at a finite argument asserts nothing.** `native-cli-tuning-flags` carried a
`max-branch-length 1.5` PARITY cell whose own comment admitted "the cap may not bind in 60 iters". ⇒ **If a
cell's subject is a threshold, prove the threshold BINDS, or convert the cell to a refusal.**

**T-8 — a refusal message that asserts a parity fact is a Pattern-8 lie waiting to happen.** Four such
messages were found false in one sweep; one is still live (`move_classes.rs:518`, W6.A-14). ⇒ **A deferral
whose message asserts a MEASURED fact must be gated by a test that FAILS when the fact stops holding.**

**T-9 — before mirroring a reference refusal, grep for a gate asserting the native CAN do it.** A
`--checkpoint × --time-tree` refusal was written, found to delete a shipped gated capability, and reverted.

**T-10 — before recording an owner as a blocker, re-measure WITHOUT that owner.** Both refusals Batch B3
lifted were held by defects unrelated to the owner named in the refusal message.

**T-11 — allocation-shaped perf refactors measure neutral here.** Four instances: history-overlay B1
(−0.4% to −3.2%, mostly noise), B2b (p=0.50, reverted after a full bit-identical implementation), the #192
`exp_at` memo (1.029× at A=20, declined), the P0.2 batch `det_log_sum_exp` (1.3–2.3× SLOWER). ⇒ **Pre-register
an abandon criterion and an expect-neutral prior before starting W11-2.**

**T-12 — a relative-error metric with a relative-to-max threshold is NOT a proxy for impact.** #191's
"1 part in 1e6" sat on a `Q_ij == 0` entry whose true value was 1.2e-05, so the error reaching one peel step
was 1.79e-15. ⇒ **Use the ABSOLUTE error, or the error in `P·v`.** Conversely at tiny π the RELATIVE error
is what the peel consumes. Say which one you measured.

**T-13 — compare the TRACE, not just `-o`.** Two separate 1-ULP scoring defects were `-o`-byte-identical for
200+ iterations while 51 and 181 trace rows differed. ⇒ **`--trace --thinning 1` AND `-o`, with the
per-iteration max|Δ| asserted `=== 0`.**

**T-14 — a two-hop or zero-hop gate can be blind by construction.** `native-cli-parity` (71 tests, the
largest) compares the binary to `engine_run_mcmc_native` — both sides the same Rust fn. The whole 11-file
resume family is native-vs-native. ⇒ **State which TWO TIERS a gate compares, in its header.**

**T-15 — broadening a guard's PREDICATE is a behaviour change for EVERY row.** Merging two capability bits
cost a passing gate. ⇒ **Re-measure row by row; never inherit.**

**T-16 — ⛔ do not re-propose the refuted or re-open the measured-dead.** The `√π` symmetrised-basis peel
(refuted twice, with a general obstruction: a per-state rescale commutes with a k-fold product only if
`f ≡ 1`); Padé-on-Q as the blanket formulation (measured 1.25×/2.62×/6.15× slower end-to-end; break-even is
`K* < 1` distinct branch lengths, so it loses at ZERO amortisation); the GPU-resident engine (dead at three
levels incl. a resident-ceiling probe); realign-winner-only (O3d); history-overlay B2b; the
`EVOLMOVES_ENGINE` env switch; "mixing worse than BAli-Phy" (a false alarm with five named traps).

**T-17 — no silent fallbacks, no invisible clamps, no env gating.** `--gpu` is a silent no-op TODAY
(W6.A-3). ⇒ **Warn loudly or refuse by name; prefer a reformulation uniformly accurate through the
degenerate limit over a threshold; `process.env` only at the CLI boundary.**

**T-18 — the dominant deletion risk is deleting an assertion whose successor was assumed, not written.**
⇒ **W10-1's manifest has no empty successor cell, and the gate for every batch is run after that batch, not
at the end.** ⛔ And `ordered_edges` (W2-5) must be frozen BEFORE deletion: its oracle is a JavaScript `Set`
insertion order, and once TS is gone there is nothing to recover the contract from.

**T-19 — the `_stat_` tier refutes, it does not prove.** DB is settled by PROOF. ⇒ **Do not let W5's size
drive a decision to skip the proof obligation, and do not let its absence be read as a DB claim.**

**T-21 — ★ AFTER RETIREMENT, "the tiers agree" IS NO LONGER AVAILABLE AS A VALIDATION.** Owner Decision 1
makes Rust the executable spec, so a numerics change can no longer be validated by cross-tier agreement —
there is no second implementation to agree with. ⇒ **Three instruments replace it, and they are NOT
interchangeable:** (i) **the ABSOLUTE oracle** — the only one that can say the new value is RIGHT, because
its arithmetic is not the engine's; (ii) **the goldens** — they say only that nothing ELSE moved, and a
wrong-but-stable engine mints a wrong-but-stable golden (that tier's own stated limitation); (iii) **the
native⇔wasm bit-identity contract** — a TARGET witness only (same source, two compile targets), so it is
blind to a source-level reassociation by construction (W11-1 says so). ⛔ **Never present (ii) or (iii) as
evidence of correctness**, and when proposing a re-baseline, name which of the three you are relying on.

**T-22 — ★ a change that moves a DRAW STREAM cannot be certified by bit-identity or by a golden, by
construction — only by the STATISTICAL tier.** Cross-tier parity compares draw streams, which differ **by
definition** after such a change; a golden freezes exactly one stream, so it can only report "changed". The
stat tier (DB / flux / SBC) is the one instrument that validates the sampler targets the right distribution
*regardless of which stream it walks*. ⇒ **A stream-moving proposal's real dependency is W5, not TS's
presence**, and its re-baseline must name the stat tier as its authority. ⚠ This generalises past the item
that produced it (O4b, relegated — §3 W11-6): it binds on ANY future reseeding, RNG swap, draw-order change,
or extra/removed draw inside a move.

**T-23 — ★ A REVIEW FAN-OUT MUTATES THE SUBJECT, and a verdict's evidence may describe the reviewer's own
edit.** MEASURED twice in one increment (W1-3): verify agents reproducing a finding changed
`path_roots` to `Vec::new()` and three validator branches to `if false &&`, and restored neither.  Both
were caught only because the diff had been captured BEFORE the fan-out and compared after; a verdict
quoting *"`run_cell` supplies an empty `path_roots`"* was describing an agent's edit, not the code.
⇒ **Capture a baseline diff before any review fan-out, snapshot the tree, read every verdict's evidence
against the BASELINE, and restore wholesale rather than chasing each mutation.**

**T-24 — ★ A FINDING FILED *REFUTED* AND THEN FIXED ANYWAY IS A GATE-SHAPED HOLE.** MEASURED: W1-3's
raw-vs-normalised certification finding was refuted (correctly for the `recorded` half, wrongly for the
byte-certified half), so the fix shipped with NO test — and a completeness critic proved it by reverting
the fix and watching the whole suite stay green.  ⇒ **If you fix something the panel refuted, you have
contradicted the refutation: write the gate, and record why the refutation was wrong.**  The same
increment produced the mirror case: an "unreachable ⇒ not a defect" refutation (three votes) on an
inverted guard that was then fixed and gated anyway — *an unreachable catastrophic case is the one
nobody notices becoming reachable.*

**T-20 — scope reductions, re-baselines and main-body LaTeX amendments are the owner's call.** ⇒ **Do not
resolve one by proceeding.** ★ **STATUS, 2026-11-22: THE REGISTER IS EMPTY. All fifteen rows are DECIDED,
and none needs re-confirmation.** #7 (D-L) was the last ORIGINAL one open — the mechanism the owner first
named would have discharged it as a CAPABILITY LOSS, which the owner's own #14 decision (D-C) forbids, so it
was put back and **CONFIRMED the same day: option (ii), *"Yes, (ii) is correct."*** **#15 was the one row
#9's decision had CREATED, and it is now CLOSED too — by RELEGATION** (the owner took the item off the plan
rather than scheduling or declining it, a third disposition the row had not offered). ⇒ **nothing in this
register is owed before any phase**, and **Phase A no longer waits on an owner answer.** ⚠ **Also
DISCHARGED earlier and not to be re-raised:** the TKF91 `log γ` re-baseline (#193/#196, shipped with zero
accept flips). ⛔ **The rows are KEPT, not deleted, so the reasoning survives** — a decided row still
records what was traded away, and §7.5's "open question" cross-references resolve here.

| # | Question | Decision | Where |
|---|---|---|---|
| ~~1~~ | the web repointing | ★ **DECIDED (2026-11-21)**: *"the web will just import Rust."* The web stays TypeScript; the TS KERNEL goes. Residual question is SCOPE, now **W9-15**'s cut — not direction | §3 W9 |
| ~~2~~ | Which of the 114 `_stat_`/`_ultrastat_` suites must be re-established in Rust, and what is written off? | ★ **DECIDED (D-A, 2026-11-22): ALL OF THEM; nothing written off.** *"I'd say all of them. Rust should generally be faster than TypeScript, and never slower (if it is then something's wrong)."* ⇒ the performance premise is recorded as a TESTABLE CLAIM (a Rust-slower suite is a defect to investigate, not a reason to drop it); 35–46 of the 114 need their TS-side REFERENCE ported too; **D12**; Phase E's gate becomes W5-6's register | §0 D12, §3 W5 |
| ~~3~~ | the executable spec | ★ **DECIDED (2026-11-21)**: Rust becomes the executable spec; LaTeX stays definitive and its amendment rule is unchanged; the mpmath oracle is the third corner ⇒ W4 is load-bearing and W7-1/-2/-3 exist | §5.5 |
| ~~4~~ | Which assertions of the 299 pure-TS kernel/plugin unit suites (~2292 blocks) need a Rust home? | ★ **DECIDED (D-B, 2026-11-22): ALL OF THEM.** *"Again: all of them. I realize it's a mammoth task, but the goal here is Rust-native for everything below the web layer, so let's embrace that."* ⇒ **workstream W12** with a sub-tranching rule; **D13**; the largest single item in the plan | §0 D13, §3 W12 |
| ~~14~~ | ★★ Ship the retirement with NAMED CAPABILITY LOSSES, or FUND W6.B? | ★★ **DECIDED (D-C, 2026-11-22): FUND W6.B. NO CAPABILITY LOSSES.** *"Again, same answer. Yes it's a big task but we need to do it. No capability losses."* ⇒ `--families` (XL, 0% ported) is ON the critical path; the register's PERMANENT NARROWING and DROPPED-BECAUSE columns are EMPTY BY DIRECTIVE (one standing exception: `--sample-dynfield`, a pre-existing directive) | §0 D11, §3 W6.B |
| ~~5~~ | O5: canonicalise and write down the Audit fold order, or accept the narrower instrument? | ★ **DECIDED (D-D, 2026-11-22): land O5 BEFORE deletion** — option (a). *"if 'land O5 before deletion' solves this issue, then just do that."* Option (b) (Phase F + ~460 cells regenerated on engine authority) is REJECTED. Accepted cost: a cross-tier re-baseline (TS + wasm + native + every parity family) ⇒ Phase B's B-6b window, under RULE 1 | §3 W11-1, §6 B-6b |
| ~~6~~ | The 33 ungoverned cargo fixtures: upgrade (L) or declare legacy by name (S)? | ★ **DECIDED (D-E, 2026-11-22): UPGRADE (W3.C-1).** `Derivation` + `Bound{Exact\|Derived}`, no chosen tolerances; W3.C-2 rejected. ⛔ RE-PROVENANCE the existing bytes, do NOT regenerate them | §3 W3.C |
| ~~7~~ | Should `summed-out` declare `ownsSubstitution`? | ★ **DECIDED + CONFIRMED (D-L, owner 2026-11-22): option (ii) — *"Yes, (ii) is correct."*** ⇒ ⛔ **do NOT flip the declaration; FIX THE SCORING** so the composition agrees across tiers and stays available. *How it got here, kept because the trap is the point:* the first instruction was *"if adding ownsSubstitution to the summed-out mode fixes this problem (which it intuitively seems like it should), then do that"*; ✔ **MEASURED, the flip "fixes" it by making BOTH tiers REFUSE `--summed-out-msa --gtr` — i.e. by removing the composition ⇒ a CAPABILITY LOSS that D-C (#14, same day) forbids** — so the conflict was put back to the owner rather than resolved by proceeding, and (ii) was confirmed. CLAUDE.md's Batch-G reading is therefore UPHELD (`ts/ancestral-target.ts` reads `p.sub` at 7 sites, incl. `:184-185` ⇒ a folded generator composes by construction; *"the declaration is correct; the missing guard was native-side"*). ⛔ **(i) is REJECTED — do not re-propose it.** ⚠ The increment is **UNSIZED** until the byte-31 divergence is root-caused (that bisection IS the sizing step); it must still land BEFORE W3.A-2, which now freezes a **PARITY** cell | §3 W6.A-2 |
| ~~8~~ | `decoding.tex`'s governance status is unrecorded | ★ **DECIDED (D-F, 2026-11-22): STANDING EXEMPTION**, like `phylodynamics.tex` and `substitution.tex` — *"decoding.tex can have a standing exemption like phylodynamics.tex and substitution.tex."* ⇒ no per-change proposal, provided it stays in the quarantined file and never touches the main body. ⚠ CLAUDE.md must record it (§9). ⚠ `tkfdp-reversibility-note.tex` is NOT covered — resolve it as "outside the spec build" | §5.1, §3 W7 |
| ~~9~~ | O4b: drop the MT19937 byte-compat RNG, or decline? | ★ **APPROVED IN PRINCIPLE (D-G, 2026-11-22)** — *"yes you can drop the MT19937 RNG once it's no longer needed for TypeScript compliance … it doesn't need to be the exact same one as TypeScript uses once TypeScript is no longer in play."* ⇒ **the permission stands and is not withdrawn.** ⛔ **But the SCHEDULE was then settled separately, and the answer was NEITHER branch this row anticipated: RELEGATED** (row #15) — off the plan, no deadline, because 189 lines + ~2.5 KB of checkpoint state does not pay for a ~460-cell re-baseline. ★ Its named sub-item **IS being done anyway**: a `Snapshot` format version (**W6.D-3**), since `Snapshot` has no version field and the resume path's check order makes any format change mis-diagnose | §3 W11-6, §3 W6.D-3 |
| ~~10~~ | Adopt the generated wasm `.d.ts`? | ★ **DECIDED (D-H, 2026-11-22): ADOPT IT** — *"build step or committed copy, whichever is cleaner."* ⇒ **BUILD STEP**, because ✔ CI ALREADY runs `npm run build:wasm:node` (`ci.yml:66`) BEFORE `npm run typecheck` (`:84`), with wasm-pack installed at `:57-60` — so the generated `.d.ts` is already on disk at typecheck time and the "gitignored `/pkg`" blocker is not one; a committed copy would be a second artifact asserting a fact about a first, i.e. drift re-introduced to escape ten hand-written interfaces. Retires all **10** module-shaped `WasmModule`-class interfaces across **9** `ts/wasm/` files | §3 W9-13/-13b |
| ~~11~~ | Refusal identity: needle-set + exit code, or byte-frozen stderr? | ★ **DECIDED (D-I, 2026-11-22): needle-set + exit code, as designed.** Exit code frozen byte-exact + a declared needle set; full stderr RECORDED-not-compared; `layer-absent: "panicked at"` mandatory | §3 W1-2 |
| ~~12~~ | A=61 ECM at a second `t` — worth ~330 KB? | ⛔ **DECLINED (D-J, 2026-11-22): "not worth 330kb."** ⚠ Keep the measured note: the ONE existing ecm61 cell is the DECLARED-RED one (#191, 425× over bound) ⇒ the decline must not be read as "ECM is covered" | §4.3, §3 W4-6 |
| ~~13~~ | The `io` family: in-process `golden_io.rs` or a `__parse-*` debug trio? | ★ **DECIDED (D-K, 2026-11-22): in-process `golden_io.rs`.** Absorbs `rust-newick-parity`, `rust-decimal-year-parity`, `rust-stockholm-annotations-parity`, `engine-io-parity` (+ the plan's fifth, `engine-simulator-parity`, whose "needs a spawnable surface" blocker the in-process choice removes). The debug trio is rejected | §3 W2-4 |

| ~~15~~ | O4b's **timing**: land it in Phase B's re-baseline window, or never? (Raised by #9's own decision, 2026-11-22) | ★ **CLOSED THE SAME DAY — RELEGATED** (owner): *"we can relegate it to a possible future low-benefit cleanup operation and take it off the plan, perhaps adding a snapshot field into the plan to lay the ground for doing it more safely later."* ⇒ **neither branch; a THIRD disposition the row had not offered.** O4b is in NO phase, is not a decision point, and is not owed before Phase C. ★ **TWO corrections this closure forces, both kept:** (a) the claim that O4b was *"the largest sequencing consequence in the plan"* is **RETRACTED** — that is **W11-1 (O5)**, which D-D moved pre-deletion; (b) the premise that its *"only certifiable window is pre-freeze, shared with O5"* named the **wrong instrument** — a draw-stream change cannot be certified by cross-tier parity or by a golden at all, so its real dependency is **W5 (the stat tier)**, not TS's presence ⇒ **T-22**, and the safe route is recorded at §3 W11-6 | §3 W11-6, §3 W6.D-3, §8 T-22 |

⚠ **Not an owner question, a MEASUREMENT obligation** (so it is not costed onto the decision list):
the `--gtr --invariable --gamma 4` 1-ULP residual in §4.5 must be re-checked against task #184's
recorded close before its cell is minted or refused. Measure; do not inherit either answer.

---

## 9. Doc-sync owed on acceptance of these decisions

⛔ **This plan owns exactly ONE file (`doc/plans/rust-endgame.md`), so every change OUTSIDE it is LISTED
here, never applied from here.** The ⚑ "update these together" rule is what makes this a register and not a
wish-list: a decision recorded in a plan and NOT reflected in the governing documents is precisely the drift
this plan replaces.

### 9.1 Owed NOW — ★ THREE were discharged 2026-11-22; ★ THREE MORE (#3, #5, #5b) on 2026-11-23 with the W1-1/W1-2 increment ⇒ only **#4** remains, and W10-4c carries it

| # | File | Change owed | Status / why now |
|---|---|---|---|
| 0 | **`CLAUDE.md`** — "Current state", + **`doc/plans/rust-port-ts-retirement.md`** header | ★ **THE ENTRY POINT: make this plan findable and the old one unfollowable.** A "Next step — EXECUTE `doc/plans/rust-endgame.md`" pointer at the top of "Current state" (naming the supersession, the *"Rust-native for everything below the web layer"* goal, the no-capability-losses directive, the ⚠ doc/tex-unchanged caveat, and §6/§8 as the start points); and a SUPERSEDED banner on the old plan replacing its `Status: ACTIVE` line | ✔ **DONE.** ⛔ **This was the load-bearing gap**: ✔ MEASURED before the change, `grep -c rust-endgame` returned **0** in CLAUDE.md, **0** in `doc/plans/README.md` and **0** in `rust-port-ts-retirement.md`, while the old plan still opened `**Status: ACTIVE**` — so an agent starting from a clean context would have found two plans, one marked ACTIVE, and followed the wrong one. The banner also names the old plan's drifted claims (1012 vs **1019**; "~45 native-cli gates" vs **73**; "Phase-2 perf is mined out" vs an active perf plan; R1's 48 incomplete by four; R5's eight mis-files; T2.3/T2.6/T2.7 open-but-shipped; the MutSel × reattachMtm self-contradiction) |
| 1 | **`CLAUDE.md`** — the LaTeX-governance section | Record the `decoding.tex` **STANDING EXEMPTION** (D-F) alongside phylodynamics (2026-07-01) and substitution (2026-07-02), same conditions: quarantined file, main body NEVER touched, owner reviews at programme end | ✔ **DONE — verified at HEAD, not assumed.** `grep -c 'EXCEPTIONAL standing exemption' CLAUDE.md` ⇒ **3**, and the new paragraph quotes the grant verbatim and adds the tally *"THREE standing exemptions + ONE amendment waiver + per-change proposal for `main.tex`/`ledger.tex`/`batch-reattach.tex`"*. ⇒ **§5.1 and W7 are now consistent with the governing record** |
| 2 | **`doc/plans/README.md`** | Record the SUPERSEDED status of `rust-port-ts-retirement.md` (⇒ `doc/archive/` at W10-4c) | ✔ **DONE** — a "Named plans worth calling out" section names this plan as the headline programme and the old one as superseded, **and states that the archive `git mv` is deliberately deferred to W10-4c so the move and its reference-repointing land as ONE change.** ★ That is a better disposition than §9's original "owed now", and it supersedes it |
| 3 ✔ **DONE 2026-11-23** | **`doc/plans/decoding-warm-start-and-consensus.md`** | A one-line note that **D-F makes `decoding.tex` proposal-free**, so its spec work is cheaper. ⚠ Measured: that plan still says *"It sits in the main body, so it needs a proposal"* (`:237`) and opens W8 with a four-item main-body proposal (`:323-327`) — **both still CORRECT** (D-F covers the appendix, not the main body), so the note must say which half the exemption frees, not that the proposal is unnecessary | ✔ **DONE 2026-11-23** (it was: **OWED**). It is the ACTIVE plan that benefits most from D-F (cross-referenced from §7.1), and it also inherits **S-S3 / W6.A-16**'s >16-sequence fixture requirement |
| 4 | **`doc/proposals/incremental-subst-clv.md`** | Annotate the DISPROVEN "headline win" framing (O3d, Ian 2026-10-23) | **OWED** (W10-4c carries it; listed because it is outside this file) |
| 5 ✔ **DONE 2026-11-23** | **`doc/plans/roadmap.md` §2**, the F2.8 row only | It reads `~` on the strength of a **TS** implementation while the Rust side is **0%** | ✔ **DONE 2026-11-23** (it was: **OWED, and D-C made it URGENT rather than cosmetic**): F2.8 is now funded and ON the critical path, so a row implying it is nearly done actively misleads anyone planning work. XS. (The full §2 audit stays at W10-4b) |
| **5b** ✔ **DONE 2026-11-23** | ★ **the FOUR sibling plans that still have no pointer here**: `rust-port-optimization-phase.md`, `rust-port.md`, `rust-port-phase1-closeout.md`, `roadmap.md` | A one-line "⇒ sequencing is now governed by `doc/plans/rust-endgame.md` §6" at the top of each | ✔ **DONE 2026-11-23** — all four now carry the pointer (`grep -c rust-endgame` ⇒ **1 in each**), and `rust-port-optimization-phase.md:201`'s O4b sentence carries the RELEGATED + wrong-instrument annotation. It was: **STILL OWED NOW** (✔ MEASURED then: **0 in all four**), but ⚠ **its stated urgency is CORRECTED, downward.** The old rationale was that `rust-port-optimization-phase.md:197` — O4b is *"only legal once TS is the follower (Phase 2+)"* — "grants permission for an uncertifiable re-baseline". With **O4b RELEGATED** (§3 W11-6) nothing is scheduled to act on that sentence, so it is no longer the dangerous direction; and the line is wrong about the INSTRUMENT anyway, since a draw-stream change is certified by the STAT tier, not by TS's presence (**T-22**). ⇒ the pointer is still owed on its own merits (four live plans with no route to the governing order, XS, 4 lines) rather than as a hazard — and the O4b sentence wants a *"RELEGATED, see rust-endgame §3 W11-6"* annotation when the pointer lands |

### 9.2 Owed AT RETIREMENT — ⛔ explicitly NOT NOW

| # | File | Change owed | Why NOT now |
|---|---|---|---|
| 6 | **`CLAUDE.md`** — the "executable spec" rule + the implementation-tier table | Flip the doctrine to **Rust = the executable spec** (Decision 1, §5.5); the tier table's "Definitive correctness reference — TypeScript" row moves | ⛔ **TypeScript IS STILL the executable spec until it is deleted** — flipping now would contradict the mint policy (`gate_at_mint` must name a live green TS-differential test). ✔ **The concurrent CLAUDE.md change already STATES this deferral explicitly** (*"flips to Rust only when the retirement actually LANDS — not now"*), so the posture is recorded and only the flip itself remains ⇒ **W10-4(a)**, Phase E |
| 7 | **`CLAUDE.md`** — the "Cross-Reference: LaTeX Specification to TypeScript" table | Title → **LaTeX ↔ Rust**; all 117 rows re-pointed (✔ **83** cite a `.ts` file, **4** cite Rust) | W7-1 is its PREREQUISITE and W7-3 (#175) is what makes the rows writable ⇒ **W7-2 / W10-4(a)** |
| 8 | **`CLAUDE.md`** — "Current state" landmarks | The counts + tier recipe change at every batch (end state: no tier-1 kernel suites, no `engine-logsub-parity`, no `native-cli-*`). ★ **D-A/D-B/D-C also change what the landmark must SAY** — the stat and unit tiers become Rust tiers rather than disappearing | ⛔ a MOVING TARGET through Phases C–E ⇒ **W10-4(a)**, discharged once at the end. ★ **EXCEPTION — three DE-STALE items are wrong TODAY and may be fixed any time:** the "Remaining P2" line (still lists the dropped item-20 degenerate-peel repair), "66 native-cli suites" (✔ 73) and `KNOWN DEFECT=6` (✔ 3) |
| 9 | **`README.md`** + **`doc/plugin-author-guide.md`** | README documents the TS CLI; every plugin-guide example is a TS closure-term, where post-retirement a plugin is a Rust tag + a registry entry | ⇒ **W10-4(b)/(d)**; the guide additionally depends on the no-closures pattern being the only one left, a Phase-E fact |
| 10 | **agent memory** | Fold the four 2026-11-21/22 decisions into `[[all-rust-engine-public-protocol]]`, `[[phase4-no-ts-privilege-rust-authoritative]]`, `[[rust-port-governing-phase-plan]]`; DELETE stale entries naming TS as the reference tier | ⇒ **W10-4(e)**. ⚠ Memory is machine-local and does NOT travel with the code — which is why these decisions live in this repo file FIRST and in memory second |
| 11 | **CLI `help:` strings** (`ts/options-spec.ts` → its Rust successor) | W8-3 moves their AUTHORSHIP, so CLAUDE.md's rule governing them (user-facing only; no `F2.x`, no `\secref`, no file paths, no "Mode 1 / Mode 2") must be re-stated against the new owner | ⇒ **W10-4(f)**, after W8 |

---

### ⚠ One review finding DECLINED, with the measurement that overturned it

A reviewer reported S-S3's / W6.A-16's TS citations as off by two — "`pair_selection.ts:120` is
`const D = args.targetDegree ?? AUTO_TARGET_DEGREE` and `:121` the `selectPairsErdosRenyi` call". ✔ **MEASURED
(`grep -n 'AUTO_TARGET_DEGREE\|selectPairsErdosRenyi(args.nSeqs, args.rng, D' ts/fsa/pair_selection.ts`):
they are `:118` and `:119`** — exactly as the plan states. `:33` (`AUTO_TARGET_DEGREE = 22`) and `:106`
(`fullThreshold ?? 16`) also verify exactly. **The plan is correct and the citation is unchanged.** Recorded
because S-S3 is this plan's strongest single port-defect finding, so a future reader who has seen the
reviewer's note should not "fix" a correct line number back to a wrong one.
