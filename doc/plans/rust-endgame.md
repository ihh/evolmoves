# EvolMoves: the Rust endgame

**Status: ACTIVE (opened 2026-11-21). SUPERSEDES `doc/plans/rust-port-ts-retirement.md`** — that plan's
tranches, its R1–R9 enumeration and its risk register are all carried forward here (§7 maps every label),
but its counts, several of its statuses and three of its stated mechanisms have drifted and are corrected
rather than inherited. This document is the authoritative map from HEAD `4dc8533c` to the all-Rust version.
**DONE = the TypeScript MCMC kernel and the TypeScript CLI are deleted from the repo, every correctness
claim they used to witness is witnessed by a Rust-hosted instrument instead, and the web UI (which stays
TypeScript by directive) runs against the wasm engine.**

---

## 0. What "done" means

Acceptance conditions. Each is checkable by a command, not by reading prose.

| # | Condition | How it is checked |
|---|---|---|
| D1 | The TS kernel is gone: `ts/mcmc.ts`, `ts/mcmc-runner.ts`, `ts/tkf.ts`, `ts/smide.ts`, `ts/felsenstein*.ts`, `ts/hmm.ts`, `ts/history.ts`, `ts/msa.ts`, `ts/submat.ts`, `ts/priors.ts`, `ts/substmodels/`, `ts/cluster/`, `ts/timetree/`, `ts/phylogeo/`, `ts/moves/`, `ts/fsa/`, `ts/ancestral*.ts`, `ts/simulator.ts` do not exist | `test ! -e ts/mcmc.ts` etc.; a `grep -rl "from '.*mcmc-runner'" ts/ web/` returns nothing |
| D2 | The TS CLI is gone: `ts/cli/`, `ts/run-analysis.ts`, `ts/replica-mcmc.ts`, `ts/multichain-mcmc.ts`, `ts/multifamily-*.ts`, `ts/*-worker*.ts` do not exist | same shape |
| D3 | `npm test` runs **no kernel or CLI correctness test**. What remains in jest is: the ledger/infra suites, and whatever TS survives in §0's "does not change" list | ⚠ **the command is `ls ts/__tests__/*.test.ts \| wc -l`** (⇒ **547**); the bare `ls ts/__tests__/ \| wc -l` returns **551** because it counts `__data__`, `__snapshots__` and `STAT_TESTS.md`. Also: no file imports a deleted module. ⛔ **state the COMMAND, never a quoted number** — every count in this plan is a `grep`/`ls` away and a quoted one drifts (T-6 applied to this document) |
| D4 | Every former TS-oracle assertion has a named Rust-hosted successor, or a written "dropped, because …" | §7 mapping table has no empty cell; the `golden verify` + cargo tiers are green |
| D5 | `cargo test --release --features cli` is the primary correctness gate and it passes | one command |
| D6 | `evolmoves golden verify` passes, with `single-oracle` count **0** for the **`kernel` family only** | ⚠ **SCOPED, deliberately.** For `mcmc`/`cli`/`engine` the oracle being deleted IS TypeScript, so after retirement they have no independent oracle BY CONSTRUCTION and an unscoped D6 is either unachievable or satisfiable tautologically — R-A re-entering through the acceptance condition designed to stop it. ⛔ **native==wasm (W2-2) is a TARGET witness, not an INDEPENDENCE witness**: same Rust source, two compile targets, so it cannot say the frozen VALUE is right (the plan says so itself in W11-1). The honest condition for those three families is: *every cell carries a TS-certified `gate_at_mint` recorded BEFORE deletion, plus a native==wasm target cross-check counted separately.* ⇒ `cross_checks[]` entries gain a `witness_kind: "independent" \| "target"` so the count cannot be read as independence |
| D7 | The wasm tier has an oracle that is not TypeScript (W2) and it is in CI | a CI job name |
| D8 | The web UI builds and runs with **no `ts/` KERNEL import**: `web/src` imports only generated descriptor data + the wasm engine + the named app-layer survivors | `grep -rhoE "from '(\.\./)+ts/" web/src` returns only modules in W9's **bucket (b)** or **bucket (c)** table. ⚠ **D8 is UNSATISFIABLE against the old "§0 exemption list" reading** — measured, `web/src` value-imports **45** `ts/` modules of which only **10** are on that list (§1.4) |
| D9 | CI actually runs the three heavy tiers and can pass | §9 W10-3: the current `ci.yml` cannot (evidence below) |
| D10 | `doc/tex/` has no section contradicted by live code, and the "what is the executable spec" question (§5) is answered in writing | §5's checklist — ★ **ANSWERED by owner decision, 2026-11-21: Rust becomes the executable spec** (§5.5) |
| **D11** | ★ **Every capability reachable from the TS CLI at HEAD is either reachable natively, or carries a written, owner-approved entry in the LOSS REGISTER** (W10-5's three-disposition register, §3 W6.B) | the register has no unclassified refusal: `commands/mcmc.rs`'s ~45 by-name refusals each map to PORT / PERMANENT NARROWING / DROPPED-BECAUSE. ⛔ **Without D11 the plan permits deleting the TS CLI while `--families`/`--family-workers`/`--shared-tree` (XL, 0% ported), `--auto`/`--chains`/`--asdsf` (L, 0%), `--rung-concurrency>1`, `--adapt-ladder`, `--s-coup`/`--ladder-coup`, 9 resume models, 6 replica models, `--bmtr-defer-pendant`, a finite `--forward-memory-budget`, `--weight-cat-topology`, `--subst-model` and `--nn-log-trajectories` are refused by name** — i.e. the retirement silently NARROWS the product, which is the one thing CLAUDE.md's faithful-port directive forbids. This is the largest owner decision in the plan (T-20 #14) and it dwarfs several that were already on the list |

**What explicitly does NOT change.**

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
| `_stat_` / `_ultrastat_` | ≈ 106 + 8 files / ~165 blocks | 30+ min | `npm run test:stat` | ✔ 59 of 114 import `../mcmc` or `../mcmc-runner` directly |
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
| pure TS (subject IS TS code) | ~426 | ~2635 | of these, **299 kernel/plugin unit suites / ~2292 blocks** die with the kernel and are absent from the old plan's R-enumeration |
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

★ **"The web UI stays TS" and "retire the TS kernel" WERE in direct tension; the tension is now RESOLVED
IN DIRECTION by owner decision (2026-11-21): "the web will just import Rust."** The web app stays
TypeScript — it is React/TSX and that was never in question — but it must stop importing the TS **kernel**.
The old plan's R8 disposes of this in one sentence ("the web UI stays TS by directive, so its suites stay"),
which addresses the TESTS and not the RUNTIME. What remains is SCOPE, not direction (§3 W9).

★ **The decisive measurement, and it reconciles the two figures that looked contradictory.** `web/src`
imports **50 distinct `ts/` modules**, of which **45 are VALUE imports** and 5 are type-only (`ledger/block`,
`mcmc-runner`, `options-spec`, `priors`, `tkf` — erased at build, free). The **92 eager files / 41,181 LOC**
figure is the TRANSITIVE closure of ONE entry point (`sampler.worker.ts`); the 45 is the DIRECT distinct
module set across all of `web/src`. Both are right and they measure different things.
⚠ **An earlier relay said "38 value imports"; MEASURED it is 45** — re-derive with:
```
grep -rnE "from '(\.\./)+ts/" web/src --include=*.ts --include=*.tsx   # classify: drop `import type`
```
★ **The decisive single line is `web/src/sampler.worker.ts:17`** — `import { buildAnalysisConfig } from
'../../ts/run-analysis'`, the TS ORCHESTRATION ROOT, which pulls `ts/tkf` (`tkf92ParamsFromState`),
`ts/mcmc` (`makeTKFLogLikelihood`) and `ts/mcmc-runner`; `:35` adds `runEpoch` from `ts/ledger/epoch` →
`runMCMC`. ⇒ **the web runs the TS kernel today**, with wasm merely accelerating inner loops.

⚠ **MATERIAL CORRECTION to D8's old "returns only survivors from the §0 exemption list" check.** Of the 45
value-imported modules: **12** are on the D1/D2 DELETE lists (`run-analysis`, `history`, `msa`, `submat`,
`ancestral`, `substmodels/codon`, `moves/move-registry`, `moves/move-descriptor`, `fsa/bionj`,
`fsa/bionj-history`, `fsa/distance`, `fsa/fitch`), **10** are on §0's exemption list (the 8 `ts/ledger/*`
+ `plugin-registry` + `plugin-registry-index`), and **23 are on NEITHER** — so D8 failed today for 23
modules with no stated disposition. W9's three-bucket table is that disposition.

### 1.5 CI

⚠ **CI as configured cannot pass.** `.github/workflows/ci.yml`'s final step is bare `npm test` with
`timeout-minutes: 60`. `grep -n 'testPathIgnorePatterns\|engine-logsub\|native-cli\|runInBand' .github/workflows/ci.yml`
returns **nothing**, and `jest.config.mjs`'s `testPathIgnorePatterns` excludes only `/_stat_`, `/_ultrastat_`,
`/.claude/`, `/__test_helpers__/`, `/ts/webgpu/`, `/web/` and the four env-dependent files — **not** the
~95-min `engine-logsub-parity` tier nor the ~37-min `native-cli-` tier, both of which CLAUDE.md records as
timing out under full jest parallelism anyway. This is a structural read of the config against measured
suite times; I did not observe a red build (the workflow does not fire on this branch's pushes), so treat
the *consequence* as UNVERIFIED and the *configuration facts* as measured.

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
  W11["W11 PERF<br/>the parallel tail<br/>(incl. O5)"]

  W6N["W6.A-numerics<br/>(-9, -13)"]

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
  W6N --> W3
  W7 -.-> W10
  W11 -.-> W10
```

**Legend.** Solid arrow = hard blocker (the target cannot be completed without the source). Dotted = should
land before the deletion but does not gate it mechanically. **W7, W8, W9 and W11 are mutually
parallel.** W1 is the single highest-leverage unblocker: without it a refusal cell is literally unrunnable
and the refusal halves of **51 of 73** `native-cli-*` suites have no freeze shape.

⚠ **FOUR EDGES WERE CORRECTED because the graph disagreed with the prose — and a graph that disagrees with
the prose is worse than no graph.** **`W4 → W3` is now DOTTED** (W4's header says "Why it UNBLOCKS" and gives
a TRUSTWORTHINESS argument, W3.B calls the two "the SAME work item", Phase C says "interleaved" — and
interleaved is not blocking; the old solid edge would have required all ~25 new kernel cells, incl. the
L-sized W4-7, to precede the FIRST freeze, which Phase C explicitly does not do). **`W1 → W5` is now DOTTED**
(no W5 increment states any W1 dependency). **`W6 → W3` is REPLACED by `W6.A-numerics → W3` (solid) plus the
per-cell RULE** stated once in §6 and per-item in W6.A — the blanket edge was contradicted by §6 putting W6 in
Phase D "in parallel with C". **`W6 → W10` is NEW and SOLID**, carrying D11.

Critical path: **W1 → W2 → W3 → W10**, with **W4 interleaved** and **W5, W6, W8, W9 as parallel hard
blockers of W10**. ⚠ **W9's scope decision (T-20 #1) is the LONGEST-LEAD item ON that path** — see W9.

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

| # | Increment | Size | Gate | Done when |
|---|---|---|---|---|
| W1-1 | **stderr / stdout / exit-code layer** (old H3), **in BOTH drivers plus a declared provenance rule for the refusal family**. (a) `RunOutput` gains `stdout`/`stderr`/`exit_code` — free from the existing `Command::output()`, which already has `out.stderr` and `out.status.code()` and discards them; `run_cell` stops requiring success (`golden.rs:922`); `CellSpec` gains `expect_exit: Option<i32>`; check order `exit-code` → `stderr.txt` → `stdout.txt`. (b) ⚠ **`scripts/golden/mint.ts` dies on a non-zero exit on BOTH legs too** (`:265` native, `:273` TS), so minting a refusal cell is blocked in the TS driver as well — the old sizing named only `golden.rs`. (c) ⛔ **the mint CERTIFICATION gate REFUSES these layers until its policy is extended**: `NATIVE_ONLY_LAYERS` is exactly `["trajectory-digest", "move-stats.tsv"]` (`golden.rs:965`), and `:1395`/`:1413` refuse any layer not in that list which has no TS reference bytes, while `:1509` stamps `certified_by = "ts-cli"` only for such layers. ⛔ **And the rule they would have to satisfy — "TS bytes must EQUAL the native bytes" — is IMPOSSIBLE for stderr**: the repo's own practice is **195** `stderr…toContain` needles vs **5** `toBe`, precisely because the two tiers' messages differ. ⇒ **the refusal family gets its OWN provenance rule**: `exit-code` is TS-certified by equality of the CODE; `stderr.txt` is declared native-only / `recorded`, with the TS-message needle recorded SEPARATELY and COUNTED, never claimed as TS-byte-certified. Without (c) the family silently falls back to exactly the uncertified stamp T4.ABS closed | **M** (not S+S) | cargo: a refusal cell runs and FAILS on a changed exit code; a perturbed needle fails; a mint that claims `ts-cli` for `stderr.txt` is REFUSED | the 33 committed cells' `input_digest` are byte-unmoved (see ⛔ below) |
| W1-2 | **refusal identity** (the brittleness answer). A refusal cell freezes `exit-code` byte-exact plus a **declared needle set** via the existing `ContentCheck` predicates (`layer-min-occurrences` positive, `layer-absent` negative); the full stderr is stored as a RECORDED-not-compared artifact. `CellSpec.layer_policy: BTreeMap<String,String>` (`frozen` default / `recorded`); `load_cell` REFUSES a `recorded` layer with no content check, since it would assert nothing. A `recorded` layer that differs prints a counted informational line, never a verdict | S | a message copy-edit does NOT turn the tier red; a message DELETION does | `not.toContain('panicked at')` is MANDATORY on every refusal cell |
| W1-3 | **path normalisation** (old H4) by TOKEN-REVERSE SUBSTITUTION: before freezing or comparing a text layer, replace every rendered absolute path with the token that produced it, DERIVED from the render map. Declared per layer (`normalize: ["paths"]`) so a raw-byte layer says so | S | a cell frozen in one work dir verifies in another | `import` stdout and the error-stderr layers become freezable |
| W1-4 | **`{{outdir}}`** — an empty per-run DIRECTORY sink (`import -o` is a dir, not a file or a prefix) | XS | `import-sidecars` cell mints | — |
| W1-5 | **`import` provenance AT SOURCE** (old H5). `import`'s `manifest.json` carries a wall-clock `"timestamp"` and the absolute out-dir **twice**. ⛔ The fix is to make the GENERATOR deterministic, copying the shape `__build-manifest` already has (the three fields PINNED IN ITS INPUT CONFIG). ⛔ NOT a `volatile_fields` redaction list — that would be a fresh hand-maintained-list drift redacting the output of the thing under test | S | two runs 60 s apart are byte-identical | `import-manifest` becomes mintable |
| W1-6 | **the TS reference shim** (old H8-shim). `__build-manifest` and `__parse-options` have NO TS subcommand — their oracle is an in-process library call (`buildRunManifest`, `parseOptions`) — so minting them needs a small TS shim writing the oracle bytes for `--ts-layer` | XS | those two cells mint with a TS-certified provenance | ⚠ W8 makes this shim obsolete; if W8 lands first, skip W1-6 |
| W1-7 | **the regen guardrail** (old R-B's named-but-unimplemented control). A CI check that a PR regenerating more than *k* cells without a `GOLDEN-REBASELINE:` commit line fails | XS | the check fires on a synthetic 10-cell regen | — |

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
step — but verification happens. What is genuinely unguarded is **re-baselining** (W1-7).

**Open question for the owner ⇒ T-20 #11** (byte-freeze stderr, or needle-set + exit code?). The argument for
the latter: a refusal-message copy-edit is a frequent legitimate change across ~330 `die()` sites, and a byte
freeze reports it as ENGINE CHANGED — the wrong word — whose natural response is a regen, i.e. R-B re-entering
through the most-edited surface in the binary. ✔ The repo's live practice agrees: **195** `stderr…toContain`
vs **5** `toBe(`.

---

### W2 — WASM-ORACLE: the R3 replacement (H-A)

**Goal.** The wasm tier retains an oracle after the TS kernel is deleted.

**Why it blocks.** ✔ **14 suites / 305 blocks** (plus 5 `_diag_*` probes / 7 blocks) compare a TS library
function against a wasm export. Delete TS and **the wasm tier has no oracle at all**. Every other R-item has
a stated successor; this one has none. ⚠ **ONE number, by name** — the membership is the 14-row table below,
paired with the W2-6b census so it cannot go stale; "16" was an arithmetic slip and must not be re-inherited.

★ **Framing decision this workstream rests on: the wasm tier needs to lose its ORACLE, not its HOST.**
`web/src/sampler.worker.ts` loads the wasm and `web/` has 17 vitest suites, and the web UI stays TypeScript
BY DIRECTIVE — so Node plus a JS wasm loader survive Phase 4 by construction. "Retire TS" means retire the
TS KERNEL and the TS CLI. A Node-hosted wasm harness whose oracle is a frozen Rust-side value is TS-free in
substance.

⛔ **REJECT wholesale wasm goldens** (a wasm golden freezes the same possibly-wrong value as the native one
and adds a second artifact to regen) **and REJECT a `wasmtime` dev-dependency.** ⚠ The old plan's stated
reason for the latter (`BuildInfo.float_deps` is asserted at exactly 4) is **WRONG**: `float_deps` is a
hardcoded four-NAME list in `rust/build.rs:76` (`["libm","wide","nalgebra","serde_json"]`) whose versions are
looked up in `Cargo.lock`, so a dev-dep leaves it at 4 and `build_info.rs:176`'s `assert_eq!(…, 4)` green.
The real reason is stronger: wasm-bindgen exports take and return **JS values** (`wasm_api.rs:318` returns
`Option<DenseReversibleExpWasm>`, a JS class handle), so a raw Rust host would reimplement the bindgen ABI
and would then be testing a DIFFERENT artifact than the one shipped.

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
| W2-1 | **`evolmoves mcmc --dump-engine-config <file>`** — write the RESOLVED engine question (history, `q_row_major`, `pi`, config) as JSON, i.e. exactly the four arguments `engine_run_mcmc_native` takes. Needs `Serialize` on `NativeRunConfig` (`run.rs:192-194` derives only `Deserialize, Default, Clone`; ✔ **68** fields) + its **✔ 21 `*Wire` sub-structs** — NOT ~12: `submodels/config.rs` **14**, `mixdom.rs` **3**, `timetree/state.rs` **3**, `submodels/tkfdp.rs` **1**. ⚠ **And one structural wrinkle: `NativeRunConfig` carries FIVE nested JSON STRING channels** — `adapt_json` (`run.rs:284`), `tkfdp_json` (`:377`), `trait_json`, `mode2_json` and the `format!`-ASSEMBLED `x5_json` — so a dumped config is JSON-inside-JSON-strings | M | cargo round-trip `from_str(to_string(x)) == x` field-for-field, **comparing the five embedded strings BYTE-WISE**, + byte-stability across two invocations of the same argv (`serde_json` `preserve_order` is already on per `BuildInfo`, so map order is stable) | ★ The no-closures HARD RULE is what makes this possible: a config of readable fields is dumpable, a config of stored closures is not. ★ **SYNERGY: W11-5 (O4a) deletes the five string channels and makes this dump clean ⇒ W2-1 is a reason to pull W11-5 FORWARD out of the perf tail, not leave it there** |
| W2-2 | ★ **the wasm-tier gate as ONE number per golden cell.** A Node harness (`scripts/wasm-tier/verify.mjs`, ~150 lines, importing no `ts/` kernel module) reads `rust/tests/golden/INDEX.json` and for every `mcmc`-family cell: runs the native binary with `--reproducible --dump-engine-config`, feeds those exact bytes to `engine_run_mcmc_native_trajectory_hash` (already exists, `wasm_api.rs:1746`), asserts the digest EQUALS the cell's frozen trajectory-digest layer | M | (a) FAILS on a one-field-perturbed config; (b) FAILS on a stale `rust/pkg` — ⚠ **THE STALENESS GATE NEEDS A SUB-STEP, because the artifact it would compare against is GITIGNORED.** ✔ `npm run provenance` DOES exist (`node scripts/emit-kernel-provenance.mjs`, run by `build:wasm` after both `wasm-pack` targets) but it writes `ts/ledger/kernel-provenance.generated.ts`, which `.gitignore:38` EXCLUDES — and `rust/.gitignore` excludes `/pkg` and `/pkg-web`. So **there is no committed wasm provenance record today** ⇒ *W2-2 sub-step: commit one* (a small JSON holding the two wasm sha256s + the git commit, written by the same script). T-4 (a native-only rebuild leaves the wasm leg on old code — three incidents) is why this cannot be left to inference: it is the single most load-bearing assertion in W2; (c) asserts >0 cells ran, so an empty filter is a failure not a pass | asserts native == wasm over the WHOLE engine — every move, every kernel, the whole accept stream — in one comparison, against a value the golden tier has already provenanced |
| W2-3 | **7 new kernel probes** for the suites whose TS half is a genuine SECOND IMPLEMENTATION of a number: `expm-pade`, `holmes-rubin-estep`, `pair-column`, `felsenstein-updown`, `smide-forward`, `gap-prob`, `tkf92-triad`. Each = a new fn in `golden_probes.rs`'s `probe_impl` registry + a `PROBE_KINDS` entry + an mpmath generator section | L | the family's existing structural non-vacuity (`Bound::Derived{formula}` must be in `bound_allowed`; non-empty `cross_checks` with ≥1 at full precision; `kernel_fixtures_contain_no_chosen_tolerance`) | see W4 — this is shared work |
| W2-4 | **a new `io` golden family** for the 5 text-in/text-out suites with no numeric oracle question: `rust-newick-parity`, `rust-decimal-year-parity`, `rust-stockholm-annotations-parity`, `engine-io-parity`, `engine-simulator-parity`. Driven IN-PROCESS by `rust/tests/golden_io.rs` (no spawn, no path normalisation, reusing `golden_probes.rs`'s shape) | M | `require.content`: for newick, `layer-min-occurrences` on an internal-node label + `layer-absent` on `NaN`; for the simulator, `layer-min-lines >= leaf count` AND `layer-min-occurrences` of a gap character (a gapless simulated history is the degenerate answer) | ⚠ four of the five have NO native CLI surface — the exports are wasm-only. In-process avoids inventing one |
| W2-5 | **`ordered_edges` normative-contract freeze** — the hardest R3 cell. `native-cli-ordered-edges.test.ts:31`'s oracle is `[...parseNewick(nwk).tree]`, a **JavaScript `Set` insertion order** — a language artifact, not an algorithm. After TS deletion there is nothing to compare against | S | the frozen order + a cargo test that `ordered_edges` reproduces it | ⚠ **MUST be done BEFORE TS is deleted** or the contract is unrecoverable. It is load-bearing: `SimulateHistory`'s BFS rng order depends on it |
| W2-6 | **wasm export census** — a cargo test asserting every NUMERIC `wasm_bindgen` export is named in either the harness coverage list or an in-source allow-list with a written reason. ⚠ **"167 `pub fn`" is NOT REPRODUCIBLE and must be replaced by a NAMED population + its grep**, because the census's assertion IS the hand-maintained-list defence and it has to be derivable. ✔ Measured in `rust/src/wasm_api.rs`: **181** `pub fn` (any), **134** `^pub fn` (top-level free functions), **159** `#[wasm_bindgen` attributes, **79** `^pub fn engine_`; and `rust/pkg/evolmoves.d.ts` carries **134** `export function` — which is why 134 and "167" were conflated. ⇒ **the census asserts over the 134 top-level `pub fn`** (the set that becomes a `.d.ts` export), with the 79 `engine_*` as its named subset | S | add a fake export ⇒ census fails; remove a real one ⇒ the STALE allowance fails | the hand-maintained-list-drift defence applied to the harness's own coverage claim (precedents: `the_cli_mirror_covers_every_capability_assert`, `every_golden_family_has_a_cargo_gate_file`) |
| W2-6b | **the R3 successor census** — a cargo test asserting that every suite matching the R3 predicate (imports BOTH a `ts/wasm/*` shim or an `engine_*` export AND a `ts/` kernel module) is named in the 14-row table above with a successor, failing on a MISSING row AND on a STALE one | S | add a fake wasm-parity suite ⇒ census fails; delete a real one ⇒ the stale row fails | ★ T-6 applied to this plan's OWN enumeration — the mechanism by which the old R1 went stale by four |
| W2-7 | **split the TWO-HOP TRIO: `native-cli-{parity, move-weights, trajectory-hash}`** — each gets a FROZEN `mcmc`/`cli` cell (the config-construction question) **and** a rehome (the cross-target question, discharged by W2-2) | L | per-row mapping recorded per suite; the frozen half mints BEFORE the rehome half lands | ⚠ see ⛔ below. `parity` is 71 tests and ~20 TS config modules; `move-weights` 2; `trajectory-hash` 5 |
| **W2-8** | ★ **the WGSL / WebGPU tier's ORACLE — a named sibling of H-A, absent from every prior plan.** ✔ **18 of 21 `ts/webgpu/scripts/run-*.ts` import the TS kernel as their oracle** (`run-bmtr-batched-weights-parity.ts:18-26` → `../../mcmc`, `../../reattach-marginal`, `../../mcmc-runner`, `../../history`, `../../submat`, `../../tkf`; `run-smide-parity.ts:23` → `../../smide`; `run-fsa-viterbi-parity.ts:15-16` → `../../fsa/*`), **13** are wired into `npm run test:webgpu`, plus `test:replica-parallel` / `test:linspace-proposal` / `profile:forward`. Delete the kernel and **the WGSL shaders lose their only per-kernel parity oracle**. ⛔ W5-4 (a statistical flux re-proof on the native wgpu lane) is a REFUTING instrument on a DIFFERENT host, not a replacement. Shape: the same as W2-2 — re-point each script's oracle at a FROZEN Rust-side value, and since WGSL is **f32** the bound must be **DERIVED, not chosen** (the `Bound::Derived{formula}` discipline, which is what makes the existing hardcoded `1e-3` tolerances suspect) | **L** | per-script: the oracle import set contains no `ts/` kernel module; a perturbed frozen value fails; the derived f32 bound is a `bound_allowed` tag with its argument in words | ⛔ **AND `ts/webgpu` must be an EXPLICIT item in W10-2's per-batch gate** — it is in neither typecheck (`tsconfig.typecheck.json:40`) nor jest (`jest.config.mjs:47`) nor CI, so its breakage is invisible to every gate the deletion walk currently runs |

⛔ **W2-7 MUST NOT be converted before its golden cells are minted.** ⚠ **CORRECTION to R5:** R5 says of its
21 suites "Their ORACLE is Rust; only the HOST is jest." That is **false for all three two-hop suites**
(measured: each imports TS config-construction modules — see §1.2's trio note), most starkly for
`native-cli-parity`: it
imports ~20 TS modules to CONSTRUCT the engine config — `parseTreeAndMSA`, `mixtureParamsFromRateMatrix`,
`gtrParamsFromRateMatrix`, `loadMixDomD3f1`, `betaLadder`, `defaultOmegaGrid`, `nucFreqsFromCodonEqm`,
`foregroundBranchSet`, `parsePartition`, `resolveClades`, `buildClusterContext`, `blockyRateMatrixFromJSON`
and more — i.e. it re-derives in TypeScript what `commands/mcmc.rs` derives in Rust. It answers TWO
questions and they split cleanly: (1) *does the native build the right config?* → a frozen `mcmc` cell at
those argv, TS-certified while TS still exists; (2) *does the engine agree across targets?* → W2-2. A plain
"port the driver to cargo" would **silently drop (1)** for every argv combination this suite covers and no
other does.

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

**Open question for the owner ⇒ T-20 #13**: W2-4 needs `engine-simulator-parity` to have a spawnable or
in-process surface (W5-1 adds `evolmoves simulate` anyway) — in-process `golden_io.rs` (recommended), or a
`__parse-{newick,date,stockholm-annotations}` debug trio on the `__parse-options` precedent?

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

| # | Increment | Size | Done when |
|---|---|---|---|
| W3.C-1 | Bring `rust/tests/fixtures/*.json` (33) under `Derivation` + `Bound{Exact\|Derived}`, fold into `INDEX.json`, replace `ATOL=1e-9`/`1e-12` with hex-exact or a DERIVED bound; also `rust/src/testdata/i5_{sequence,iupac}_fixture.json` and `rust/tests/data/o3c-prefill/{config,history,pi,q}.json`. ⛔ **The upgrade RE-PROVENANCES THE EXISTING BYTES — it does NOT re-generate them.** Record the TS generator's sha retroactively (`ts/experiments/rust-port/gen-{,fsa-}fixtures.ts`) or declare it unrecoverable; re-generating a frozen value from the engine it certifies is exactly what the `EngineInaccurate` / `FIXTURE STALE` discipline forbids (§4, T-2). ⇒ **W5-1's `evolmoves simulate` is the provenanced generator for NEW fixtures ONLY** | L | no chosen tolerance survives; every cell has a generator sha; the 33 artifact bodies are BYTE-UNCHANGED by the upgrade |
| W3.C-2 | Or: **declare them legacy BY NAME** with a written reason, in one place, and gate that the list cannot grow | S | — |

**Open question for the owner ⇒ T-20 #6**: W3.C-1 (upgrade, ~L) vs W3.C-2 (declare legacy, ~S). These are the
cells most at risk of R-A — a TS dump with no recorded gate, no recorded toolchain, a chosen tolerance.
Upgrading is the right answer and the expensive one.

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

**Coverage today:** 24 cells over 5 probes — `reversible-expm` 12, `reversible-log-expm` 1, `rate-matrix` 3,
`gamma-rates` 6, `tkf91-joint-log` 2.

⚠ **CORRECTION to task #197's framing.** It says "every current cell sits at an ordinary parameter value".
In fact `t=1e-9`, `π_min=3.3e-61` and `α=0.05` are genuine edges. The accurate statement is that **the edges
are ONE-SIDED**.

| # | Increment | Size | Gap it closes | Done when |
|---|---|---|---|---|
| W4-1 | ★ **an expm cell at `t ≈ 1e-17` on LG08** | XS | nothing below `t=1e-9` exists, although #190 MEASURED the pre-fix eigensolve **2.1e+05** relative error at `t=1e-17` on LG08 | the regime that motivated the shipped identity-explicit `expm1` fix finally has a cell |
| W4-2 | **expm cells at `t > 1`** | XS | every one of the 13 expm/log-expm cells is `t ≤ 1` (`t ∈ {1e-9, 1e-5, 0.3, 1.0, 0.37}`) — long branches are wholly unprobed | — |
| W4-3 | **`rate-matrix` `gtr` + `zero` generators** | XS | the probe that BISECTS the expm pipeline exists only for lg08/ecm61/cat189 — it is missing its two simplest, exactly-known generators. A `zero` cell is `Exact` with no tolerance at all | cheapest gap in the programme |
| W4-4 | **`gamma-rates` at k ∈ {2,3,8,16} and α > 2** | XS | only k ∈ {1,4} and α ≤ 2; α is sampled by a log-RW `alphaSlide` ⇒ unbounded above | ★ **a REGRESSION-GUARD cell for a SHIPPED fix** (#194's relative stop condition, `numerics/gamma.rs:90`), not a live defect — which is a STRONGER reason for the cell than "close a defect", because the fix currently has one cargo test (`:179`) and no absolute cell at a NEW α |
| W4-5 | **`tkf91-joint-log` at more rate pairs, incl. the `λt > 709` edge** | S | frozen at ONE pair (λ=0.01, μ=0.011) × t ∈ {0.35, 1.0}; **#196** found `log γ = +∞` at `λt > 709` in BOTH tiers | ★ same: **#193/#196 are SHIPPED** (`kernels/tkf92.rs:112`, `:209-214`, pinned at `:471`), so this cell ADDS absolute coverage at the overflow edge the rewrite introduced-and-fixed. ⛔ Do not re-read it as re-opening the defect |
| W4-6 | **A=61 ECM at a second `t`** | S | frozen at ONE `t` (0.3) and **that cell is the declared-red one** (#191, 425× over bound). Named-and-declined on size (~330 KB/cell) | **OPEN QUESTION (owner):** worth 330 KB? |
| W4-7 | **the 7 new probes** (= W2-3): `expm-pade`, `holmes-rubin-estep`, `pair-column`, `felsenstein-updown`, `smide-forward`, `gap-prob`, `tkf92-triad` | L | ★ whole kernel surfaces have NO absolute probe: the Felsenstein column peel, SMIDE Forward, Triad Forward, `logGapProb`/2F1, the Holmes-Rubin E-step, the RK4 tree-prior ODEs, Padé expm, block-Gibbs, MEA, `det_log_sum_exp` | sub-batch by probe |
| W4-8 | ★ **three nearly-free INVARIANTS the existing `check_invariant` registry can carry with NO mpmath** | S | `updown`: inside × outside = the column probability at every node. The H-R expected-count matrix has row/column conservation identities. `pair-column` reduces to the single-sequence column probability when one sequence is empty | **land these FIRST** — they would have caught the #189 class |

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

⚠ **CORRECTION: T4.1's one "already shipped" instrument is TS-kernel-hosted.** The old plan calls the
`--sample-histories` flux re-proof "the O0d-3 shape, already shipped" (`:604`) as if TS-independent. It is
not: `ts/__tests__/_stat_db_engine_reattach.test.ts:31-38` imports `../sequence`, `../history` (`History`,
`BuildMSA`, `parseStockholm`), `../tree` (`parseBranch`) and `../../experiments/oracle/boss-dp`
(`multiLeafMatchKey`). The native binary supplies the TRAJECTORY; **TypeScript supplies the state LUMPING**.
So T4.1's shipped instrument dies with TS unless the lumping is ported.

| # | Increment | Size | Gate | Done when |
|---|---|---|---|---|
| W5-1 | **`evolmoves simulate`** — a native subcommand writing a forward-simulated TKF92 history to Stockholm (`-m`/`--alphabet`, `--newick`, `-s`, `--max-seq-length`, `-o`). A thin wrapper over the EXISTING `simulate_history_capped` (`simulator.rs:383`, MT19937-seeded) plus the `ordered_edges` construction `calibrate_weights.rs:148` already performs | S | cargo: same seed ⇒ byte-identical twice; different seeds ⇒ differ | ★ pays three ways: it generates W5-3's fixture, it gives `engine-simulator-parity` a surface, and it is the deterministic in-repo provenanced GENERATOR that W3.C's 33 fixtures lack |
| W5-2 | **port the state LUMPING** (`multiLeafMatchKey` + the `BuildMSA`/`parseBranch` key assembly) into Rust, or expose it as a native subcommand/flag, so the flux harness has no TS leg | M | the existing flux numbers reproduce within their stated tolerance | the one shipped stat instrument becomes TS-free |
| W5-3 | ★ **the GPU/large-alignment fixture** (old H-C) | S | see the four gates + the DISTINCT-COLUMN requirement below | — |
| W5-4 | **a `--features cli,gpu` build lane + a GPU-f32 flux re-proof** on the W5-3 fixture | M | MANDATORY non-vacuity: (a) assert the GPU path actually OFFLOADED via a COUNTER, not an inference; (b) assert ≥1 ACCEPT FLIPPED vs the Audit run on the same seed. If either is unmet, report "job 2 has no GPU half" — **not** a GPU null | the only available statement about a tier where byte-freezing cannot apply by construction |
| W5-4b | ★ **a THROUGHPUT-tier flux re-proof** — named separately because **Throughput is the native CLI's DEFAULT** and it had no numbered instrument | S | same two non-vacuity gates in spirit, but ⚠ the accept-flip gate is **NOT guaranteed here**: `[[o0d3-rust-direct-db-reproof]]` MEASURED configs where `--fast` and `--reproducible` give IDENTICAL trajectories, so a cell must either demonstrate a flip on its fixture or declare itself a (useful) DEGENERATE-AGREEMENT cell | ⛔ W2-2 is AUDIT-ONLY by construction (`dot_fast_reassoc` is gated on `!is_audit()` at runtime), and byte-freezing cannot apply to a deliberately non-cross-tier mode ⇒ a DB/flux statement is the only instrument the default tier can have |
| W5-5 | **port the DB/flux gates** that cover a shipped sampler surface, in batches by move family | XL | each batch: the Rust-direct flux/SBC reproduces the TS gate's verdict | **OPEN QUESTION (owner):** which of the 114 are load-bearing? See below |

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

**Open question for the owner ⇒ T-20 #2**, the largest unsized item in the programme (114 files):
(a) port all DB/flux/SBC gates (XL, months); (b) port a NAMED subset chosen by which sampler surfaces are
reachable from the CLI, and write down the rest as dropped with reasons; (c) keep `_stat_` as the one TS
exemption, which contradicts D1. ⛔ **W5 hard-blocks W10, so Phase E cannot START without an answer.**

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

⛔ **And the decision in T-20 #15 (whether W6.A-2's `ownsSubstitution` flip happens) must be resolved BEFORE
W3.A-2**, because flipping it newly refuses `--summed-out-msa --gtr` ⇒ a frozen parity cell would become a
frozen refusal cell, i.e. a different question.

| # | Item | Size | Evidence | Status note |
|---|---|---|---|---|
| W6.A-1 | **the TS Mode-2 wrapper-slot crash.** TS throws on `--time-tree × {--mixdom, --sample-mixdom}` (`withIndelOrdering(mixdom): the 'indel.ordering' slot is unset`) and on `--time-tree × --summed-out-msa` (`withAncestralSeqs(...): the 'ancestral.sequences' slot is unset`). A hard crash on a composition the ENGINE supports; the native refuses by name and the gate PINS the TS throw so it fails when TS is fixed | S | native refusals live at `commands/mcmc.rs:1952`, `:1955`; the re-seed loop is `ts/mcmc-runner.ts:3964-3971` | ⚠ **THE PLAN'S STATED MECHANISM IS NOT SUPPORTABLE AS WRITTEN and must be re-derived before anyone fixes it.** The plan says the wrapper-owned slot "is not covered" because it is not in a term's declared `stateSchema`. It **IS**: `ts/indel-ordering.ts:238` declares `stateSchema: [{ slotName: INDEL_ORDERING_SLOT, kind: BRANCH_PATHS_KIND }]` and `:241` supplies `sampleInitial`; `ts/ancestral-target.ts:196` likewise. The loop skips a term only when `schema.every(e => currentExtra.has(e.slotName))`, so it should seed both. The CRASH is real (pinned by a gate); its cause is elsewhere — likely an initial-likelihood / tree-mode resolution ordering |
| W6.A-2 | **the `summed-out` `ownsSubstitution` DECLARATION.** It installs a substitution factor OVERRIDE but declares no `ownsSubstitution`, so the owner mutual-exclusion census does not separate it from a real substitution owner and BOTH claim the factor | S | `ts/factor-registry.ts:379-383` (`ownsIndel: true`, no `ownsSubstitution`); the Rust `summed_out` row is likewise exempted in `owner_caps_match_plugin_registry` | Batch H discharged the SYMPTOM (the claimant class is refused by name); the DECLARATION is untouched. Flipping it makes `checkFactorExclusivity` newly refuse `--summed-out-msa --gtr` ⇒ **OPEN QUESTION (owner):** a TS-side modelling decision, not a fix |
| W6.A-3 | **`--gpu {felsenstein,both}` WITHOUT `--reproducible`, on a non-gpu build, is a SILENT NO-OP** — accepted, exit 0, EMPTY stderr, no reader of the policy, because the sole consumer is `#[cfg(feature = "gpu")]` and compiles out. A faithfulness defect by the project's own no-silent-fallback rule | XS | ⚠ **CORRECTED, narrower than the first reading.** ✔ At `main.rs:59-73`: `set_gpu_policy(gpu)` IS unconditional (`:69`), but **`set_mode(ExecMode::GpuF32)` is INSIDE `if gpu_on`** (`:70-71`), and the same block already **REFUSES `--gpu × --reproducible/--ledger` BY NAME with exit 1** (`:65-68`). So the silent-no-op claim holds ONLY without `--reproducible`. ⚠ And the resulting mode is **`GpuF32`, not `Throughput`** (`set_reproducible` is not called at all on that branch, `:73` is the `else`); "byte-identical to plain Throughput" is an **INFERENCE** from `is_audit()` being false in both, NOT a measurement — no A/B command was recorded. The only reader is `engine/likelihood.rs:1340` inside a `cfg(gpu)` block | Two siblings fall out of the same read, both ✔ verified: `gpu_smide()` has **ZERO call sites** (`exec_mode.rs:174` is only its definition — and `:31` admits it in a comment) so `--gpu both ≡ --gpu felsenstein`; and `set_gpu_fels_min_cols` (`likelihood.rs:1310`) has no caller and no flag, so the 500-column crossover cannot be lowered |
| W6.A-4 | **`marginal-likelihood` is missing 36 TS flags and RENAMES 7**, so essentially every TS `marginal-likelihood` command line fails natively with clap exit 2, and the native stepping-stone runs **treeScale+branchSlide only** | M | python diff of `options_spec_data.json` (41 flags) vs the clap `MarginalLikelihood` variant (17): MISSING = the whole move-weight set, the pendant/attach set, the BMTR set, the envelope set, `--scale-bound`, `--json`; RENAMED = `--rungs→--mcmc-k`, `--alpha→--mcmc-alpha`, `--num-iter-per-rung→--iters-per-rung`, `--burn-in-per-rung→--burnin-per-rung`, `--bootstrap-replicates→--bootstrap`, `--prior-rate→--bl-prior-rate`, `--weight-slide→--weight-branch`. `commands/marginal_likelihood.rs:1632` wires only `w_tree_scale`/`w_branch_slide` and hardcodes `w_batch_reattach: 0.0` | ★ The old inventory called this "marginal-likelihood reduced move-set". It is much bigger: the flag NAMES diverge, so even the shared concepts are not callable |
| W6.A-5 | **`init --strict-input`** undefined in the native clap ⇒ clap exit 2 | XS | python diff: init ts=15 nat=14, MISSING `strict-input`; the `Init` variant in `args.rs` has no such field | `--strict-input` IS implemented for `mcmc` (`commands/mcmc.rs:339`), so this is one-flag wiring |
| W6.A-6 | **`calibrate-weights --alphabet`** undefined ⇒ clap exit 2 for the modelless calibration path | XS | python diff: ts=13 nat=12, MISSING `alphabet` | — |
| W6.A-7 | ★ **NOTHING mechanically guards that the native clap defaults equal the TS spec `default:` values.** The dump-parity test pins the committed JSON against the TS spec, not against the clap arm. One live divergence found: `--snapshot-interval` spec default **1000** vs native **0** | S | `ts/options-spec.ts` `snapshotInterval` default `"1000"` vs `args.rs` `default_value_t = 0`; `options-spec-dump-parity.test.ts` asserts only `committed == serializableSpecs()`; `cli/launch.rs:70-75` carries the live admission "a general native-vs-TS scalar-default reconciliation is deferred-by-name" | the fix is a DERIVED guard (walk the embedded spec, ask clap for each default), not a hand table. ~375 `mcmc` scalars ⇒ hand-maintained-list drift at scale, and a drift is a SILENT wrong answer for any copied TS command line that omits the flag |
| W6.A-8 | **widen the COMPLETE-SURFACE flag test to every subcommand.** `native-cli-flag-surface.test.ts` probes `command: 'mcmc'` flags only, which is why W6.A-4/-5/-6 were never seen | S | the test's own filter | ⚠ scope the CLAUDE.md "covers every TS flag" claim to `mcmc` wherever it appears. The `mcmc` diff IS clean (0 TS flags missing; `--gpu` and `-n/--iterations` are global on `Cli`) |
| W6.A-9 | **T0.1 / #101 — fold `trait_prior` into `engine_prior`** at the bl-prior / Mode-2 / second-family sites. `apply_score_accept` never adds `trait_prior` after `log_bl_prior`, and the 6 trait term-op arms + `log_prior_full` fold trait BEFORE bl where TS's `sumPrior` is a flat left-fold `(E+bl)+T` | L | call sites `state.rs:2751`/`:2773`; trait arms `:5135/5137/5159/5161/5182/5184`; `log_prior_full:1513-1514`; the pattern to copy is `realign_prior_delta` (`align/moves.rs:156-164`), already at 0.00e+0 | maxHRΔ 3.553e-15, `-o` and all 1200 trace rows byte-identical at the CLI ⇒ CLI-INVISIBLE, but the canary rule says chase it. Scope: 94 call sites (90 `state.rs` + 4 `align/moves.rs`) plus a 77-site `param_prior_const`/`mode2_log_prior_onto` seed path; a DOUBLE-COUNT hazard in the 6 trait arms; 4 named DO-NOT-TOUCH sites. ⛔ the ungated attempt on `wip/t01-trait-fold-ungated` (`c8fd216b`) predates a plan correction and MUST NOT be merged |
| W6.A-10 | **T0.2 / #102 — Dirichlet boundary cleanup.** The DB question is SETTLED BY PROOF (the guards fire on a predicate over the UNORDERED pair ⇒ a symmetric support restriction ⇒ DB-preserving). What remains: (R1) one shared `dirichletProposalLogHR` helper, byte-neutral at 15/16 TS sites and all 13 Rust arms, deliberately NOT at the trait site; (R2) the symmetric clamp `alpha_i = max(kappa*x_i, 1e-300)` at the two unfloored sites (CAT, partition), closing TS's `sampleGamma: shape must be positive` abort | S | the unguarded TS site is `ts/phylogeo/trait-ctmc.ts:198` | ★ **half of this EVAPORATES at Phase 4**: the faithfulness divergence (TS aborts where Rust cleanly rejects) has no meaning once there is no TS to be faithful to. After retirement #102 reduces to (R2), a small cleanup. ⚠ Separately FLAGGED and unfixed: the conjugate `siteOmega`/`siteNu`/`mutselSites.weightGibbs` draws are `kind:'gibbs'` with `logHR: 0`, so a zero draw enters the state unchecked — unreachable at δ=1 (`P~exp(-744)`) but LIVE below δ≈0.02, which IS CLI-exposed via `--site-omega-conc` / `--raser-persite-conc` / `--mutsel-sites-conc` / `--partition-conc` |
| W6.A-13 | **#198 — `log(1−κ)` via `log1p(−κ)` is a cancelling form in BOTH f64 tiers**, reachable via the indel κ move | S | task #198 pending | ⚠ **CORRECTION:** the task's framing ("untriaged pending a measurement of the reachable κ range") presupposes the range is unknown. It is not, at the config level: ✔ **the clap default is `args.rs:527` `#[arg(long = "indel-kappa-max", default_value_t = 1.0)]`** — cite THAT, since the row's whole argument is that the κ→1⁻ support needs no special configuration. (`run.rs:614` is the wire's corroborating `<= 0.0 ⇒ 1.0` coercion for an unset field; `commands/mcmc.rs:469` is the range VALIDATOR `if sample_indel && !(indel_kappa_max > 0.0 && indel_kappa_max <= 1.0)` — neither shows the default.) So the `U(0, κ_max)` support is all of (0,1) and `κ → 1⁻` needs no special configuration. What is unmeasured is whether a real chain on real data VISITS the ill-conditioned neighbourhood — a weaker question, and the #193/#196 precedent suggests it should not block a reformulation with an exact algebraic cure. ⛔ **DO NOT CONFLATE #198 WITH the `log(1−γ)` microscopic-positivity finding** — different quantity (κ=λ/μ, an indel-move parameter, vs the TKF91 γ assembled in `kernels/tkf92.rs`), different defect, and γ's is already SHIPPED (W6.C). ★ **This item is now a NUMERICS-MOVING item under the sequencing rule above** |
| W6.A-14 | **Pattern-8 message corrections.** `OWNER_CAPS`'s mutsel row (`move_classes.rs:518`) and `native-cli-mutsel-topology.test.ts:20-22` both still assert a live "known native-vs-TS K=4-MTM divergence under investigation" | XS | ⚠ **the briefing's "DIRECT CONTRADICTION" RESOLVES in favour of byte-identical, and no re-measurement is needed:** `native-cli-default-weights-parity.test.ts:130-131` carries a LIVE `{ name: '--sample-mutsel (DEFAULT weights ⇒ reattachMtm live)', expect: 'parity' }` cell, and at default weights reattachMtm IS the mover. A passing differential gate outranks two prose notes | a text correction, not a measurement. ★ But it is a USER-VISIBLE `die()` message asserting a false fact — the Pattern-8 class CLAUDE.md names |
| W6.A-15 | **`--time-tree` auto-imply fires SILENTLY natively** where TS prints `impliesTimeTreeMessage`, because the Rust plugin-descriptor struct does not expose that field | XS | `commands/mcmc.rs:318-328` says so in its own comment; the `--strict-clock` and `--calibrate`/`--constraint` rules DO carry their messages | blocked by W8 |
| W6.A-16 | ★ **FSA pair subsampling: a LIVE native-vs-TS divergence in a shipped path** (= `spec-s4` / **S-S3**'s part (ii)). `fsa/pipeline.rs:719-720` passes `select_pairs(n_seqs, &mut rng, strategy, 16, 2.0)` under a comment claiming those are "defaults the pipeline leaves unset" — ⚠ **MEASURED FALSE**: the TS caller leaves `c` UNSET, so `pair_selection.ts:119` takes the AUTO arm `c = AUTO_TARGET_DEGREE / ln N` with `AUTO_TARGET_DEGREE = 22`. At N=20: TS `c = 7.34 ⇒ p = 1.10` saturates to FULL pairs; Rust `c = 2.0 ⇒ p = 0.30` | S | **needs a >16-sequence TREELESS fixture** (⇒ shares W5-3; see §4.4's two-dimension requirement) | **FIX = pass the TS auto rule and DELETE the false comment.** Reachable from `init` (`commands/init.rs:16`) **and** from the treeless `mcmc` warm start (`model.rs:291`). ⚠ **Invisible to every current gate**: the only `cli/init` cell sits on a fixture where all three `--aligner` values give the SAME sha256. ★ The TS source itself rejects the constant-c rule by name: "c=2 … **starves the annealer and collapses deep MSAs to ≈1 residue/column**" — so this is a mis-score, not a tuning preference. ⚠ Not contradicted by the old plan's "`mcmc` REFUSES unaligned input": that statement is about the `--aligner` FLAG being `init`-only; the pair SELECTION still runs on the treeless warm-start path |

#### W6.B — unported capability (refused by name today; each is a real loss)

⛔ **W6.B NOW HARD-BLOCKS W10 (the graph edge `W6 → W10`), carrying acceptance condition D11.** W6's own
goal is "Nothing a user can do today is lost", and before this revision **no D-condition, no graph edge and
no open question required any of it before the deletion** — so the plan as written permitted shipping the
retirement with the whole table below silently refused. That is a product NARROWING, which CLAUDE.md's
faithful-port directive forbids. The gate is not "finish W6.B"; it is **D11: every refused item carries a
written, owner-approved disposition.** ⇒ **T-20 #14 is the decision: ship with NAMED LOSSES, or FUND W6.B** —
and if the latter, `--families` (XL) moves ONTO the critical path and Phase E slips by months.

⚠ **THIS TABLE IS THE LARGE ITEMS ONLY — it is NOT the refusal inventory.** Measured against the
2026-10-26 inventory, the native binary refuses ~45 items by name and this table carries ~17 of them.
⛔ **Every refusal needs a CAPABILITY disposition, which W3.A-7 does not supply** (W3.A-7 gives each
refusal a CELL — "it still refuses, with this message" — which says nothing about whether it SHOULD).
The complete register is **W10-5's re-scoped #170**, and it must assign every refused item exactly one
of three dispositions:

| Disposition | Meaning | Obligation |
|---|---|---|
| **PORT** | the capability is intended; this table's rows are the sized ones | a size + a sequencing note |
| **PERMANENT NARROWING** | declared, accepted, will not be ported | the USER-VISIBLE consequence written in the register AND in the refusal message |
| **DROPPED-BECAUSE** | the premise is gone (e.g. the item is a `__data__`-only TS path) | the reason, once, in the register |

★ **~28 items are absent from the table below with no disposition yet — the register must cover them all:**
`owner-fixed-alignment-narrowings` (XL, the largest), `checkpoint × adapt-weights`, finite
`--max-branch-length` (⚠ a PINNED TS defect ⇒ a PERMANENT NARROWING *while TS exists*, and a free capability
the day it does not), `adapt-weights` with an untracked move, `slice-branch × owner`,
`rate4site × column owner`, the five `summed-out ×` narrowings, `owner × trait-ctmc`,
`gaps-as-missing × m·A`, `extended-obs × m·A`, `treeless-electric-monk`,
`{mutsel,cmixture} × Mode-2 dated topology`, `branch-site-omega-alignsubtree` + the `moving` wire,
`cat-alignsubtree-local-envelope`, `class-weight-param × mixdom`, `reattach-attach nn`, sparse-Q
`partition-unlinked-gtr`, `fbd-sampled-ancestor-move`, `plain-cmixture-model-path`,
`final-target × {cmixture, folded mixture}`, `bare-codon-q-no-owner`, `leaf-annotations`, non-default
`trait-kind`, `max-seconds`, `ledger-tier`, `manifest-inline-emit`, `diagnostics-json`,
`tabulate-time-grid`, `samples-v2-per-draw-params`.

| Item | Size | Evidence |
|---|---|---|
| `--families` / `--family-workers` / `--shared-tree` / `--shared-topology-{moves,beta,mtm}` (F2.8 multi-family multi-locus) | **XL** | refusals at `commands/mcmc.rs:111/114/117/161`; TS impl = `ts/multifamily-mcmc.ts` + `multifamily-sharedtree.ts` + `family-worker-pool.ts` + `family-worker.ts`. ⚠ `roadmap.md:78` reads F2.8 as `~` with only "hierarchical/global SBC" remaining — because it IS shipped **in TS**. The Rust side is 0% |
| `--auto` / `--chains` / `--asdsf` (multi-chain ASDSF) | L | `commands/mcmc.rs:120/123/126`; TS impl `ts/multichain-mcmc.ts`. The ported single-chain pieces are `--auto-burn-in` and `--target-ess` |
| `--rung-concurrency > 1` (the PARALLEL replica rung path) | L | `commands/mcmc.rs:167`; TS has it fully (`ts/replica-worker.ts` + the leafAnnotations channel, task #69) |
| `--adapt-ladder` | M | `commands/mcmc.rs:170` |
| `--s-coup` / `--ladder-coup` (the T_coup replica axis, DP-7) | M | `commands/mcmc.rs:173` |
| native resume model coverage: `--partition`, C-mixture, MixFrag, trait-CTMC, electric-monk, `--bdmm`, `--masco`, `--seir-phydyn`, Mode-2 × a substitution owner | L | `commands/mcmc.rs:2623` enumerates the supported 11; `MoveChainOut` already produces several needed values (`final_site_nu`, `final_tkfdp_*`, `final_ancestral`) — only the `Snapshot`/`resume_*` plumbing is missing for those |
| native `--replica` model coverage: Mode-2, every per-column owner, electric-monk, MixFrag, trait-CTMC rungs | L | `commands/mcmc.rs:2754-2758`; owner rungs additionally need result-level T_sub owner tempering |
| `--replica` × readouts: `--trace`/`--target-ess` refused; `--samples`/`--sample-histories`/`--move-stats`/`--trajectory-hash`/`--auto-burn-in` refused because the replica branch returns before every readout writer. **TS DOES honour `--samples` there** | M | `commands/mcmc.rs:2708`, `:2727` |
| `--replica` × `--checkpoint`/`--resume` | M | `commands/mcmc.rs:2705` |
| periodic mid-run `--snapshot-interval` write (needs an engine callback; end-of-run only today) | M | `commands/mcmc.rs:2897`, note at `:2904` gated on `> 0` — ⚠ which never fires at the TS default, because of W6.A-7 |
| TS-exact `manifestDigest` (sha256) | S | `commands/mcmc.rs:3019`. Matters only for cross-tier TS↔native checkpoint interop — ★ which is exactly what cross-ENGINE resume (W9) needs |
| `--bmtr-defer-pendant` (Rao-Blackwellised deferred pendant) | M | `commands/mcmc.rs:914`; spec `doc/plans/rust-port-bmtr-port-spec.md` Part 4 |
| `--forward-memory-budget <finite>` (linear-strip realign traceback; the RNG order is not reproduced) | M | `commands/mcmc.rs:2211`; `Infinity` (the default) is byte-identical |
| `--weight-cat-topology` (the CAT `tkfdpTopology` move) + TKF-DP co-sampling | M | old T2.9-rest |
| `--subst-model`, `--nn-log-trajectories` | S | refused by name |
| `--trace-dashboard` | — | ⛔ **NOT a loss** — a deliberate omission, see §0's table. Listed here only because it is a refused FLAG |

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

#### W6.D — two READOUT/TRIAGE items with no home in any tranche

| # | Item | Size | Disposition needed |
|---|---|---|---|
| W6.D-1 | ★ **the `MCMCTrace.errorCounts` / `MCMCConfig.strictMoves` fault channel has NO native equivalent** — a per-move-type counter of errors raised inside a proposal kernel, plus a strict mode that re-throws instead of counting. MEASURED: `grep -rn 'errorCounts\|strictMoves' rust/src/` ⇒ **1** hit; the live TS consumers are `ts/experiments/*` diagnostics. It is a DIAGNOSTIC readout that disappears silently at deletion | S | **PORT** (a `--move-errors <file>` sibling of `--move-stats`, which exists precisely because the native binary prints nothing on success) **or DECLARE DROPPED with the user-visible consequence** — today a kernel fault is tallied and surfaced; natively there is no channel for it at all |
| W6.D-2 | **burn-in adaptation residue** — the old `burnIn>0` multi-boundary σ/K/S adaptation was shipped at CO-4, but whether any residue survives is UNMEASURED | S | **TRIAGE FIRST**: re-measure a `burnIn>0` chain native-vs-TS at `--trace --thinning 1` (T-13) before sizing anything. It is listed so the unknown is tracked rather than forgotten |

---

### W7 — SPEC: complete and de-stale `doc/tex`

See §5 for the full inventory, the proposal/exemption split, and the executable-spec question. Summary of
the workstream: 10 under-specced capabilities (1 free under a standing exemption, 7 needing main-body
proposals, 2 needing a waiver decision), 7 staleness items (one of which is also a LIVE tier divergence),
0 broken cross-references, 11 orphan algorithm labels.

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
| `rust/src/cli/{options_spec_data,plugin_descriptors}.json` | `ts/experiments/rust-port/dump-*.ts` ⇒ `include_str!` at `cli/options_spec.rs:28`, `cli/plugin_descriptors.rs:70` | the native binary; drift guards at `engine/move_classes.rs:1368/1378/1431` |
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
full 10-key union. **(3) no increment said where the Rust-side AUTHORED representation lives** — the JSON is
still TS-generated. ⛔ **Mid-flip the repo would hold TWO hand-edited artifacts behind a symmetric equality
test: strictly WORSE than today, where one is generated.**

| # | Increment | Size | Gate | Done when |
|---|---|---|---|---|
| W8-1 | **widen `OptionSpec` to all TEN keys + `Serialize` with a PINNED field order**, and add the public dump surface. Today the binary's only options/manifest entries are HIDDEN debug harnesses `__parse-options` / `__build-manifest` (`args.rs:1671-1673`, `:1684-1686`, both `hide = true`); there is no subcommand that dumps the options-spec table or the plugin-descriptor registry as JSON | S | a round-trip that compares **all ten keys**, not the 6 the struct reads today | ⛔ the old "dumped bytes == committed JSON" gate is retained only as a smoke check; it proves nothing about the 4 discarded keys |
| W8-1b | ★ **DECIDE AND WRITE DOWN THE AUTHORED ARTIFACT.** Best answer: **DERIVE `options_spec_data.json` FROM THE CLAP DEFINITIONS in `args.rs`** — which also discharges **W6.A-7** (nothing guards that the clap defaults equal the spec defaults; ~375 `mcmc` scalars; one live divergence, `--snapshot-interval` 1000 vs 0) **STRUCTURALLY instead of adding a third place for the same fact** | M | the generated JSON's `default` for every `mcmc` key EQUALS what clap reports; a deliberate divergence is an explicit per-key annotation with a reason | ⛔ the alternative — hand-author the JSON — leaves two hand-maintained artifacts and is refused by name |
| W8-2 | **ONE ATOMIC COMMIT: emit `ts/options-spec.generated.ts`, re-point the 3 web + 8 `ts/` consumers, REPLACE the symmetric parity test with a REGENERATE-AND-DIFF check** (the `kernel-provenance.generated.ts` convention, but COMMITTED), and delete `ts/experiments/rust-port/dump-options-spec.ts` | M | regenerating produces no diff; editing the generated file by hand is caught | ⛔ **the window is safe only if W8-1b + W8-2 are ATOMIC.** W8-1/-2 as previously written leave it open. ⚠ the generators live under `ts/experiments/rust-port/` — the Phase-4 deletion target contains the codegen for a Phase-4 survivor (⇒ W8-8) |
| W8-3 | **generate `ts/options-spec.ts` from Rust** | M | `npm run typecheck`; the 3 web + 8 ts consumers compile unchanged | ★ **the hard part is already done**: all **479 of 479** specs in the committed JSON carry a non-empty `help` field (keys `cliFlag/command/group/help/key/kind/mandatory/manifestRole`), and TS has 479 too. The CLAUDE.md-governed user-facing `help:` surface does not need re-authoring — only a decision on who OWNS it |
| W8-4 | **generate `web/public/registry.json` from the native binary** (`evolmoves registry --json` in web's prebuild, replacing `npx tsx scripts/emit-registry.ts`) | S | `cd web && npm run build` with no `ts/` registry present | — |
| W8-5 | **re-source `kernel-provenance`** from `evolmoves build-info`, which already emits exactly this class of fact as JSON | XS | a ledger block still attests the wasm sha + commit | — |
| W8-6 | **expose `impliesTimeTreeMessage`** on the Rust descriptor struct (unblocks W6.A-15) | XS | native stderr matches TS | — |
| W8-7 | ★ **the FLIP ORDER and the both-directions window** (hf-3 — the hole the increments above leave open). State, in writing, which artifact flips first and which test is oracle at each step: **(1)** W8-1 lands the Rust dump surface with NO direction change ⇒ for ONE commit, assert **BOTH directions** (`committed == serializableSpecs()` AND `dumped == committed`), which is the only moment the two authorships are provably consistent; **(2)** `options_spec_data.json` ⇒ **(3)** `plugin_descriptors.json` ⇒ **(4)** `web/public/registry.json` (it breaks the web BUILD, so it goes last). Each step deletes exactly one TS-as-oracle assertion | S | the both-directions commit passes; removing either half fails | ⛔ without this the two dump-parity tests have UNDEFINED meaning mid-flip, and a half-flipped pair can be green while disagreeing with each other through a third artifact |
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
| W9-6 | **record the exec mode IN the output artifact AND in the checkpoint**, so audit-tier eligibility is a checkable property of the artifact rather than an assumption in UI code | S | — | ⚠ changes output/snapshot CONTENTS, which the desktop requirements flag as "the expensive kind to revisit". `snapshot.rs` (82 lines) has no exec-mode field. The golden tier already refuses a non-Audit cell at load, so the harness wants this too |
| W9-7 | **keep `MCMCSnapshot` engine-agnostic** ⇒ cross-ENGINE resume (start in the browser on wasm, finish natively) | M | a browser-written checkpoint resumes natively byte-identically | UNVERIFIED whether any cross-engine resume test exists; the whole resume family is native-vs-native. "Free to preserve, expensive to remove once present." Entangled with the TS-exact `manifestDigest` (W6.B) |
| W9-8 | **`ts/ledger/epoch.ts`** — the block PRODUCER (`:193` `await runMCMC(...)`) must carry the epoch contract (genesis checkpoint, bit-exact resume from {state, rngState}, one block per epoch) across to Rust | L | a signed block is produced with no `ts/mcmc-runner` import | the resume PRIMITIVE exists engine-side; what is missing is the checkpoint/block assembly above it |
| W9-9 | **`scripts/mcp-server.ts` / `ts/agent/tools.ts`** (75 eager `ts/` files) — re-point at the native binary or the wasm engine via the existing `RunHost` injection seam (`ts/agent/tools.ts:363` `export interface RunHost`, `:379` `setRunHost`) | M | `npm run mcp` works with no kernel import | ★ the RunHost seam is the pattern to generalise; one Rust-backed run host serves both the MCP server and the web agent path |
| W9-10 | **the web Playwright determinism gate** (`web/playwright/determinism-gate.spec.ts`) has NO Rust leg (`grep -n 'native\|rust\|engine_'` returns nothing) — its oracle is `ts/ledger/determinism-harness.runDeterminismHashVector`. Successor: compare the browser hash vector against the native `--trajectory-hash`, already gated native-vs-wasm | S | the gate passes with a Rust oracle | turns a TS-oracle gate into a cross-tier one |
| W9-11 | **the 17 web vitest suites** — 14 import into `ts/` (run-analysis, agent/tools, plugin-registry-index, manifest-builder, diagnostics, history, tree, sequence, fsa/*, ledger/*). A **fifth oracle tier absent from R1–R9** | M | `cd web && npx vitest run` green with no deleted import | fold this tier into the suite inventory alongside tier-1 / engine-logsub / native-cli / cargo |
| W9-12 | **`ts/browser.ts` — delete or make load-bearing.** Nothing imports it (only `package.json`'s `exports['.'].browser` points at it); `web/src` imports `../../ts/*` directly. Worse, its header at `:24-26` asserts `ts/mcmc-runner.ts` is "kept excluded for the v1 in-browser surface", which is false in effect — the worker reaches mcmc-runner via `run-analysis` (`ts/run-analysis.ts:45`) and `ledger/epoch` | XS | — | ⚠ a stale claimed invariant with no enforcing consumer is `[[hand-maintained-list-drift-class]]` in doc form |
| W9-13 | **the wasm `.d.ts` decision.** wasm-pack generates `rust/pkg/evolmoves.d.ts` (79 KB, **134** typed exports) and `rust/pkg-web/evolmoves.d.ts` (108 KB) on every build, and **no `ts/` file imports those types**. Typing is instead carried by **NINE hand-written `WasmModule` interfaces** against **167** `pub fn` in `wasm_api.rs`, over a loader typed `Record<string, unknown>` (`ts/wasm/wasm-loader.ts:60`) | M | a Rust signature change is a TS compile error | ⚠ BLOCKER: `rust/.gitignore` excludes `/pkg` and `/pkg-web`, so adopting the generated types needs a build step or a committed copy. **OPEN QUESTION (owner)** |
| **W9-15** | ★ **the WASM INTERFACE increment — coarse-grained entry points + marshalling for all of bucket (a).** This is the scope the decision leaves open, and it is **L, not M**, justified: it is not porting (the Rust side exists — see above) but it must (i) design the coarse entry shape for ~23 fine-grained call sites across 2 worker files + `data-input.ts` + 6 panels, (ii) marshal `History` / `MSA` / tree structures across the boundary where the web today holds TS objects and calls methods on them, (iii) carry the THREE modules with no wasm counterpart (`proposal-models`, `tree-consensus`, `io/writers::historyToNewick`), and (iv) do it without a differential gate, because the TS halves are what is being deleted. It subsumes W9-2/-3/-4 as its sub-increments rather than replacing them | **L** | `grep -rhoE "from '(\.\./)+ts/" web/src` returns only buckets (b) and (c) (= D8); the dashboard renders identically; `cd web && npx vitest run` green | ⚠ if this is sized S or M by a future reader, they have mistaken "the Rust function exists" for "the interface exists" |
| **W9-16** | ★ **the (c)→(a) dependency: `ts/ledger/determinism-harness` must call WASM.** Its premise is that a block is a pure function of `(manifest, checkpoint)`, i.e. a KERNEL-reproducibility assertion; with the kernel behind wasm it must assert about wasm. Bundles with W9-10 (the Playwright gate) and W9-8 (the block producer) | M | a signed block is produced and its hash vector verified with NO `ts/mcmc-runner` import, on both legs | ⛔ the ONE place "app-layer TS stays" and "no TS kernel" conflict. Leaving it implicit is how bucket (c) silently becomes a kernel carve-out |
| W9-14 | **`ts/mcmc-engine-driver.ts` (`runMCMCViaEngine`, 103 lines) has exactly ONE consumer: its own test.** It is the TS-side prototype of the web replacement — it drives a chain through `engine_run_mcmc_native` and reconstructs real `History` objects plus the readouts a harness consumes | S | a second, production consumer exists | ★ its header already documents the governing constraint: `MCMCConfig.priorTerms` are opaque closures that cannot be marshalled back into the engine's typed owner config, which is why the direct-config shape is mandatory |

---

### W10 — DELETE: the deletion, the CI tiers, and the doc migration

**Goal.** D1–D3, D9, D10.

| # | Increment | Size | Gate | Done when |
|---|---|---|---|---|
| W10-1 | **a deletion manifest.** One table: every `ts/` file to be deleted, and for each, the successor instrument (a cell id, a cargo test name, or "dropped, because …"). Derived mechanically from §7 plus the oracle census. ★ **It must classify each `cli-*` suite as (a) SUBJECT DELETED ⇒ drop, or (b) SUBJECT SURVIVES ⇒ name the successor** | M | the manifest has no empty successor cell; no `cli-*` suite is unclassified | this is the artifact that makes the deletion reviewable instead of a bulk `git rm` |
| W10-1b | ★ **re-home `cli-wasm-load`'s no-silent-fallback assertion BEFORE deleting it.** It is the ONLY gate asserting the wasm loader does not silently fall back to pure TS — and `ts/wasm/` is **NOT** in D1's or D2's deletion lists (the ledger, MCP and web paths all need it), so its SUBJECT survives. Deleting the suite removes the enforcement of T-17 for every surviving Node entry point | S | a `scripts/wasm-tier` check (or a web vitest) fails when the loader falls back, and fails when `process.getBuiltinModule` is deleted — the exact two conditions the suite tests today | ⚠ same class, same obligation: `cli-path-collisions`, `cli-manifest-drift`, `cli-resume-trace-continuity` (the last overlaps W3.A-9) |
| W10-2 | **delete, in dependency order.** ⚠ **FIRST BATCH, CORRECTED: `ts/cli/` + ALL 53 TS-CLI-DEPENDENT `native-cli-*` SUITES + the 17 `cli-*.test.ts` + `cli.test.ts`, IN ONE COMMIT.** ✔ Measured: of the 73 `native-cli-*` suites, **53 reach the TS CLI** (24 by a literal `ts/cli/evolmoves.ts` path, the rest via an `npx tsx` argv), so deleting `ts/cli/` alone turns **53 suites RED** — they must go ATOMICALLY with it. The old batch-1 named only the 18 `cli-*`. Then: the runner + orchestration, then the kernel, then the plugins, then `ts/__tests__/__data__/` | L | ⚠ **after each batch the gate must be able to SEE the breakage, and the old one could not — it contained NO `npx jest` at all**: `cargo test --release --features cli`, `golden verify`, `cd web && npm run build && npx vitest run`, `npm run typecheck`, **PLUS `npx jest` (the tier-1 recipe with all TWELVE ignore patterns re-stated)**, **PLUS an explicit `ts/webgpu` + `ts/experiments` check** — `npm run typecheck`'s `include` is `ts/**/*.ts` (so it does cover `ts/__tests__`) but its `exclude` is `["node_modules","ts/experiments","ts/webgpu","ts/mcp",…]` (`tsconfig.typecheck.json:40`), and jest ignores `ts/webgpu` too (W2-8) | ⛔ **MECHANICAL PRE-CONDITION on the final batch**, not a per-tranche habit: `golden verify` must report ZERO cells whose `inputs` resolve outside `rust/tests/golden/inputs/`. See §4.4 — **21 of the 73 `native-cli-*` suites read from `__data__` today and only 12 content-addressed inputs exist** |
| W10-3 | ★ **encode the three tiers in CI** (fixes §1.5). Three jobs: tier-1 fast; `native-cli-*` `--runInBand`; and `engine-logsub-parity` alone, nightly/dispatch only. ⚠ **TWELVE ignore patterns, not eleven** — and better: ⛔ **have the CI job READ the patterns from `jest.config.mjs` rather than re-state them**, since a re-stated list IS a hand-maintained list (this plan's own T-6) and `ledger-dynamodb-store` is exactly the entry whose omission breaks the 0-skip property. (Passing `--testPathIgnorePatterns` on the CLI **REPLACES** the config list, which is why the list has to appear at all.) ★ **PIN THE CARGO PROFILE for the golden jobs: `--release --features cli`, matching the mint provenance.** ✔ `ci.yml:76` runs a DEBUG `cargo test --manifest-path rust/Cargo.toml --features cli`, so `golden_{mcmc,cli,kernel}.rs` spawn the DEBUG `CARGO_BIN_EXE_evolmoves` against cells minted from a RELEASE binary — while `BuildInfo` records the release-profile knobs incl. `debug_assertions` (CLAUDE.md records that one as load-bearing, Batch C ⑨) and is deliberately EXCLUDED from pass/fail. ✔ **And the two profiles do not even run the same test SET**: 316 in debug vs **315** in release, because `engine/topology/carried_clv.rs:243` is `#[cfg(all(test, debug_assertions))]`. The tier is green today ⇒ the profile is EMPIRICALLY neutral, but any future profile sensitivity would be silent by design. ⇒ add a cargo test asserting the running binary's `BuildInfo` profile block matches the cells' recorded one, **reported as a NAMED DIAGNOSTIC (R-D), not folded into pass/fail** | S | CI goes green on a no-op PR | ⚠ do this EARLY, not at the end: an un-passable CI means none of the programme's guards actually gate a merge, which is the stated reason `ci.yml` exists |
| W10-4 | **doc migration — the FULL ⚑ "update these together" checklist**, not just CLAUDE.md. (a) **CLAUDE.md**: the "Cross-Reference: LaTeX Specification to TypeScript" table is 117 rows, of which **83 cite a `.ts` file and 4 cite Rust** ⇒ title changed + every row re-pointed; plus de-stale its "Remaining P2" line (which still lists the dropped item-20 degenerate-peel repair) and its "66 native-cli suites" / `KNOWN DEFECT=6` figures. (b) **README.md** Capabilities + Usage — the user-facing "what the tool does + how to run it", which currently documents the TS CLI. (c) **`doc/plans/roadmap.md` §2** — see W10-4b. (d) **`doc/plugin-author-guide.md`** — it is the plugin/extension REFERENCE and every example is a TS closure-term; post-retirement a plugin is a Rust tag + a registry entry. (e) **agent memory** — the index plus the topic files naming TS as the reference tier. (f) **CLI `help:` strings** — W8-3 moves their AUTHORSHIP, so the CLAUDE.md rule governing them (user-facing only; no `F2.x`, no `\secref`, no file paths) must be re-stated against the new owner. The 861 `\secref{…}` annotations across 254 `ts/` files need a stated disposition (port the subset naming a spec section for a ported function, or accept losing it); Rust has **44** across 19 files | M–L | no CLAUDE.md row cites a deleted file; `grep -rn 'ts/' README.md doc/plugin-author-guide.md` has no kernel path | ★ the `\secref` skew is measurable and burn-down-able: the 44 Rust sites are the already-traceable ones |
| W10-4b | ★ **the roadmap F2.8 row, as a standalone item** (this plan has now recorded the problem TWICE — in W6.B and §7.1 — with no owner). `roadmap.md:78` reads F2.8 as `~` with only "hierarchical/global SBC" remaining; that is true **in TS** and the Rust side is **0%**. A reader planning work off the roadmap would conclude multi-family is nearly done | XS | the row states the tier split explicitly | ⚠ audit the WHOLE of §2 the same way: any `✓`/`~` whose evidence is a TS implementation must say so |
| W10-4c | **archive the superseded plan + annotate the stale pointer.** `git mv doc/plans/rust-port-ts-retirement.md doc/archive/` (the doc-hierarchy policy: a plan graduates when its work ships or is superseded) and fix its in-repo path references; and annotate `doc/proposals/incremental-subst-clv.md`, whose "headline win" framing is DISPROVEN (O3d) yet still reachable from a live plan | XS | `grep -rn 'rust-port-ts-retirement' doc/ CLAUDE.md` resolves only to the archive path | ⛔ ALSO applies to `doc/plans/rust-port-optimization-phase.md`'s two stale pointers (infra-prereq #4 and ladder O0d still name the retired `EVOLMOVES_ENGINE` switch) |
| W10-5 | **task-list hygiene**: close #164 (W6.C), **re-scope #170 into W6.B's complete three-disposition refusal register** rather than re-running it (the 2026-10-26 inventory has known-stale entries — incl. a written retraction of its `--calibrate` entry — and predates three fix batches), and convert #174 from a finite task into a per-increment review criterion. Also close #197's superseded framing and #193/#194/#196 if still open in the tracker | XS | every W6.B-absent refusal has a disposition | — |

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
measured-neutral-or-worse attempts in this repo, (b) O4a/O4b, which are maintainability and a flag-day
respectively with no measured perf claim attached, and (c) O5, which is a reproducibility item.

| # | Increment | Size | Status / note |
|---|---|---|---|
| W11-1 | ★ **O5 / item 25 — a fixed shared summation order for the Audit tier, MOVED OUT of the perf plan and INTO this one** | XL | **This is the item the owner most needs to decide, and it is not in the perf plan's natural home.** `exec_mode.rs:5-16` gives Audit TWO justifications: (a) "every numeric path reproduces the TS expression tree bit-for-bit" and (b) "native⇔wasm bit-identical, ledger-safe". **(a) DIES with TS. (b) SURVIVES and is load-bearing** — the web UI stays JS by directive, so wasm remains a production engine, and the ledger audit tier is evolbrew's reproducibility firewall. ★ **The consequence nobody has written down:** what PINS the audit summation order TODAY is `engine-logsub-parity` — **1019 jest cases over 263 blocks** against the TS reference, spanning every model family. The native⇔wasm trajectory hash **CANNOT see a source-level reassociation**, because native and wasm are the SAME Rust source compiled to two targets (a reassociation moves both); it only catches TARGET divergence (FMA, BLAS dispatch, libm), which `detgemm` + `detm` already close by construction. So deleting TS removes the only broad instrument over the audit fold order. ⚠ **CORRECTION — the "4 `mcmc` cells + 24 kernel cells" successor count is computed against TODAY's estate, not the post-Phase-C one, and the "cheaper after Phase 4" reasoning INVERTS the instrument dependency.** By Phase F the estate is **~150+ `mcmc`/`cli` cells + 263 `engine` cells + ~49 `kernel` cells** (§4.0's granularity rule), so a post-deletion fold-order change is a **regen of ~460 cells with no certifying oracle** — and the `kernel` family **REFUSES `WriteMode::Regen` outright**. So the Phase-F placement buys MECHANICAL cheapness at the price of making the change UNVERIFIABLE, which is the opposite of O5's stated purpose. ⇒ **T-20 #5 must present BOTH costs with the right numbers:** **(a) land O5 BEFORE deletion**, while the 1019 jest cases still pin the fold order, and accept the cross-tier re-baseline cost (TS + wasm + native + every parity family); or **(b) keep Phase F and STATE IN WRITING that the resulting fold order is UNCERTIFIED and that ~460 cells are regenerated on ENGINE AUTHORITY ALONE** — i.e. T-2's canonisation hazard, accepted deliberately |
| W11-2 | **#32 / items 17 + 11 — constant-factor hygiene** (4 traceback front-inserts at `align/kernels.rs:537,883` + `align/triad.rs:203,240`; a per-call `Vec::with_capacity` in `numerics/math.rs:113` `log_hypergeom_2f1`; ~28 per-call `vec!`s in `kernels/holmes_rubin.rs:39-128,171-346,371-417`; the per-candidate `FelsensteinUpDownScratch::new` in `score_edge`) | M | ⚠ **MEASURE-FIRST with a pre-registered abandon criterion and an explicit expect-neutral prior.** This is the SAME SHAPE as three items this repo has already measured neutral and reverted: history-overlay B1 (−0.4% to −3.2%, mostly noise), B2b (change `[-0.89%, +0.52%, +2.03%]`, p=0.50, reverted), and the #192 `exp_at` result memo (achievable 1.029× at A=20, declined). All three were allocation/indirection-shaped |
| W11-3 | **item 12 — the `TreeLayout` half** (the double-compute half is done: `tree.rs:117-120` `postorder_from_dir` exists with 51 call sites; plain `postorder(` still at 25, `directed_topology(` at 109, `canonical_root(` at 80; `grep -rn 'TreeLayout\|struct Layout' rust/src/` returns NOTHING) | S | bit-neutral, low value |
| W11-4 | **item 18 — 5 Mode-2 RK4 integrators → one generic `rk4_step`** (`grep -rn 'fn rk4\|rk4_generic'` returns nothing; k1/k2/k3/k4 still inlined at `densities.rs:1112, 1231, 1888`) | S | ~60 lines, no perf. The §29 Mode-2 parity re-run is the whole price |
| W11-5 | **O4a / item 15 — finish the one-serde-struct config.** `NativeRunConfig` exists, but **5 JSON STRING CHANNELS survive inside the native path**: `adapt_json` (`run.rs:284`), `tkfdp_json` (`:377`), `trait_json` (`:384`), `mode2_json` (`:390`) and an ASSEMBLED `format!`-concatenated `x5_json` (`:620-694`); `grep -c '_json' rust/src/engine/run.rs` = 32; `grep -rn 'fn parse_.*_json' rust/src/ \| wc -l` = 20; and `EngineState::new` is still called with ~50 positional args (`run.rs:1091`) | L | half-done, and the remaining half is a maintainability + Phase-4-codegen prerequisite, **not** a perf win. No measured perf claim was ever attached to it |
| W11-6 | **O4b / item 26 — drop the MT19937 byte-compat RNG + the per-move fork** | XL | flag-day, changes-numerics project-wide. `numerics/rng.rs:35-47` still carries the JS 16×16 split multiply with the comment "avoids the JS 32-bit float-mult overflow" — the byte-compat is still load-bearing. **Only legal once TS is the follower.** Its gating cost is the ENTIRE corpus. Benefit = modest throughput + big simplification: the weakest benefit/cost ratio in the ladder. **OPEN QUESTION (owner):** sequence it after the goldens are broad enough to be the re-baseline target, or decline it? |
| W11-7 | **commit a criterion baseline.** The benches exist (`rust/benches/{engine_chain,engine_external}.rs`, wired at `Cargo.toml:96-110`) but there is **no committed baseline**: `git check-ignore -v rust/target/criterion/engine_chain_dna4_len20_n100/p2-pre/estimates.json` resolves to `rust/.gitignore:1:/target`, and `engine_chain.rs:14` says "NOT a CI gate". ⚠ Additionally the quoted `p2-pre` figures (dna4 54 ms / protein8 840 ms) in CLAUDE.md and the bench header are **STALE BY ~2×** — re-measured 40.25 / 416.80 ms | S | if a perf lane survives at all, this is its cheapest prerequisite. Any future A/B against "p2-pre" on a fresh checkout silently has no baseline |
| W11-9 | ★ **the n=400 TKF-DP PAIR PEEL — where the runtime actually is, and the one unclosed perf question** | L | #192 MEASURED it at **≥68.5% of an n=400 chain, 31 ms/call**, and cache-hostile in BOTH layers (hit rate EXACTLY 0 below C=512 = 655 MB; `felsenstein_paired.rs:222` calls `ReversibleExp::new` directly with ~100 distinct generators over ~100 calls, so a decomposition cache misses too). ⛔ Its own finding's conclusion is "it needs a different algorithmic idea, not a cache" ⇒ this is NOT a W11-2-shaped item and the T-11 expect-neutral prior does not apply. Listed so the perf ladder's CLOSURE is complete rather than appearing mined out while its largest measured hot spot has no row |
| W11-8 | **#49 — unify the align-proposal emission on sampled params** (`override → proposalSub` hook) | L | ⚠ **its blocker IS TS.** Today it is a cross-tier behaviour change: both tiers must move together or every override-owner parity gate reds, so it costs a coordinated TS+Rust edit plus a re-baseline of ~10 owner families. After Phase 4 it is a Rust-only change plus a golden re-freeze. **Sequence it AFTER retirement.** It is a mixing INEFFICIENCY, not a correctness bug (the proposal is a free choice) |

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
| `mcmc` | `rust/tests/golden_mcmc.rs` | spawn the native binary | TS CLI (while it exists) | 4 | ⚠ **≥38 SUITES ⇒ ~150+ CELLS** per §4.0 (one per argv, not one per suite) | layers: `trajectory-digest`, `trace.tsv`, `out.sto`, `move-stats.tsv`. ★ the ExecMode control is NON-VACUOUS here |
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
| subcommand | `calibrate-weights`, `import-sidecars`, `posterior-predictive` | W1-3, W1-4 | ★ `posterior-predictive`'s PARITY half was never assigned a shape |
| library-oracle | `build-manifest`, `options-spec`, `loadmodel` | W1-6 (or W8) | re-tranched IN from R5 — their oracle is an in-process TS LIBRARY call |
| normative | `ordered-edges` | — | ⚠ **must precede TS deletion** (W2-5) |
| provenance | `import-manifest` | W1-5 | |
| refusals (**51 of 73 suites** carry one) | incl. `flag-surface`, **`latent-state-refusals` (the WHOLE suite — it is refusal-only ⇒ a native-only-layer CELL, not a rehome)**, `validate-composition` + the error halves of `score-msa` (5), `consensus-tree` (3), `posterior-predictive` (4), `model-finder` (1), `consensus-alignment` (1), `init` (1), `import` (1), `calibrate-weights` (1), `treeless-bionj` (1), `rate4site` (1) | W1-1, W1-2 | ⚠ `flag-surface`'s COMPLETE-SURFACE test becomes a pure cargo census after W8 — schedule it there |
| config-construction halves of the TWO-HOP TRIO | `parity`, `move-weights`, `trajectory-hash` | W2-7 | ★ each ALSO appears in the rehome row below — that is the W2-7 split, not a contradiction |
| REHOME not freeze | `faithfulness-nits`, `profile-mixture-siblings`, `launch` (3 cells), `branch-site-moving`, the 10-file resume family (⚠ zero-hop BOTH before and after ⇒ W3.A-9 must WRITE DOWN the continuity contract), `felsenstein-order-invariance`, `engine-history-roundtrip`, `detgemm-fingerprint-parity` (⚠ the wasm-EXECUTING half cannot rehome — W2-2), + the CROSS-TARGET halves of the two-hop trio | — | their oracle is already Rust. ⛔ `latent-state-refusals` is NOT here — see §1.2's rule |

### 4.3 `kernel` (mpmath) cells — current and planned

| Probe | Frozen now | Planned additions | Why |
|---|---|---|---|
| `reversible-expm` | gtr-dna4 t∈{1e-9,1e-5,0.3,1.0}; lg08 t∈{1e-9,1e-5,0.3,1.0}; cat189-degenerate t∈{0.3,1}; ecm61 t=0.3 **(declared red, #191, 425× over bound)**; zero-generator (Exact) | ★ **lg08 t=1e-17** (W4-1); **t>1** cells (W4-2); ecm61 t=1.0 (W4-6, ~330 KB) | nothing below 1e-9 and nothing above 1.0 exists, although #190 measured the pre-fix form **2.1e+05** wrong at 1e-17 on LG08 |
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
| `import × manifest.json` | NON-FREEZABLE — a wall-clock `timestamp` + the absolute out-dir twice | **W1-5** (fix the GENERATOR; ⛔ NOT a `volatile_fields` redaction list) |
| `resume-cross-tier` as resume cells | NON-FREEZABLE — a two-invocation question `run_cell` cannot express | **W3.A-8** (`steps: Vec<Invocation>`) ⇒ the refusal LIFTS |
| `resume-cross-tier --summed-out-msa` | ★ **KNOWN-WRONG — NEVER MINTABLE.** It pins a KNOWN TS DEFECT by design (TS writes an unresumable checkpoint, then dies `unknown StateSlot kind: 'AncestralSeqs'`) | no successor. It is a TS-defect pin and it DIES with TS. Record the defect in the W6.B register, not as a cell |
| `resume-cross-tier` legs 3 and 4 | **KNOWN-WRONG-ADJACENT — they assert a TS BEHAVIOUR**, which a golden cannot freeze without making TS immortal | capture as a RECORDED MEASUREMENT before deletion — the middle link of W3.A-10's transitivity chain |
| `launch` (3 cells) | the oracle is NATIVE ⇒ not a differential question at all | **REHOME** to cargo (§4.2) |
| the error halves of 7 suites | NON-FREEZABLE today — no stderr/exit-code layer | **W1-1 + W1-2** ⇒ **W3.A-7** |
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
| `decoding.tex` | 369 (8 labels) | ⚠ **UNRECORDED** | no written grant exists in CLAUDE.md, which CLAUDE.md itself designates as the governing record |
| ⚠ `tkfdp-reversibility-note.tex` | **782** (14 `section`/`seclabel` hits) | ⚠ **OUTSIDE THE SPEC BUILD** | ✔ **`main.tex` does NOT `\input` it** ⇒ excluding it from the build is DEFENSIBLE, but §5.1 is presented as the governance inventory of `doc/tex/` and a SECOND, LARGER file with the identical "no recorded status" problem was simply absent. ⛔ **The "all 7 `.tex`" grep scope also means the staleness / under-spec audit below never READ it** — so any claim of the form "0 hits across every `.tex`" is scoped to the build set, not the directory |

- **OPEN QUESTION (owner).** `decoding.tex` — the MEA / progressive-decoding family that W3.A's `cli`
  cells (`consensus-tree`, `consensus-alignment`) freeze against — has no recorded governance status, **and
  `tkfdp-reversibility-note.tex` (782 lines, standalone) has the same gap**. I am not asserting either is
  unexempt; only that no grant is written down. Confirm their status, or budget a proposal per edit. ⇒ **the
  honest resolution for the note is probably "standalone working document, outside the spec build", stated
  once in §5.1 so the exclusion is a choice.**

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

The analysis that led here is kept below, because the options' COSTS are what make the decision legible.

**Measured, so the decision is informed, not abstract.** ✔ **861 `\secref{…}` sites across 254 files in
`ts/` vs 44 across 19 in `rust/src/`** (~20× denser in TS); CLAUDE.md's cross-reference table is 117 rows
of which **83 cite a `.ts` file and 4 cite Rust** ⇒ **~95% of spec→code traceability is a TypeScript
artifact** (⇒ W7-1/-2). The spec also already appeals to an implementation in SIX places, inconsistently:
NAMED TS at `main.tex:3561` ("as confirmed by the criterion-free flux test … in the TypeScript
implementation"); NAMED JAX at `main.tex:8090`; UNNAMED "the reference implementation" at `main.tex:3373`,
`substitution.tex:668`, `:680`; plus `decoding.tex:24` naming an external Python reference in a comment.

| Option | What it means | Consequence |
|---|---|---|
| ★ **(A) Rust becomes the executable spec**, doctrine unchanged ("LaTeX is definitive; Rust is the bug") | ★ **CHOSEN.** Cheapest conceptually | ⚠ **and the cost is real and accepted:** Rust is the PRODUCTION engine, so the role that made TS safe — an independent implementation with no perf pressure — disappears. Every future numerics optimisation becomes a change to the executable spec, and the T4.ABS absolute oracle becomes the ONLY thing between the spec and the engine. ⇒ consequences 1 and 4 above |
| **(B) the spec becomes self-contained**: no appeal to any implementation; the frozen goldens + the mpmath oracle are the executable artifacts | no appeal to any implementation; precedent at `main.tex:8090`, where the spec names a per-appendix numerical authority **(recommended, had (A) not been chosen)** | the 3 unnamed appeals and the 1 named-TS evidence claim must each be rewritten to state the FACT rather than cite the tier (`main.tex:3561`'s flux number would become a measured constant with a provenance note, like the T4.ABS derivations) — ★ **an obligation (A) inherits anyway**, see consequence 5 |
| **(C) a third independent tier** (revive the JAX port, or treat the wasm build as independent) | preserves the differential instrument | CLAUDE.md's amended tier table already demotes JAX to "not on the critical path", and the wasm build is the SAME Rust source ⇒ this is really "revive JAX", a large standing cost |

⛔ **Two things are mechanical and are now INCREMENTS, not observations** (the decision made them so):
(i) the 861 TS `\secref` annotations are the spec's traceability and need a stated disposition ⇒ **W7-1**;
(ii) CLAUDE.md's cross-reference table must be re-pointed row by row and its own title ("to TypeScript")
changed ⇒ **W7-2**, with **W7-3** (#175) as its prerequisite. ★ The plan can USE the skew
constructively: the 44 Rust sites are the already-traceable ones, so the gap is measurable and
burn-down-able rather than open-ended.

---

## 6. Ordering, with reasoning

Sizes are **estimates**. XS ≈ <1 day, S ≈ 1–3 days, M ≈ 1 week, L ≈ 2–4 weeks, XL ≈ >1 month.

⛔ **RULE 1 — THE NUMERICS RULE, binding on the whole schedule: *no change that moves a float may land
AFTER the freeze of a cell it moves, because its certifying oracle is being deleted.*** The affected items
are **W6.A-13** and **W6.A-9** only (the other two shipped — W6.C); each names the tranche it gates in
§3 W6.A. This moves them OUT of "Phase D, in parallel with C" and INTO Phase B.

⛔ **RULE 2 — EVERY INCREMENT IS PLACED OR EXPLICITLY DEFERRED.** An earlier draft left **eleven named
increments in no phase at all, two of them HARD BLOCKERS of the deletion** (W8-4, which the plan itself
identifies as the one whose absence "breaks the web BUILD"; and W5-5, its own "largest unsized item"). The
placements below are therefore exhaustive, and **W11-2/-3/-4/-7/-9 are the only increments deliberately
left unplaced** — W11 is dotted, so they are capacity-driven, and that is said rather than implied.

### Phase A — unblock the harness and CI (≈ M)

| What | Why now |
|---|---|
| **W1-1, W1-2** (stderr/exit layer + refusal identity) | ★ **51 of 73 suites assert a non-zero exit, and not one of those assertions is expressible today.** The old plan sized this at "~27 tests over 11 suites" and filed it in batch 3; measured, it is the largest single blocked population in the programme |
| **W10-3** (encode the three tiers in CI) | ⚠ An un-passable CI means none of this programme's guards gates a merge, which is the stated reason `ci.yml` exists. Cheap, and everything after it is better protected |
| **W1-3, W1-4, W1-5, W1-7** (path normalisation, `{{outdir}}`, **`import` provenance at source**, the regen guardrail) | small, and each unblocks a named tranche. ⚠ **W1-5 was in NO phase** and it is what lifts §4.5's `import × manifest.json` refusal |
| **W4-8** (the three no-mpmath invariants) + **W4-1, W4-2, W4-3** (the XS domain-edge cells) | ★ free or XS, they would have caught the #189 class, and W4 is now load-bearing (Decision 1) |
| **W6.A-3, W6.A-5, W6.A-6** (the `--gpu` silent no-op; two one-flag gaps) | XS faithfulness repairs; `--gpu` violates a standing rule today |
| **W10-5's loss register, FIRST DRAFT** | ⛔ it is D11's artifact and it gates Phase E; drafting it early is what turns T-20 #14 from a surprise into a decision |

**Buys:** a harness that can express a refusal; a CI that can pass; the cheapest absolute checks; a written
statement of what the retirement would cost the user.

### Phase B — the two long poles start, in parallel (≈ L each)

| Track | What | Why now |
|---|---|---|
| B-1 **wasm oracle** | **W2-1** (`--dump-engine-config`) → **W2-2** (the one-number wasm-tier gate) → **W2-6** (the export census) | ★ Until this exists, deleting TS removes the wasm tier's only oracle. It also discharges the old R6 (the trajectory digest's missing second witness) and replaces `detgemm-fingerprint-parity`'s unique contribution |
| B-2 **repointing** | **W9-0** (record the epoch/resume premise) → **W9-1** (generated protocol) → **W9-5** (`capabilities --json`) → **W9-6** (exec mode in artifacts) → **W9-15** (the wasm interface, subsuming W9-2/-3/-4) → **W9-16** (the ledger determinism harness onto wasm) → **W9-7/-8/-9/-10/-11/-12/-13/-14** | ⚠ **CORRECTED, in the direction that UNDER-stated risk.** The old note said "starting the small, decision-free pieces now keeps the decision from being on the critical path" — **it does not.** W9 is a HARD BLOCKER of W10, so the W9 scope decision **IS on the critical path**: the chosen option (a) requires **W9-15 (L)** on top of W9-2 (L) / W9-3 (M) / W9-4 (L), the longest unresolved chain in the plan. Starting W9-1/-5/-6 only keeps the SMALL pieces from waiting. ★ With Decision 2 the DIRECTION is settled; what remains on the path is SCOPE. **Decide W9-15's cut by the START of Phase C**, or Phase E slips by its length |
| B-3 **in parallel, decision-free** | **W2-5** (`ordered_edges` normative freeze) | ⚠ **MUST precede TS deletion or the contract is unrecoverable.** Do it early so it cannot be forgotten |
| B-4 **in parallel** | **W8-1 → W8-1b → W8-2** (widen `OptionSpec`, decide the authored artifact, the atomic flip) → **W8-7** (the flip ORDER) → **W8-3, W8-4, W8-8, W8-9** | ⚠ **W8-3/-4 are the ACTUAL web-build prerequisites and were in no phase**; W8-4 breaks `cd web && npm run build`, so it goes LAST within W8 per W8-7. **W8-9** (the `plugin-registry-index` chain) is what makes §0 self-consistent with D1. Makes W1-6 unnecessary and turns `flag-surface` into a cargo census. **W8-5, W8-6** are XS riders |
| B-5 **in parallel** | **W5-1** (`evolmoves simulate`) → **W5-3** (the GPU / large-alignment fixture) → **W5-2** (port the flux state LUMPING) | ★ W5-1 pays three ways at size S and **GENERATES W5-3** (which is S, and was referenced in Phase D without ever being placed). ⚠ **W5-2 was in no phase** and it is what makes T4.1's one shipped stat instrument TS-free |
| B-6 **numerics, by RULE 1** | **W6.A-13** (#198) and **W6.A-9** (the trait prior fold) | ⛔ both MOVE A FLOAT, so both must land BEFORE the tranches they re-baseline (§3 W6.A's table). W6.A-9 is L and gates W3.B-4 ⇒ start it here, not in Phase D |
| B-7 **in parallel** | **W2-8** (the WGSL tier's oracle) | ★ a whole correctness tier that §0 wrongly declared a survivor; L, and invisible to every gate ⇒ it cannot be discovered later by a red build |

**Buys:** the wasm tier keeps an oracle; the WGSL tier keeps one; the descriptor authorship moves; the one
irrecoverable contract is frozen; the two float-moving repairs land before anything freezes them.

### Phase C — freeze (≈ XL, the bulk)

Order within the phase: **W3.A-1** (the two zero-cost cells, to shake out Phase A) → **W3.A-2** (the
folded/owner bulk) → **W3.A-7** (the refusal halves of 51 suites, now expressible) → **W3.A-8/-9/-10**
(the two-step shape + the resume-continuity gate + the transitivity note; ★ do these BEFORE the resume
tranche, not after, or the resume cells freeze leg 1 and the contract is lost) →
**W3.A-3/-4/-5/-6** → **W3.B-0** (⛔ the case dumper FIRST — without it W3.B-1 is XL) → **W3.B-1..5**
(`engine-logsub-parity`, sub-tranched; ⛔ never one commit) → **W3.C-1 or W3.C-2** (T-20 #6: upgrade or
declare) → **W4-4/-5/-6/-7** (the remaining absolute additions, interleaved with W3.B because for ~5 probes
they are the same work; ★ required before Phase E under Decision 1, not "as capacity allows") →
**W2-3, W2-4, W2-6b, W2-7** (⚠ all four were in NO phase: W2-3 == W4-7's probes, **W2-4** is the new `io`
family, **W2-6b** is the census that stops the 14-row table going stale, **W2-7** is the two-hop-trio split
at L — and W2 is a hard blocker of W10) → **W5-4, W5-4b** (the GPU-f32 and Throughput flux lanes, on the
W5-3 fixture).

⛔ **Frozen fixtures are ADDITIVE in this phase.** Both a golden and its live differential twin must pass.
A frozen value disagreeing with a green TS gate is INFORMATION — report it, never `golden regen` it away.

**Buys:** D4 and D6. This is the phase that makes deletion possible.

### Phase D — parity and spec, in parallel with C (≈ L–XL)

**W6.A-1/-2/-4/-7/-8/-14/-15** (the remaining Tranche-0-grade faithfulness; ⚠ **W6.A-13 and W6.A-9 have
MOVED to Phase B** under RULE 1, and **W6.A-2's declaration decision must be resolved before W3.A-2**) —
★ with **W6.A-16** (FSA pair subsampling) sequenced immediately after **W5-3**, since it is the one W6.A
item that is BLOCKED on a fixture, and that fixture is W5-3's; **W5-5** (port the DB/flux gates) — ⛔ **it
has a named phase now, and it is HERE, but Phase E CANNOT START until T-20 #2 (which of the 114 are
load-bearing) has an ANSWER**, because W5 is a hard blocker of W10 and an XL with no scope is not a plan;
**W6.B** (unported capability) driven by **D11 / T-20 #14**, with **W10-5's three-disposition register
written BEFORE any W6.B porting** so nobody ports an item that should have been a declared narrowing;
**W6.D** (the two readout/triage items) at any point;
**W7-1/-2/-3** (the traceability increments promoted by Decision 1) and **§5** starting with **S-U10**
(SEIR-PhyDyn, no proposal needed, retires a misleading sentence), then **S-S2 + S-U2 + S-S6** as one
main-body proposal, then **S-U1** (substitution.tex, no proposal) and **S-S1** (its main-body
prerequisite), then **S-U3/-U4/-U5**.

### Phase E — delete (≈ L)

⛔ **ENTRY CONDITIONS: D11's loss register approved (T-20 #14), and T-20 #2 (W5-5's scope) answered.**

**W10-1** (the deletion manifest, derived from §7) → **W10-1b** (⚠ in no phase before, and the plan names
it as a prerequisite: re-home `cli-wasm-load`'s no-silent-fallback assertion, whose SUBJECT `ts/wasm/`
SURVIVES) → **W10-2** (delete in dependency order; batch 1 = `ts/cli/` + the 53 TS-CLI-dependent
`native-cli-*` + the 17 `cli-*.test.ts` + `cli.test.ts`, atomically) → **W10-4 + W10-4b + W10-4c**
(doc migration, the roadmap F2.8 row, archive the superseded plan) → **W10-5** (task hygiene).
Gate after every batch: `cargo test --release --features cli`, `golden verify`, `cd web && npm run build &&
npx vitest run`, `npm run typecheck`, **`npx jest` (tier-1, twelve patterns)**, and an explicit
`ts/webgpu` / `ts/experiments` check.

### Phase F — after retirement, because they get cheaper (≈ M–XL)

**W11-8** (#49 align-proposal emission — a Rust-only change plus a golden re-freeze instead of a
coordinated TS+Rust edit), **W6.A-10**'s faithfulness half (it evaporates), **W11-6** (O4b, legal only once
TS is the follower).
⚠ **W11-1 (O5) is NO LONGER automatically Phase F** — see §3 W11-1: the "cheaper after Phase 4" argument
was computed against today's 28-cell estate, and post-Phase-C it is a regen of **~460 cells with no
certifying oracle** (the `kernel` family refusing `Regen` outright). T-20 #5 now presents both placements
with the right numbers; **if (a) is chosen it lands in Phase C, not here.**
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
| **O5 moves OUT of the perf plan INTO this one** | it is a reproducibility item that COSTS perf, and TS deletion removes the only broad instrument over the audit fold order |
| **The 33 ungoverned cargo fixtures get a decision, not a to-do** | they run TS-free, so they survive deletion silently as the least-trustworthy frozen data in the repo |
| **`faithfulness-nits`, `latent-state-refusals`, `profile-mixture-siblings` move from FREEZE to REHOME; `loadmodel`, `ordered-edges`, `options-spec`, `build-manifest` move from REHOME to FREEZE** | four suites each way: the old plan's R1a/R5 split was wrong in both directions |

### ★ The FIRST increment

**W1-1 + W1-2, in one commit: the stderr / stdout / exit-code layer plus the refusal-identity policy.**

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
| *(never folded into T0)* `summed-out` `ownsSubstitution` | **W6.A-2** | OPEN QUESTION (owner) — a declaration, not a fix |
| *(never folded into T0)* `tkfdp` capability-row gap | **DROPPED — already CLOSED** | ⚠ a `tkfdp` row exists at `move_classes.rs:717-733`; `:25` records it was added in Batch B2-d |
| T1.1 `--weight-timevalid-slide[-mtm]` | ✔ shipped | `c81b1ee2` |
| ≈ **shipped, no open work** (grouped so every label still LOOKS UP, without a row that says only "shipped") | T1.2 `--samples` · T2.1 `--calibrate-correction` · T2.2 `--final-target` (dense single-class) · T2.8 `--rate4site` under a rate mixture | ⚠ all four `≈` INHERITED-UNVERIFIED |
| T1.3 small flags | **W6.A-5/-6** + **W6.C** | ⚠ `--strict-input` is SHIPPED for `mcmc` (`commands/mcmc.rs:339`) but MISSING on `init`; the modelless-init trio is CLOSED |
| T2.3 `--weight-cat-profile-informed` (#146) | **DROPPED — SHIPPED** | ⚠ listed open at `:497` AND unported at R7 `:1058`. Wired at `commands/mcmc.rs:1201`, gated by `native-cli-cat-profile-informed.test.ts` |
| T2.4 `--bmtr-defer-pendant` | **W6.B** | — |
| T2.5 `--forward-memory-budget <finite>` | **W6.B** | — |
| T2.6 RASER-global × topology | **DROPPED — STALE-DONE** | ⚠ `raser` row is `TopoSet::ALL`, `msg: NO_MSG` (`move_classes.rs:464-469`) |
| T2.7 electric-monk × rate mixture (+I+Γ deferred) | **DROPPED — STALE-DONE** | ⚠ no +I+Γ guard survives in `mcmc.rs` |
| T2.9 / -b / -c MutSel + site-omega × topology | ≈ shipped; **W6.A-14** for the stale message | ⚠ the briefing's "DIRECT CONTRADICTION" resolves to byte-identical — a live `expect: 'parity'` cell at default weights outranks two prose notes. The `die()` message at `move_classes.rs:518` still asserts the retracted divergence |
| T2.9-rest CAT topology + TKF-DP co-sampling | **W6.B** | — |
| T3.1 native resume model coverage (#141) | **W6.B** | 11 families done |
| T3.2 native `--replica` model coverage | **W6.B** | — |
| T3.3 `--families` / `--shared-tree` (F2.8) | **W6.B** | XL, 0% ported. ⚠ `roadmap.md:78` reads F2.8 as nearly done because it is shipped in TS |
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
| R4 the 33 unprovenanced cargo fixtures | **W3.C** | OPEN QUESTION (owner): upgrade or declare legacy |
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
| H1 generic artifact layers | ≈ shipped (R1e batch 1) | — |
| H2 `{{outprefix}}` / `{{file:<tag>}}` | ≈ shipped | — |
| **H3** stdout/stderr/exit layer | **W1-1 + W1-2** | ⚠ **51 of 73 suites**, not ~11 ⇒ the FIRST increment |
| **H4** path normalisation | **W1-3** | — |
| **H5** `import` provenance at source | **W1-5** | ⛔ not a redaction list |
| H6 content-based non-vacuity | ≈ shipped | 5 pure predicate fns, each refusing a vacuous parameterisation |
| H7 `golden_cli.rs` + family census | ≈ shipped | — |
| H8-tokens | ≈ shipped | — |
| **H8-shim** TS reference shim | **W1-6** | ⚠ obsolete if W8 lands first |
| H9 ExecMode control absent for `cli` | shipped, premise pinned | ⚠ R1a–R1d are `mcmc`-shaped: the control APPLIES and is non-vacuous there |
| **`{{outdir}}`** | **W1-4** | — |
| *(old plan's H-A..H-F as briefed)* | H-A ⇒ **W2**; H-B ⇒ **W1-1/-2**; H-C ⇒ **W5-3/-4/-4b**; H-D ⇒ **W3.A-8/-9/-10**; H-E ⇒ **W1-7**; H-F ⇒ **W8-1..-8** | ⚠ H-C's fixture EXISTS (and must be large in BOTH dimensions, §4.4); ⚠ **H-D is given three INCREMENTS, not a restatement** — "freeze leg 1" alone asserts nothing about resume, and rehoming the 10-file resume family keeps it zero-hop (T-14), so the continuity contract needs the two-step cell shape + a cargo gate + the written transitivity argument; H-E is partly already gated; H-F is three artifacts + a fourth |

### 7.3 The optimization ladder

| Old | New | Note |
|---|---|---|
| INC-O0a CI cargo + clippy · INC-O0c ExecMode split | ≈ shipped | ⚠ O0a shipped **two** clippy steps (lib + cli), not one |
| INC-O0b trajectory-hash gate | ≈ shipped | ★ it CANNOT see a source-level audit reassociation (same source, two targets) ⇒ **W11-1**, and it is why D6 counts it as a TARGET witness only |
| INC-O0d-1/-2 direct-config driver | ≈ shipped | ⚠ infra-prereq #4 and ladder O0d still name the retired `EVOLMOVES_ENGINE` env switch |
| INC-O0d-3 Rust-direct DB re-proof | shipped, **but TS-hosted** ⇒ **W5-2** | ⚠ the plan calls it TS-independent; it imports 4 TS modules for the state lumping |
| INC-O1 dedup (items 6, 7, 8, 9, 16) | ≈ shipped | — |
| item 10 history overlay | A1+B1+B2a shipped; ⛔ **B2b REVERTED, never re-attempt**; B3 **W11** (measure first) | the item's premise was refuted by its own measurement |
| item 11 obs-table Rc + scratch pool | **W11-2** | deferred-by-directive with a recorded scoping verdict |
| item 12 topology dedup | **W11-3** | half done (`postorder_from_dir`, 51 sites); no `TreeLayout` exists |
| item 13 `build_msa` Vec-by-node · item 14 | ≈ shipped | — |
| item 15 one-serde-struct config | **W11-5** | ⚠ half done: 5 JSON string channels survive; `EngineState::new` still ~50 positionals |
| **item 17** constant-factor hygiene | **W11-2** (= task #32) | ⚠ **the O2c LABEL was repurposed**; item 17 is NOT shipped |
| item 18 RK4 generic | **W11-4** | — |
| item 19 felsenstein builder trio | **DROPPED — shipped** under Batch B2 (`likelihood.rs:630` + 3 documented wrappers) | ⚠ cosmetic artifact: the two mixture wrappers carry DUPLICATED doc paragraphs (`:812-836`, `:852-864`) |
| **item 20** degree-2 invariant-block carried-CLV peel ROOT-CAUSE repair (deferred) | **DROPPED — STALE-DONE** | ⚠ MEASURED: `grep -rn 'history_is_attach_degenerate' rust/src/` ⇒ **0** hits. The selection fallback it was about was removed by **O3a Part 1** (tasks #161/#162), so there is nothing left to restore. ⇒ a **W10-4 de-stale item**: CLAUDE.md's "Remaining P2" line still lists it |
| INC-O2a resident `ReversibleExp` · INC-O2b reattach K-hoist | ≈ shipped | ~6–7% · ~flat |
| **INC-O2c** | ⚠ **SHIPPED as the `--fast` f64x4 dot** (`87b73226`/`c1d12bb3`); the ladder text's item-17 content is **W11-2** | the briefing lists O2c as unshipped — label drift |
| INC-O2d reattach edge-peel reuse | ≈ shipped | reattach 2.18×, chain 1.76×, **bit-neutral ⇒ all tiers** |
| INC-O2e `pull_up_prob` exp hoist | ≈ shipped | 1.39× |
| INC-O3a falsy-zero root cause + perf Parts 1/2 | ≈ shipped | — |
| **INC-O3b** probspace sweep→consumer | ⚠ **SHIPPED and COMPLETE** (`:189` says so), across 3 sub-increments + tasks #156/#157 | the briefing lists it as unshipped |
| INC-O3c rayon edge-peel | ≈ shipped | 1.46× on len-400 protein reattach-only |
| ⛔ INC-O3d carried-scored / realign-winner-only | **DROPPED — DISPROVEN** (Ian, 2026-10-23) | re-proposed ≥2×. ⚠ `incremental-subst-clv.md`'s "headline win" framing is still unannotated |
| INC-O4a JSON-boundary deletion | **W11-5** | maintainability + a Phase-4 codegen prerequisite; no perf claim |
| INC-O4b drop MT19937 byte-compat | **W11-6** | XL flag-day; legal only once TS is the follower. OPEN QUESTION (owner) |
| **INC-O5** fixed audit summation order | ★ **W11-1 — MOVED OUT of the perf plan** | it CHANGES numerics and COSTS perf; its job is reproducibility. ★ TS deletion removes the only broad instrument over the audit fold order, and it is CHEAPER after Phase 4 |
| INC-O6 / items 27–29 GPU-resident | **DROPPED — MEASURED DEAD** at three levels (O6a 0.85–0.92×, O6b 0.87–1.05× across taxa 4/8/16, O6g resident-ceiling still losing at 8 and 16 taxa) | ⛔ do not re-open O6c/O6d |
| infra-prereq #5 perf harness with committed baselines | **W11-7** | ⚠ PARTIAL: benches exist, **no committed baseline** (`/target` is gitignored), and the quoted `p2-pre` figures are **stale by ~2×** |
| infra-prereq #6 shared summation-order spec | **W11-1** | no artifact exists |
| infra-prereq #7 wasm-boundary reshape | **W9-3** + **W11-5** | — |
| row 23 / §(4) "headline win" | ⛔ dropped, see O3d | the pointer is stale and still reachable |

### 7.4 Task-list labels

| Task | New | Note |
|---|---|---|
| #32 constant-factor hygiene | **W11-2** | measure-first, expect-neutral prior |
| #47 Rust-native stat tier | **W5** | on the critical path |
| #49 align-proposal emission | **W11-8** | ★ sequence AFTER retirement |
| #101 trait prior fold | **W6.A-9** | — |
| #102 Dirichlet boundary | **W6.A-10** | half evaporates at Phase 4 |
| #141 CO-6 native resume | **W6.B** | — |
| #148 "give Rust first-class standalone tests" | **W3** + **W4** + **W5** | the umbrella this plan refines |
| #164 `--summed-out-msa` under a rate mixture | **CLOSE — SHIPPED** | ⚠ superseded by `commands/mcmc.rs:2065-2110` |
| #165 descriptor source-of-truth | **W8** | — |
| #169 TS-retirement programme | **this plan** | — |
| #170 T-REF refusal inventory | **W10-5** (re-scope, do not re-run) | ⚠ has known-stale entries and predates three fix batches (incl. a written retraction of the `--calibrate` entry) |
| #174 abstraction parity | **W10-5** (convert to a per-increment review criterion) | a standing POSTURE, not a finite task |
| #175 LaTeX ↔ Rust name audit | **§5.4** + **W10-4** | ★ it is what makes CLAUDE.md's table writable at all ⇒ do it as part of the doc migration, not as a separate "later" |
| #197 domain-edge kernel cells (opened 2026-11-21) | **W4-1..6** (W4-1/-2/-3 in Phase A, W4-4/-5/-6 in Phase C) | ⚠ its framing ("every current cell sits at an ordinary parameter value") is inaccurate: the edges are ONE-SIDED. ★ **RE-RANKED by Decision 1** — the absolute tier is now load-bearing, so these are required before Phase E, not "as capacity allows" |
| #198 `log(1−κ)` cancelling form (opened 2026-11-21) | **W6.A-13**, and now in **Phase B** under §6 RULE 1 | ⚠ its stated blocker presupposes the κ range is unknown; ✔ the clap default is `args.rs:527 default_value_t = 1.0` ⇒ `U(0,1)` support, κ→1⁻ reachable with no configuration. ⛔ **NOT the same as the `log(1−γ)` microscopic-positivity finding** — different quantity (an indel-move parameter vs the TKF91 γ), different defect, and γ's is SHIPPED (W6.C). ★ It MOVES A FLOAT ⇒ it must land before every `--sample-indel` cell |
| #193 / #196 TKF91 `log γ` | **W6.C — SHIPPED** | ⚠ an earlier draft of this plan carried it as an OPEN W6.A item with an owner re-baseline question. Both the fix and the re-baseline are DONE (zero accept flips) ⇒ **close the tracker items and do not re-raise** |
| #194 `yang_gamma_rates` relative stop | **W6.C — SHIPPED** | `numerics/gamma.rs:90`; the relative-accuracy cargo test is at `:179` |

### 7.5 Items in the inventory that no old label covers

| New item | Why it is new |
|---|---|
| **W9** (the whole workstream) | the web app's compute path is the TS kernel; R8 addressed only its tests |
| **W9-1/-4/-5/-6/-7** | the five requests in `doc/plans/desktop-native-engine-requirements.md` appear in NO tranche |
| **W9-8** (`ts/ledger/epoch.ts`) / **W9-9** (MCP) | kernel-bound consumers named nowhere |
| **W9-11** (web vitest), **W9-10** (Playwright determinism) | a fifth oracle tier absent from R1–R9 |
| **W9-13** (the unused generated wasm `.d.ts`) | 134 typed exports on disk, 9 hand-written interfaces instead |
| **W9-12** (`ts/browser.ts` dead + asserting a false invariant) | — |
| **W10-3** (CI tiers) | CI as configured cannot pass |
| **W6.A-4** (`marginal-likelihood` −36 flags, 7 renamed) | the COMPLETE-SURFACE test probes `mcmc` only |
| **W6.A-7** (clap defaults vs spec defaults) | nothing guards ~375 scalars; one live divergence found |
| **W6.A-8** (widen the surface test) | the mechanism that would have caught W6.A-4/-5/-6 |
| **W5-1** (`evolmoves simulate`) | — |
| **W5-2** (port the flux state lumping) | T4.1's shipped instrument has a TS leg |
| **W2-5** (`ordered_edges` normative freeze) | ⚠ irrecoverable after deletion |
| **W4-8** (the three no-mpmath invariants) | free, and would have caught #189 |
| **W3.A-8/-9/-10** (the two-step cell shape, the resume-continuity cargo gate, the transitivity note) | the old plan pushed the two-invocation question onto the R9 refuse-list, so the resume CONTINUITY contract over 11 shipped families had no successor at all |
| **W6.A-16** (FSA pair subsampling) | a LIVE native-vs-TS divergence found by the SPEC audit (`spec-s4`), invisible to every gate, with no increment in any tranche |
| **W6.D-1/-2** (the `errorCounts`/`strictMoves` fault channel; the burn-in adaptation residue) | a readout that disappears silently, and an unmeasured residue |
| **W10-1b** (re-home `cli-wasm-load`'s no-silent-fallback assertion) | ★ its SUBJECT (`ts/wasm/`) SURVIVES Phase 4; deleting the suite would un-enforce T-17 for every Node entry point |
| **W10-4b** (the roadmap F2.8 row) / **W10-4c** (archive the superseded plan, annotate `incremental-subst-clv.md`) | the doc-hierarchy policy and the ⚑ "update these together" rule, neither of which the old plan's doc item covered |
| **W11-9** (the n=400 TKF-DP pair peel) | ≥68.5% of an n=400 chain, measured, with no row in the perf ladder |
| **W2-8** (the WGSL/WebGPU tier's oracle) | ★ 18 of 21 `run-*.ts` have a TS-kernel oracle, 13 are wired into `test:webgpu`, and the tier is in NEITHER typecheck NOR jest NOR CI — so §0 declared a survivor that dies with the kernel, invisibly |
| **W8-1b** (DERIVE the options spec from clap) / **W8-9** (the `plugin-registry-index` chain) | the H-F window was undesigned: `toEqual` is symmetric so "flip the direction" is a no-op, the Rust `OptionSpec` reads 6 of 10 keys, and no increment said where the AUTHORED artifact lives |
| **W9-15** (the wasm interface) / **W9-16** (the ledger determinism harness onto wasm) | Decision 2's residue: the Rust functions exist, the INTERFACE does not — and bucket (c)'s determinism harness asserts KERNEL reproducibility, so it must call wasm |
| **W3.B-0** (the TS-side engine case dumper) | without it W3.B-1 is a hand transcription of 122 blocks whose fixtures are constructed in TypeScript, i.e. XL not L |
| **W7-1/-2/-3** (spec→code traceability onto Rust) | promoted from an observation to increments by Decision 1; #175 is now ON this path |
| **D11 / T-20 #14** (the capability LOSS REGISTER) | the deletion was not gated on feature parity at all — no D-condition, no graph edge, no open question |
| **§4.5** (the refusal register) | R9's KNOWN-WRONG entries had no destination |
| **W8-4** (`web/public/registry.json`) / **W8-5** (kernel-provenance) | two generated artifacts outside H-F |
| **§5.4 N2/N3** (notation hazards) | — |
| **the 299 pure-TS kernel/plugin unit suites (~2292 blocks)** | ★ the largest single population in the estate and absent from R1–R9. **OPEN QUESTION (owner):** which of their assertions must be re-established in Rust (W3/W5 cover the differential and statistical ones; the per-plugin spec-faithfulness unit assertions are a third category with no named home) |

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

**T-20 — scope reductions, re-baselines and main-body LaTeX amendments are the owner's call.** ⇒ **Do not
resolve one by proceeding.** The plan marks **13** of them, in rough order of consequence. ⚠ **Three are
now DISCHARGED and must not be re-raised:** the TKF91 `log γ` re-baseline (#193/#196, shipped with zero
accept flips); **#1** (the web repointing — *"the web will just import Rust"*, owner 2026-11-21, §3 W9);
and **#3** (the executable spec — *"Rust is the new executable spec"*, owner 2026-11-21, §5.5). Two are
NEW (#14; the `ownsSubstitution` sequencing folded into the existing #7). Net: **12 open.**

| # | Question | Where |
|---|---|---|
| ~~1~~ | ★ **DECIDED (2026-11-21): repoint the web worker at the wasm engine.** The web stays TypeScript; the TS KERNEL goes. Residual question is SCOPE, now **W9-15**'s cut — not direction | §3 W9 |
| 2 | ★ Which of the 114 `_stat_`/`_ultrastat_` suites must be re-established in Rust, and what is written off? ⛔ **Phase E cannot START without an answer** | §3 W5-5 |
| ~~3~~ | ★ **DECIDED (2026-11-21): Rust becomes the executable spec**; LaTeX stays definitive and its amendment rule is unchanged; the mpmath oracle is the third corner ⇒ W4 is load-bearing and W7-1/-2/-3 exist | §5.5 |
| 4 | ★ Which assertions of the 299 pure-TS kernel/plugin unit suites (~2292 blocks) need a Rust home? | §7.5 |
| **14** | ★★ **Ship the retirement with NAMED CAPABILITY LOSSES, or FUND W6.B?** This is D11, and it is the largest decision in the plan — it dwarfs several already on this list. Funding it puts `--families` (XL, 0% ported) ON the critical path and slips Phase E by months; not funding it means the retirement NARROWS the product, which CLAUDE.md's faithful-port directive forbids. ⇒ the three-disposition register (PORT / PERMANENT NARROWING / DROPPED-BECAUSE) is the artifact either way | §0 D11, §3 W6.B |
| 5 | O5: canonicalise and write down the Audit fold order, or accept the narrower instrument? | §3 W11-1 |
| 6 | The 33 ungoverned cargo fixtures: upgrade (L) or declare legacy by name (S)? | §3 W3.C |
| 7 | Should `summed-out` declare `ownsSubstitution`? (flipping it newly refuses `--summed-out-msa --gtr`) ⛔ **answer it BEFORE W3.A-2** — a frozen parity cell would become a frozen refusal cell, i.e. a different question | §3 W6.A-2 |
| 8 | `decoding.tex`'s governance status is unrecorded — confirm, or budget a proposal per edit? | §5.1 |
| 9 | O4b: drop the MT19937 byte-compat RNG after the goldens are broad enough, or decline? | §3 W11-6 |
| 10 | Adopt the generated wasm `.d.ts` (needs a build step or a committed copy, `/pkg` is gitignored)? | §3 W9-13 |
| 11 | Refusal identity: needle-set + exit code (recommended), or byte-frozen stderr? | §3 W1-2 |
| 12 | A=61 ECM at a second `t` — worth ~330 KB? | §4.3 W4-6 |
| 13 | The `io` family: in-process `golden_io.rs` (recommended) or a `__parse-*` debug trio? | §3 W2-4 |

⚠ **Not an owner question, a MEASUREMENT obligation** (so it is not costed onto the decision list):
the `--gtr --invariable --gamma 4` 1-ULP residual in §4.5 must be re-checked against task #184's
recorded close before its cell is minted or refused. Measure; do not inherit either answer.

---

### ⚠ One review finding DECLINED, with the measurement that overturned it

A reviewer reported S-S3's / W6.A-16's TS citations as off by two — "`pair_selection.ts:120` is
`const D = args.targetDegree ?? AUTO_TARGET_DEGREE` and `:121` the `selectPairsErdosRenyi` call". ✔ **MEASURED
(`grep -n 'AUTO_TARGET_DEGREE\|selectPairsErdosRenyi(args.nSeqs, args.rng, D' ts/fsa/pair_selection.ts`):
they are `:118` and `:119`** — exactly as the plan states. `:33` (`AUTO_TARGET_DEGREE = 22`) and `:106`
(`fullThreshold ?? 16`) also verify exactly. **The plan is correct and the citation is unchanged.** Recorded
because S-S3 is this plan's strongest single port-defect finding, so a future reader who has seen the
reviewer's note should not "fix" a correct line number back to a wrong one.
