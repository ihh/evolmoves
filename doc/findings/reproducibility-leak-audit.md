# Reproducibility-leak audit — the audit-tier MCMC trajectory

**Date:** 2026-07-08 · **Branch:** `evolbrew-param-sampling` (base `fbf4040a`) · **Scope:** the
trajectory-affecting kernel only (`mcmc.ts`, `mcmc-runner.ts`, `ts/moves/*`, term operators under
`substmodels/ cluster/ timetree/ phylogeo/`, `felsenstein.ts smide.ts tkf.ts hmm.ts submat.ts priors.ts
history.ts tree.ts msa.ts envelope.ts pairalign.ts sequence.ts`). Excludes `io/ cli/ web/ experiments/
__tests__/ webgpu/ wasm/` shims and the server/ledger indexer.

## Goal / invariant

The audit-tier trajectory must be a **pure function of `(manifest = model+data+N+seed)` and
`(checkpoint = history+extra+rngState+moveState)`**. Any other input that changes the trajectory (or its
length, or the resume→continue equivalence) is a leak.

## TL;DR — prioritized "fix these first"

1. **`mcmc-runner.ts:3624` wall-clock cap truncates the trajectory** (LEAK — highest priority). Default
   `maxWallClockSeconds = 1800`. On a slow machine a long audit chain hits the cap and stops at fewer than
   `N` iterations ⇒ a **different final checkpoint** than a fast machine. The cap-hit point is a function of
   ambient CPU speed, not of the manifest. **Fix:** the audit tier must set `maxWallClockSeconds: Infinity`
   (and `shouldStop: undefined`), OR the manifest must record the exact stop iteration so the entry is
   "ran to iter K" rather than "ran N iters". `targetESS` stopping is *not* a leak (ESS is a pure function
   of the trajectory) — only the wall-clock/`shouldStop` truncations are ambient.
2. **`submat.ts:269` `EVOLMOVES_DISABLE_EIGEN_EXPM`** (LEAK-class env var). Forces the JS `math.expm`
   (iterative QR) path for matrix exponentiation, which the code itself documents as
   "cross-engine-NONDETERMINISTIC". Changes both the numeric result (vs the WASM eigendecomp) and
   cross-engine determinism. Default-off, diagnostic. **Fix:** assert-off in the audit tier / capture in
   the manifest env-fingerprint. (See also the related tier note below: even with the env var unset, a
   *non-reversible* Q or non-positive π silently falls back to the same `math.expm` path — a
   WASM/tier-layer determinism dependency, out of scope here but worth a manifest note.)
3. **`cluster/dynfield-repair.ts:146` `DYNFIELD_REPAIR_AGENT_VERSION`** (LEAK-class env var). When `='1'`
   it switches to the "broken" incomplete `correction`/`classRatio` — i.e. it **changes `logHR`**, hence
   the accept/reject decision, hence the trajectory. Default-off, labelled "NEVER set in production."
   **Fix:** assert-off in the audit tier / capture in the manifest env-fingerprint.
4. **`priors.ts:239/264` StringMap/RealMap codec — latent integer-key round-trip hazard** (NEEDS-REVIEW,
   defensive). `deserialize` rebuilds the Map via `Object.keys(obj)`. For **integer-like** string keys, JS
   spec reorders them numeric-ascending ahead of string keys — so a *resumed* Map's iteration order could
   differ from the *live* insertion order. Today this is **safe** because every persisted slot's keys are
   non-integer-like (`columnCoordsKey` → `'K…'`-prefixed; `tree.*` slots are excluded from the snapshot
   entirely), so no divergence exists. But a **future** slot keyed by a bare integer string that is
   iterated in a trajectory-affecting way (RNG order / ordered float sum / decision) would silently break
   resume↔continue equivalence. **Fix:** make the codec canonicalize (e.g. sort keys on serialize) or
   assert keys are non-integer-like.

## Prong 2 — differential test results (all bit-identical ⇒ no *confirmed* runtime-ambient leak)

Throwaway harness (deleted) ran a ~250–400-iter `runMCMC` exercising alignment (AlignSubtree) + topology
(PruneGraft/PruneGraftAlign/NNI) + branch-length (TreeScale/BranchSlide) moves, hashing the final
`ChainState` via the ledger's `hashChainState`.

| Perturbation | Result |
|---|---|
| Same vector run twice (per-engine determinism) | **Identical** |
| `LANG=en_US.UTF-8 TZ=America/New_York` **vs** `LANG=C LC_ALL=C TZ=Asia/Kolkata` (separate node processes) | **Byte-identical** hashes (`a7583934…` and `ec851639…`) |
| Ambient env flip mid-process (`LANG/LC_ALL/TZ` + an unrelated `EVOLMOVES_*` var) | **Identical** |
| **Tie-prone fixture** (4 taxa, all branch lengths = 0.1; duplicate/identical sequence columns) run twice | **Identical** |

Interpretation: locale/timezone do **not** affect the trajectory (confirming `localeCompare` is
off-trajectory and `Date`/`TZ` touch only wall-clock+timestamps). The tie-prone fixture surfaced **no**
sort/Map order divergence — consistent with the static finding that JS `.sort` is spec-stable across
V8/JSC and Map/Set/Object iteration order is spec-deterministic across engines. **No leak that fires under
default config was differentially reproduced.** The confirmed leaks (#1–#3) are *ambient/config inputs*
(wall-clock time, opt-in env vars) that the harness does not exercise by default.

## Prong 1 — full static findings table

### Time (`Date.now` / `performance.now` / `new Date`)
| File:line | Category | Justification |
|---|---|---|
| `mcmc-runner.ts:3624` (`Date.now()-start > wallClockCapMs` → `break`) | **LEAK** | Truncates trajectory by wall-clock time. See fix #1. |
| `mcmc-runner.ts:3525` (`wallClockStartMs`) | LEAK (same defect) | The start timestamp feeding the cap. |
| `mcmc-runner.ts:3582` (`timestampMs` in snapshot) | BENIGN | Snapshot metadata; resume uses history+extra+rngState, not the timestamp. |
| `mcmc-runner.ts:3646,3786` (`_moveT0`, `_moveDt`) | BENIGN | Feeds only per-move timing stats (`wallByMove`, `bumpPerf`) — diagnostics, never the trajectory or adaptation. |
| `mcmc-runner.ts:3620` (`config.shouldStop?.()`) | NEEDS-REVIEW | Cooperative-cancel callback (browser Stop button). `undefined` in a headless audit re-run ⇒ no-op. A leak only if the audit tier injects a stop tied to ambient UI state — it must not. |

### Non-seeded randomness (`Math.random`, crypto)
| File:line | Category | Justification |
|---|---|---|
| `tkf.ts:1890,1960`, `smide.ts:657` (`() => Math.random()`) | BENIGN | JSDoc comment examples only — not executed. |
| (crypto/randomUUID/randomBytes/getRandomValues) | — | **None found** in scope. |

### Locale-sensitive ops (`localeCompare` / `Intl` / `toLocale*`)
| File:line | Category | Justification |
|---|---|---|
| `mcmc.ts:2345` (`initialSampledPathsArr.sort((a,b)=>a[0].localeCompare(b[0]))`) | BENIGN (flag) | Sorts the **diagnostic** `AlignSubtreeBreakdown.initialSampledPaths` only; consumes no RNG and never feeds `logHR` or `history_prime`. Differentially confirmed off-trajectory (locale flip → identical hash). Still, `localeCompare` is locale-dependent — if this breakdown is ever hashed/persisted, it becomes a leak. Recommend replacing with a code-unit compare (`a<b?-1:a>b?1:0`). |
| (other `Intl`/`toLocaleString`) | — | **None found** in scope. |

### Sorts with a non-total-order comparator (tie-order)
JS `Array.prototype.sort` is **stable** (ES2019, V8+JSC), so equal-comparator elements keep input order —
deterministic across the two engines *provided the input order is deterministic*. Numeric-comparator sorts
on distinct keys have no ties. All sorts below are BENIGN for that reason; the ones with a `||0` tiebreak
are called out as NEEDS-REVIEW only in the narrow sense that they *rely* on stable-sort + deterministic
input (both hold here).

| File:line | Comparator | Category | Justification |
|---|---|---|---|
| `mcmc.ts:47,60,72,96,2340,2903,2914` | `(a,b)=>a-b` on node/branch ints | BENIGN | Distinct integers ⇒ total order. Lines 60/96 deliberately sort **before** an RNG pick/shuffle to canonicalize. |
| `mixdom.ts:160`, `pair-marginal.ts:145`, `dynfield-hr-accum.ts:79`, `msa.ts:287`, `pairalign.ts:29` | `(a,b)=>a-b` numeric | BENIGN | Distinct-key numeric sorts (node ids / positions). |
| `substmodels/{raser,codon-site-omega,branch-site-omega,raser-persite}.ts` (cache-key builders) | `(a,b)=>a[0]-b[0]` on BranchKey | BENIGN | Distinct branch keys ⇒ total order; builds a deterministic fingerprint string. |
| `mixdom-colorder.ts:65` | least-leaf-label string `<`/`>` | BENIGN | Sibling subtrees have disjoint leaf sets ⇒ distinct minima ⇒ no ties; code-unit compare (not locale). |
| `cluster-likelihood.ts:40`, `reassign.ts:424,425,443` | default `.sort()` | BENIGN | Default sort = UTF-16 code-unit order = engine-independent (not locale). |
| `coalescent.ts:106,109`, `birth-death.ts:137`, `fbd.ts:175`, `bdsky.ts:238`, `mascot.ts:84`, `bdmm.ts:325` | age with `||`-tiebreak (can return 0) | NEEDS-REVIEW → BENIGN | Ties only for exactly-equal-age + equal-type events; stable sort preserves the (deterministic, tree-traversal-built) input order identically across engines. Float-sum order over equal-age intervals is therefore fixed. No divergence observed. |
| `mcmc.ts:2345` | `localeCompare` | see Locale row | Diagnostic only. |

### `process.env` reads
| File:line | Var | Category | Justification |
|---|---|---|---|
| `submat.ts:270` | `EVOLMOVES_DISABLE_EIGEN_EXPM` | **LEAK** | Switches matrix-exp algorithm to the cross-engine-nondeterministic `math.expm`. Fix #2. |
| `cluster/dynfield-repair.ts:146` | `DYNFIELD_REPAIR_AGENT_VERSION` | **LEAK** | Changes `logHR` (the "broken" correction). Fix #3. |
| `mcmc.ts:1125`, `felsenstein.ts:404`, `cluster/dynfield-kernel.ts:332,352` | `EVOLMOVES_DISABLE_WASM` | out-of-scope (tier) | TS↔WASM tier selection; the tier audit's concern, not the trajectory scope. Both are f64 and expected bit-identical. |
| `mcmc.ts:1006,1135`, `substmodels/mixfrag.ts:396` | `EVOLMOVES_DISABLE_{PREFELS,COLUMN,MIXFRAG}_CACHE` | BENIGN | Pure memoization toggles — a correct cache returns the same value as a fresh compute; no algorithm change. (Assumes cache-key correctness, a separate correctness property.) |
| `mcmc.ts:2105` | `ALIGNSUBTREE_DIAG_CAPTURE_INPUTS` | BENIGN | Diagnostic capture; source comment "algorithm body is unaffected either way"; reads `getCallCount` (does not advance RNG). |
| `cluster/dynfield-kernel.ts:360` | `EVOLMOVES_DYNFIELD_PARITY_ASSERT` | BENIGN | Assertion only. |
| `cluster/reassign.ts:464,481` | `TKFDP_DECLINE_COUNT` | BENIGN | Increments a `globalThis.__decline` diagnostic counter; does not alter flow. |

### Map/Set/Object iteration feeding a decision / RNG / hash
Key fact for the **cross-engine** ledger (V8 Node vs JSC Safari): ECMAScript mandates Map/Set iterate in
**insertion order** and Object own-key order is **integer-keys-ascending then string-keys-insertion** —
both spec-deterministic and identical across engines. So iteration order is *not* a cross-engine leak in
JS (unlike Go maps / old Python dicts). The residual risks are (a) the **serialize→deserialize** reorder
of integer-like Object keys (finding #4), and (b) insertion order that is itself non-deterministic — none
found.
| File:line | Category | Justification |
|---|---|---|
| `priors.ts:239,264` StringMap/RealMap `deserialize` via `Object.keys` | NEEDS-REVIEW | Integer-key round-trip hazard — see fix #4. Safe today (all keys `'K…'`-prefixed or `tree.*`-excluded). |
| `priors.ts:281`, `mcmc-runner.ts:3573,4110` `Object.{keys,entries}` on `extra`/`acceptanceCounts` | BENIGN | Slot names are `kind`-prefixed strings; acceptanceCounts keys are move-type strings. Non-integer-like ⇒ insertion order preserved; used for serialization/reporting, not RNG. |
| `tree.ts:312` `mrca` `S.values().next()` | BENIGN | Picks an arbitrary start member, then climbs; the returned MRCA is the unique answer, independent of which member was picked. |
| `mcmc-runner.ts:3821,3822` `GetTreeNodes(...).values().next()` | BENIGN | Root pick for RF-displacement **diagnostic**; RF is root-invariant. |
| `cluster/reassign.ts:345,617` `for..of partition` | BENIGN | Keys are `columnCoordsKey` (`'K…'`, non-integer-like); builds key-lookup helper maps (order-independent set ops). Block-size arrays fed to `crpLogDensity` come from iterating the deterministic `ctx.msa` array, not the Map. |

### Async RNG interleaving (the `ForkedRng` concern)
| File:line | Category | Justification |
|---|---|---|
| `mcmc-runner.ts:619,2418,2634,2639,2861` `Promise.all(...)` | BENIGN | Each mapped op is a **pure, RNG-free** scorer (`scoreDatedEdge`/`scoreCarriedEdgeSub` — deterministic likelihood eval, no `rng` param), placed at a fixed array index. RNG is consumed **sequentially after** the `Promise.all` resolves (`pickProportionalLog(rng,…)`, `Math.floor(rng()*…)`), in a fixed order. Resolution order cannot affect draws. The `ForkedRng` brand (rng.ts) enforces "fork before an async RNG consumer" as a compile-time obligation, so a stream-sharing hazard is a build error, not a latent leak. |

### Module-level mutable state
| File:line | Category | Justification |
|---|---|---|
| `felsenstein.ts:60,61` `_felsWasmShim`, `_injectedShim` | BENIGN | WASM-shim injection (tier/backend); f64 parity, not a trajectory branch. |
| `mcmc-runner.ts` `setForwardMemoryBudget`/`setGpuPolicy` (run-scoped, restored in `finally`) | BENIGN / NEEDS-REVIEW | Run-scoped globals restored after each run. `forwardMemoryBudget` selects linear- vs quadratic-space SMIDE Forward — **must be bit-identical** (same math, different memory layout); if ever not, it is a config-driven leak. Recommend a standing linear-vs-quadratic bit-identical regression if not already pinned. |
| module-scope memo caches (prefels/column/exp) | BENIGN | Per-process, key-correct ⇒ a fresh audit process starts empty and repopulates identically; cache hit ≡ fresh compute. |

### Transcendental drift (raw `Math.*` off the `Util.*` seam)
- The native-transcendental lint (`detmath-seam-guard.test.ts`) is **green with a zero widening backlog** —
  every chain-eligible file routes `exp/log/pow/sin/cos/…` through `Util.*`. Verified.
- **Gaps the lint does not cover, checked manually here — all clean:**
  - The `**` exponentiation operator (≡ `Math.pow` for non-integer exponents): **none** in scope (the one
    `**` hit is inside the codon-translation string literal in `codon.ts:111`).
  - Destructured/aliased Math methods (`const {exp}=Math` / `const log=Math.log`): **none** found.
  - `Math.{sqrt,abs,floor,…}` are IEEE-754 correctly-rounded ⇒ deliberately not flagged (bit-identical).
- **Recommendation:** widen the lint regex to also catch the `**` operator and `= Math.<fn>` aliasing so a
  future such usage can't slip the seam.

## What is provably NOT a leak (so the reviewer can skip re-checking)
- Locale / timezone / ambient env (except the two opt-in env vars above) — differentially confirmed.
- Sort tie-order and Map/Set/Object iteration order — spec-deterministic across V8/JSC; tie-prone fixture
  confirmed identical.
- `targetESS` auto-stop — a pure function of the (deterministic) trajectory.
- Async `Promise.all` scorers — RNG-free; RNG consumed sequentially; `ForkedRng` brand enforced.

## Suggested follow-ups (no production edits made here)
1. Audit-tier run config: force `maxWallClockSeconds: Infinity`, `shouldStop: undefined`, and assert the
   three trajectory-affecting env vars (`EVOLMOVES_DISABLE_EIGEN_EXPM`, `DYNFIELD_REPAIR_AGENT_VERSION`,
   and — for the tier boundary — `EVOLMOVES_DISABLE_WASM`) are unset; capture the env-fingerprint in the
   manifest.
2. Harden the StringMap/RealMap codec (sort keys on serialize, or assert non-integer-like) to close the
   latent resume-reorder hazard (#4).
3. Widen the transcendental lint to the `**` operator and `= Math.<fn>` aliasing.
4. Replace the `localeCompare` diagnostic sort (`mcmc.ts:2345`) with a code-unit compare for hygiene.
