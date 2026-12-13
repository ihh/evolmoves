# Design proposal: incremental substitution likelihood (per-branch CLV reuse) for regraft candidate scoring

Status: PROPOSAL (design + implementation plan; no code beyond the measurements cited).
Author/date: 2026-07-15.
Related: `doc/findings/baliphy-movesec-timing-2026-07-14.md` (the profile + BaliPhy head-to-head),
`ts/carried-clv.ts` (`makeCarriedCLVScorer`), `ts/reattach-marginal.ts` (`contentKeyedWholeTreePeel`,
the BMTR whole-tree peel), `ts/mcmc.ts` (`computeLogSub`). Memory: `carried-clv-scorer`,
`STOP-baliphy-is-not-magic`.

## 0. Non-magic framing (read first)

Our reattach move and BaliPhy's SPR are the **same algorithm**: Gibbs-∝-likelihood SPR — score candidate
attachment points by a likelihood weight, select ∝ weight, MH-accept. There is **no structural trick**.
Reading `sample-topology-SPR.cc` (`SPR_search_attachment_points`) confirms BaliPhy scores **every**
candidate edge with the carried-alignment likelihood, exactly as we can (`scoreCarriedEdgeSub` /
`--bmtr-no-realign`). The only thing BaliPhy has that we don't is a **per-branch CLV cache** (`cache(int b)
→ Likelihood_Cache_Branch`, `parameters.H:113`): moving the pruned subtree between adjacent branches
invalidates only the branch CLVs on the moved path, so each candidate's full likelihood is an incremental
delta, not a whole-tree peel. "Realign only the winner" is a config knob, not a BaliPhy advantage; the
speed is the cache.

**This proposal is about that cache, and nothing else.** It does not change the move, the target, or the
proposal (except in the explicitly-flagged DB-relevant Option 2).

## 1. Motivation (grounded in the profile)

Current per-candidate cost, `batchReattach` N=32 on globins (`doc/findings/…`, current code):

| phase | % of move | per-candidate work |
|---|---|---|
| reverse density (`logSplitAndAlignProbDecomposed`) | 22% | BuildMSA(h′) + peel |
| full-tree likelihood of h′ (`logTarget` + Felsenstein) | 22% | **whole-tree `computeLogSub` per candidate** |
| forward realign (`SplitAndAlign`) | 13% | per-candidate realign |
| seqm peel (`fels-secondary`) | 3% | ← already amortized by the BMTR whole-tree peel |

The 22% "full-tree likelihood" recomputes **every branch's CLV for every candidate**, even though the
contracted tree `T′` (everything except the pruned subtree `x`) is identical across candidates and only
the attachment neighbourhood changes. That redundant recompute is the ~b× (b = #branches ≈ 17 here) we
pay and BaliPhy doesn't.

## 2. The key realization: the primitive already exists, in the wrong (slow) form

`makeCarriedCLVScorer` (`ts/carried-clv.ts`) is **already the up-down decomposition** BaliPhy uses:

- It peels the pendant subtree `X` **rooted at `x`** (`prefelsX = precomputeFelsensteinParams(sub, …, x)`),
  giving `x`'s CLV — **candidate-invariant** — cached in `xMsgCache`.
- It runs an **up-down pass of `T′`** (`upPass → restAtP`) giving every edge's directional messages in one
  sweep — candidate-invariant (`T′` is fixed).
- Per candidate edge `(l,n)` it **combines at `m`** in O(A²): `logPi[s] + downMsg[s] + restMsg[s] + xMsg[s]`.
- It is **parameterized by the rate matrix** `sub`, so it already works for any plain-Q model (base, GTR,
  empirical, GY-M0, MutSel) — see §6.

It is correct: `carried-clv-parity.test.ts` pins it to `pruneGraftCarriedLogSub` at 1e-9, and I re-verified
9e-13 on globins. **But it is measured 1.7× SLOWER than the full re-peel** (globins leaf prune, 14
candidates: full re-peel 243 ms/move vs scorer 418 ms/move), because:

1. **Sorted-string content keys** (`key()` builds `"${v}:${sym}"` sorted+joined per column) for
   `colProbCache` / `xMsgCache` — the same killer the BMTR peel work already diagnosed and fixed with the
   O(1) packed leaf key (`columnLeafKeyPacked`).
2. **Log-space `pullUp`** (per-cell `logSumExp`) + mathjs `.toArray()` — the slow path, while the full
   re-peel it competes with uses the **fast WASM/probspace Felsenstein** (~17 ms/candidate).
3. For a **leaf** prune, `x` is present in ~150/159 columns, so the candidate-invariant (x-absent) fraction
   is small; most reuse comes from the up-down `restAtP` messages, not the column caches.

So the engine is right; the arithmetic tier is wrong. The whole task is to move it onto the fast tier —
exactly the transform that took the BMTR whole-tree peel from 7.5× a re-peel to bit-parity + a net win.

## 3. Rooting: do we benefit from rooting at x? (yes — two ways)

**Yes, and we already do it for the pendant.** The reuse-maximizing rooting places the "fixed" and "varying"
parts on opposite sides of the moving attachment:

- Root the **pendant subtree at `x`** ⇒ `x`'s inside CLV is computed **once** and reused for every candidate
  (already done: `prefelsX` rooted at `x`). This is the direct analogue of BaliPhy's "attachment node keeps
  its name … we always peel up to this node."
- The **contracted tree `T′`** is scored by an **up-down (inside-outside) pass** — root-agnostic under a
  reversible Q — which yields every edge's directional message in one sweep. BaliPhy's "root at the moving
  attachment node" ≡ our "read the up-down message at the candidate edge."

There is a **second** rooting benefit, for the general `computeLogSub` cache (§6): the dirty CLV set is the
path from the changed region **to the root**. `computeLogSub` today roots at `max(node id)` (a fixed,
arbitrary node), so the dirty path runs the whole way to `max` — worst case. Rooting **near `x` / the
attachment** shortens the dirty path to O(depth-of-attachment), the same reason BaliPhy roots at the moving
attachment node rather than a fixed root. So: root the pendant at `x` (reuse `x`'s CLV) **and** root the
incremental peel near the attachment (shrink the dirty set).

## 4. Design

### 4.1 Phase 0 — fast up-down carried scorer (the de-risking core)

Rewrite `makeCarriedCLVScorer`'s hot loop onto the fast tier, reusing the BMTR peel machinery verbatim:

- Replace the sorted-string `colProbCache` / `xMsgCache` keys with the **O(1) packed key**
  (`columnLeafKeyPacked`, bit-parity-preserving) — the fix already proven in `reattach-marginal.ts`.
- Replace log-space `pullUp` + `logExpMatrixBlocks(mathjs)` with the **probspace** `pullUpProb` /
  `flatProbExp` + rescale from `reattach-peel-probspace.ts` (bit-parity ~1e-12).
- The up-down pass is exactly `contentKeyedWholeTreePeel`'s inside+outside sweep — factor it so both the
  seqm PSWM (already shipped) and the full carried `logSub` read from one sweep.

**Gate:** bit-parity (≤1e-9) vs `pruneGraftCarriedLogSub` (the existing parity test, extended to globins/
protein), AND a **measured net win** vs the full re-peel at the real fixture — because the current version
LOSES, this gate is mandatory before any wiring (the lesson from three prior failed perf premises this
session). Target: below the ~17 ms/candidate full re-peel, i.e. the up-down sweep + O(cols)/candidate combine
beats N independent WASM peels for N ≥ some small K*(b) (the same crossover analysis as the peel work).

**Go/no-go MEASURED (2026-07-15, globins leaf prune, 14 candidates) — GO.** The diagnosis corrects the
"string keys are the killer" assumption above; a clean bisection (setup vs first-vs-subsequent candidate,
uninstrumented) found:
- Scorer setup: **3.5 ms** (cheap — not the cost).
- **First `scoreEdge`: ~233 ms** — fills the up-down caches, done per-column in **log-space** (`computeFelsensteinMatrix`
  + log-space `upPass` per distinct column). This is the sweep, and it is ~14× a single WASM peel.
- Each subsequent `scoreEdge`: **~13 ms** (the cached combine: 2 log-space `pullUp(half)` per x-present column).
- Total: 233 + 13×13 = **~402 ms** vs the full re-peel's **~244 ms** ⇒ 1.7× slower, all of it the log-space sweep.
- **The fix, measured:** `contentKeyedWholeTreePeel(T′, Q)` — the probspace whole-tree inside+outside sweep
  already built for BMTR — does the same sweep in **36.6 ms (6.4× faster** than the 233 ms log-space sweep).
- **Projection:** probspace sweep 37 ms + probspace combine (~4 ms/candidate) ≈ **90–150 ms vs 244 ms
  ⇒ ~1.6–2.6× win**. Sweep is measured; the combine port is the build's own measurement. String keys (0.5 ms)
  and the mathjs matrix-exp (`half`, cached, 0.2 ms) are NOT the cost — do not chase them.

So Phase 0 is: reuse `contentKeyedWholeTreePeel` for the sweep, port the per-candidate combine (the
`down`/`restAtP` → midpoint propagation + x-pendant fold + column sum) to probspace (reuse
`pullUpLogViaProb` / `midpointColumnPSWMForSplitFromPeel`-style machinery), assemble the full carried
`logSub`. Both sweep and combine must be probspace — the sweep is the big lever (233→37) but the log-space
combine (13 ms/candidate ≈ the WASM full peel's 17 ms) also has to drop or the amortization barely wins.

**Phase 0 SHIPPED + MEASURED (2026-07-15) — 2.16× win, done as a surgical swap (not a rewrite).** The
diagnosis made the rewrite unnecessary: `makeCarriedCLVScorer`'s two hot log-space computations were swapped
for their probspace equivalents in place, leaving all caching / keys / column-classification identical, so
parity is preserved by construction:
- `getUpDown`: `computeFelsensteinMatrix` + log-space `upPass` → `insideProbspace` + `outsideProbspaceRestAtP`
  (`reattach-peel-probspace.ts`), converted back to log via `scaledVecToLog`. Fixes the 233 ms sweep.
- case-3 combine: the two `pullUp(half, …)` → `pullUpLogViaProb(half, …)`. Fixes the 13 ms/candidate combine.

Measured (globins leaf prune, 14 candidates): first `scoreEdge` **233 → 38 ms** (6.1×); amortized combine
**13 → 5.9 ms/candidate**; full scorer **402 → 115 ms**; vs the full re-peel **249 ms ⇒ 2.16× faster**.
Gates: `carried-clv-parity.test.ts` still 1e-9 (parity preserved); the BMTR reductions + goldens
(`deferred-reattach-batched` fingerprint unchanged) + resume-invariance + full fast suite green — the
~1e-12 probspace shift in the `g` surrogate flipped no selection/accept at any fixture boundary, so **no
re-baselining**. This accelerates the SELECTION scorer (`scoreCarriedEdgeSub` / BMTR `g` / `--reattach-attach
likelihood`) directly. It does NOT yet touch the ~22% `logLHPrime` weight — that is Phase 1.

### 4.2 Phase 1 — DB-NEUTRAL acceleration of the existing weight (recommended first wiring)

The current `logLHPrime = computeLogSub(realigned h′)` per candidate. The realigned `h′` differs from the
**carried** `h′` only in the local columns the realign touched (near `m`). So, exactly:

```
logSub(realigned h′) = logSub(carried h′)  −  Σ[carried local cols]  +  Σ[realigned local cols]
```

Compute `logSub(carried h′)` from the fast up-down scorer (Phase 0), and the local delta (a handful of
columns where `m`/`x` are present) by a direct per-column Felsenstein on `h′`. This reproduces the **same**
`logLHPrime` the full re-peel produces — **bit-parity, no proposal change, DB-neutral** — but replaces the
per-candidate whole-tree peel with (one up-down sweep) + (O(1) combine) + (O(local cols) delta).

- Gate: `logLHPrime` bit-parity (≤1e-9) vs the current full `computeLogSub(h′)`, over gapped fixtures.
- Because the value is unchanged, the DB gates and trajectory goldens are preserved (guarded to the plain-Q
  path; structured overrides keep the full re-peel — §6).
- The same treatment applies to the **reverse density** (22%): `logSplitAndAlignProbDecomposed` re-peels
  `h′`; its substitution part can read the same up-down messages. (Its `BuildMSA(h′)` bookkeeping is a
  separate, smaller target.)

**Phase 1 SHIPPED (2026-07-15).** Two pieces, both committed:
- **Primitive** `carried-clv.ts:scoreExternalHPrime(hp, m, l, n)` — `computeLogSub(hp)` for an EXTERNAL
  (realigned) `hp` at hp's ACTUAL geometry (split lengths READ from `hp`, not passed — the near/far
  endpoint convention in `buildCarriedHPrime` otherwise mirrors the split). Gate `carried-clv-external-hprime.test`:
  7e-15 parity vs `computeLogSub` (subtree + leaf prunes, non-midpoint splits × pendants), exact reduction to
  `scoreEdge` at the midpoint.
- **Wiring** — `pruneGraftAlignForward` gains `substLogSubFast?`; when present, `logLHPrime =
  computeLogIndel(h′) + substLogSubFast(h′, m, l, n)` instead of the full `logTarget(h′)`. The runner
  (`reattachMTMProposal`) builds a per-base-history scorer (memoized) and passes it ONLY on the plain-Q,
  untempered, no-factor-override, Mode-1 realign path AND above the peel's `kStar(b)` try-count crossover —
  so `logTarget = computeLogIndel + computeLogSub` holds (bit-parity) and small trees / few tries keep the
  full peel (tiny goldens BIT-IDENTICAL). Gates: `pga-fast-logsub-parity.test` (fast `logLHPrime` == full,
  same forked rng, 1.4e-14); goldens (`attachment-proposal`/`branch-length-migration`/`deferred-reattach-batched`)
  preserved by the kStar gate; DB gate `_stat_db_batch_reattach` (N=1000 exercises the fast path).
  **Deferred:** the reverse density (`logSplitAndAlignProbDecomposed`, the other 22%) — same up-down treatment,
  a separate wiring.

### 4.3 Phase 2 — carried-scored weight, realign winner only (DB-RELEVANT, optional, bigger win)

Adopt BaliPhy's exact structure: score candidates by the **carried** likelihood (the fast Phase-0 scorer),
select ∝ weight, and realign **only the selected winner** (`SplitAndAlign` once, not per candidate). This
removes the per-candidate realign entirely (the 13% forward + the realign share of the 22% reverse), not
just accelerates it.

- **This changes the proposal weight** (carried vs realign-marginal), so it is DB-relevant: it needs the
  flux/DB re-validation (`_stat_db_batch_reattach`, the reattachMTM DB gates) and a mixing check (does the
  carried weight give comparable per-attempt acceptance? the profile says our per-attempt rate ~3.6% is
  already ~BaliPhy's, so the realign-marginal is likely not buying proportional mixing — but that must be
  measured, not assumed).
- This is the `--bmtr-no-realign` direction made the default-fast path; the machinery (carried scoring for
  `g`) already exists — Phase 2 is promoting it from the selection surrogate to the acceptance weight, with
  the winner realigned for the actual state.

### 4.4 Phase 3 — general `computeLogSub` CLV-cache seam (optional, broad coverage)

Generalize beyond the regraft move: give `computeLogSub` an **optional** cache argument so any plain-Q caller
benefits (§6). Signature (additive, default preserves today's pure behaviour):

```ts
computeLogSub(history, sub, cache?: { store: CLVStore; dirtyBranches: Set<BranchKey>; root?: Node })
```

- Absent ⇒ current pure full peel ⇒ **bit-identical**, every plugin unaffected.
- Present ⇒ reuse clean branches by `branchKey` identity from `store`, recompute only `dirtyBranches`
  (supplied by the **caller**, which knows what it changed — the move doesn't have to *discover* the dirty
  set, which is the expensive part), rooted at `root ?? nearAttachment`.
- **Guards:** a substitution-param move (Q change) dirties **all** branches; an alignment change dirties the
  affected **columns** (so carried scoring — tree-only change — is the clean regime); structured overrides
  that don't route through `computeLogSub` auto-opt-out.

Phase 3 is the "cache lives at the chokepoint" realization. It is more invasive (threads mutable state
through a currently-pure function) and should follow Phases 0–2, which already deliver the regraft win via
the up-down decomposition (a stateless-friendly form that fits our pure-History architecture better than a
dirty-bit store).

## 4.5 ★ SCOPE CONSTRAINT for Phase 3 (measured 2026-12-12)

⛔ **The MSA root and the PEEL root must be DECOUPLED — do not move both.**

`log_sub_history` (`rust/src/engine/likelihood.rs:883`) picks ONE `canonical_root` and uses it for
FIVE things: `directed_topology`, `postorder_from_dir`, `build_msa`, `build_felsenstein_params_*`
and `peel_columns_sum`.  The naive Phase-3 edit — "root near the attachment" — moves all five.

✔ That would be WRONG.  `build_msa`'s column order is CANONICAL by construction
(`history.rs:313`: *"in canonical (`canonical_root` = max node id → `directed_topology` →
`postorder`) column order"*), and canonical enumeration is a LEDGER-REPRODUCIBILITY requirement,
not a stylistic one ([[canonical-enumeration-ledger-reproducibility]]).  Re-rooting `build_msa`
re-orders columns, which moves every downstream float AND breaks the content-addressed ledger.

⇒ **Phase 3 keeps `build_msa` at `canonical_root` and gives the PEEL its own root.**  The peel is
root-INDEPENDENT in value (`\columnprob` holds "for any root in r"), so this is a float-association
change on the peel only, confined behind the optional cache argument: absent ⇒ `canonical_root` ⇒
BIT-IDENTICAL.

⚠ **AND: local rooting ALONE buys ZERO performance.**  `prune_column_probspace_into` zeroes the whole
CLV array and walks the FULL postorder on every call, so the peel's cost does not depend on its root.
Re-rooting without the cache is a re-baseline of the goldens and every parity gate in exchange for
nothing.  The two MUST land together: the cache supplies the saving, the local root is what makes its
dirty set O(1) instead of O(depth).  Sequencing them apart is the one way to pay the whole cost and
collect none of the benefit.

## 5. Rooting decision, restated

- Pendant `X`: root at `x` (compute `x`'s CLV once). Already done; keep.
- Contracted `T′`: up-down pass (root-agnostic), all-edge messages in one sweep.
- General cache (Phase 3): root the incremental peel **near the attachment**, not at `max(node)`, to bound
  the dirty path.

## 6. Coverage — which models get the cache

| model | routes through `computeLogSub`? | cacheable? |
|---|---|---|
| base TKF92 (LG / empirical default) | yes (`mcmc.ts:1247`) | ✅ |
| GTR / HKY / JC (`nucleotide.ts`) | yes | ✅ |
| Goldman-Yang M0 (`goldman-yang.ts`) | yes | ✅ |
| MutSel (`mutsel.ts`) | yes | ✅ |
| CAT, codon-site-ω, RASER(-persite), Rate4Site | no (per-column mixture peel) | ❌ auto-fallback |
| branch-ω, branch-site | no (per-branch Q dispatch) | ❌ auto-fallback |
| MixDom, dynfield | no (per-domain / latent field) | ❌ auto-fallback |

The topology-mixing benchmark runs on **protein + LG/GTR** — squarely in the cacheable set, so the cache
covers exactly the regime the BaliPhy comparison is about. Structured plugins keep the current full recompute
(a fast-path/fallback split, same shape as the WASM and probspace fallbacks).

## 7. Correctness / DB posture

- Phases 0, 1, 3-off: **bit-parity** with the full re-peel (perf-only; DB-neutral by construction —
  `reason-dont-experiment-for-db`: the value is unchanged, so the DB gates cannot move). Gates are
  parity tests + preserved goldens, not new DB runs.
- Phase 2: **DB-relevant** (changes the proposal weight). Requires the flux/DB gates + a paired-seed mixing
  measurement (ESS/sec, RF/sec) before it becomes default. This is the only phase that touches invariance.

## 8. Risks / open questions (measure before wiring — this has bitten three times this session)

1. **The existing primitive LOSES.** Any wiring must be gated on a *measured* net win at the real fixture,
   not an op-count argument. The fast-tier rewrite (Phase 0) is the make-or-break; if it doesn't beat the
   WASM re-peel, stop.
2. **Leaf vs subtree prunes.** For a leaf prune, `x` is present in most columns → limited x-absent reuse;
   the win must come from the up-down `restAtP` messages + the O(1) combine, not the column caches. Measure
   on both leaf and deep-subtree prunes.
3. **Content-key vs identity-key.** Phases 0-1 use content-addressing (packed keys) fitting our pure
   `History`; Phase 3's dirty-bit store is faster but needs mutable state. Don't build Phase 3 until 0-1
   prove the win.
4. **Alignment-dirty complication.** Phase 1's local-delta must correctly identify the realign footprint
   (which columns `SplitAndAlign` changed); an over-broad dirty set erodes the win, an under-broad one
   breaks parity. Pin with the bit-parity gate.
5. **Does carried scoring (Phase 2) cost mixing?** Assumed comparable (per-attempt ~3.6% ≈ BaliPhy) but must
   be measured on protein+GTR with paired seeds (`neural-kernel-benchmarks-protein-gtr`,
   `timed-ab-needs-cpu-isolation`) before defaulting.

## 8b. Rust tier (yes — sequenced after the TS win, numeric core only)

**PHASE 0b SHIPPED (2026-09-24, `doc/findings/rust-port-p0b-2026-09-24.md`).** The inside+outside sweep's
numeric core is now in the Rust crate: `felsenstein_probspace.rs` `updown_column_probspace_into` (the
OUTSIDE pass added on top of P0.1's shared inside prune, mirroring `outsideProbspaceRestAtP` node-for-node)
+ the batched WASM kernel `felsenstein_batch_updown` (one dispatch over ALL columns → per-column per-node
`down`/`restAtP` in log space). `contentKeyedWholeTreePeel` (the BMTR whole-tree peel, the ~25% "regraft
peel" hot spot) calls it via `felsensteinBatchUpDown`, TS-sweep fallback when WASM is off
(`setRustUpDownDisabled`). It is **BYTE-IDENTICAL** to the TS sweep (parity 0.00e+0 on DNA + protein — same
exp'd transitions, same rescale order), so `forEdge` and every BMTR/golden/DB downstream is unchanged (no
re-baseline). Measured **3.67× faster** on the whole-tree peel (8-leaf protein, 150 cols: 128.6→35.0 ms),
matching the estimate below. `contentKeyedEdgePeel` stays on the TS sweep — it is the independent reference
the `reattach-wholetree-peel` gate pins the Rust whole-tree sweep against, edge by edge.


The tier of truth for acceleration is the **Rust crate** (`rust/src`); WASM (via wasm-bindgen) is just the
binding that lets TS-in-Node/browser call it, and the same crate runs natively in Rust. So this is a Rust
port that happens to serve the WASM binding — not a "WASM port." The two speedups are independent axes and
must be ordered:

- **Axis 1 (algorithmic, Phase 0):** one amortized up-down sweep + O(1)/candidate combine instead of N full
  peels. This wins *in pure TS probspace* — the BMTR whole-tree peel already showed amortization beats even
  a fast per-candidate WASM re-peel. Prove this first; it is the go/no-go.
- **Axis 2 (per-op, Rust):** the up-down's cost is dominated by the **sweep** (≈ one peel). Op-count sizing
  (globins, N=21): full re-peel ≈ 21 × 17 ms (WASM) ≈ 360 ms; TS-probspace up-down ≈ one TS sweep + 21 small
  combines ≈ ~2× the re-peel; with the sweep's inner loop in the **Rust crate (f64)** ≈ ~6×. So Rust roughly
  **triples the win** — a real multiplier because the sweep is the bottleneck, not marginal. (Estimates, not
  measured for this kernel — measure before committing.)

**What ports:** only the dense-numeric inner loop — the per-branch inside/outside `pullUpProb` applies. The
probspace **Rust** kernels from `probspace-dp-conversion` already provide most of it (reuse `pullUpProb` /
`flatProbExp` in the crate; do **not** rewrite). **What stays host-side (TS):** the packed-key column-message
dedup / reuse — orchestration, not a dense kernel; the crate does the column arithmetic, TS drives the reuse.

**What does NOT port:** WGSL/GPU — probspace underflows in f32 (why the GPU tier stayed log-space), so this
is **Rust/WASM(f64)-only**, not the GPU tier. Tax: the TS↔Rust(f64) bit-parity gate (the standard audit
chain) + the `build:wasm`-after-`rust/src` / gitignored-`rust/pkg` rebuild discipline
(`wasm-rebuild-target-nodejs` — the drift gotcha), and native-Rust callers get it for free from the same crate.

**Order:** it is **Phase 0b** — after Phase 0 proves the TS-probspace up-down beats the WASM re-peel, add the
sweep's numeric core to the Rust crate (reusing the probspace kernels), keep the keying in TS, add the parity
gate; the WASM binding and native-Rust path both consume it. Not a prerequisite for Phases 1–2 (those wire
the algorithmic win); it is the multiplier on top.

## 9. Recommended order

1. **Phase 0** (fast up-down carried scorer, probspace + packed keys) — measured vs full re-peel. Go/no-go.
2. **Phase 1** (DB-neutral `logLHPrime` = up-down carried + local realign delta) — bit-parity, ship the
   safe acceleration of the existing weight. Re-profile; re-measure moves/sec + RF/sec vs the head-to-head.
3. **Phase 2** (carried-scored weight, realign winner) — only if Phase 1's remaining per-candidate realign
   is still the bottleneck; DB-revalidate; mixing check.
4. **Phase 3** (`computeLogSub` cache seam) — only if broader likelihood evals (outside the regraft) surface
   as a cost; the general chokepoint.

Each phase is independently shippable and independently measured. The honest expectation, sized against the
profile: Phase 1 removes most of the ~22% full-likelihood item and the substitution share of the 22% reverse
density (≈ up to ~1.3–1.5× on a topology move); Phase 2 removes the per-candidate realign on top (the path
to approaching BaliPhy's per-attempt cost). Neither is a single silver bullet — the gap is the sum of
per-candidate recomputes, and this removes them one class at a time.
