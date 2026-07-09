# nn-kernel — RESUME SNAPSHOT (context-switch stash, 2026-07-07)

> **REFOCUS 2026-07-09.** The neural program has pivoted from reattachment-location scoring (axis C)
> to proposing the **move type** (axis A), then the **locus** (axis B). Axis C is PARKED on the
> carried-CLV surrogate; its worklist lives in `nn-attach-reattach-INVESTIGATION.md` and its code is
> being quarantined under `ts/nn/attach/`. **Active plan: `doc/plans/nn-movetype-policy.md`.** The
> §0-reattach material below (and the E-A…E-E worklist) is the parked axis-C context, not the current
> thread. The Mamba/GCN substrate (`tree-mp-framework.md` §1–8) is shared and underpins axis A.

**Why this file exists.** Neural-kernel work was PAUSED to run an unrelated multi-session build
(`batched-multitry-reattachment`, on its own branch off `main`). This is the "start here" to rehydrate
the NN thread after a cleared context.

**To resume NN work:** `git checkout nn-kernel`, then read `doc/plans/nn-movetype-policy.md` (axis A,
the active thread). For the parked axis-C reattach context see `nn-attach-reattach-INVESTIGATION.md`.

---

## Branch state at pause
- Branch **`nn-kernel`**, pushed to `origin/nn-kernel`, working tree clean.
- `origin/main` was merged into `nn-kernel` **twice** this session: (1) EvolBrew front-end + browser-safe
  runner refactors; (2) the det-math **WASM-everywhere seam** (all chain transcendentals via `Util.*` →
  Rust-libm) + the **ledger** subsystem. So nn-kernel is current with main through `92f0e28`.

### 2026-07-08 re-merge with `origin/main` (the whole BMTR program, PR#29/#30) — DONE
- Merged `origin/main` (47 commits: BMTR batched-MTM + deferred-pendant, ledger server, doc-sync) into
  nn-kernel (merge `51b0220`). Fast suite green (2281 passing / 273 suites; only the env `ledger-sqlite-store`
  fails). No `rust/src` change in the merge ⇒ no WASM rebuild needed.
- **Three conflicts, resolved:** (a) `mcmc-runner.ts` `ReattachMTMOpts` — kept BOTH nn-kernel's
  `attachmentResidual` and main's `batch` fields; the BMTR batched path's `reattachTrace` now also populates
  nn-kernel's featurizer fields (`candL/candN/sSubst`, the last captured β-less via a new `scoreG` `sSubstOut`
  out-param — deterministic, no rng, only when `logTrajectory && external==='carried'`). (b) `CLAUDE.md` header.
  (c) **`felsenstein-marginals.ts` (add/add) — the interesting one.** main's commit `2b9caf6` refactored
  `computeColumnNodeMarginals` to delegate to the shared `carried-clv.ts:insideOutsideMessages` (DRY, one
  inside-outside impl); nn-kernel had its own inline `pullUp` outside pass. The two are numerically equal but
  **bit-different** (main keeps the outside message `logπ`-LESS and adds `logπ` once at the marginal; nn-kernel's
  inline carried `logπ` in β via a `+logπ/−logπ` dance — float add isn't associative). **Resolution (DRY):** kept
  main's unified `computeColumnNodeMarginals` and **reformulated the nn framework** (`nn-tree-mp.ts`) to match
  `insideOutsideMessages`' convention — `felsInit` is now `logπ`-less, `felsExpmEdge.outsideMessage` drops the
  dance, and a new optional `TreeMPPass.marginalPrior` (= `logπ` for FelsExpm) folds the prior in at the readout
  as `(prior+α)+β`. The INC-A `Object.is` gate (`nn-tree-mp-reduction`) passes against the shared primitive.
  So the framework's reduction anchor is now **`insideOutsideMessages`**, not the old inline pass.
- Fast suite: **254/255 green**. The one red, `ledger-sqlite-store`, is ENVIRONMENTAL — `better-sqlite3`
  v12 needs a C++20 compiler and this box has only g++-9 (C++2a); its native binding can't build locally
  (JS deps installed via `--ignore-scripts`). NOT an nn defect; CI builds it.

## Where the NN thread actually is (honest, no overclaim)
- **SHIPPED:** the v-next architecture (attention + bidirectional Mamba-SSM row encoder) and the DB-safety
  **firewall positive control** (`_stat_nn_control_firewall`: selection weighting can't move the stationary).
- **PAUSED and NOT decisively mapped:** the reattach/mixing investigation. Four consistent controls, no map
  (tree-mp §0.1): firewall ✓, linear-on-geometry residual ≈ base on-policy, E1 toward-truth oracle null,
  realign decomposition PG≈PGA.
- **KEY finding (corrects the earlier "offset is the cap" framing):** the "kernel that proposes branch
  lengths (pendant/offset)" **already exists** — `\spraPendantMTM` (main.tex), CLI `--pendant-tries`. The
  mixing harnesses never enabled it, so every ~16% acceptance number measured the WEAK random-split default.
  #103 lever ranking (`branchlen-spr-diagnostic.ts`, BB12029): **pendant +31, offset +1.3, ~−12 indel residual**.

## Next steps when resuming (tree-mp §0.4)
- **E-A** enable + benchmark the existing pendant MTM on a headroom fixture (never turned on in the harnesses).
- **E-B** add its **MISSING** `_stat_*_db` gate — blocking; spec'd+shipped+CLI-wired but never DB-validated.
- **E-C** Gibbs-consistency + "propose staying" (score & propose with the same protocol; add a stay candidate).
- **E-D** the ~−12-nat indel-barrier relief.
- **E-E** ONLY THEN the neural question (does a learned kernel beat a Gibbs-optimal pendant move?).

## Rehydration pointers
- Full map: `doc/plans/tree-mp-framework.md` §0. Numbers: `doc/findings/nn-residual-measurement-2026-07-03.md` (UPDATE 4).
- Agent memory (loads EVERY session, on ANY branch): `nn-kernel-status`, `regraft-branchlen-bottleneck`, `nn-kernel-signal-thesis`.
- Environment gotchas: rebuild WASM after any `rust/src` pull (`npm run build:wasm`); the det-math seam means
  **new chain-eligible code must route transcendentals through `Util.*`, never raw `Math.exp/log/expm1`** (a
  `detmath-seam-guard` test enforces it).

## Cross-branch note (why this isn't copied to the reattachment branch)
This snapshot lives ONLY on `nn-kernel` — deliberately not copied onto the `batched-multitry-reattachment`
branch. Copying it would (a) drift from the live version here and (b) leak nn-resume notes onto `main` when
that branch merges. The branch-INDEPENDENT "NN work is paused here" pointer lives in **agent memory**
(`nn-kernel-status`), which is loaded on every branch regardless of checkout — that is the cross-branch
breadcrumb, not a repo file.
