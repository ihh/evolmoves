# BMTR marginal weight → NN-kernel handoff (M1–M4 delivered)

**Audience:** the paused NN-kernel thread (resume via `git checkout nn-kernel` +
`doc/plans/nn-kernel-RESUME.md`).  This documents what the BMTR marginal build
(`batched-multitry-reattachment` branch, commits `a7b7c92`→`bda0291`) delivered and how it
plugs into the neural proposal, respecting your naming conventions.

**One-line status:** the reattachment weight can now be evaluated *marginally over the pendant
alignment* from ONE peel, and the coordinate proposal `(u, ℓ_mx[, ρ])` is a plain external input.
This is the seam the NN kernel scores.  Nothing here is wired into an acceptance yet, and nothing
changes the DB-exact `reattachMTM` path (all its gates + goldens are green).

---

## 1. What landed

| Increment | Symbol (file) | What it is |
|---|---|---|
| M1 | `insideOutsideMessages`, `computeColumnNodeMarginals` (`carried-clv.ts`, `felsenstein-marginals.ts`) | The exact inside×outside peel primitive, unified to ONE pass (your peel, ported + shared). |
| M2 | `midpointColumnPSWM` (`reattach-marginal.ts`) | Midpoint-node PSWM at split `u` on edge (l,n) from one peel (parity-pinned vs a per-candidate re-peel, 1e-9). |
| M3a | `marginalReattachWeight` (`reattach-marginal.ts`) | The deferred-pendant marginal weight `W(l,n)` — whole-history log-density of the graft, **marginalised over the pendant alignment** (no pendant sampled). |
| M4 | `peelEdge` / `midpointPSWMFromPeel` / `marginalReattachWeightsForEdge` (`reattach-marginal.ts`) | Peel ONCE per edge; evaluate an **externally-supplied** `CoordinateTry[]` list of `(u, ℓ_mx)`. |

Tests: `reattach-marginal.test.ts` (M2 parity), `reattach-marginal-weight.test.ts` (M3a
marginal-vs-marginal oracle), `reattach-marginal-coords.test.ts` (M4 peel-reuse == per-call, 1e-12),
`_diag_reattach_marginal_correction.test.ts` (the m-invisible mechanism).

---

## 2. The weight decomposition (and its one non-obvious term)

```
W(l,n) = getLogForward                        (a) m-present cols' sub via m's PSWM + (b) x-insert cols'
                                                  sub + the (m,x) pendant indel — MARGINAL over φ_mx
       + Σ_{cols invisible to both m,x} logSub (c) the substitution getLogForward cannot see
       + logIndel(h_m)                          non-pendant indel (contracted tree split at m)
```

Term **(c)** is the subtle one and was Ian's catch: `getLogForward` (the pendant realign-marginal)
only scores columns where m or x is present.  Columns invisible to *both* — sites deleted above m /
inserted below m / on another subtree — carry substitution that **varies per candidate target edge**
and is missed.  `reattachMTM` never has to isolate it because it works with the full `logLHPrime`;
the marginal path must add it back (cheap — the same peel gives every contracted column's likelihood).
The `_diag_reattach_marginal_correction` test pins the mechanism; the M3a oracle shows that without
(c) the B/D grafts blow out by ~4 nats.

**`W` is a PROPOSAL weight, not the exact marginal.**  It tracks the true marginal
`logSumExp_φ logTarget(H'(φ))` up to a near-constant baseline offset (~3.5 nat on the fixture): the
`getLogForward` joint pendant HMM includes an m-from-equilibrium term that cancels in `AlignNodes`'
H-R but survives as an absolute weight (odds-cancelled to ~const; residual per-candidate wobble
~0.1 nat, weakly ∝ `Lm=seqLen(l)`).  Making it exact needs a conditional pendant HMM to subtract the
m-generation term — named refinement, **not needed for a proposal weight** (§4).

---

## 3. Where the NN plugs in — two axes, one firewall

Your existing seam (`priors.ts:AttachScorerCtx` + `attachmentPolicy.candidateScorer`) is the
**branch axis**: an additive residual `f_θ(l,n)` on the per-candidate selection logit.  M4 adds the
**coordinate axis**: `marginalReattachWeightsForEdge(contracted, hx, l, n, x, coords, params)` takes
the `(u, ℓ_mx)` list from *outside* and reuses one peel.

- The NN supplies `CoordinateTry[]` per edge (its coordinate proposal).  The kernel does not bake in
  how they're chosen — exactly the branch-axis `candidateScorer` contract, one axis over.
- The NN reads the SAME peeled quantities the weight uses — `peelEdge` → per-column directional
  messages, `midpointPSWMFromPeel(peel, u)` → m's PSWM — as features, **without re-running the peel or
  encoding the surrogate likelihood**.  This was Ian's explicit requirement, and it is the
  consistency `reattachMTM` already relies on (its `attach` policy scores the branch from the carried
  CLV; this scores the coordinate from the same peel).
- Mode-2 `ρ`/clock coordinates ride in `CoordinateTry` (named-deferred field).

**DB firewall (unchanged):** correctness rests on the `w_z` weight being applied consistently forward
and reverse ([[prunegraftalign-mtm-wz-db-exact]], Extension I firewall) — a Liu–Liang–Wong MTM is
invariant under ANY per-candidate weight.  So `f_θ` on the branch AND the NN coordinate proposal
affect **mixing, not correctness**.  This is the same firewall your `nn-kernel.tex` §`\secref{nnresidual}`
formalises; the coordinate seam is its natural extension and does not need a new invariance argument.

---

## 4. What is NOT done (deliberately, named)

- **M3b — the deferred two-stage acceptance.**  Using `W` to *select* a candidate and then sampling
  only the winner's pendant (folding its density into the accept) is a DB-critical restructure of the
  MTM acceptance (a matching reverse `W̃`, the winner's pendant sampled after selection).  NOT wired.
  Until it is, the shipped, DB-exact path is `reattachMTM`'s sampled-pendant `reattachWeight`
  (`mcmc-runner.ts:2467`), which samples the pendant per candidate — correct, just more DP per trial.
  The marginal path's payoff is (i) one pendant Forward instead of Forward+traceback per candidate and
  (ii) this external-coordinate seam.
- **Exact marginal** (subtract the joint-HMM m-generation via a conditional pendant HMM). Only matters
  if you want `W` to be the true marginal rather than a proposal weight; the conditional 6-state pair
  HMM was removed in the strip-J refactor, so it's real work for marginal gain.
- **GPU** for the marginal path (the batched linear-space Forward kernel exists for the sampled path;
  the deferred-pendant path reuses it once M3b lands).

---

## 5. Cross-references

- BMTR plan + LaTeX: `doc/archive/batched-multitry-reattachment.md`, `doc/tex/batch-reattach.tex`
  (`\secref{batchreattach}`).
- NN kernel: `doc/plans/nn-kernel-kickoff.md`, `doc/tex/nn-kernel.tex`
  (`\secref{nnresidual}`/`\secref{nnkernel}`), `doc/archive/proposals/nn-candidate-scorer-latex-amendment.md`.
- The firewall + branch seam: `priors.ts:AttachScorerCtx`, `mcmc-runner.ts:reattachWeight`,
  `\secref{pluggableattach}`, [[prunegraftalign-mtm-wz-db-exact]], [[extension-i-pluggable-attachment]].
- Peel primitive: `ts/carried-clv.ts:insideOutsideMessages`, `ts/felsenstein-marginals.ts`.
