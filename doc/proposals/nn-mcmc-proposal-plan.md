# Neural-guided MCMC proposals — implementation plan (reconciliation of `nn-mcmc-proposal-design.md`)

**Prepared 2026-06-25.** Companion to `nn-mcmc-proposal-design.md` (the design
sketch, written by an agent without repo knowledge). This plan reconciles that
sketch with the actual EvolMoves codebase and the `ihh/selectssm` Rust/Burn
Mamba, flags mismatches/hiccups, and lays out a phased build. All `file:line`
citations are into `/Users/yam/evolmoves/ts` and `/Users/yam/selectssm` as of
the 2026-06-25 pulls. No code changed.

---

## 0. Verdict

The design is **sound and well-aimed**, and its core safety property — *MH owns
correctness; the learned net only ever affects mixing rate* — is exactly the
"proposals can be anything" firewall this project already relies on. Two facts
make it far more buildable than the sketch assumes, and one premise mismatch
must be corrected:

- **selectssm already is the trainable Mamba.** The sketch's biggest
  "to-implement" (a trainable chunked selective scan ported from JAX) is
  **done**: `selectssm` has a burn-Autodiff chunked scan (matmul-within-chunk +
  sequential cross-chunk loop, no associative-scan primitive), a
  `BidirectionalMamba`, JAX golden-fixture parity for *forward and gradients*,
  and the Mamba-3 complex-SSM trick — with RCPS severable (`rust/Cargo.toml`
  `features = ["std","autodiff","ndarray"]`, `wgpu`/`rcps` opt-in;
  `rust/tests/parity_learning.rs` trains parity end-to-end with Adam).
- **EvolMoves already has most of the substrate** (see §2): `reattachMTM` *is*
  the RLOO + partition-function machinery; `likelihoodWeightedAttachmentProposal`
  *is* the regraft anchor; Fitch, outside-CLV, displacement metrics, simulator,
  SBC, adapt-hook, async runner all exist.
- **Premise mismatch (§3, H0):** the sketch says "the sampler is already Rust /
  WASM / WebGPU" and proposes an all-Rust system. **The authoritative sampler is
  TypeScript** (`mcmc-runner.ts`); Rust is *kernel acceleration only* (no MCMC
  runner in Rust). The architecture is therefore **TS environment ↔ Rust/burn
  policy**, not all-Rust. The "nothing crosses the autodiff boundary" property
  still holds — but the boundary is TS↔Rust, crossed by (i) per-move WASM
  inference and (ii) serialized trajectories for offline training.

Net: this is **mostly integration + a few new features + an RL training loop**,
not a from-scratch build. The dominant *risk* is not feasibility but
**cost/benefit at current scales** (H2) — the neural proposal is an ESS/second
*bet* that must be measured, and pays off most clearly at genomic alignment
length.

---

## 1. The design in one paragraph (so we agree on what we're building)

Treat MCMC as an MDP; tune the proposal net `π_θ` by REINFORCE on a
**backward-windowed mean-squared-displacement** reward (estimates trace-weighted
integrated autocorrelation; backward ⇒ no forward rollout), variance-reduced by
the **sibling leave-one-out** baseline native to Multiple-Try Metropolis. The
net encodes per-node features (Felsenstein marginals, Fitch homoplasy, structure,
∂ℓ/∂t) through a **bidirectional Mamba over alignment columns** (chosen because
the encoder is paid uncached every move and must be subquadratic in L), and
emits an **autoregressively factored** proposal (move-type → source → regraft
target → continuous lengths) whose regraft head is a **learned residual on the
existing data-informed attachment score**. MH against the true target keeps the
chain exact for any θ; validation is the simulation oracle + SBC.

---

## 2. Reconciliation map (design component → repo reality)

| Design component | Status in repo | Evidence | Work |
|---|---|---|---|
| **MTM K-sibling structure + DB-exact reverse density** (RLOO baseline; attention partition-function ratio in α) | **EXISTS** | `reattachMTM` (`mcmc-runner.ts:1794, 2040–2118`): K fwd trials → `logZF`; select ∝ W; home stratum + K−1 reverse → `logZR`; Hastings via `selectionLogQ` | Compute the *windowed reward per sibling* (new); reuse the rest |
| **Data-informed regraft anchor** `s_i^subst` | **EXISTS** | `likelihoodWeightedAttachmentProposal` (`mcmc-runner.ts:507–571`), `makeCarriedCLVScorer.scoreEdge(l,n)` (`carried-clv.ts:103–254`), bali-phy edge selection ∝ exp(β·logLH) | Add the learned residual `f_θ` on top of `scoreEdge` |
| **Outside / directional CLV** (for marginal features) | **PARTIAL** | `carried-clv.ts:283–313` `upPass` computes outside messages; inside CLVs cached. **Marginals (inside×outside) not materialized** | Add `μ_v = down_v ⊕ up_v` (log-add); pay the ~2× outside cost per neural move |
| **Fitch parsimony / homoplasy load** | **PARTIAL** | `fsa/fitch.ts:38–115` does **presence/absence** Fitch (gap imputation), not residue-alphabet homoplasy | Extend to residue-alphabet Fitch + per-node homoplasy tally |
| **Branch-length gradient ∂ℓ/∂t_e** | **EASY (analytic)** | indel half already analytic (`fsa/derivatives.ts:22–89` `chiAtoms`); substitution half = the **peeled branch logSub differentiated** — the peeled scorer (`makePeeledLogSub`, used by slice/scale moves) already separates t-independent endpoint CLVs from the t-dependent transition matrix | Add a `∂/∂t` variant to the peeled scorer: swap `exp(Qt)`→`Q·exp(Qt)` (eigenbasis: scale diag `e^{λt}` by `λ` — free); **analytic, no FD** (H4) |
| **Displacement metrics** for the reward | **EXISTS (composite)** | `diagnostics.ts`: RF (`:133`), branch-length L2 (`:219`), alignment SP-distance (`:156`), `windowedStructureESS` import | Define the *scalar* windowed-MSD from these standardized components (H3) |
| **Forward simulator** (training data) | **EXISTS** | `simulator.ts` exact TKF92 branch sampling | Reuse; generate the "manufactured crossings" curriculum |
| **SBC harness** (correctness) | **EXISTS** | `experiments/sbc.ts`, `_stat_sbc*.test.ts` | Reuse as the neural-proposal correctness gate |
| **Freeze-θ-after-warmup hook** | **EXISTS** | `Operator.adapt` (`priors.ts:264`), called burn-in-only (`mcmc-runner.ts:~2257`) | Prefer **offline-train-then-freeze** (cleaner); adapt-hook is the fallback |
| **Canonical ordering** (invariance) | **PARTIAL** | canonical branch keys (`tree.ts:26–36`), bipartition canon (`diagnostics.ts:96`); **child rotation not normalized** | Sort children by canonical id in feature extraction (H6) |
| **Async proposal kernel slot** | **EXISTS** | async `runMCMC`/`reattachMTM`/`AlignSubtree` | Slot the net as an async WASM kernel |
| **Trainable bidirectional Mamba** | **EXISTS (selectssm)** | `BidirectionalMamba`, `ssm_chunked_scan`, burn Autodiff, JAX parity | Wrap as a burn `Module`; assemble heads around it |

**Reading:** the two pieces the design treats as hardest — the DB-exact
multiple-try reverse density and the data-informed regraft anchor — are *already
built and validated*. The net plugs into `reattachMTM` by supplying candidate
**logits**; `logZF`/`logZR` and the Hastings term are computed by existing,
DB-tested code.

---

## 3. Mismatches & hiccups (with resolutions)

**H0 — "All-Rust sampler" premise is wrong; the sampler is TypeScript.**
Re-map: *environment* = the TS runner + moves + Felsenstein/Fitch/diagnostics
(authoritative per `CLAUDE.md`); *policy* = a Rust/burn net compiled to WASM.
The score-function estimator still keeps the environment out of the autodiff
graph. Cross the boundary two ways: (i) **per-move inference** — the TS runner
calls the WASM net like it already calls the WASM Forward kernels; (ii)
**offline training** — log `(features, action, reward)` trajectories from the TS
sampler, serialize, and train the Rust net on the logs (REINFORCE needs only
those tuples + `∇log π_θ`). This *strengthens* the design's train/deploy story:
the same burn forward pass trains (on logged data) and deploys (as the WASM
kernel).

**H1 — Two WebGPU stacks.** The existing accel tier is a hand-written WGSL set
behind `webgpu/host.ts` (its own `navigator.gpu` device); burn-wgpu manages its
*own* wgpu device. In one WASM/Worker app these are two GPU contexts. Decide
early: (a) run the net on burn-**ndarray**/CPU-WASM first (no GPU contention) and
only add burn-wgpu once it pays; (b) if both on GPU, confirm two devices coexist
in the Web-Worker host from `doc/plans/web-readiness.md`. Recommend (a) for P0–P2.

**H2 — Cost/benefit inverts at small scale (the binding strategic risk).** The
design's "encoder asymptotically free vs the Felsenstein floor" holds at genomic
L (thousands). At current EvolMoves scales (small N, L in the hundreds) the floor
is *cheap*, and the neural move adds real overhead: the **outside pass for
marginals (~2× likelihood) every neural move** (H5) + Mamba over L per node +
heads + WASM/GPU readback. So the net only wins if ESS/second improves enough to
beat that overhead — **not guaranteed at small scale**. Mandate: gate adoption on
a measured **ESS/second** improvement (the repo already has the per-move
observability + ESS machinery), and treat genomic-L as where the design's
asymptotics actually bite.

**H3 — The reward metric is composite, not Euclidean.** `||x_t − x_{t−w}||²`
over (topology, branch lengths, alignment) is three different spaces. Define the
scalar displacement as a **standardized weighted sum** of per-statistic
windowed-MSD — RF² (topology), bl-L2² (continuous), SP-distance² (alignment) —
each z-scored to a common scale (their raw units differ by orders of magnitude).
This realizes the design's "all directions at once" honestly. Keep the per-
statistic rewards available for diagnosis (a chain can mix topology while
freezing alignment — the repo's `--ess-metric mixed` already encodes this
intuition).

**H4 — ∂ℓ/∂t_e is analytic and easy — *not* finite-difference (corrected per
author).** The peeled single-branch log-likelihood used by the slice/scale moves
is exactly the bilinear form `ℓ_b(t) = Σ_cols outsideᵀ · exp(Qt) · inside`, with
the endpoint CLVs (outside/inside messages) **independent of t**. Its derivative
is the *same* form with the derivative transition matrix:

$$\frac{\partial}{\partial t}e^{Qt}=Q\,e^{Qt}=e^{Qt}Q,
\qquad
\frac{\partial \log\ell_b}{\partial t}=\sum_{\text{cols}}
\frac{\text{outside}^\top (Q\,e^{Qt})\,\text{inside}}
{\text{outside}^\top e^{Qt}\,\text{inside}}.$$

Given the eigendecomposition `Q = U Λ U⁻¹` that `submat.ts` already uses for
`exp(Qt) = U e^{Λt} U⁻¹`, the derivative matrix is `U (Λ e^{Λt}) U⁻¹` — **free**
(scale the already-computed diagonal `e^{λ_i t}` by `λ_i`). So the substitution
gradient is one extra mat-vec on the **cached** endpoint messages: no second peel,
no FD step-size, exact. The **indel half** `∂ logL_indel/∂t` is *already* analytic
(`fsa/derivatives.ts` `chiAtoms`), so the full `∂ logL/∂t_e` is analytic
end-to-end. Nothing enters burn's graph — the gradient is an environment-computed
*feature* (consistent with H9). Implementation: extend `makePeeledLogSub` with a
`derivative` variant reusing its cached endpoint CLVs. *(Bonus: the same analytic
gradient is reusable later for gradient-informed continuous-length proposals —
MALA/Langevin-style — under the §5 P3 continuous heads.)*

**H5 — Marginals not materialized.** Small extension to `carried-clv.ts`
(log-add up+down), but it imposes the outside pass on every neural move — the
real per-move tax behind H2. Cache what the outside pass allows for *local*
moves; accept the bust for global moves (the design's §2.2 already concedes
marginals don't fully cache).

**H6 — Child-rotation / leaf-order invariance (correctness-adjacent).** Features
must be a *deterministic function of the canonical history*, or `q(x'|x)` and the
reverse `q(x|x')` could be computed from different orderings and the MH ratio
breaks. Canonical branch keys exist; **additionally sort children by canonical id
before feature extraction**, and confirm the Mamba column-scan order is fixed by
alignment coordinate (not leaf label). Add a unit test: features invariant under
child permutation + leaf relabeling.

**H7 — selectssm integration shape.** It exposes `.forward()` + safetensors
weight loading (`Store`), not a from-scratch `burn::Module` with optimizer wiring
beyond the `parity_learning.rs` pattern. Wrap the SSM block as a `burn::Module`
sub-component of the policy net; follow `parity_learning.rs` for random-init +
`Adam` + `GradientsParams`. Drop RCPS (DNA-specific). Use `BidirectionalMamba`
(non-causal) for the column encoder.

**H8 — burn version / dep surface.** evolmoves' Rust crate currently has **no
burn dependency** (hand-written wasm-pack). Adding burn 0.21 is a new, sizeable
dependency surface for the WASM bundle (size budget — ties to
`web-readiness.md`). Keep the net crate *separate* from the kernel crate so the
non-neural WASM path stays lean; load the net lazily.

**H9 — "reverse-mode" features vs the firewall.** Reaffirm (the design is right
but the wording invites confusion): the only differentiated quantity is
`∇_θ log π_θ(a|s)` on logged pairs. Every environment feature (marginals, Fitch,
∂ℓ/∂t) is computed by non-differentiated TS/Rust code. Nothing about the sampler
enters burn's graph.

---

## 4. Target architecture

```
┌─ TS sampler (authoritative ENVIRONMENT) ───────────────────────────────┐
│  runMCMC / reattachMTM / moves / Felsenstein / Fitch / diagnostics      │
│   per move:  extract canonical features ──► [WASM net.forward] ──► logits│
│              reattachMTM uses logits as candidate weights                │
│              logZF / logZR / Hastings  (existing DB-exact code)          │
│              MH accept/reject against the TRUE target  ◄── correctness    │
│   log (features, action, windowed-reward) trajectories ──────────────┐  │
└──────────────────────────────────────────────────────────────────────┼──┘
                                                                        ▼
┌─ Rust/burn POLICY (trainable; deploys as WASM) ────────────────────────┐
│  encoder: BidirectionalMamba (selectssm) over columns → per-node embed  │
│  heads: move-type | source | regraft-residual(f_θ) | continuous(density)│
│  TRAIN offline (REINFORCE + sibling-LOO baseline) on the logged trajs    │
│  DEPLOY: identical forward pass as a WASM kernel back into the TS runner │
└─────────────────────────────────────────────────────────────────────────┘
```

Key properties: the environment never enters the graph (H9); the same burn
forward pass trains and deploys (no train/deploy drift; and any residual drift is
demoted to inefficiency by the MH firewall); the net plugs in at the *one* place
the repo already does DB-exact multiple-try selection (`reattachMTM`).

---

## 5. Phased plan

- **P0 — Substrate completion + offline scaffolding (≈2–3 wk).**
  (a) Materialize per-node **marginals** (carried-clv log-add) + extend **Fitch**
  to residue-alphabet homoplasy + **∂ℓ/∂t** via the analytic peeled-branch
  derivative (H4/H5/H6);
  unit-test invariance (H6). (b) Assemble the **scalar windowed-MSD reward**
  from `diagnostics.ts` metrics (H3) + a **trajectory logger** on the TS runner
  emitting `(features, action, per-sibling reward)`. (c) Wrap **selectssm
  `BidirectionalMamba` as a burn `Module`** + a tiny heads stub; reproduce
  `parity_learning`-style training on toy logged data. *Deliverable: end-to-end
  offline gradient flows on real EvolMoves features; nothing wired into sampling
  yet — zero correctness risk.*
- **P1 — Inference wired into `reattachMTM`, untrained (≈1.5 wk).** Net emits
  candidate logits as a **residual on `scoreEdge`**; `reattachMTM` consumes them;
  with `f_θ ≡ 0` the chain must be **bit-identical** to today (regression gate),
  proving the wiring + reverse-density bookkeeping is intact. Run **SBC** — it
  must pass for *any* θ (correctness is MH-owned). *Deliverable: a neural-capable
  reattach move that is provably correctness-neutral.*
- **P2 — Offline training + ESS/second evaluation (≈3–4 wk).** Train on the
  simulator's "manufactured crossings" curriculum; **freeze θ**; deploy as the
  WASM kernel. Measure **ESS/second** and the **oracle check** (high reward must
  correlate with approach-to-truth tree distance). *Deliverable: the go/no-go
  number for H2 — does it beat the hand-designed likelihood-weighted attachment?*
- **P3 — Scale & extras (deferred, demand-driven).** burn-wgpu path (H1) once
  CPU-WASM proves the win; larger-L families; the continuous length heads /
  Jacobian terms for joint topology+length moves; optionally the GCN, the
  learned critic `V_φ`, the Mamba-3 complex-SSM, or online diminishing
  adaptation — all the sketch's §7 deferrals, none on the critical path.

---

## 6. Correctness plan (non-negotiable)

- **MH firewall.** Every neural move accepts against the true target; θ never
  enters α except through the (exactly computed) proposal-density ratio. The
  `reattachMTM` `logZF`/`logZR`/`selectionLogQ` machinery already computes the
  forward/reverse candidate partition functions and the selection Hastings — the
  net only changes the *weights* fed in.
- **Bit-identical `f_θ≡0` gate (P1).** Pins that adding the residual path didn't
  perturb the existing DB-exact move (the repo's standard regression pattern,
  e.g. `branch-length-migration-bit-identical`).
- **SBC as a θ-agnostic regression (P1+).** Reuse `experiments/sbc.ts`; it must
  pass at any θ, trained or not — a failure means a reverse-density/bookkeeping
  bug, not a model bug.
- **Invariance test (P0).** Features identical under child permutation + leaf
  relabeling (H6).
- **Reward must not enter acceptance.** The windowed reward trains θ *offline*;
  it is never in α. If truth ever enters the offline reward, it must be
  potential-based shaping only (the design's §5 caveat) — recommend **not** using
  truth in the reward at all for v1 (windowed-MSD is truth-free).

---

## 7. Open decisions

1. **CPU-WASM (ndarray) vs burn-wgpu for v1** (H1/H8) — recommend CPU-WASM first.
2. **Where features are computed** — TS (reuse Felsenstein/Fitch/diagnostics) and
   passed to the net, vs recomputed in Rust (the kernel crate has Felsenstein).
   Recommend **TS-computed, serialized to the net** for v1 (single source of the
   marginals/Fitch logic; avoids a second Felsenstein), revisit if the
   serialization cost shows up.
3. **Scalar reward weighting** across RF/bl/alignment (H3) — start equal z-scored
   weights; tune as a reward-design knob (cheap, outside the graph).
4. **Move scope for v1** — start with the **regraft target head only** (residual
   on `scoreEdge` inside `reattachMTM`); defer move-type and continuous-length
   heads (they carry the Jacobian obligations of §3 of the sketch). Smallest
   correctness surface, largest reuse.
5. **Training data source** — log real-chain trajectories vs pure simulation.
   Recommend **simulation-curriculum** (manufactured crossings) for signal
   density, transfer-tested on real BAliBASE families already in the repo.

---

## 8. Effort

| Phase | Effort | Gating risk |
|---|---|---|
| P0 substrate + offline scaffolding | 2–3 wk | none (offline) |
| P1 wire-in + correctness gates | 1.5 wk | reverse-density bookkeeping (mitigated by bit-identical + SBC) |
| P2 train + ESS/s evaluation | 3–4 wk | **H2 cost/benefit** — the real go/no-go |
| P3 scale/extras | demand-driven | two-GPU-stack (H1), bundle size (H8) |

**To a measured go/no-go (P0–P2): ~7–9 person-weeks.** The decision gate is P2's
ESS/second vs. the existing likelihood-weighted attachment — *not* feasibility,
which §2 shows is largely a matter of assembling parts that already exist.

---

## 9. Bottom line

The design sketch is correct in spirit and its MH firewall is exactly right for
this project. It under-estimated how much already exists (selectssm's trainable
Mamba; `reattachMTM`'s DB-exact multiple-try machinery; the likelihood-weighted
attachment anchor; simulator + SBC + diagnostics) and over-assumed an all-Rust
sampler. With the architecture re-cast as **TS environment ↔ Rust/burn policy**,
the build is mostly integration plus a small set of new features and an offline
REINFORCE loop. The one thing no amount of engineering settles up front is
whether the neural overhead buys enough mixing at the scales we actually run —
so the plan is structured to reach that **ESS/second measurement** as early and
cheaply as possible (P2), behind an absolute correctness firewall the whole way.
