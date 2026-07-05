# Neural tree message-passing — a forward-compatible framework (planning doc)

**Status:** design synthesis. Workflow-designed + adversarially verified (`tree-mp-framework-design`, 2026-07-04).
Records Ian's architecture space, the unifying framework, the refinements from the design thread, and the
adversarial critiques **with their resolutions**. Near-term BUILD scope is deliberately narrow (INC-A/B only —
see §7); the rest is *written design*, materialized only when a specific variant is trained and shown to help.
Spec-first under the Amendment Waiver (the LaTeX appendix follows once a variant beats FelsDot). Sibling docs:
`reproduce-felsenstein-tree-mp.md` (the reproduce-`sSubst` line), memory `nn-kernel-signal-thesis`.

## 0. STATE OF PLAY + HANDOFF (2026-07-04) — read this first

**We are pausing here (Ian taking a breather). Nothing below is building yet.** This section is the single
discoverable entry point for whoever picks the branch up. The neural-framework design (§1–§8) is intact and
unchanged; what follows is where the *reattach-move / mixing* thread actually stands and what the next
experiment is — reconciled with the pre-existing production diagnostics, NOT just this session's synthetic runs.

### 0.1 Honest status — four controls, all consistent, none conclusive
This stage is **not decisively mapped**; we have poked in a few directions and they agree, that is all:
1. **Firewall control** (`_stat_nn_control_firewall.test.ts`) — selection weighting cannot move the stationary
   law (DB-safe, Extension-I). Real, and load-bearing for any learned scorer.
2. **Linear-on-geometry residual ≈ base** once trained on-policy with reward `[1,0,0]` — no headroom in the
   local likelihood axis (matches [[nn-kernel-signal-thesis]]).
3. **E1 null** (`ts/experiments/nn-oracle-mixing.ts`) — a *toward-truth* selection oracle barely moves reattach
   acceptance (16.9→14.6 %) or meanRF-to-truth. Selection is not the acceptance bottleneck.
4. **Realign decomposition** (run `bqv6rh5gk`, 2026-07-04) — **PG ≈ PGA (~16 % both)**: turning the alignment
   resample OFF barely changes acceptance, so the alignment is not the cap on the synthetic fixture either.

### 0.2 The mechanism: sSubst is a scoring↔proposing PROTOCOL MISMATCH
`sSubst` (`scoreCarriedEdgeSub`, `mcmc-runner.ts:553`) is the carried-homology **substitution-only** log-lik of
the *no-realign* regraft, evaluated at the branch **MIDPOINT** (`0.5·lLn`) with the **inherited** pendant. But
the default proposal attaches at a **random** offset (`l_lm = rng()·lTarget`, `mcmc-runner.ts:1788`) with the
inherited pendant (`:1789`). The scored config ≠ the proposed config — so feeding `sSubst` straight in gives
~16 %, not ~100 %. This is a proposal-design mismatch, **not** a training bug. Ian's two fixes to approach 100 %:
(a) **score and propose with the same attachment protocol** (and the *full* factors, not substitution-only);
(b) **propose staying** — a Metropolized-Gibbs / MTM over `{stay ∪ candidates}` self-transitions when the
current config is best, which is what lets acceptance climb.

### 0.3 RECONCILIATION — the branch-length kernel ALREADY EXISTS (corrects "offset is the cap")
The earlier "the random offset is the killer" framing was **under-resolved**: the E1/decomposition harnesses ran
the **weak default path** (random offset + inherited pendant) — they never set `pendantTries`. That path is
exactly the #103 "random split" regime. The lever ranking was already established by the production-faithful
`ts/experiments/branchlen-spr-diagnostic.ts` (#103, BB12029, fast-LL drift = 0):

| scope | Δ vs H0(opt) | recovers |
|---|---|---|
| random split (`ℓ_lm=u·ℓ_ln`, `ℓ_mx=ℓ_jx`) | −21.7 | — |
| offset only (best `u`) | −20.4 | **+1.3 — offset is NOT the lever** |
| **+ pendant `ℓ_mx`** | **+11.0** | **+31 — the pendant IS the lever** |
| local-3 (`ℓ_lm,ℓ_mn,ℓ_mx` free) | +23.2 | +12 more |
| all branches | +35.7 | +13 more (later branch-slides do this) |

The offset+pendant MTM is **already spec'd, implemented, and CLI-wired**: `\spraPendantMTM` (`main.tex:4117`) —
a K-try Liu–Liang–Wong MTM over (offset, pendant) pairs with the `w_z` augmented-target form; `reattachMtm`
pendant path in `mcmc-runner.ts` (~`:2098–2199`); CLI `--pendant-tries <K>` (default 4), `--pendant-rate <r>`.
See [[regraft-branchlen-bottleneck]]. **So the "kernel that proposes branch lengths (midpoint, pendant)" Ian
asked about is mostly already built** — the residual `~−12` nats is INDEL-driven (the re-threaded alignment
hasn't relaxed to the new topology).

### 0.4 Next-step map (the actual worklist when we resume)
- **E-A — benchmark the existing pendant MTM on a HEADROOM fixture.** It was never enabled in the mixing
  harnesses. Turn on `pendantTries` and measure reattach acceptance + topology-ESS vs the random-offset /
  inherited-pendant default, paired seeds, CPU-isolated ([[timed-ab-needs-cpu-isolation]]). Ladder:
  random-split → offset-only → +pendant → local-3, mirroring the #103 nat table but on ACCEPTANCE / ESS. Does
  it lift acceptance out of the ~16 % regime?
- **E-B — DB gate for `\spraPendantMTM` (MISSING, blocking).** No `_stat_*_db` test exercises the pendant MTM
  today. It is spec'd+shipped+CLI-wired but never DB-validated — a real gap. Reason the LLW `w_z` reversibility
  first, add a flux/DB backstop ([[reason-dont-experiment-for-db]]). This blocks trusting any E-A number.
- **E-C — Gibbs-consistency + "propose staying" (Ian's refinement, §0.2).** The current MTM neither includes a
  "stay" candidate nor selects against the full-factor target of the exact proposed config. Test whether closing
  both gaps takes acceptance toward ~100 % (LaTeX-first amendment on top of §spraPendantMTM).
- **E-D — the indel-barrier residual (~−12 nats).** Even at MLE branch lengths the hardest families keep an
  indel deficit. Named relief: mild indel tempering on topology moves, or pairing with the realign-marginal.
- **E-E — ONLY THEN the neural question.** Does a learned kernel add anything on top of a Gibbs-optimal
  pendant / local-3 move? Per [[nn-kernel-signal-thesis]] the winnable axes are long-horizon strategy + the
  move-DISTRIBUTION head, not reproducing the local likelihood. §1–§8 + the reproduce-`sSubst` line are the
  substrate for E-E; the branch-length move is the more immediate, likelihood-grounded lever, and it's mostly
  already built.
- **Mode-2 analog (named):** offset/pendant have node-height/stem-time equivalents in `--time-tree`; the
  time-valid slide MTM (`doc/proposals/f3-timevalid-slide-mtm.md`) is the seam. A pendant-time resample is the
  Mode-2 version of E-A.

### 0.5 Pointers
- **Move code:** `mcmc-runner.ts` — random default path `:1788–1789`; `\spraPendantMTM` pendant MTM `~:2098–2199`;
  `sSubst` `scoreCarriedEdgeSub` `:553`; likelihood-weighted selection `:582+`.
- **Spec:** `main.tex` §spraPendantMTM (`:4117`). **Diagnostic:** `ts/experiments/branchlen-spr-diagnostic.ts`
  (#103, the lever table). **Mixing harnesses:** `nn-oracle-mixing.ts` (E1), `nn-measure.ts` (A/B).
- **Findings (numbers):** `doc/findings/nn-residual-measurement-2026-07-03.md` (2026-07-04 update).
- **Memory:** [[regraft-branchlen-bottleneck]], [[nn-kernel-signal-thesis]], [[nn-kernel-status]],
  [[reason-dont-experiment-for-db]], [[timed-ab-needs-cpu-isolation]].

## 1. Goal + the anchor that already exists

Replace the reattachment **proposal** scorer (`sSubst`) with a neural tree message-passing surrogate that
REPRODUCES Felsenstein exactly and can add signal beyond it — a DB-safe proposal scorer (MH keeps the true
likelihood, so it is DB-exact for any params by the Extension-I firewall, PROVIDED it is a canonical function
of the *unlabelled* history). Increment 1 (`ts/felsenstein-marginals.ts`, `computeColumnNodeMarginals`) already
does the exact log-semiring inside+outside pass — every node reads out `ColumnLogProb`. That is the R²=1 anchor;
it stays UNTOUCHED as the oracle, and the framework is a bit-identical generalization of it.

## 2. The unifying framework

Every variant is a composition of a small **closed** component set over a common state — a **per-node PSWM
(channels × columns)** at every node. (Ian's "all-ones PSWM at internal nodes" generalization already exists,
implicitly: `felsenstein.ts:250` inits internal nodes to all-zeros-in-log = the all-ones mask.) The Pass runs
per-column (matching `computeColumnNodeMarginals` + the WASM kernel shape); the `Real[node][col][channel]`
3-tensor is materialized ONLY at RowEncoder boundaries, confining the transpose to the Mamba seam and keeping
the hot Fels path column-local.

**Six pluggable components** (grounded in shipped code):
- **InitFn** — leaf multi-one-hot (`felsenstein.ts:254-259`) + internal all-ones mask.
- **EdgeFn** — the branch message. `FelsExpm(Q,t)` = `pullUp` (`carried-clv.ts:78`); its reverse (outside) =
  `logπ + pullUp(logP, rest − logπ)` (the reversible-Q transpose, `felsenstein-marginals.ts:86-88`).
- **CombineFn** — the internal-node combine. Felsenstein = **un-normalised** elementwise log-sum over the child
  *set* (`felsenstein-marginals.ts:83`). (Convex/softmax combine is FORBIDDEN — it cannot represent the
  un-normalised child-sum on ≥3-child nodes; the reproduce-Felsenstein crux.)
- **RowEncoder** — bidirectional Mamba across columns | identity.
- **TimeParamFactory** — a **pre-sweep factory** producing a per-edge `τ` (column-independent, like `exp(Q·t)`),
  NOT an inner-loop peer: `FixedBranchLength` | `PredictedTime(τ = softplus(w·(embeds⊕t)+b))`. (This is the
  tree analog of Mamba's selective Δt; keeping it pre-sweep is what lets `exp(R·τ)` cache like `exp(Q·t)`.)
- **ReadoutFn** — the reattachment scorer. **See the blocking-defect resolution in §6: it is an ADDITIVE
  RESIDUAL over the FelsExpm base score, not a replacement.**

A **Pass** = one inside+outside sweep → a per-node PSWM at every node (`computeColumnNodeMarginals` generalized
to take `(init, edge, combine)`). Two ordered sweeps realise full-diameter reach (not a diameter-deep stack).
A **Stream** = an optional RowEncoder then a Pass; **multiple parallel streams** (A-channel exact-Felsenstein ‖
D-channel Mamba side streams) are concatenated ONLY at the readout — so new signal never competes with
Felsenstein's A channels (fixes the `FelsWithMambaAtLeaves` disadvantage). Streams cannot read each other's
state inside a Pass (a *structural* impossibility — `runTreeMPPass` takes exactly one stream), except the one
legitimate ordered feed-forward (the peeled variant's D-pass uses the A-stream's per-node PSWMs as internal
selfMasks), carried by an explicit ordered `crossStreamMasks` map.

**Reduction discipline (the load-bearing property):** each component has a Felsenstein/identity setting, so the
whole framework collapses to OrigFels by knobs; each variant is a partial de-reduction. The strongest and
cleanest reduction is **readout-zeroing**: a side stream reduces to OrigFels because the readout MLP zeroes its
D-block — so *nothing in the side stream* (Mamba, channel-norm, learned-R peel, MLP-propagator) needs its own
Felsenstein reduction. This decouples side-stream internals from the anchor.

## 3. The variant catalog (each a config)

1. **OrigFels** (= Increment 1): A-stream {FelsInit, FelsExpm, FixedBL, LogSum} → FelsDot. The anchor, already
   green.
2. **FelsWithMambaAtLeaves+RateResiduals**: Mamba at LEAVES (ungapped seq, canonical-for-free) → `PerturbedExpm`
   (Δ_e = MLP(pooled leaf summary), a rate residual on the existing Q,t). Reduces at Δ_e=0. **EXACT-BUT-
   DEPRECATED** — its mixed-channel design is the disadvantage Ian flagged; kept only as the reduction baseline.
3. **FelsWithPeeledMambaSideChannels(TimeWarped)**: A-stream ‖ D-stream {Mamba (Checkpoint 1) → Pass with
   `LearnedExpm(global R)`, `PredictedTime τ`, internal selfMask = A-stream PSWMs (Checkpoint 2)} → MLPChannel
   readout. Reduces by readout-zeroing the D-block (exact, whole-stream).
4. **FelsWithMambaSideChannels**: as 3 but skip the D-pass (Checkpoint-1 features → readout). Cleanest reduction.
5. **…UsingMLPs**: the D-pass edge is a site-local MLP instead of `LearnedExpm`. The MLP-propagator has no
   log-semiring identity, but that is IRRELEVANT — the readout zeroes the D-stream, so it never has to be
   Felsenstein.
6. **OrigFelsWithInterleavedMamba(TimeWarped)**: Mamba before each message-passing level. **A distinct Pass
   implementation, not a free option** (see §6 correction) — the lone asymptotic cost blow-up (×tree-depth);
   deferred.

## 4. Refinements from the design thread (fold-ins)

- **Cut the JX (pruned) edge**, not MX — matches `DeleteBranch(j,x)`; the candidate-L PSWM must have no X signal
  (else the reattach dot-product is self-referential).
- **Per-stream tree-context (intact-H vs cut-T′).** The correctness-bearing A-stream peels on cut-T′; the Mamba
  side streams may peel on intact-H, computed once and shared across the move-type/source/destination heads (the
  expensive Mamba is what gets reused). DB-safe (intact-H side channels are a canonical function of H); only a
  mixing-quality question (leaking X's current position). A one-flag switch, "do it twice" the clean fallback.
- **Shared embeddings feed multiple heads** (the factored proposal): topology-destination (reattach residual
  firewall), **realignment-coordinates**, and **alignment envelope / banded bandwidth** (adaptive from the
  entropy signal — wide where uncertain, narrow where conserved; the principled fix for the fixed-band-freeze
  rule). Each head declares which of the **two DB mechanisms** it uses.
- **Two DB mechanisms, not one per head:** (a) the **additive-residual-riding-selection** seam (the reattach
  scorer — DB-safe for any weights by the firewall); (b) the **pluggable support-restriction** seam (topology
  `candidateFilter` + alignment envelope both plug in — DB-preserving when symmetric-canonical, via the existing
  local-envelope membership guard for a deterministic band, or a `q(band|H')/q(band|H)` density for a stochastic
  one). Realignment-coords / move-type / source heads carry their own Hastings density.
- **Logit-space PSWMs.** Keep every stream's per-node state as unnormalised log-vectors (the log-CLV backbone
  already is) — the natural home for linear/MLP/attention, and it makes positional **entropy** (softmax →
  per-column entropy) a cheap conservation/confidence signal for the realignment/envelope heads.
- **Auxiliary "neural momentum" (fair comparison to HMC) (Ian, 2026-07-04).** MCMC is Markov, so a learned
  proposal cannot carry persistence across moves without breaking DB — UNLESS the persistence is an auxiliary
  variable, which is exactly what HMC's momentum is. To make the HMC baseline (roadmap F5.11) FAIR to the
  neural kernel, give the neural kernel its OWN auxiliary state `u`: augment the target to `π(x)·p(u)` with a
  fixed marginal `p(u)`, and let the policy read/write `u` however it likes, with the firewall preserving DB on
  the joint `(x,u)`. Refresh `u ~ p(u)` periodically (a Gibbs step, always accepted — the HMC momentum-refresh
  analog) for ergodicity in `u`. Two flavours: **discrete `u` + categorical proposal** (DB = the categorical
  density ratio, no Jacobian — easiest); **Gaussian `u`** (the direct momentum analog; deterministic transform
  ⇒ a straightforward Jacobian in the acceptance, stochastic ⇒ the density ratio). It only helps once the reward
  credits the momentum-like persistence ⇒ a Phase-3/4 experiment (the move-distribution / long-horizon axes),
  not near-term; but the design is recorded so the HMC comparison is BOTH-get-aux-state (isolating whether the
  learned policy uses `u` better than leapfrog uses momentum), not neural-handicapped.

## 5. Canonicality + DB (the sole gate)

The featurizer-invariance is the SOLE selection-correctness gate (flux/DB is provably blind to a miscalibrated
selection weight). The dominant hazard, verified:
- **The MSA COLUMN axis is not *relabel*-invariant** (`BuildMSA`, `history.ts:275`, roots at `Math.max(...nodes)`
  + a node-id-dependent postorder scan) — but relabel-invariance is a SUFFICIENT, not NECESSARY, condition
  (Ian, 2026-07-04). The actual requirement is forward/reverse CONSISTENCY of the scorer, and for the reattach
  surrogate it holds structurally: forward and reverse score the SAME reduced tree T′ (H−X = H′−X, since H,H′
  differ only in X's attachment), and `DeleteBranch`/`MergeBranches` preserve the surviving node ids ⇒ T′ has
  the same labeling, same max-id root, same column order computed from H or H′ ⇒ by the "arbitrary weights
  affect mixing not correctness" firewall, ANY deterministic scorer (even a node-id-dependent column order,
  hence internal-node Mamba across columns) is DB-exact. So **FIX A is DOWNGRADED**: not a content-canonical
  column-order increment, but (i) a forward/reverse column-order CONSISTENCY TEST for the reattach (verify, do
  NOT assume — flux/DB is blind to a renumbering violation; a passing test closes the blind spot; a failing one
  localizes a bug), plus (ii) a stable root convention. On the SAFE side, leaf-over-ungapped-sequence Mamba is
  canonical-for-free regardless; and ΔT=0-at-gaps makes a GAPPED-row Mamba equivalent to the ungapped-sequence
  one (exp(A·0)=1 perfect retention, B·0=0 no input) ⇒ canonical gap-skip for free. FIX A survives ONLY for the
  intact-tree heads (move-type/source/realignment), where H,H′ genuinely differ and fwd/rev do NOT share a
  reduced tree — those need a stable-root/canonical-column convention or true relabel-invariance, analyzed
  per-head.
- **G-LATENT:** never concat a binary node's two children in `Children()` order (a child-order leak). Use an
  order-free reduce, or the per-EDGE `τ = proj(D_parent, D_child_of_this_edge, t)` form (canonical by
  construction — an edge names one parent + one child).

## 6. Adversarial critiques and resolutions

**BLOCKING 1 — ReadoutFn must be an ADDITIVE residual over FelsExpm, not a replacement.** *Critique:* the shipped
DB seam (`withResidual`, `mcmc-runner.ts:605-644`) ADDS `f_θ` to the true FelsExpm `scoreEdge`, never replaces
it; a `score(...)→logits` ReadoutFn that plugs a neural EdgeFn into the reattach Pass would DISCARD the exact-
Felsenstein anchor and is only DB-safe if the neural score is itself canonical — defeating the firewall.
*Resolution:* **adopt** — `ReadoutFn` is typed `residual(xPSWM, candPSWMs, baseScore) → Map<Node,Real>`, returning
a residual ADDED to the FelsExpm `scoreEdge`. The A-stream always contributes the exact base; side streams
contribute a residual, never the whole logit. This *is* the firewall, and it makes "reduces to OrigFels"
literal (zero residual ⇒ the base score). The doc's earlier "swap the EdgeFn" framing was wrong; the neural
content lives in the ReadoutFn residual, not a replacement EdgeFn.

**BLOCKING 2 — CombineFn permutation-invariance must be typed-or-tested.** *Critique:* `combine(messages:
NodeState[])` takes an ORDERED array; if the order is `Children()`/Map order (node-id-dependent), a non-
commutative Combine breaks DB silently (flux/DB is blind to it). `LogSum` is commutative (safe), but a future
`AdditiveResidualCombine` (attention over children) is at risk, and the gate has NO message-permutation test.
*Resolution:* **adopt** — Combine consumes an unordered multiset (or every impl must be a commutative +
associative + float-stable reduce), and a permute-invariance test (mirroring `nn-ssm-invariance.test.ts`,
permuting the messages array + relabelling) is added to the reduction gate. The `encodeSubtreeSSM`
residue-sort is the float-stability precedent; the same discipline applies here. Same fix covers the
`crossStreamMasks` selfMask (must be read via the `TreeContext` schedule, never a positional node index).

**CORRECTION 3 — variant 6's interleaved encoder is a distinct Pass impl, not a closed-set option.** *Critique:*
a per-level Mamba needs a cross-node, per-tree-LEVEL signature and forces per-level 3-tensor materialization
inside the hot loop — a different data dependency from every per-column/per-edge component. *Resolution:* accept
— it is a `LevelEncoder` + a second Pass implementation (materialize-per-level), and it is deferred anyway (the
lone ×tree-depth cost blow-up, blocked on FIX A + `ssmPassSeq`). The closed-component-set claim holds for
variants 1–5; variant 6 is honestly a second Pass shape.

**CORRECTION 4 (the important one) — do not build the full config space on speculation.** *Critique:* six
EdgeFn / four Combine / TimeParamFactory / crossStreamMasks / a StreamSpec DSL is de-reduction scaffolding for
variants that are all DEFERRED, for a surrogate not yet shown to beat FelsDot (the NN kernel is still 6-leaf-
noisy, 2 GO / 1 NO-GO). CLAUDE.md: "don't churn production code on speculation." *Resolution:* **strongly adopt**
— the near-term BUILD is only the reduction skeleton (INC-A, + maybe INC-B); everything past that stays as *this
written design*, and a component impl is materialized only when a specific variant is being trained and
measured. The full framework is the FORWARD-COMPATIBLE map, not the near-term worklist. The `StreamSpec`
generalizes to a stages-array only when the peeled variant's second pass actually lands (YAGNI until then).

**Not over-engineered (kept):** the multi-stream concat-at-readout enforced as a *structural* impossibility
(one stream per `runTreeMPPass`, no API to read another stream) is a real invariant in the type system, not a
convention — keep it.

## 7. Build order + near-term scope

**BUILD NOW (bit-identical refactors, zero neural code):**
- **INC-A — the FelsExpm reduction skeleton.** `nn-tree-mp-types.ts` (interfaces); `nn-tree-scaffold.ts` (lift
  `edgeLogExpGetter` bit-neutrally); `nn-edge-fels.ts` / `nn-combine-fels.ts` / `nn-init-fels.ts` (thin wrappers
  over `pullUp` / elementwise-log-add / the leaf-init loop); `nn-tree-mp.ts` `runTreeMPPass` (the inside+outside
  body generalized from `computeColumnNodeMarginals`). **THE GATE** (`nn-tree-mp-reduction.test.ts`): on the
  5-leaf DNA fixture, `runTreeMPPass(FelsExpm/LogSum/FelsInit)` is **Object.is-equal** to `computeColumnNodeMarginals`
  at every present node+column, and Σ_col == `computeLogSub`. `computeColumnNodeMarginals` stays untouched (only
  `edgeLogExpGetter` relocates bit-neutrally) ⇒ Increment 1 + its test stay green. The gate must exercise the
  three outside-pass special cases (leaf-root β mask, sibling-rest order, the transpose) — the reduction is
  "same functions, same operand order," and the test proves it.
- **INC-B (optional, if clean) — Readout-as-Pass.** Parameterize `makeCarriedCLVScorer` → `nn-tree-readout.ts`;
  gate: the existing carried-CLV parity test stays bit-for-bit.

**WRITTEN DESIGN ONLY (materialize per trained/measured variant):** INC-C pipeline+streams; INC-D
`ssmPassSeq` per-column exposure + `initSSMPassThrough` (+ thread `Dm`, a hard-coded const today); INC-E first
side-channel stream + the readout-zeroing reduction test (one test, three configs — the proof that reduction is
via the readout); INC-F EdgeFn de-reductions (PerturbedExpm Δ=0 first, then LearnedExpm R≡Q via the reversible
eigendecomp dispatch); the reproduce-`sSubst` training gate; the `candidateScorer` wiring (additive residual).

## 8. Open questions + deferrals (named)

- **FIX A (downgraded, see §5):** for the REATTACH surrogate, replaced by a forward/reverse column-order
  consistency test + a stable root convention (internal-node Mamba is likely DB-safe with NO content-canonical
  order, because fwd/rev share the reduced tree T′). Content-canonical column order is retained only as a
  fallback if that test fails, and as the real requirement for the intact-tree heads (move-type/source/
  realignment). ΔT=0-at-gaps gives canonical gap-skip for row Mambas for free.
- Mamba exact pass-through needs `ssmPassSeq` (per-position output — `encodeRowSSM` pools and DISCARDS it today)
  AND `Dm` settable to `A` (`SSM_DM=4` is a frozen const). If it can't pass through, that IS the finding (a
  skip must be wired).
- `LearnedExpm` R≡Q bit-identity REQUIRES dispatching through the reversible-Q symmetric eigendecomp
  (`submat.ts:245`), not a generic dense expm (~1e-13 drift otherwise).
- Per-branch LEARNED MATRIX (R itself branch-specific) is FORBIDDEN as default — de-amortizes the expm to
  O(nodes·D³). Only global-R + predicted-τ is on the cheap path.
- MLP-across-sites on the A-stream is FORBIDDEN (no standalone log-semiring identity); only valid as a zeroed
  side stream or a zero-init residual on a FelsExpm base.
- Interleaved variant (6), AdditiveResidualCombine/AttentionReadout trained paths, per-stream intact-H context,
  the realignment/envelope heads — all named, all deferred behind a proven-to-help gate.
