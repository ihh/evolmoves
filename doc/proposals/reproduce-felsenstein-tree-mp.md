# Build plan — neural tree message-passing that reproduces the Felsenstein likelihood (Priority 1)

**Status:** design record, workflow-designed + adversarially verified (`reproduce-felsenstein-tree-mp-design`,
2026-07-04). Conditional-pass with three fixes (folded in below). Spec-first under the Amendment Waiver; the
LaTeX section is drafted after Increment 1 lands.

## Goal

Replace the *proposal* scorer `sSubst` (NOT the acceptance target) with a neural form — a bidirectional
selective-SSM (Mamba) per MSA row → per-node features, then FULL tree message-passing (graph convolution) — that
first **reproduces** the Felsenstein substitution likelihood, then (optionally, on top) beats it via
sequence-context signal. DB-safe for any params by the Extension-I firewall (proposal-only; MH keeps the true
`computeLogSub`), gated by the featurizer-invariance test (the sole DB gate).

## Key repo finding (de-risks everything)

The Felsenstein-exact inside+outside message-passing ALREADY EXISTS in `ts/carried-clv.ts`: `pullUp` (`:78`,
the log-semiring edge transform `logsumexp_j(logP[i][j]+α_c[j])`), the SUM-combine over children
(`felsenstein.ts:288-298`), `combinePi` (`:194`, root `logsumexp_i(logπ_i+α_r[i])`), `upPass` (`:287`, the exact
outside pass, correct `pullUp`-not-pullDown for non-symmetric reversible Q). So Rung 0 is R²=1 **by
construction** — a wrapping + parity harness, not new math.

## Architecture: the swappable-closure schema + zero-init superset ladder

Four closures; each rung swaps ONE and an identity/zero-init recovers the rung below EXACTLY (residual/skip
wiring), so training starts Felsenstein-exact and can only improve the proposal:
```
f_init(residue) → h0_v          // Felsenstein: multi-one-hot log-CLV
f_edge(state_u, edgeParams) → m // Felsenstein: pullUp = logsumexp_j(logP[i][j]+·)
g_combine({m_u}, self_v) → v    // Felsenstein: order-free SUM  (see FIX 1)
ρ(states) → score               // Felsenstein: logsumexp_i(logπ_i+·)
```
- **Two ordered sweeps (postorder inside + preorder outside) realise full-diameter reach** — NOT a
  diameter-deep stack of synchronous conv layers. The ordered schedule IS the long-range mechanism (exact for
  the SUM combine by associativity; the non-associative-combine case is openQuestion #2, an empirical check).
- **Canonicality is automatic:** order-free SUM/logsumexp combine, unordered edges, `f_init` a pure function of
  residue, `ρ`=logsumexp. DISALLOWED: positional `children[0]/[1]`, RNN/Mamba across children, positional child
  attention bias, node-integer-id features. Binary-root stipulation: merge the degree-2 root's two branches
  (exact by root-invariance for reversible Q — which EvolMoves is throughout).

**The learnable edge transform — two options (Ian, 2026-07-04), both reduce to Felsenstein:**
- **Option 2 (perturb the existing `exp(Q·t)`) — faster, cheap warm-up rung.** Add a ZERO-INIT learnable
  perturbation to the precomputed log-transition matrices (`Δ_e = MLP(g_e)`, D=A). No expm in the net.
  Felsenstein = zero-perturbation. But same state count ⇒ limited beyond-Felsenstein capacity (reweights
  transitions, can't add latent states). Wire this FIRST (one-liner on the existing log-P; validates the
  perturbation-trains-and-reduces loop cheaply).
- **Option 1 (predict a rate residual `ΔQ` on a LARGER state space, net expm's it) — the expressive payoff
  rung.** Base `Q` embedded in a D×D zero-padded block + predicted `ΔQ_node` (from node features),
  row-normalized to a valid generator (off-diag ≥ 0, diag = −row-sum), then `P_edge = expm(Q_node·t)`. Reduces
  to Felsenstein EXACTLY at `ΔQ=0, D=A`. The D−A extra latent states are covarion/hidden-rate states the expm
  mixes ⇒ the real heterogeneity capacity a fixed Q lacks (⇒ width D ≥ 20, 24-32 on protein). Cost: a
  DIFFERENTIABLE expm per edge (D³/eigendecomp), amortized over columns (rate matrix is per-node), GPU-batchable
  over edges. This is where beating Felsenstein on heterogeneous data actually lives.
- Firewall bonus: it is a PROPOSAL scorer, so neither perturbed-P nor predicted-Q must be a valid likelihood —
  be loose for mixing, tighten only for interpretability.

**The ladder:** Rung 0 (Felsenstein-exact) → Rung 1 (learnable edge — Option 2 first, then Option 1 for the
larger state space; zero-init ⇒ Felsenstein) → Rung 2 (edge-local **additive-residual**
attention combine — see FIX 1) → Rung 3 (widen D, add Mamba per-COLUMN row features as `f_init`, one-hot block
skipped through so zeroing the SSM block = Rung 1). "Graph conv alone may be fine" — attention/MLP-on-top is
optional and only after graph-conv matches Felsenstein.

## Fork resolved: (A) log-semiring backbone + reduction knobs (Ian, 2026-07-04)

The message-passing nonlinearity IS logsumexp (the log-semiring — the operation that marginalizes latent
ancestral states); that is the correct inductive bias, NOT a limitation, and it is WHY Felsenstein is exactly
recoverable. The generic activation functions (ReLU/GELU) live in the correction/feature pathways (the
edge-correction MLP `Δ_e`, the additive-residual attention, the Mamba), never in the core sum-combine. Rejected
(B): a generic-activation net with no logsumexp backbone only APPROXIMATES Felsenstein (no exact special case).

**INIT AT THE SPECIAL CASE.** The net is initialized to be EXACTLY Felsenstein, then training perturbs — so
"does training stay put (fixed-Q ⇒ no headroom) or move away and help (heterogeneous ⇒ real headroom)" is the
single clean measurable. Ingredients: zero-init the edge-correction MLP + attention residual; pass-through-init
the Mamba. Two reduction FLAVORS, each a strict-superset TEST:
- **Exact (set the weights):** (i) no Mamba — one-hot leaves + all-zeros-in-log (all-ones-in-prob) ancestral
  init + D=A ⇒ bit-identical Felsenstein. (ii) Mamba on but state-space ZEROED (WB=WC=0 ⇒ h≡0, so C and the
  Δt time-warp are both irrelevant) + the D skip + identity input/output projections ⇒ still bit-identical
  (per-column pass-through: y_t = D·(Win·x) with Win=I, D=1 ⇒ the residue one-hot). Assert-R²=1 tests.
- **In-the-limit (zero-variance init):** the pass-through IS the MEAN of the init — init the Mamba at
  pass-through (identity Win, WB=WC=0, D=1, gate open) + small variance; the UNTRAINED net is then Felsenstein
  up to O(init-variance), and variance→0 recovers it exactly. A continuous knob.
Caveat to verify: nn-ssm.ts must HAVE an exact pass-through weight setting (D-skip + zeroed state is most of it;
the projections are linear so identity is representable). If it CANNOT be made an exact pass-through, that is
itself a useful finding — the variant needs a skip we haven't wired. The Mamba pass-through needs the
PER-COLUMN (per-position) output (Increment 6), not the pooled vector.

## The three adversarial fixes (BLOCKING — apply before building the relevant rung)

1. **Attention combine = ADDITIVE residual, FORBID convex-combination.** A softmax/convex-combination combine
   (weights sum to 1) CANNOT represent Felsenstein's un-normalised sum (implicit child weights all 1, summing to
   #children). Use `g_combine = Σ_u m_u + bilinear_residual` (the existing `nn-attention.ts` q·k form, additive
   + zero-init-inert). Attention sits ON TOP of the sum, never replaces it. (This is Ian's clarification,
   independently confirmed by the adversary — the crux.)
2. **The heterogeneous-win experiment needs a per-column-MIXTURE third baseline.** MixDom's cross-domain-Q
   signal is largely captured by a per-column class-mixture Felsenstein (CAT / codon-site-ω, both shipped) with
   NO Mamba; the Mamba's only genuine edge is exploiting domain CONTIGUITY. Win criterion: context-free (single
   pooled Q) ≤ **per-column mixture** ≤ neural ≤ oracle (`mixdomForwardLogZ`), with the neural win demonstrated
   OVER the per-column mixture (paired-bootstrap CI + seed sweep). Otherwise the "strategic win" is illusory.
3. **Increment-1 parity assertion holds only on present/induced-subtree nodes.** `logsumexp_i γ_v ==
   ColumnLogProb` is FALSE for nodes absent from a gapped column's induced subtree (`computeFelsensteinMatrix`
   skips `!msaColumn.has(node)`, `felsenstein.ts:263`). Restrict the γ_v assertion to present nodes (mirror the
   `anyIn`/`cKey` branching `scoreEdge` already uses).

## Build order (each a committable increment)

1. **(FIRST COMMIT) Felsenstein-exact MP + parity.** `ts/felsenstein-marginals.ts` factoring the inside+outside
   out of `carried-clv.ts` (import `pullUp`/`upPass`/`combinePi`; do NOT duplicate) + expose per-node marginals
   `γ_v = α_v + β_v`. Test: (a) per-column root readout == `ColumnLogProb` ≤1e-12, (b) Σ_col == `computeLogSub`
   ≤1e-12, (c) γ_v-marginal identity at every PRESENT node (FIX 3). Bit-identical, zero-risk, the R²=1 anchor.
2. Swappable schema + Rung 0 (`ts/nn-tree-mp.ts`, `EdgeFn/CombineFn/InitFn/ReadoutFn`) + invariance test
   (permute + relabel + the column-scatter step — extend `nn-ssm-invariance.test.ts`; the SOLE DB gate).
3. Reproduce-gate harness: held-out fresh-Yule-tree simulator, fixed known Q, metrics (Spearman ρ, top-1,
   centered R²), Rung-0 R²=1 assertion.
4. Rung 1 (learnable edge, zero-init) — must recover Rung-0 accuracy on held-out.
5. Rung 2 (additive-residual edge-local attention, zero-init) — reuse `nn-attention.ts`; assert residual=0 ⇒ Rung 1.
6. `nn-ssm.ts` per-column exposure (`ssmPassSeq`/`encodeRowSSMPerPosition`); keep pooled path bit-identical (regression test).
7. Rung 3 (+Mamba features) + heterogeneous eval: `simulateMixDom` (≥2 divergent Q^(d)); IID negative control
   FIRST (neural−context-free ≈ 0), then the four-way win criterion of FIX 2.
8. Per-candidate scorer + DB-safe wiring (`makeNeuralCLVScorer` mirroring `makeCarriedCLVScorer`;
   `attachmentPolicy.candidateScorer`; bit-identical when zero).

## Named deferrals

End-to-end Mamba-projection training (v1 fixed-seed random-feature); GPU port of the neural sweeps (after the
gate); layer stacks beyond the 2 ordered sweeps (widen d, don't stack); conditioning the edge on Q
(cross-Q generalization, after fixed-Q reproduction); sampled-graft-offset scorer; NeuralTKF as an alternative
heterogeneous source; production ESS/second wiring (gated behind parity-beating on held-out heterogeneous data).

## Open questions (flagged, empirical)

ℒ=2-reaches-diameter once the combine is non-associative (check on deep/caterpillar); pooled `encodeRowSSM`
ySum/yLast bit-identicality under per-position exposure; MixDom Q-divergence needed to open a measurable gap;
whether Rung-1 edge features (ℓ_e, branch embedding) suffice without Q as an input.
