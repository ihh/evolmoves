# Neural-guided MCMC proposals for Bayesian phylogenetics — design note

> **⚠ Reconciled 2026-06-25 — the buildable plan is `nn-mcmc-proposal-plan.md`.**
> This sketch was written without EvolMoves repo knowledge; the companion plan
> maps it onto the actual codebase + the `ihh/selectssm` Burn Mamba. Its core
> thesis — **MH owns correctness; the net only affects mixing** — is correct and
> adopted in full. Redirections/corrections (details + `file:line` in the plan):
>
> - **Premise (§6):** the authoritative sampler is **TypeScript**, not "already
>   Rust/WASM/WebGPU." Architecture is re-cast as **TS-environment ↔
>   Rust/burn-policy**; the score-function firewall still keeps the environment
>   out of the autodiff graph.
> - **Mamba (§6):** `selectssm` **already** provides a *trainable*, bidirectional,
>   JAX-parity-verified chunked selective scan (+ the Mamba-3 complex-SSM trick),
>   RCPS severable — **don't reimplement; wrap it.**
> - **Reuse, don't rebuild:** `reattachMTM` already is the MTM **RLOO baseline +
>   attention-partition-function** machinery (DB-exact `logZF`/`logZR`/Hastings);
>   the likelihood-weighted attachment scorer is the regraft anchor
>   $s_i^{\text{subst}}$; the simulator, SBC, RF/branch/alignment displacement
>   metrics, Fitch (presence/absence), the outside-CLV pass, and the adapt hook
>   all exist.
> - **∂ℓ/∂t_e (§2.1):** **analytic, not "reverse-mode"/finite-difference** —
>   differentiate the peeled branch scorer ($\partial_t e^{Qt}=Q e^{Qt}$, free in
>   the eigenbasis); the indel half is already analytic. An *environment feature*,
>   never in burn's graph.
> - **Cost (§2.2):** "asymptotically free vs the likelihood floor" holds at
>   *genomic* $L$; at current EvolMoves scales the net is real overhead —
>   adoption is an **ESS/second** bet to be *measured*, not assumed (the binding
>   risk).
> - **Reward metric (§1):** $\|\cdot\|^2$ is **composite** over
>   topology+branch-length+alignment (three spaces), not Euclidean — needs
>   standardized per-component weighting.
> - **GPU (§6):** burn-wgpu and the existing hand-written WGSL are **two** WebGPU
>   stacks — start CPU-WASM (ndarray) before adding GPU contention.

## TL;DR

A state-augmented MDP whose augmentation is the backward autocorrelation window, optimized by REINFORCE with a **memoryless, MH-corrected proposal network** (per-node Felsenstein/Fitch content + tree-structure features → **Mamba sequence embedding** → autoregressively factored heads, with attention over regraft candidates anchored on data-informed substitution/parsimony scores), variance-reduced by a **multiple-try sibling (RLOO) baseline**, with the reward window set adaptively by Sokal/Geyer and the whole thing validated against a simulation oracle via SBC. Correctness is owned by Metropolis–Hastings throughout; only the mixing rate is ever exposed to the learned components. **Target platform: all-Rust on `burn` (wgpu backend), co-located with the existing sampler, deploying to WASM/WebGPU.**

---

## 1. RL framing

**Setup.** Treat MCMC as an MDP and tune the proposal by policy gradient,
$$\nabla_\theta J = \mathbb{E}\Big[\textstyle\sum_t \nabla_\theta\log\pi_\theta(a_t\mid s_t)\,(G_t - b_t)\Big],$$
estimated from the chain itself. The MH correction against the *true* target holds invariance for any $\theta$, so the learned proposal affects only efficiency, never correctness — the firewall that licenses everything aggressive downstream (simulation pre-training, reward design that would otherwise be reckless). REINFORCE already expresses "short-term loss for long-term reward" through the return-to-go $G_t$ (an unbiased single-sample estimate of $Q(s_t,a_t)$); no critic is required to express that capability.

**Reward.** Acceptance alone collapses to $\delta$-moves; raw ESJD $\|x_t-x_{t-1}\|^2$ is the lag-1 surrogate and is gamed by oscillation (any period $\nmid w$ for fixed lag $w$). We use a **backward-windowed mean squared displacement**
$$R_t = \frac{1}{W'}\sum_{w=1}^{W'} \|x_t - x_{t-w}\|^2,\qquad W'=\min(W,t),$$
which at stationarity estimates $2\,\mathrm{tr}(\Sigma)\,(1-\bar\rho_w)$ — i.e. maximizing it minimizes a truncated, trace-weighted integrated autocorrelation across all directions of state space at once. The window is **backward**, which is load-bearing: the reward is fully determined the instant $x_t$ is chosen, so no forward rollout is needed to evaluate it. Optional mild long-lag tilt $\alpha^{W-w}$ ($\alpha\lesssim 1$); aggressive concentration re-narrows toward single-lag gaming, so keep it gentle and let the baseline strip the trivial short-lag offset instead.

**State.** The windowed reward makes the true Markov state the order-$W$ window $(x_{t-W+1},\dots,x_t)$ — a non-Markovian reward promoted to Markovian by state augmentation. Consequence: the *return* depends on the window, but the **proposal stays point-defined**, $\pi_\theta(\cdot\mid x_t)$, which keeps MH reversibility tractable (a history-dependent proposal would not). Window-defined objective, point-defined proposal: the asymmetry is the operating point.

**Baseline (no critic for now).** A non-repeating state space rules out tabulating $V(s)$. We use the **sibling leave-one-out** baseline native to Multiple-Try Metropolis: the $K$ proposals from $s_t$ share the entire backward window, so the LOO mean of their *windowed* (not one-step) rewards is a valid, action-independent baseline at the cost of $K$ single-step proposal evaluations — no rollouts, no revisiting. Its reach is backward/local: it removes the pick-at-$s_t$ variance but not the forward return-wandering variance. A plain running-mean baseline sits underneath as the zero-effort floor. A learned window-aware $V_\phi$ is the deferred upgrade if and only if the forward-horizon variance later proves to be the binding constraint — not built now.

**Window selection.** $W$ must clear the slowest timescale of interest (inter-mode crossings) without reaching into stationarity, where lags contribute a $\theta$-independent constant that only adds gradient noise. Set adaptively by **Sokal windowing** — smallest $W$ with $W\ge c\,\hat\tau(W)$, $c\approx 5$–$10$ — or Geyer initial-sequence estimators (licensed by reversibility). Same ESS machinery as standard diagnostics; note $W$ is a *multiple* of $\tau$, not $\tau$ itself. Honest limit: both detect the *first* noise floor, so a run too thin on crossings truncates at the within-mode plateau and never sees the slow knee. The windowing is only as honest as the crossings in the run — cross-check with between-chain $\hat R$ on a tree-distance statistic.

**Online adaptation.** Adapting $\theta$ along the chain breaks the Markov property; use diminishing adaptation (Roberts–Rosenthal) or freeze $\theta$ after warmup and run a clean chain.

---

## 2. Policy network

The encoder produces per-node embeddings shared across all heads; the heads form an autoregressively factored proposal. Separate physical networks for the parameter heads (reattachment/split point, branch lengths) is an efficiency choice, not a semantic one — treat them as one factored policy.

### 2.1 Inputs / embeddings (per node or branch)

- **Content (soft, model-based):** Felsenstein conditional-likelihood / PSWM vectors at the node. Captures the substitution-model posterior over states.
- **Content (hard, model-free):** Fitch parsimony state-sets and **per-node homoplasy load** (sites with ambiguous/non-singleton Fitch sets, or incident parsimony changes). One bottom-up integer pass, no derivatives. This is the topological-uncertainty signal — high load marks nodes where sites disagree about resolution, i.e. where topology moves should concentrate. Complementary to Felsenstein, but note both degrade on the *same* long-branch configurations (Felsenstein saturates, Fitch homoplasy explodes).
- **Saturation / low-trust flag:** a per-node branch-length / divergence indicator so the network *knows* when both content surrogates are unreliable rather than confidently interpolating. Cheap; turns a silent failure mode into a represented one.
- **Local tree structure:** min/mean distance-to-leaf, hops-to-root, surrounding branch lengths. Partly proxies for the history the memoryless policy cannot see.
- **First-order likelihood gradient $\partial\ell/\partial t_e$** w.r.t. branch lengths — one reverse-mode sweep, no Hessian. "Distance from optimum" signal. (This replaces the originally-floated curvature feature, which would have cost a Hessian diagonal per proposal; dropped.) **[Reconciled — analytic, not reverse-mode/FD:** differentiate the peeled branch scorer ($\partial_t e^{Qt}=Q\,e^{Qt}$, free in the eigenbasis `submat.ts` already computes); the indel half is already analytic (`fsa/derivatives.ts`). An environment-computed feature, never in burn's graph. Plan H4.**]**
- **Embedding — Mamba (recommended).** Squash the per-node feature sequence (over alignment columns) to a vector via a **bidirectional Mamba / selective-SSM encoder**. This is a deliberate choice forced by the cost analysis in §2.2, not a default: the column-sequence embedding is the one component paid, uncached, on every neural-guided move, and it must be **subquadratic in alignment length $L$** or it dominates the per-move likelihood scan. Check the SSM scan ordering does not smuggle in a spurious dependence on leaf order — features must be invariant to leaf ordering and child rotation, since forward and reverse must see identical orderings or the MH ratio breaks. (The data-dependent RoPE-trick / complex-SSM variant — Mamba-3 — is available as an option but its value for MSA-column sequences, versus its parity/state-tracking motivation, is open; off by default. See §7.)
- **Graph convolution (deferred):** 2–3 rounds of message passing along tree edges, added *only if* move-type selection needs non-local context. The data-informed reattachment score already carries the non-local signal for graft placement, so this is postponable rather than day-one. When added, 2–3 layers is the natural amount (propagate subtree summaries to internal nodes without oversmoothing away the locality that distinguishes candidate branches).

### 2.2 Encoder cost — why the embedding must be subquadratic

The per-neural-move floor is the Felsenstein scan over the whole MSA, $O(N L A^2)$ (cached partially for local moves, busted entirely by global parameter moves). The encoder's content features are internal PSWMs, i.e. posterior **marginals** = inside $\times$ outside. Inside conditionals cache (path-to-root for local moves); **marginals do not**, because the outside messages are globally coupled — any change shifts every node's outside message, hence every marginal. So the encoder has **no caching lever** and is paid in full on every neural-guided move (and computing marginals adds the outside pass, ~2× the bare inside-only likelihood — a cost the data-informed feature itself imposes).

Given that, the only lever on encoder cost is per-node column work, $L$ vs $L^2$:

- Self-attention over $L$ columns: $O(L^2)$ per node, $O(L^2 N)$ total → **$L\times$ the floor**.
- Subquadratic SSM (Mamba): $O(L)$ per node, $O(L N)$ total → **$O(1)$ over the floor**, i.e. asymptotically free relative to the likelihood scan already run every step.

Caching does not rescue the quadratic version: both encoder and floor would take the same path-to-root discount, leaving the ratio $L$ intact — and the marginals don't admit even that discount. For genomic-scale $L$ (thousands) the $L\times$ factor is decisive, which is why the embedding is Mamba rather than attention. (Short-alignment / small-$L$ regimes could use plain attention for simplicity; we are targeting genomic $L$.) Note this concerns only the **content encoder**; the regraft cross-attention is separate and cheap — $O(N)$ candidate keys, not $L^2$ — so that stays attention.

> **[Reconciled — scope caveat:** the "$O(1)$ over the floor" argument holds at *genomic* $L$. At current EvolMoves scales (small $N$, $L$ in the hundreds) the Felsenstein floor is cheap, and the encoder — plus the ~2× outside pass needed to materialize the marginal content features on *every* neural move — is real per-move overhead. So at present scales the net is an **ESS/second bet to be measured**, not a free lunch; the asymptotics bite at genomic $L$. Plan H2/H5.**]**

### 2.3 Outputs / heads (autoregressively factored)

$$\pi_\theta(a\mid s) = \pi(\text{type})\cdot\pi(\text{branch}\mid\text{type})\cdot\pi(\text{target}\mid\text{type},\text{branch})\cdot\pi(\text{lengths}\mid\cdots)$$

- **Move type:** categorical over the move set.
- **Source branch | type:** categorical over nodes/branches, driven by per-node features including homoplasy load (propose where topology is contested).
- **Regraft target | …:** **attention-style softmax** over the candidate attachment set. Query = pruned-subtree summary (the substitutions it carries); keys = candidate-branch embeddings. Logits are a **residual on the existing data-informed scores**:
  $$\text{logit}_i = \underbrace{s_i^{\text{subst}}}_{\text{match-column score}} + \underbrace{\Delta_i^{\text{pars}}}_{\text{parsimony delta (pSPR)}} + f_\theta(\text{embeddings})_i.$$
  Anchoring on the two cheap, independently-derived surrogates means the network at worst recovers the current hand-designed proposal and at best learns where they are miscalibrated; it also keeps the reverse density well-behaved. The substitution and parsimony surrogates fail *differently* off long branches, so the net can learn to arbitrate.
- **Continuous parameter heads** (pendant length, split point, branch lengths): explicit densities (Gaussian/lognormal, or a flow) so the reverse density is evaluable. These carry obligations the categorical heads do not (see §3).

---

## 3. Acceptance-ratio bookkeeping (load-bearing terms only)

Factored proposal ⇒ the reverse density is a product of per-factor ratios, each tractable. The terms that do **not** cancel and must be computed exactly:

- **Attention partition functions.** The forward regraft softmax normalizes over candidates available at $x$; the reverse over candidates available at $x'$ — a *different* set, since the tree changed. The ratio of denominators is a genuine term in $\alpha$, not a constant.
- **Continuous-proposal densities and Jacobians.** Each continuous head needs its reverse density evaluated; any move that simultaneously changes topology and proposes lengths carries a dimension-matching / change-of-variables (Jacobian) term. The discrete and continuous factors multiply into one ratio — the continuous ones are where reversibility usually breaks in practice.
- **Invariance.** MH against the true target gives invariance for any $\theta$; the network is therefore optimized for efficiency only, and a wrong network costs mixing rate, never correctness.

(Detailed-balance / reversibility conditions on the factored move are assumed in context and enforced by the above; not re-derived here.)

---

## 4. Training

- **Objective:** REINFORCE on the windowed reward, $\nabla_\theta J = \mathbb{E}[\sum_t \nabla_\theta\log\pi_\theta(a_t\mid s_t)\,(G_t-b_t)]$, with $G_t$ the discounted windowed return-to-go and $b_t$ the sibling-LOO baseline. Forward discount $\gamma$ / horizon truncation are the credit-assignment axis — orthogonal to the backward reward window $W$ (reward design). Index each displacement term at its *later* endpoint $t$ (earliest step at which it is fully determined) to keep reward-to-go unbiased.
- **Sampling:** one or a few chains supply the trajectory estimate; the $K$ multiple-try siblings per step supply the baseline ensemble.

---

## 5. Validation

- **Diagnosis (unconditional win):** with simulated data the true tree is an external oracle the chain-internal diagnostics structurally lack. Check that high reward actually correlates with approach-to-truth (tree distance) — a high-reward / far-from-truth chain is being gamed, and you can *see* it.
- **Correctness via SBC:** prior-drawn $\theta^\star$ ranks uniformly among posterior draws (this is just exchangeability), testing the sampler **without ever evaluating the intractable posterior**. Over tree space, use a univariate projection (clade indicator or distance-to-truth) to define the rank. $\theta^\star$ must come from the prior or it is spot-checking, not calibration; SBC validates the sampler, not the model.
- **Manufactured crossings:** simulate a curriculum of knife-edge multimodal datasets (short alignment, long branches, near-equally-supported topologies) where mode-hopping is frequent, so reward and window-estimator are not signal-starved; train there, transfer.
- **Simulation gap:** a sim-trained proposal meeting real (often misspecified, hence genuinely multimodal) data is exposed — but the MH firewall demotes this from bias to mere inefficiency. If truth enters the *offline* reward at all, it must be **potential-based shaping** ($\gamma\Phi(s')-\Phi(s)$) or a known-target match — never raw distance-to-truth, which trains a mode-seeker (the Tree Reconstruction Game regime: RL for search, wrong measure-theoretic object for sampling).

---

## 6. Implementation: Rust / `burn` / WebGPU

**Recommendation: build the whole system in Rust on `burn` (wgpu backend), co-located with the existing sampler — not a JAX trainer + Rust-environment split.** The reasoning is structural, not preference:

- **Score-function estimator ⇒ clean environment/policy split; nothing crosses the autodiff boundary.** The sampler (already Rust / WASM / WebGPU) is the *environment*: it owns the tree, Felsenstein/Fitch, the windowed reward, and MH. The network is the *policy*. The only differentiated quantity is $\nabla_\theta\log\pi_\theta(a\mid s)$ on collected $(s,a)$ pairs — the sampler is never in the graph. JAX's usual edge (flexible autodiff over an awkward computation) is therefore neutralized: the awkward computation isn't differentiated, and the in-graph surface (matmuls, a selective scan, a masked softmax) is vanilla.
- **The unsettled research surface is outside the graph.** Reward design (window, shaping, $\alpha$ tilt) is a scalar function of chain history — cheap to iterate in any language, so JAX buys little where the iteration actually happens.
- **Train/deploy unification.** `burn`'s wgpu backend trains on the *same* WebGPU abstraction you deploy to (WASM), so the forward pass is identical code in training and deployment: the WASM deploy port is essentially free and cannot drift from what was trained. The alternative (JAX net + Rust env) requires a second, hand-written WebGPU inference path for deployment plus a feature-serialization/RPC boundary at every step.
- **MH owns correctness**, so any residual train/deploy numeric drift costs efficiency, not correctness — making the shared-forward-pass property a safety margin rather than mere convenience.
- **`burn` specifics:** autodiff is a core decorator (`Autodiff<Wgpu<…>>`) composable with the wgpu backend; an `ndarray` backend gives deterministic CPU tests; WASM deployment is supported. (Add `#![recursion_limit = "256"]` for the wgpu backend's type nesting.)

> **[Reconciled — largely already DONE:** `ihh/selectssm` provides a *trainable* burn-Autodiff chunked selective scan (matmul-within-chunk + sequential cross-chunk loop — exactly the construction described below), a `BidirectionalMamba`, and JAX golden-fixture parity for forward *and gradients* (+ the Mamba-3 complex-SSM trick; RCPS severable). Wrap it as a burn `Module`; do **not** reimplement the scan. Plan §0/§2/H7.**]**

**Mamba on `burn`.** Existing Rust Mamba implementations are inference-only, so the trainable layer is something to implement. The piece to write is the **chunked selective scan**: matmuls within a chunk plus a short *sequential* scan across chunks. This needs **no associative-scan / prefix-sum primitive** (neither `burn` nor WebGPU exposes one at a high level), and the short cross-chunk loop differentiates for free under `burn` autodiff. At per-node column-sequence lengths the chunked form is more than adequate — a hardware-aware parallel scan is unnecessary. Port from the existing JAX chunked-scan implementation rather than reinventing, sharing nomenclature across the two languages.

**Ergonomics caveat.** Rust DL ergonomics for architecture search are rougher than JAX. Mitigated here because the real iteration surface is the reward (outside the graph) and the tree/state interface (Rust-native regardless), not the layer zoo. Do **not** reimplement the sampler in Python/JAX — keep it authoritative in Rust as the environment.

---

## 7. Open / deferred

- **Learned window-aware critic $V_\phi$** — only if forward-horizon return variance becomes the binding constraint; would reuse this encoder plus an order-$W$ window summary.
- **Data-dependent RoPE-trick / complex-SSM (Mamba-3) encoder variant** — enables sequential state-tracking; open whether that helps MSA-column embedding versus its parity/modular-arithmetic motivation. Optional, off by default.
- **GCN message passing** — only if move-type selection needs non-local context the data score doesn't already supply.
- **Long-lag tilt $\alpha$** — tune mild; watch the gaming boundary.
