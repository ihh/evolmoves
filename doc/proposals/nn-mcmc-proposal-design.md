# Neural-guided MCMC proposals for Bayesian phylogenetics — design note

## TL;DR

A state-augmented MDP whose augmentation is the backward autocorrelation window, optimized by REINFORCE with a **memoryless, MH-corrected proposal network** (per-node Felsenstein/Fitch content + tree-structure features → Mamba embedding → autoregressively factored heads, with attention over regraft candidates anchored on data-informed substitution/parsimony scores), variance-reduced by a **multiple-try sibling (RLOO) baseline**, with the reward window set adaptively by Sokal/Geyer and the whole thing validated against a simulation oracle via SBC. Correctness is owned by Metropolis–Hastings throughout; only the mixing rate is ever exposed to the learned components.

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
- **First-order likelihood gradient $\partial\ell/\partial t_e$** w.r.t. branch lengths — one reverse-mode sweep, no Hessian. "Distance from optimum" signal. (This replaces the originally-floated curvature feature, which would have cost a Hessian diagonal per proposal; dropped.)
- **Embedding:** squash the per-node feature sequence to a vector via **bidirectional Mamba (RoPE trick)**. Check the SSM ordering does not smuggle in a spurious dependence on leaf order — features must be invariant to leaf ordering and child rotation, since forward and reverse must see identical orderings or the MH ratio breaks.
- **Graph convolution (deferred):** 2–3 rounds of message passing along tree edges, added *only if* move-type selection needs non-local context. The data-informed reattachment score already carries the non-local signal for graft placement, so this is postponable rather than day-one. When added, 2–3 layers is the natural amount (propagate subtree summaries to internal nodes without oversmoothing away the locality that distinguishes candidate branches).

### 2.2 Outputs / heads (autoregressively factored)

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

## 6. Open / deferred

- Learned window-aware critic $V_\phi$ — only if forward-horizon return variance becomes the binding constraint; would reuse this encoder plus an order-$W$ window summary.
- GCN message passing — only if move-type selection needs non-local context the data score doesn't already supply.
- Long-lag tilt $\alpha$ — tune mild; watch the gaming boundary.
