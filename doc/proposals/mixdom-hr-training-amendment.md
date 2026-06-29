# Proposal: MixDom parameter training (Holmes–Rubin block moves + per-domain indel + top-level process) + a prior-coverage audit

**Status:** proposal for review (LaTeX-first). No `doc/tex/main.tex` edit until approved.
**Task:** #240. **Depends on:** `\secref{mixdom}` (the MixDom forward, shipped), `\secref{subparamgibbs}`/`\secref{subparamgibbsmix}` (Holmes–Rubin block-Gibbs template), `\secref{indelparam}` (TKF92 indel moves template).
**Provenance:** derived + adversarially verified by a 15-agent workflow (numerical brute-force enumeration confirmed the forward–backward algebra; several drafting errors were caught and are folded in below — see §10).

---

## 0. What this proposes

Make the MixDom model **trainable**: resample every MixDom parameter inside the MCMC, with proper priors on all of them. Concretely:

- **Per-domain substitution** `(S^{(d)}, \eqm^{(d)})` — data-informed Holmes–Rubin block-Gibbs, reusing the C-mixture facility, but with the responsibility supplied by a **domain-segmentation forward–backward** rather than the iid per-column mixture ratio (§2, §3).
- **Per-domain indel** `(\lambda_d, \mu_d)` + the per-domain fragment-extension chain `\varepsilon^{(d)}` (and weights `\phi_d`) — the **same three Metropolis slides as TKF92** (`\secref{indelparam}`), one set per domain, data-informed by the segment posterior (§4).
- **Top-level process** `\kappamain` (domain-count geometric) and `\nu` (domain-class distribution) — Dirichlet/Beta data-informed moves driven by the expected domain count `E[D]` and per-class count `E[n^{\mathrm{dom}}_d]` (§5).
- **Priors on all of the above** (§6), plus an **audit** confirming the existing TKF92 / MixFrag / TKF-DP / C-mixture / GTR / +Γ / +I parameters already carry proper priors — with one real gap flagged (MixFrag `λ,μ`).

The deliverable on approval is a new spec subsection (proposed placement in §9) followed by the TS implementation (term + operators + CLI + codec) and SBC + joint-DB validation (§7).

---

## 1. The MixDom parameter set (from `\secref{mixdom}`)

| Level | Parameter | Meaning | Sampled how |
|---|---|---|---|
| top | `\kappamain = \lambda_{\mathrm{main}}/\mu_{\mathrm{main}}` | geometric domain-count | Beta move (§5) |
| top | `\nu` (`domDist`, length `\ndom`) | domain-class distribution | Dirichlet move (§5) |
| per-domain `d` | `\eqm^{(d)}` | equilibrium freqs | uniformization-Dirichlet block (§3) |
| per-domain `d` | `S^{(d)}` | exchangeabilities (`Q_d = S^{(d)}\eqm^{(d)}`, RAW, no unit-rate norm) | pooled-Gamma block (§3) |
| per-domain `d` | `\lambda_d, \mu_d` | TKF92 insertion/deletion | Metropolis slides (§4) |
| per-domain `d` | `\varepsilon^{(d)}` (`F×F`), `\phi_d` | fragment-extension chain | Dirichlet block / slide (§4) |

**v1 scope (d3f1).** `\nfrag = 1`, one substitution class per domain, so a *domain* is a *site class* and `\varepsilon^{(d)}, \phi_d` have no free parameters. The derivations below are written generally but are validated on d3f1; the general-`\nfrag` / per-(domain×fragment×site-class) emission `E(d,j,f)=\sum_c\omega_{dfc}U(j,c)` case (spec `\eqref{eq:mixdom-emission}`) is noted as a scope caveat wherever it changes the responsibility (§3, §10).

---

## 2. Foundation: the domain-segmentation forward–backward

MixDom is a **semi-Markov (segmental) HMM**: the latent is a partition of the `L` columns into contiguous blocks `0=l_0<\dots<l_B=L`, each block carrying a class `d`. The shipped forward already integrates out the within-block latents (fragment chain, per-branch last-touched carry, End-closure) into `G(i,j,d)`, leaving the segmentation as the only top-level latent. Training needs the **posterior over that segmentation**, which is a forward–backward over block boundaries.

**Forward (shipped, `mixdom.ts`):** `\bar F(0)=1`, `F(l,d)=\kappamain\,\nu_d\sum_{k<l}\bar F(k)\,G(k{+}1,l,d)`, `\bar F(l)=\sum_d F(l,d)`, and `Z=(1-\kappamain)\,\bar F(L)`.

**Backward (new, one `O(L^2\ndom)` sweep):**
```
β̄(L) = 1 − κ_main                                            (the geometric terminator, folded in here)
β̄(l) = Σ_{m>l} Σ_e  κ_main · ν_e · G(l+1, m, e) · β̄(m)        (l = L−1 … 0)
```
It is **class-independent** (a later block's `G` does not depend on an earlier block's class), so a single sequence `β̄(l)` suffices. Self-check (forward–backward consistency): `β̄(0) = Z = (1-\kappamain)\bar F(L)` — assert to f64.

**Posteriors:**
- Block posterior: `Pr(block=[k+1,l], class=d | MSA) = F̄(k)·κ_main·ν_d·G(k+1,l,d)·β̄(l) / Z`.
- Boundary posterior: `π_bd(l) = F̄(l)·β̄(l)/Z`, with `π_bd(L)=1`.
- **Per-column-per-class responsibility** (the key object): `γ_d(j) = Σ_{k<j≤l} [block posterior]`, with `Σ_d γ_d(j) = 1`. (Naïvely `O(L^2)` per column → `O(L^3\ndom)`; computed in `O(L^2\ndom)` total by scattering each block's mass over its column span with a prefix/difference array.)
- Expected domain count: `E[D] = Σ_{l=1}^{L} F̄(l)β̄(l)/Z` (always `≥1`; the terminal block is certain).
- Expected per-class domain count: `E[n^{\mathrm{dom}}_d] = (1/Z) Σ_{l} F(l,d) β̄(l)`, with `Σ_d E[n^{\mathrm{dom}}_d] = E[D]`.

Total added cost is `O(L^2\ndom)` — the backward sweep plus the posterior reductions — asymptotically equal to (and reusing the tables of) the existing forward.

**Why this is NOT the C-mixture responsibility.** In the C-mixture (`\secref{subparamgibbsmix}`) the class is drawn iid per column, so `γ^{\mathrm{mix}}_c(j)=w_c L^{(c)}(j)/Z_{\mathrm{mix}}(j)` is a per-column ratio with the cancellation `γ_c/L^{(c)}=w_c/Z_{\mathrm{mix}}`. MixDom couples columns: a block forces a *run* of columns to one class, the block likelihood `G` is a joint over a variable-length run that does **not** factor per column, and there is a single global `Z`. **The `γ/L=w/Z` cancellation has no MixDom analogue** — this matters for the substitution E-step weight (§3). MixDom also has a sufficient statistic the mixture lacks entirely: the segment-count posterior `E[D]`, which drives the top-level `\kappamain`/`\nu` moves.

---

## 3. Per-domain substitution moves (Holmes–Rubin block-Gibbs)

Reuse the C-mixture facility (`\secref{subparamgibbsmix}`, `block-gibbs.ts`, `holmes-rubin.ts`), with the responsibility from §2. Per-domain expected substitution stats (endpoint-conditioned Felsenstein HR integrals run **under `Q_d`**):
```
n_d        = Σ_j γ_d(j)
T^{(d)}_i  = Σ_j  [γ_d(j) / U(j,d)] · Σ_branches Σ_{a,b} α^{(d)}_a β^{(d)}_b I^{ab,(d)}_{ii}(t)
N^{(d)}_ij = Σ_j  [γ_d(j) / U(j,d)] · S^{(d)}_ij ... (transition flux, same weight)
r^{(d)}_x  = Σ_j  γ_d(j) · (root occupancy at j under d)        ← root term uses γ_d(j) directly
```
**Critical correction (verifier-caught):** the branch (dwell/transition) accumulators take weight **`γ_d(j) / U(j,d)`**, *not* `γ_d(j)`. `U(j,d)` is the Felsenstein column likelihood of column `j` under `Q_d`. This is the segmentation analogue of the C-mixture's `w_c/Z_{\mathrm{mix}} = γ_c/L^{(c)}`: there the `1/L^{(c)}` is folded in by the cancellation, but MixDom has no such cancellation so the `1/U(j,d)` must be applied **explicitly**. (Equivalently, `T_i(\text{col }j,d)` is the *conditional* expectation `E[T_i\mid j,d]` = contraction `/U(j,d)`.) The root-occupancy accumulator, working on already-normalized quantities, takes `γ_d(j)` directly. Reusing `holmes-rubin.ts:329–347` verbatim with `γ_d(j)` in the `wB` slot would drop the `1/U(j,d)` and give wrong sufficient statistics.

**Conditionals** (mirror `\secref{subparamgibbsmix}`, but **per-domain** since d3f1 carries distinct `Q_d`):
- `\eqm^{(d)} ~ Dir(a_\pi + r^{(d)}_x + N^{(d)}_{\cdot x} + \eqm^{(d)}_x(M^{(d)}-G^{(d)}_x))` (uniformization-Dirichlet, sub-simplex block, as the single-class freq move).
- `S^{(d)}_{ij} ~ Gamma(a_S + N^{(d)}_{ij}+N^{(d)}_{ji},\ b_S + T^{(d)}_i\eqm^{(d)}_j + T^{(d)}_j\eqm^{(d)}_i)` — **per-domain, not pooled** (each domain has its own exchangeabilities in d3f1).

**Exchangeability prior — Gamma, conjugate, folds directly into the HR conditional (recommended; verified).** Place an iid `Gamma(a_S,b_S)` prior on each symmetric exchangeability `S^{(d)}_{ij}` (`i<j`). For the reversible RAW generator `Q^{(d)}_{ij}=S^{(d)}_{ij}\eqm^{(d)}_j`, the endpoint-conditioned complete-data CTMC likelihood, as a function of `S^{(d)}_{ij}` (holding `\eqm^{(d)}` fixed), is
```
Π_{i≠j} (Q^{(d)}_ij)^{N^{(d)}_ij} · exp(−Σ_i T^{(d)}_i Σ_{j≠i} Q^{(d)}_ij)
  = Π_{i<j}  S^{(d)}_ij^{ N^{(d)}_ij + N^{(d)}_ji } · exp( −S^{(d)}_ij ( T^{(d)}_i \eqm^{(d)}_j + T^{(d)}_j \eqm^{(d)}_i ) )   × (π-only terms),
```
an exact Gamma kernel `S^{cnt} e^{−S·dwell}` with **no normalizer** (`Q_d` is RAW/unnormalized, so the native-scale Gamma is exact). Hence the `Gamma(a_S,b_S)` prior is conjugate and the data-informed conditional `Gamma(a_S + cnt, b_S + dwell)` simply **adds the prior pseudocounts to the HR sufficient statistics** (`cnt = N^{(d)}_{ij}+N^{(d)}_{ji}` → shape, `dwell = T^{(d)}_i\eqm^{(d)}_j+T^{(d)}_j\eqm^{(d)}_i` → rate). The proposal *is* the posterior → near-Gibbs; the only acceptance cost vs no prior is the tiny pseudocount shift. This is exactly what the C-mixture exch move already does (`cmixture.ts` adds a per-entry `logGammaPdf(\rho)`; conditional `Gamma(a_\rho+\dots,b_\rho+\dots)`). Default `a_S=b_S=1` (mean-1, weakly informative); it also harmlessly regularizes the per-domain substitution rate scale (which is real for RAW `Q_d`, since branch lengths are shared across domains). **Spec reconciliation note:** `\secref{paramprior}` currently states the GTR exchangeability prior as `\rho\sim\mathrm{Dir}(\mathbf 1)` (a simplex/scale-fixing choice appropriate to the unit-rate-normalized GTR `Q`), whereas the HR-sampled code uses a per-entry `Gamma` (matching the data-informed conditional). For the RAW per-domain MixDom `Q_d` the Gamma is the natural conjugate; I recommend stating the MixDom exch prior as `Gamma` and adding a one-line note that the GTR `Dir(1)`-vs-`Gamma` choice differs because GTR normalizes `Q` to unit rate (absorbing the scale) while MixDom does not.

Each move is data-informed → Metropolis–Hastings with the reverse density recomputing the E-step at the proposed state (the C-mixture discipline). Only the per-domain emissions `U(j,d)` change (which re-weight the partition posterior); the indel/partition transition factors are functions of `\lambda_d,\mu_d,\kappamain,\nu,\varepsilon^{(d)}` alone and are untouched — but the runner recomputes the full `mixdomForwardDP` ratio, so `P(H')/P(H)` is correct.

---

## 4. Per-domain indel moves (mirror TKF92 `\secref{indelparam}`, one set per domain)

The user's steer: *not just substitution* — every domain needs the TKF92-style indel moves, and so does the top level (§5).

**Per-domain `(\lambda_d, \mu_d)`.** These are **not conjugate** (the TKF `α=e^{-\mu t}, β, γ` are transcendental — same reason the base TKF92 indel move is Metropolis, not Gibbs). So use the **same three scalar Metropolis slides as `\secref{indelparam}`, per domain**:
- ratio: `logit κ_d' = logit κ_d + σ_κ z`, `κ_d=\lambda_d/\mu_d ∈ (0,1)` (so `\lambda_d<\mu_d`); proposal Jacobian `κ_d'(1−κ_d')/[κ_d(1−κ_d)]`;
- rate: `\lambda_d,\mu_d ↦ s\lambda_d, s\mu_d`, `\log s ~ N(0,σ_s^2)`; Jacobian `s^2`;
- (fragment extension handled below).

The segment posterior supplies optional **data-informed drift estimates** (expected per-domain insertion/deletion/match event counts from the block posterior × the per-(branch,column) TKF state types restricted to class-`d` blocks), but since `(\lambda_d,\mu_d)` is non-conjugate the recommended v1 is plain prior-Metropolis slides (data-informed proposals are a later optimization). Per-domain **prior**: identical form to TKF92 — `\lambda_d ~ Exp(h)`, `κ_d ~ U(0,1)`, carrying the `\log\lambda_d - 2\log\mu_d` change-of-variable Jacobian in stored `(\lambda_d,\mu_d)` coords (exactly as `indel-rates.ts:112`).

**Fragment chain `\varepsilon^{(d)}` (general `\nfrag>1`).** MixDom applies fragment extension at the **column level** (across same-presence-profile adjacent columns), with the per-branch TKF built at `r=0` — deliberately different placement from TKF92's branch-HMM `r` (so a "bit-identical to TKF92 `rSlide`" check is *invalid*; validate via the MixDom-vs-itself joint-DB gate, §7). The fragment-extension counts (responsibility-weighted, restricted to same-profile columns) **are** conjugate: each row of `\varepsilon^{(d)}` and the initial `\phi_d` get Dirichlet conditionals, with row priors `Beta(1,1)=U(0,1)` reducing to the TKF92 `r ~ U(0,1)` at `\nfrag=1`. (Moot for d3f1: `\nfrag=1` ⇒ no free fragment parameter.)

---

## 5. Top-level process: `\nu` and `\kappamain` — and a correction to the stated premise

**`\nu` (domain-class distribution).** Categorical–Dirichlet conjugate: `\nu ~ Dir(\alpha_\nu + E[n^{\mathrm{dom}}_d])`, the per-class expected domain counts of §2 as pseudocounts. Marginalizing the segmentation makes this a data-informed M-H step (reverse recomputes the E-step at proposed `\nu`), exactly the C-mixture `MixWeightOperator` pattern. Prior `\nu ~ Dir(\mathbf{1})` (uniform).

**`\kappamain` (domain-count geometric).** The partition weight is `(1-\kappamain)\kappamain^{B}\prod\nu`, so per realized partition `\kappamain | B ~ Beta(a+B, b+1)` is **exact** (the `B` "extend" events and the single `(1-\kappamain)` terminator); marginally `\kappamain ~ Beta(a+E[D], b+1)` is the data-informed proposal. A **direct `mixdom.kappa` slot** (unlike the indel `[\lambda,\mu]` slot) needs **no Jacobian** — the Beta prior is on `\kappamain` directly. (NB: this differs from `indel-rates.ts`, which stores `κ` implicitly via `\lambda/\mu` and carries the `\lambda/\mu^2` Jacobian — the proposal should *not* claim to mirror those lines verbatim.)

### `\kappamain` identification — resolved (top-level *rate* vs *ratio*)

**Resolution (Ian, 2026-06-28).** The original worry was that the top-level *scaling factor* (the magnitude of `\lambda_{\mathrm{main}},\mu_{\mathrm{main}}`) would drift to zero without a prior — which is **correct in principle**: under the vanishing-top-level-indel approximation the forward depends on the top-level process *only* through the ratio `\kappamain=\lambda_{\mathrm{main}}/\mu_{\mathrm{main}}` (the partition weight `(1-\kappamain)\kappamain^{B}` has no rate scale), so the overall top-level *rate* is unidentified and would sink to its prior floor. **But MixDom does not expose a top-level rate as a free parameter** — only the ratio `\kappamain` is sampled, and that *is* data-identified (the domain count `B` via substitution heterogeneity, below). So there is no unanchored scaling factor in the current parameterization; if a top-level rate were ever exposed (e.g. a non-approximate born/die GGI), it would need exactly the prior originally envisioned. The supporting analysis for the *ratio*'s identification follows (the adversarial brute-force check), retained because it justifies the form of the `\kappamain` prior:

1. **There is data on the domain *count* even with no top-level indels.** `\kappamain` is the geometric parameter for the number of domains `B`. `B` is identified by **substitution heterogeneity**: because domains carry *different* per-domain substitution models, segmenting a heterogeneous region into class-matching blocks raises `∏_blocks G(·,·,d)` and can beat the `\kappamain^{B}` count penalty + boundary cost. That trade-off — the whole point of MixDom — identifies `B`, hence `\kappamain`. So `\kappamain` is **not** one-sidedly pulled down.

2. **The `(1-\kappamain)` terminator + `B≥1` floor prevent collapse to 0.** The conjugate update is `Beta(a+B, b+1)`; with `B≥1` (a nonempty alignment always has ≥1 domain) the posterior mean is `≥0.5` even under a flat/Haldane prior. The self-consistent fixed point of the data-informed update (using `E[B]=\kappamain/(1-\kappamain)`) is `\kappamain^*≈0.5, E[B]^*≈1` for a *homogeneous* alignment — **not 0**. When heterogeneity resolves more domains, `\kappamain` is pulled *up*, not down.

3. **If anything, the dangerous edge is `\kappamain→1`** (not 0): the equilibrium expected domain count `\kappamain/(1-\kappamain)→∞` there (the same infinite-mean gotcha as the TKF92 `κ~U(0,1)` length prior). So a regularizing prior is best motivated as **capping the upper tail** + handling **weak count-identification on short/homogeneous alignments**, the opposite of the stated lower-edge collapse.

**Net recommendation:** still place a proper prior on `\kappamain` — a mild symmetric `Beta(2,2)` is defensible (regularizes the weakly-identified count on short data and tames the `\kappamain→1` infinite-length tail). But the *justification* is weak identification + upper-tail control, **not** a lower-edge collapse. **Question for you:** does this match your mental model, or are you thinking of a degeneracy the brute-force check missed (e.g. in the full GGI model where domains *can* be born/died, which this approximation removes)? I'll write the spec rationale whichever way you confirm.

---

## 6. Priors: full set + audit of existing coverage

You asked me to *ensure* priors exist on TKF92, MixFrag, and TKF-DP parameters too. Audit result (every cell code-verified):

| Parameter group | Prior (exists today) | Status |
|---|---|---|
| TKF92 `(\lambda,\mu,r)` | `\lambda~Exp(h)`, `κ~U(0,1)`, `r~U(0,1)` (`indel-rates.ts:109`, `\secref{paramprior}`) | ✅ complete |
| GTR `\rho`, `\eqm` | `Dir(1)`, `Dir(1)` (`\secref{paramprior}`) | ✅ |
| +Γ `\alpha` | `Exp(1)` (`gamma.ts:252`) | ✅ (workflow initially flagged "unverified" — it IS complete) |
| +I `p_{\mathrm{inv}}` | `Beta(1,1)` (`invariable.ts:135`) | ✅ |
| C-mixture `w, \eqm^{(c)}, \rho` | `Dir`, per-class `Dir`, per-entry `Gamma` (`cmixture.ts:273`, always in `logProb`) | ✅ |
| TKF-DP Potts `H` | `N(0,σ_H^2)` iid (`column-crp.ts:249`) | ✅ |
| TKF-DP `\alpha_z` | `Gamma(1,1)` (gated on `alphaZWeight>0`) | ✅ (footgun: prior keyed on weight>0, not slot presence — minor) |
| TKF-DP partition | CRP-cap2 density | ✅ |
| MixFrag `r_f, w_f` | `r_f~U(0,1)`, `w~Dir(1)` (`mixfrag.ts:673`, `\secref{mixfragsample}`) | ✅ |
| MixFrag `r_f, w_f` | (above) | ✅ |
| **MixFrag `\lambda,\mu`** | the model's TKF92 `\lambda,\mu` (read live from `params.indel`); resampled + priored by co-loading `--sample-indel` | ✅ **resolved** (documented contract) |
| MixDom (all, §1) | none yet (v1 = fixed external constants) | ➕ this proposal |

**MixFrag `\lambda,\mu` — RESOLVED (2026-06-28).** Confirmed by code trace + smoke test: `mixfragIndelScore` reads `\lambda,\mu` from the *live folded* `params.indel`, so co-loading **`--sample-indel`** resamples `(\lambda,\mu)` under their TKF92 priors (`\lambda~Exp(h)`, `κ~U(0,1)`) via the κ-ratio + overall-rate slides, and MixFrag uses the new values — i.e. MixFrag `(\lambda,\mu)` resampling *is* TKF92 `(\lambda,\mu)` resampling, no separate mechanism. The TKF92 `r`-slide is auto-disabled under MixFrag (`moveWeightOverrides: ['indelRSlide',0]`), so no moves are wasted on `r` (which MixFrag replaces with the fragtype mixture); the frozen `r`'s `U(0,1)` prior is an inert constant. The contract is now documented in the `--mixfrag`/`--sample-mixfrag` CLI help and emitted as a runtime note (held-fixed vs resampled depending on `--sample-indel`). No code change to the MixFrag term was needed.

**MixDom priors proposed (§3–§5):** per-domain `\eqm^{(d)}~Dir(1)`, `S^{(d)}~Gamma(a_\rho,b_\rho)` per entry; per-domain `\lambda_d~Exp(h)`, `κ_d~U(0,1)`, `\varepsilon^{(d)}` rows `~Dir(1)`; top-level `\nu~Dir(1)`, `\kappamain~Beta(2,2)` (per §5).

---

## 7. Validation plan

- **Unit / Jacobian** (mirror `substmodels-indel-rates.test.ts`, `cmixture` tests): each operator proposes in-bounds, exact Jacobian, unchanged slots untouched; the forward–backward `β̄(0)≈log Z` self-check; `Σ_d γ_d(j)=1`; `Σ_d E[n^{\mathrm{dom}}_d]=E[D]`.
- **SBC** (gold standard): draw all MixDom params from their priors, simulate, recover; rank-uniformity on each parameter group (reuse the `reconstructParams` SBC hook from the indel-rates SBC). Truncate `\kappamain∈(0,0.95)` and per-domain `κ_d` when drawing truth (infinite-length gotcha).
- **Joint detailed-balance gate** (the decisive one): a small-fixture `_stat_mixdom_param_db` comparing the param-move chain to the exact enumerated MixDom posterior over `(params, partition)` — the MixDom-vs-itself pattern of `_stat_mixdom_joint_db`, **not** a TKF92 cross-check (MixDom's column-level fragment placement differs from TKF92's branch-HMM `r`, so a TKF92 bit-identical check would wrongly fail).

---

## 8. Implementation notes (load-bearing)

- **Slot→params fold (currently missing).** `mixdomTarget`/`mixdomOrderedTarget` close over a *fixed* `MixDomParams` and ignore their `extra` arg. Training needs a `mixDomParamsFromSlots(base, extra)` fold (the MixDom analogue of `mixtureRateMatrixFromSlots`, `tkf.ts:302`) and the `LikelihoodFactorOverride` must **read** the proposed `mixdom.*` slots from `extra` and rebuild `MixDomParams` per evaluation. Without this, `bindExtra(targetConfig, proposedState.extra)` (`mcmc-runner.ts`) sees no change, `newLL−currentLL≡0`, and the move silently accepts on the proposal ratio alone — sampling nothing. Operators must fold patched slots into a fresh `MixDomParams` before the E-step, for both the forward and the reverse recompute.
- **E-step module.** New `holmesRubinMixDomEStep(history, MixDomParams)` doing the §2 forward–backward + the §3 per-domain HR accumulation (weight `γ_d(j)/U(j,d)`). It takes `MixDomParams` (not a folded blocky), unlike `holmesRubinMixtureEStep`.
- **Block-Gibbs facility reuse:** the substitution conditionals (§3) reuse `block-gibbs.ts` directly; the indel slides (§4) reuse the `IndelSlideOperator` pattern per domain; `\nu`/`\kappamain` (§5) are new small operators.
- **Tempering:** all of this rides MixDom's single `mixdom` axis (= the sub axis today; see the deferred named-ladder note). Cold-rung exact.
- **Rooting:** `holmes-rubin.ts` uses `chooseRoot`, `mixdom.ts` uses `max(node)`; harmless under reversibility (HR stats + `U(j,d)` are root-invariant) but worth a comment.

---

## 9. Proposed LaTeX placement

A new subsection `\seclabel{mixdomtrain}` immediately after `\secref{mixdom-colorder}` (the end of the MixDom appendix), structured as: (1) the segmentation forward–backward + responsibility (§2); (2) per-domain substitution conditionals (§3, citing `\secref{subparamgibbsmix}`); (3) per-domain indel moves (§4, citing `\secref{indelparam}`); (4) top-level `\nu`/`\kappamain` (§5); (5) the prior block (§6). New macros: `\mixdomresp` (`γ_d(j)`), `\mixdombackward` (`β̄`), `\expdomcount` (`E[D]`). Plus a one-line addition to `\secref{mixfragsample}` for the MixFrag `\lambda,\mu` prior note (§6).

---

## 11. Verbatim LaTeX for `main.tex` — please approve before I apply it

Proposed new subsection, to be inserted at the **end of the MixDom appendix** (after `\secref{mixdom-colorder}` and the per-branch/forward subsections, before the appendix closes). It reuses the existing MixDom macros (`\ndom`, `\domdist`, `\kappamain`, `\mixdommsa`, `\mixdomtree`, `G(i,j,d)`, `\eqref{eq:mixdom-forward}`, `\eqref{eq:mixdom-partition-sum}`) and cites `\secref{subparamgibbs}`/`\secref{subparamgibbsmix}` (HR block-Gibbs) and `\secref{indelparam}` (TKF92 indel slides).

```latex
\subsection{Resampling MixDom parameters}
\seclabel{mixdomtrain}

All MixDom parameters may be resampled with proper priors: the per-domain
substitution models $(\submat^{(d)})$, the per-domain TKF92 indel rates, and the
top-level domain process $(\kappamain,\domdist)$.  The data-informed moves reuse a
single \emph{segmentation forward--backward} to weight the per-domain sufficient
statistics, then the Holmes--Rubin block-Gibbs conditionals of
\secref{subparamgibbsmix} (per domain) for substitution, the scalar indel slides of
\secref{indelparam} (per domain) for indels, and conjugate Dirichlet/Beta moves for
the top level.  As in \secref{subparamgibbs} every move is data-informed
Metropolis--Hastings: the proposal uses the segmentation E-step at the current
state and the reverse density recomputes it at the proposed state, so the moves are
detailed-balance--exact for the MixDom target.

\paragraph{Segmentation forward--backward.}  The MixDom Forward \eqref{eq:mixdom-forward}
is the marginal of a semi-Markov (segmental) latent: a partition into contiguous
domain blocks.  Write the shipped forward as $\bar F(0)=1$,
$F(l,d)=\kappamain\domdist_d\sum_{k<l}\bar F(k)\,G(k{+}1,l,d)$, $\bar F(l)=\sum_d F(l,d)$,
and $Z=(1-\kappamain)\bar F(L)$.  Define the (class-independent) backward
\begin{equation}
  \bar\beta(L)=1-\kappamain,\qquad
  \bar\beta(l)=\sum_{m=l+1}^{L}\sum_{e=1}^{\ndom}\kappamain\,\domdist_e\,G(l{+}1,m,e)\,\bar\beta(m),
  \label{eq:mixdom-backward}
\end{equation}
with the consistency check $\bar\beta(0)=Z$.  The posterior that a domain occupies
exactly columns $k{+}1..l$ with class $d$, the per-column class responsibility, the
expected number of domains, and the expected per-class domain count are
\begin{eqnarray}
  \Pr([k{+}1,l],d\mid\mixdommsa) &=& \bar F(k)\,\kappamain\,\domdist_d\,G(k{+}1,l,d)\,\bar\beta(l)/Z, \nonumber\\
  \gamma_d(j) &=& \tfrac1Z\sum_{k<j\le l}\bar F(k)\,\kappamain\,\domdist_d\,G(k{+}1,l,d)\,\bar\beta(l),
    \qquad \textstyle\sum_d\gamma_d(j)=1, \label{eq:mixdom-resp}\\
  E[D] &=& \tfrac1Z\sum_{l=1}^{L}\bar F(l)\,\bar\beta(l),\qquad
  E[n^{\mathrm{dom}}_d] = \tfrac1Z\sum_{l=1}^{L}F(l,d)\,\bar\beta(l), \nonumber
\end{eqnarray}
with $\sum_d E[n^{\mathrm{dom}}_d]=E[D]$.  All quantities reuse the forward's
$G$-table; the added cost is the $O(L^2\ndom)$ backward and posterior reductions
(the $\gamma_d(j)$ table by a difference-array scatter), asymptotically equal to the
forward.  Unlike the i.i.d.\ site-class responsibility of \secref{subparamgibbsmix}
(a per-column ratio with the cancellation $\gamma_c/L^{(c)}=w_c/Z_{\mathrm{mix}}$),
$\gamma_d(j)$ couples the whole alignment through $\bar F,\bar\beta$ and admits no
such cancellation.

\paragraph{Per-domain substitution.}  Run the endpoint-conditioned recursion of
\secref{subparamgibbs} under each domain generator $\submat^{(d)}$ and accumulate
the per-domain statistics, the branch (dwell/transition) terms weighted by
$\gamma_d(j)/U(j,d)$ (the column-conditional expectation; $U(j,d)$ is the
Felsenstein column likelihood under $\submat^{(d)}$) and the root occupancy by
$\gamma_d(j)$:
\[
  T^{(d)}_i=\sum_j\frac{\gamma_d(j)}{U(j,d)}\!\sum_{\mathrm{br}}\sum_{a,b}\alpha^{(d)}_a\beta^{(d)}_b I^{ab,(d)}_{ii}(t),
  \quad
  N^{(d)}_{ij}=\sum_j\frac{\gamma_d(j)}{U(j,d)}\,\submat^{(d)}_{ij}\!\sum_{\mathrm{br}}\sum_{a,b}\alpha^{(d)}_a\beta^{(d)}_b I^{ab,(d)}_{ij}(t),
\]
with $r^{(d)}_x=\sum_j\gamma_d(j)\,(\text{root occupancy})$.  The per-domain
equilibrium $\eqm^{(d)}$ is resampled from the uniformization-Dirichlet conditional
of \secref{subparamgibbs} with these statistics; the per-domain exchangeabilities,
under an independent prior $S^{(d)}_{ij}\sim\mathrm{Gamma}(a_S,b_S)$, have the
\emph{conjugate} data-informed conditional
\begin{equation}
  S^{(d)}_{ij}\mid(N^{(d)},T^{(d)}) \;\sim\;
  \mathrm{Gamma}\!\big(a_S+N^{(d)}_{ij}+N^{(d)}_{ji},\; b_S+T^{(d)}_i\eqm^{(d)}_j+T^{(d)}_j\eqm^{(d)}_i\big),
  \label{eq:mixdom-exch}
\end{equation}
the prior pseudocounts adding directly to the Holmes--Rubin sufficient statistics
(the complete-data CTMC likelihood is $\propto S_{ij}^{N_{ij}+N_{ji}}\exp(-S_{ij}(T_i\eqm_j+T_j\eqm_i))$,
an exact Gamma kernel; MixDom's $\submat^{(d)}=S^{(d)}\eqm^{(d)}$ is RAW, so no
unit-rate normaliser appears and \eqref{eq:mixdom-exch} is exact at native scale,
the Gamma also regularising the per-domain rate scale).  Exchangeabilities are
per-domain, not pooled.

\paragraph{Per-domain indel.}  The per-domain TKF92 rates $(\insrate_d,\delrate_d)$
are resampled by the three scalar Metropolis slides of \secref{indelparam} --- the
ratio $\kappa_d=\insrate_d/\delrate_d$, the overall rate, and (where a per-domain
fragment chain is free) the fragment extension --- one set per domain, under the
priors below.  The segmentation posterior supplies expected per-domain indel event
counts (the per-block posterior $\times$ the per-(branch,column) TKF state types
restricted to class-$d$ blocks) as optional data-informed drift; $(\insrate_d,
\delrate_d)$ are not conjugate (the TKF $\alpha,\beta,\gamma$ are transcendental),
so the v1 moves are prior-Metropolis slides as in base TKF92.

\paragraph{Top-level process.}  Under priors $\domdist\sim\mathrm{Dirichlet}(\bm1)$
and $\kappamain\sim\mathrm{Beta}(a_\kappa,b_\kappa)$, the data-informed conditionals
are
\[
  \domdist\mid\mixdommsa \sim \mathrm{Dirichlet}\!\big(\bm1+E[n^{\mathrm{dom}}_\cdot]\big),
  \qquad
  \kappamain\mid\mixdommsa \sim \mathrm{Beta}\!\big(a_\kappa+E[D],\; b_\kappa+1\big),
\]
the latter exact per partition from the geometric domain count
$(1-\kappamain)\kappamain^{B}$ \eqref{eq:mixdom-partition-sum} (one $(1-\kappamain)$
terminator, $B$ extensions).  The domain count, hence $\kappamain$, is identified by
substitution heterogeneity (heterogeneous regions are segmented into class-matching
blocks against the $\kappamain^{B}$ penalty); the $\mathrm{Beta}(a_\kappa,b_\kappa)$
prior (default $a_\kappa=b_\kappa=2$) regularises the weakly-identified count on
short alignments and bounds the $\kappamain\to1$ tail (where the expected
equilibrium domain count $\kappamain/(1-\kappamain)$ diverges).  The top-level rate
$(\lambda_{\mathrm{main}},\mu_{\mathrm{main}})$ is unidentified under the
vanishing-top-level-indel limit (the Forward sees only the ratio $\kappamain$) and
is not exposed as a free parameter.

\paragraph{Priors.}  Collecting the above: per domain $d$,
\begin{eqnarray*}
  \eqm^{(d)} &\sim& \mathrm{Dirichlet}(\bm1), \qquad
  S^{(d)}_{ij} \;\sim\; \mathrm{Gamma}(a_S,b_S)\ \ (a_S=b_S=1), \\
  \insrate_d &\sim& \mathrm{Exp}(\treehyper),\qquad
  \insrate_d/\delrate_d \;\sim\; \uniform(0,1),
\end{eqnarray*}
and at the top level $\domdist\sim\mathrm{Dirichlet}(\bm1)$,
$\kappamain\sim\mathrm{Beta}(2,2)$.  (The Gamma exchangeability prior is the natural
conjugate for the RAW per-domain $\submat^{(d)}$; the GTR $\rho\sim\mathrm{Dirichlet}(\bm1)$
of \secref{paramprior} differs because GTR normalises $\submat$ to unit rate,
absorbing the exchangeability scale, whereas MixDom does not.)
```

(A one-line addition to `\secref{mixfragsample}` will also document the MixFrag `\lambda,\mu` contract — that they are resampled under the TKF92 indel priors of `\secref{indelparam}` when those moves are enabled.)

---

## 10. Errors caught by the adversarial pass (folded into the above)

For the record (these were in the first-draft derivations and are corrected here):
1. **Substitution branch weight** must be `γ_d(j)/U(j,d)`, not `γ_d(j)` — the C-mixture cancellation doesn't transfer (§3). *(Most consequential.)*
2. **`\kappamain` does not collapse to the prior floor** — it's identified by substitution heterogeneity; rationale for its prior corrected (§5). *(Contradicts the stated premise — flagged for confirmation.)*
3. **Backward terminator** `β̄(L)=1-\kappamain` must be embedded (else `E[D]` is off by `1/(1-\kappamain)`); the FB-consistency identity is `F̄(l)β̄(l)=Z·π_bd(l)`, `=Z` only at `l∈{0,L}` (not every `l`) (§2).
4. **Complexity:** `γ_d(j)` is `O(L^2\ndom)` total via difference-array, not the naïvely-stated `O(L^2)` (which is actually `O(L^3\ndom)`) (§2).
5. **`(\lambda_d,\mu_d)` are not conjugate** → Metropolis slides, not a Gamma-Gibbs (§4).
6. **Wiring:** the `mixDomParamsFromSlots` fold + slot-reading override are load-bearing and currently absent (§8).
7. **Validation** must be MixDom-vs-itself joint-DB, not a TKF92 bit-identical cross-check (fragment placement differs) (§7).
