# Dynfield archetype-DP + double-Γ+I rewrite — design report (2026-07-02)

## Ian's decisions (2026-07-02)

0. **ARCHETYPE-STATIONARY DIRICHLET PSEUDOCOUNT = 2.0 (Laplace +1), NOT tkf-dp's 0.5.** tkf-dp used a
   sparsity-inducing Dirichlet prior `α_prior = 0.5` over the archetype stationary probabilities, but
   that causes **infinities/NaNs when data counts are < 1** (the posterior mode `(N_a + α − 1)/…` goes
   negative/undefined). ALWAYS use a Laplace +1 smoother: **Dirichlet pseudocount `α_prior = 2.0`** for
   the archetype-stationary prior (`κ_π π̄` in the augmented `π^(k) ~ Dirichlet(κ_π π̄ + N^(k))` draw and
   in the term's `logProb`). This is the ONE numeric default that must NOT be copied from the tkf-dp
   reference. [MUST verify in the shipped code — the implementation agent may have picked up 0.5.]


1. **LaTeX: scoped standing exemption** — amend `\secref{tkfdp-dynfield}` (main.tex Appendix B)
   directly + implement; Ian reviews the math at program end (same deal as phylodynamics/substitution).
2. **HR-Gibbs: make it DB-EXACT via the SECRET-DESTINATION AUGMENTATION** (`~/tkf-dp` appendix
   §"Secret-destination augmentation" ~L2954 + "Gamma-Poisson conjugacy for η_s" ~L2988) — NOT the
   F81 approximation and NOT settling for MH on π^(k). PLUS:
   - **TEMPER the proposals**: scale the total concentration to a FIXED, data-size-INDEPENDENT value
     (as the existing evolmoves HR-Gibbs samplers already do — see `ts/substmodels/holmes-rubin.ts` /
     `gtr-blockgibbs.ts` / `block-gibbs.ts`). Prevents the augmented posterior from over-peaking with
     large data (which kills accept rates / makes the "Gibbs" a near-point-mass).
   - **BLOCK updates, not all-params-at-once**: update parameters in blocks so the product of many
     sub-100% accept rates doesn't compound (the GTR block-Gibbs lesson,
     [[hr-data-informed-gtr-proposal]] / [[gtr-freq-move-needs-rw]]).


Source: a design/read agent that pulled `~/tkf-dp` (`34b4838..8def7b6`), read
`~/tkf-dp/math-paper/appendix-tkfdp.tex` (§`sec:archetype-suppl`, lines 1062–2153) + the Python
reference (`~/tkf-dp/src/tkfdp/coupling/dynfield/{archetypes,hr,hr_jax,emission,updates,state}.py`)
and mapped it to the EvolMoves dynfield plugin (`ts/cluster/column-dynfield.ts` + siblings).

## HR-Gibbs mechanics — VERIFIED (2026-07-02, second design pass)

- **Secret-destination augmentation** (`~/tkf-dp` appendix §`sec:base-measure-conj` ~L2954): the
  F81-form rate `Q^s_{xy}=η_s·S_{xy}·π^(c)(y)·exp(−½ΔH)` = S-driven Poisson proposal clock × Bernoulli
  accept filter. Augment each REJECTED proposal with a secret destination `j~π^(c)(j)/(1−π^(c)(y))`
  ⇒ every proposal casts one categorical vote ⇒ **`N^(c)~Multinomial(·,π^(c))` ⇒ exact conjugate
  `π^(c)~Dirichlet(κ_π π̄ + N^(c))`**. The un-augmented HR M-step replaces the vote with its
  expectation ⇒ a fixed-point MODE (exact ML only at F81) — that is the non-DB-exact path we AVOID.
- **η_s Gamma-Poisson** (no augmentation): `η_s~Gamma(a_η+N_s^acc, b_η+T̃_s)`,
  `T̃_s=Σ_b Σ_x T^{(b,s)}_x Σ_{y≠x} S_{xy}π^(c_s)(y)` (the dwell integral already in `block-gibbs.ts`
  `uniformizationAlpha`). Same conjugacy for `ρ_chain~Gamma(a+ΣN_θ, b+ΣT)` (pure jump process).
- **Tempering convention = `block-gibbs.ts:subSimplexBlockAlpha(full,B,S)`**: restrict to a K-subset
  block, renormalize to unit sum, ×**fixed data-size-independent concentration S (default 80, adapt
  to 0.30 accept, `S*=exp(0.4(0.30−accept))`)**. Hold the block total + complement fixed (Jacobians
  cancel). **THE CRUX (landmine #1): this is `kind:'mh'`, NOT `kind:'gibbs'`** — propose from the
  tempered data-informed Dirichlet, then METROPOLIZE (`logHR = logDir(q_cur|S·α̂_B(N_proposed)) −
  logDir(q_new|S·α̂_B(N_current))`, the reverse E-step at the proposed state is mandatory). Tempering
  lives in the proposal Q ⇒ it changes MIXING only, never the stationary. A `kind:'gibbs'` would
  accept the tempered proposal and sample the WRONG (tempered) target.
- **Precedent to reuse VERBATIM:** `FreqBlockOperator` (`gtr-blockgibbs.ts`) + `pickBlock` /
  `proposeFreqSubSimplex` / `freqSubSimplexLogQ` / `makeEStepCache` (`block-gibbs.ts`). dynfield π^(k)
  is a PURE stationary (no root dual-role) ⇒ the plain augmented multinomial `N^(k)` is the full
  conditional — SIMPLER than GTR's uniformization (no `π_x(M−G_x)` dwell-penalty term; agent Q5).
- **Blocks (B1–B7):** B1 per-archetype π^(k) K≈4 sub-simplex (MH, ~50–83% accept); B2 ρ_chain
  conjugate Gamma; B3 ρ_arch Beta-TSB; B4 arch-assignment Gibbs sweep; B5 η_s conjugate Gamma OR the
  discrete Γ+I grid marginalised; B6 α_γ / p_inv SEPARATE RW; B7 α_arch/α_z slice. NEVER all
  archetypes' full simplices at once (the dimension-curse 0%-accept wall).
- **DB gates:** (i) closed-form-HR UNIT test — port `~/tkf-dp/tests/dynfield/test_hr_stats_closed_form.py`,
  bit-check the E-step `{V,U,W,N_θ}` vs a direct spectral/Gillespie oracle on the compound CTMC to
  ~1e-14 (fixture MUST have ρ_chain·t large enough for M≥1 jumps, to exercise the `U^last` i↔j swap
  landmine #6); (ii) grid-vs-MCMC ρ_chain (the RASER-ν-DB analog); (iii) augmented-Dirichlet
  closed-form π^(k) block DB test (the S0/CAT 2-column pattern, TV<0.035). **Off-F81 fixture required**
  (F81 can't distinguish augmented-draw from MAP — landmine #3).

## The change = three separable increments

- **A — Archetype DP.** The free `(K_c, L, A)` stationary tensor `piField` is replaced by an
  indirection `π^(c,θ)=π^(arch(c,θ))` through a shared vocabulary of `K_a` archetypes
  `π^(k)~Dir(α)`, with `arch(c,θ)~Cat(ρ_a)` (truncated-stick-breaking, concentration α_arch). Each
  archetype keeps full simplex mass ⇒ **the per-(field-rate, site-rate) ELBO / cherry emission is
  structurally UNCHANGED** (confirmed verbatim, appendix line 1085); only the PRIOR over the
  (c,θ)→stationary map and which params the moves touch change. New slots `dynfield.piArch`,
  `dynfield.archAssign`, `dynfield.rhoArch`, `dynfield.alphaArch`; materialise `piField` on read.
- **B — per-CLUSTER field-flip Γ+I.** `ρ^(q)_chain = 0` (inv, prob p_inv) or `ρ_chain·m_{b}` for
  the `K_r` equal-mass quantile-means of Γ(α_γ,α_γ). The block likelihood MARGINALISES:
  `logSumExp_b[log p(b) + blockLogLikAtRate(ρ_chain·m_b)]`.
- **C — per-SITE substitution Γ+I.** `Q^(k,s)=0` (inv) or `m^site_{b}·Q^(k)`. Scalar `eta` → a
  per-site rate vector; **eigenvalue-scaling** `ξ→m^site·ξ` reuses the archetype eigendecomp (no
  re-diagonalisation). WITNESS-SITE inv atom (NOT Yang's "no evolution"): at m=0, Case-0 emission =
  `𝟙[X=Y]`, but Case-≥1 (a field jump occurred) = `π^(k(c,θ_Y))[Y]` — keeps `inv` per-cherry-Gibbs-safe.

## HR closed forms (Gillespie-verified in `test_hr_stats_closed_form.py`, rel-err ≲1e-14)

Field survival `g_τ=e^{−ρ_chain τ}`, `β_τ(i)=g_τ^{1−ρ[i]}`; whole-branch bridge jump count
`E[N_θ]·P_θ = Σ_1+Σ_23+Σ_4` (σ=Σρ[i]²); per-destination arrivals; the **exact τ_1 density is a
two-exponential mixture** `∝ β_1 e^{δ_1τ}+β_2 e^{δ_2τ}` (δ_1=−ρ_chain(1−ρ[θ_X]), δ_2=ρ_chain ρ[θ_X]),
so every segment SS is a linear `a_1·prim(δ_1)+a_2·prim(δ_2)` via the Z/τ̄/H/T truncated-exp
primitives. Segment HR: M=0 GTR bridge (spectral `J^{αβ}`); first segment free-end (Dynkin holds,
`U=Q·W`); last segment reversed-bridge (`U^last_ij=π[i]S[i,j]W_j`, an **i↔j swap** — reversibility-
forced, `U≠Q·W`); middle segments stationary. M-steps: `ρ_chain` conjugate-Gamma; `π^(k)` a
Newton fixed-point (MODE, exact ML only in the F81 limit). Full equations quoted in the agent
transcript (task `a1d7893f`); NumPy reference `~/tkf-dp/src/tkfdp/coupling/dynfield/hr.py`.

## Master reduction (bit-identical-when-off)

`K_a=K_c·L_max` + identity `arch` (archAssign fixed) + `K_r=K_r_site=1` + `p_inv=0` + `m≡1` ⇒ EXACTLY
today's dynfield. Sub-reductions: single archetype (K_a=1); ρ_chain→0 (per-class GTR singletons, an
existing SBC limit); witness-site m=0 hand-value.

## The two blockers (need Ian)

1. **LaTeX governance.** `\secref{tkfdp-dynfield}` (F2.5b, Appendix B) lives in **main.tex** — NOT a
   quarantined `\input`ed appendix, so it is under the "propose-before-edit" rule (the phylodynamics
   / substitution standing exemptions do NOT cover it). Archetype DP + double-Γ+I + the HR closed
   forms are a genuine spec change ⇒ a written proposal + approval, OR a scoped standing exemption
   like the other two build-outs. **No TS production edit should land before this is settled.**
2. **HR-Gibbs scope (DB-exactness).** The conjugate `ρ_chain` block-Gibbs is exact. But the `π^(k)`
   HR M-step is a MAP fixed-point, exact ML **only in the F81 limit** — wrapping it in a Gibbs draw
   is NOT detailed-balance-exact off F81 (needs the appendix's secret-destination / Gamma-Poisson
   augmentation to be exact). Options: (a) HR closed forms → DB-exact `ρ_chain` conjugate-Gibbs +
   keep `π^(k)` on MH [recommended — real HR use, DB-safe]; (b) full HR EM trainer as a SEPARATE
   non-MCMC parameter-fitting entry point (matches tkf-dp, off the MCMC critical path); (c) full HR
   M-step-in-Gibbs incl. `π^(k)` [not DB-exact off F81].

## Finer scope choices (defaultable, will flag)

- Archetype E-step conditional: counts-based `\eqref{eq:arch-Estep-cat}` vs HR-based
  (`compute_arch_probs_from_hr`) — differ off F81.
- Rate bins: marginalise (exact, ×(K_r+1) cost) vs sample per axis.
- CLI defaults: K_a≈5–10, K_r=K_r_site=4, α_arch, p_inv, …
- "Cluster" = coevolution BLOCK within one MSA (per-block Γ+I), not corpus family (agent's reading).

## Landmines (verified)

L2 Γ weights normalise to 1 + use quantile-MEANS not cut-points; L3 witness-site ≠ Yang's +I; L4
arch E-step (counts) ≠ M-step (trajectory) — not monotone EM off F81, pick one; L5 `U^br≠Q·W` +
`U^last` i↔j swap; L6 eigenvalue-scale (don't re-diagonalise), cache key must include m^site; L7
trainer-vs-sampler: `q_q(b)`-weighting is MAP EM, NOT a Gibbs draw — marginalise the bins in the
likelihood, keep every operator DB-exact; L8 `piField` is now DERIVED — migrate the codecs, don't
leave a stale direct read; L9 SBC depth-1 exactness must survive; L10 the off-reduction must FIX
archAssign so the archetype prior also reduces.
