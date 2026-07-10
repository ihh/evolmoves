# MixFrag — orientation for indel scoring

**Audience:** an agent in this repo (evolmoves) that wants to **score indels**
with MixFrag — i.e. use a *fixed, already-trained* MixFrag model as the indel
transition model in the Pair HMM / Singlet HMM. **No training is involved** —
ignore everything about Baum-Welch / EM below; you only need the transition
matrix construction and the trained parameters.

Author: cross-repo handoff from `~/tkf-dp` + `~/tkf-mixdom`, 2026-06-24.

---

## 0. TL;DR

MixFrag is **TKF92 with the single fragment-extension parameter `r` promoted to
a per-fragment categorical latent** ("fragtype"). When a fragment is created it
draws a fragtype `f ∈ {1..F}` with weight `w_f`, then extends geometrically with
its own probability `r_f`. Substitution and the birth/death/insertion (BDI)
process are **shared across fragtypes** — the only new parameters are `{r_f}` and
`{w_f}`. **At F=1, w=[1] it is exactly TKF92.**

For scoring you need three things, all pointed to below:
1. the **transition matrix** `τ^F(λ, μ, t, {r_f}, {w_f})` (the indel model) —
   same emissions as TKF92, just a bigger transition matrix;
2. a forward / forward-backward over the resulting Pair HMM (you already have
   this for TKF92 — MixFrag changes only the state count and `τ`);
3. the **trained F=2 parameters** (§5).

Why bother: on held-out Pfam the trained **F=2 MixFrag beats matched TKF92 on
validation log-likelihood by ~9,900 nats, entirely on the indel side** (the
substitution log-likelihood is identical by construction). The two fragtypes it
learns are a *short-fragment* class and a *long-fragment* class — a single
geometric can't be both at once.

---

## 1. Why this fits evolmoves

evolmoves already scores indels with **TKF92** (geometric fragment length, the
GGI ≈ TKF92 story in `doc/tex/main.pdf` / the README). MixFrag is a **drop-in
generalization of that exact machinery**:

| | TKF92 (what you have) | MixFrag (this) |
|---|---|---|
| BDI rates | `λ, μ`, branch length `t` | **same** `λ, μ, t` |
| substitution | `exp(Q t)`, equilibrium `π` | **same** (fragtype-independent) |
| Pair HMM states | 5: `S, M, I, D, E` | **3F+2**: `S, M_1..M_F, I_1..I_F, D_1..D_F, E` |
| fragment length | one geometric, prob `r` | **mixture** of F geometrics `{(r_f, w_f)}` |
| transition matrix | `τ²(λ,μ,t,r)` (5×5) | `τ^F(λ,μ,t,{r_f},{w_f})` (3F+2 square) |

So: wherever you build the TKF92 5×5 transition matrix and run the Pair-HMM
forward, you can swap in the MixFrag `(3F+2)`-state matrix and run the **same**
forward (your DP almost certainly already routes by a per-state type tag
`S/M/I/D/E` rather than hardcoded indices; MixFrag maps every `M_f→M`,
`I_f→I`, `D_f→D`, so emissions and the DP recursion are unchanged).

**Where this plugs in (evolmoves side).** TKF92 lives in `ts/tkf.ts`: the indel
parameters are `[λ, μ, r]` (insertion rate, deletion rate, fragment-extension
`r`), and the joint/conditional Pair HMMs + Triad HMM are built there over the
`PairHMM` / `StateTransitionMatrix` / `PairHMMStateType` abstractions in
`ts/hmm.ts`. MixFrag is the same construction with the scalar `r` replaced by
`{(r_f, w_f)}` and the 5-state lattice replaced by the `3F+2`-state one — i.e. a
new transition-matrix builder alongside the TKF92 one, emitting the same
`PairHMMStateType` tags (`M_f→M`, etc.) so the Triad HMM, emissions, and DP are
untouched. The fragtype is latent and never enters the interface alphabet, so it
does **not** affect branch-to-branch composition / the Triad construction (this
is exactly why MixFrag has a clean Pair/Singlet HMM but *no* WFST — see
mixfrag.tex lines 44–49).

---

## 2. The model — LaTeX definition (the spec)

**Primary source:** `~/tkf-mixdom/tkf/mixfrag.tex`, `\label{sec:mixfrag}`
("The TKF92 Model with Fragment Mixtures (MixFrag)"). It is `\input` into the
TKF-DP supplement and renders as **appendix §A.3** of the published
`supplement.pdf` (tkfdp.net). Self-contained; ~200 lines; read it first.

Key blocks in that file:
- generative definition (fragtype draw → fragtype-specific geometric run): lines 5–38.
- **Singlet HMM** (`2+F` states, stationary/length distribution): `\label{sec:mixfrag-machines}`, lines 62–84.
- **Pair HMM** (`2+3F` states, finite-time joint — *this is the one you score
  pairwise alignments with*): lines 86–139, the explicit transition matrix at lines 96–127.
- §B.6 / `\label{sec:bw-mixfrag}` (Baum-Welch): **training only — ignore.**

Reduction to TKF92 (line 36) and "no null states" (line 38) are the two facts
that make it a clean drop-in.

---

## 3. The transition matrix (the scoring core)

This is the only thing that changes vs TKF92. Build it from your existing
**TKF91 Pair-HMM matrix** `τ91(λ,μ,t)` (5×5, order `S,M,I,D,E`; entries in terms
of the usual TKF α,β,γ,κ — you already have these for TKF92).

### Construction rule (portable — implement this)

Starting from `τ91`, for the `(3F+2)`-state lattice
`S, M_1..M_F, I_1..I_F, D_1..D_F, E`:

- a transition **out of** an emitting state of fragtype `f` gets a `(1 − r_f)` factor
  (the current fragment terminates);
- a transition **into** an emitting state of fragtype `g` gets a `w_g` factor
  (the new fragment is assigned fragtype `g`);
- each emitting state gets an added **self-loop** `+ r_f` on the *same state and
  same fragtype* (extend the current fragment).

Concretely, with `x,y ∈ {M,I,D}` and source fragtype `f`, dest fragtype `g`:

```
τ[S,      y_g] = w_g · τ91[S, y]                       # start a fragment
τ[S,      E  ] = τ91[S, E]
τ[x_f,    y_g] = (1−r_f)·w_g·τ91[x, y]  + r_f·[x==y][f==g]   # extend OR end+open
τ[x_f,    E  ] = (1−r_f)·τ91[x, E]                     # end fragment → finish
τ[E,      ·  ] = 0                                     # absorbing
```

The `[x==y][f==g]·r_f` term is the fragment-extension self-loop; everything else
is "end this fragment (`1−r_f`), then open a new one of type `g` (`w_g`) and take
the TKF91 link transition". Each emitting row sums to 1 because `Σ_g w_g = 1`
collapses the weights, exactly as in TKF92.

### Reference implementation (port from this)

`~/tkf-mixdom/python/tkfmixdom/jax/core/params.py`:
- **`mixfrag_trans(ins_rate, del_rate, t, exts, weights)`** → `(3F+2, 3F+2)`
  matrix (lines 136–179). `ins_rate=λ`, `del_rate=μ`, `exts={r_f}`, `weights={w_f}`.
  *This is the function to translate to TypeScript.*
- `mixfrag_pair_index(F)` → `(S, M0, I0, D0, E) = (0, 1, 1+F, 1+2F, 3F+1)` —
  the state-block base indices (line 127). `M_f` at `1+f`, `I_f` at `1+F+f`,
  `D_f` at `1+2F+f`, `f = 0..F−1`.
- `mixfrag_singlet_trans(ins_rate, del_rate, exts, weights)` → `(F+2, F+2)`
  Singlet HMM (lines 182–209) — for **single-sequence** length/composition
  scoring (states `S, I_1..I_F, E`).
- built on `tkf91_trans(ins_rate, del_rate, t)` (line 29); the TKF92 analogue
  `tkf92_trans(...)` (line 92) is the F=1 special case of `mixfrag_trans`.

### Builders (matrix + state types + emissions, ready to feed a DP)

`~/tkf-mixdom/python/tkfmixdom/jax/models/left_regular.py`:
- `make_mixfrag_pair_hmm(ins_rate, del_rate, t, exts, weights, Q, pi)` (line 69)
  → `(log_trans, state_types, sub_matrix, pi)` where
  `state_types = [S] + [M]*F + [I]*F + [D]*F + [E]` and `sub_matrix = exp(Q t)`.
- `make_mixfrag_singlet_hmm(ins_rate, del_rate, exts, weights, pi)` (line 94).

**Emissions are inherited unchanged from TKF92 and are fragtype-independent**
(mixfrag.tex line 128): every `M_f` emits an aligned residue pair under
`exp(Q t)`; every `I_f`/`D_f` emits one residue from `π`. So your existing
emission code applies verbatim once it routes by the `S/M/I/D/E` type tag.

State-type constants: `S, M, I, D, E = 0, 1, 2, 3, 4`
(`~/tkf-mixdom/python/tkfmixdom/jax/core/params.py:22`).

---

## 4. How to actually score (recipes)

The pair-HMM DP entrypoints (reference, JAX) are in
`~/tkf-mixdom/python/tkfmixdom/jax/dp/hmm.py`:

- **Marginal pair likelihood** (sum over all alignments of two sequences at
  branch length `t`): `forward_2d(log_trans, state_types, x_seq, y_seq, sub_matrix, pi)`
  (line 1776) → `log P(x, y | t)` under the indel+substitution model. This is
  the "indel-aware pairwise score".
- **Posteriors + logZ** (e.g. for an MCMC move / alignment sampling):
  `forward_backward_2d(...)` (line 1835).
- **Emission table** (if building your own DP):
  `pair_hmm_emissions(state_types, x_seq, y_seq, sub_matrix, pi)` (line 628).
- **Single-sequence** score: build the singlet HMM and run `forward_1d(...)`
  (line 127).

**Score of a *given* alignment** (no marginalization): walk its state path and
sum `log_trans[prev, cur] + emit[i, j, cur]` over cells, plus the trailing
`log_trans[last, E]`. Because the fragtype is latent, a *given* residue-level
alignment does **not** fix the fragtypes — if you want the indel score of a fixed
alignment you must **sum over fragtype labelings** (a cheap `F`-state linear-chain
forward along the path: dynamic-program the fragtype of each column with the
`τ^F` block as the transfer matrix). If you only need the marginal pair
likelihood, `forward_2d` already marginalizes both alignment and fragtype for you.

**Reduce-check (do this first):** build `mixfrag_trans(λ, μ, t, [r], [1.0])` and
confirm it equals your TKF92 `τ²(λ, μ, t, r)` to machine precision. This F=1
bridge is the cheapest correctness test for your port (it held bit-for-bit
between the two reference builders).

---

## 5. The trained F=2 parameters (use these)

**Files** (just trained on Pfam; pulled into tkf-mixdom 2026-06-24):
`~/tkf-mixdom/python/params/best/cem_mixfrag_F2_pfamTrain.{npz,json}`.

```
λ (ins_rate) = 0.0339242        # 'lam'
μ (del_rate) = 0.0346904        # 'mu'
exts    (r_f) = [0.4139631, 0.8603085]
weights (w_f) = [0.7008607, 0.2991393]
n_fragtypes  = 2
substitution = "lg"            # LG08 exchangeabilities + equilibrium
```

**Interpretation** — two fragment-length classes (mean length `1/(1−r_f)`):
- fragtype 1: `r≈0.414`, **mean length ≈ 1.71 residues**, weight 0.70 (short fragments);
- fragtype 2: `r≈0.860`, **mean length ≈ 7.16 residues**, weight 0.30 (long fragments).

**Matched TKF92 baseline** (same corpus, single fragment class):
`cem_tkf92_pfamTrain.{npz,json}` — `λ=0.03110, μ=0.03174, ext=0.67352`
(mean length ≈ 3.06). Trained on the *identical* 19,660 families / 361,930
cherries with LG fixed, so its substitution LL is byte-identical to MixFrag's;
the MixFrag val-LL advantage (~9,900 nats) is **all indel**.

**npz keys** you'll read: `lam, mu, exts, weights, n_fragtypes, substitution`
(+ `val_ll, val_indel_ll, val_sub_ll, final_ll, sub_ll`, and `hist_*` EM
traces you can ignore). The `.json` is a human-readable subset.

**⚠️ Units caveat (important for a scoring consumer).** `λ, μ` are TKF
insertion/deletion *rates* and the model is evaluated at a branch length `t` in
**expected substitutions per site** (Pfam trees were `FastTree -lg`; the EM bins
cherries by that branch length, substitution = LG08). They transfer verbatim
**only if evolmoves uses the same branch-length unit and substitution model**.
If evolmoves' time unit or `Q` differs, re-fit or re-interpret `λ, μ` from your
own indel rates; **`exts` and `weights` are dimensionless** and describe the
fragment-length mixture independent of the substitution/time convention, so they
transfer regardless.

---

## 6. Gotchas

- **`r_f ∈ [0, 1)`**, **`Σ_f w_f = 1`**. Order matters: `M_f@1+f`, `I_f@1+F+f`,
  `D_f@1+2F+f` (0-based `f`). Get this wrong and emissions misroute silently.
- **κ = λ/μ → improper at κ=1 (λ=μ)**: `τ[·,E] = (1−β)(1−κ) = 0`, `log` → −∞.
  The trained params have `λ<μ` (κ≈0.978) so you're fine, but if you ever sweep
  rates use the ancestor-conditioned matrix (`tkf91_trans_cond`,
  `params.py:57`) near κ=1.
- **The fragtype is LATENT** — never read it off a sequence or a fixed alignment;
  always marginalize it (the pair-HMM forward does this automatically; for a
  fixed alignment use the `F`-state path forward of §4).
- **Ignore the EM** — `mixfrag_cherry_em.py`, `train_mixfrag_cherry_em.py`,
  `build_mixfrag_cherry_counts.py`, and mixfrag.tex §B.6 are *training*; scoring
  needs none of it.
- Reference impl is JAX; it's pure transition-matrix algebra + a standard pair
  HMM, trivially portable to TypeScript. The only `tkf-mixdom`-specific helpers
  are `tkf_alpha/beta/gamma/kappa` (standard TKF91 quantities you already have).

---

## 7. Pointer summary

| What | Where |
|---|---|
| Math spec (Pair + Singlet HMM, transition matrices) | `~/tkf-mixdom/tkf/mixfrag.tex` `\label{sec:mixfrag}` (supplement §A.3) |
| Transition matrix (port this) | `~/tkf-mixdom/python/tkfmixdom/jax/core/params.py:mixfrag_trans` (136), `mixfrag_singlet_trans` (182), `mixfrag_pair_index` (127) |
| Pair/Singlet HMM builders | `~/tkf-mixdom/python/tkfmixdom/jax/models/left_regular.py:make_mixfrag_pair_hmm` (69), `make_mixfrag_singlet_hmm` (94) |
| Emissions + scoring DP | `~/tkf-mixdom/python/tkfmixdom/jax/dp/hmm.py:pair_hmm_emissions` (628), `forward_2d` (1776), `forward_backward_2d` (1835), `forward_1d` (127) |
| Trained F=2 params | `~/tkf-mixdom/python/params/best/cem_mixfrag_F2_pfamTrain.{npz,json}` |
| Matched TKF92 baseline | `~/tkf-mixdom/python/params/best/cem_tkf92_pfamTrain.{npz,json}` |
| Cross-repo context (consumer side) | `~/tkf-mixdom/MIXFRAG_HANDOFF.md`, `~/tkf-mixdom/CLAUDE.md` ("MixFrag") |
| State constants | `S,M,I,D,E = 0,1,2,3,4` (`params.py:22`) |

**Do not modify `~/tkf-mixdom`** — it's the canonical reference; consume/port,
don't edit.
