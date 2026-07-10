# Proposal: `main.tex` amendment — the MixFrag indel model (new Appendix C)

**Status:** awaiting human approval (per the `CLAUDE.md` LaTeX rule).
**Author:** agent, 2026-06-24.
**Companion plan:** `doc/archive/mixfrag-indel-plugin.md` (pushed `31829b4`).
**Orientation/handoff:** `doc/archive/mixfrag-indel-scoring-orientation.md`.
**Canonical source:** `~/tkf-mixdom/tkf/mixfrag.tex` (`\label{sec:mixfrag}`) +
`~/tkf-mixdom/python/tkfmixdom/jax/core/params.py` (`mixfrag_trans`,
`mixfrag_singlet_trans`, `mixfrag_pair_index`) — both re-read after the 2026-06-24
`~/tkf-mixdom` update.

This is the **Phase-1, propose-first** step. No TypeScript and **no `doc/tex/` edit** is
made until this is approved. On approval: apply the LaTeX edit, *then* write the
TypeScript to match it.

---

## 0. Provenance and what is/ isn't a port

- **The model + both transition matrices are a faithful port** of the canonical
  `mixfrag.tex` / `mixfrag_trans`, verified term-for-term:
  - the `3F+2` Pair HMM matrix (mixfrag.tex lines 96–127; `mixfrag_trans`
    params.py:136–179) — the construction rule `(1−r_f)` out / `w_g` in / `r_f δ_{fg}`
    self-loop is reproduced exactly;
  - the `F+2` Singlet matrix (mixfrag.tex lines 67–79; `mixfrag_singlet_trans`
    params.py:182–209) — used here for the equilibrium length distribution;
  - state order `(S,M0,I0,D0,E)=(0,1,1+F,1+2F,3F+1)` (`mixfrag_pair_index`
    params.py:127–133);
  - reduction to TKF92 at `F=1,w=[1]` (mixfrag.tex line 36; the rule collapses to the
    existing `\jointpairmatrix`, \secref{tkfjointmatrix}, lines 1984–1986 — pinned to
    spec already in this tree).
- **The fixed-alignment gap-probability DP (§ "Gap probabilities for the MixFrag model")
  is new evolmoves-specific content.** The canonical source scores by marginal
  forward over both sequences (`forward_2d`); evolmoves instead scores the indel factor
  of a **fixed** history via `\pairaligngapprob`/`\gapprob` (\secref{gapprob}). MixFrag
  cannot reuse the `₂F₁` closed form there (a mixture of geometrics is not a single
  geometric), so this section gives the forward DP that replaces it. It has no
  counterpart in `mixfrag.tex`; it is the evolmoves generalisation of \secref{gapprob}.

I translate into **evolmoves house notation** (`\insrate,\delrate,\ell,\sta,\mat,\ins,
\del,\fin,\tkfonejointpairmatrix,\jointpairmatrix,\rootlengthprob,\gapprob,
\pairaligngapprob`), not the source's macros (`\ext,\nfrag,\fragdist,\evoltime,
\tkftrans`), per `spec-first-cite-sources` (route through main.tex in house style **and**
cite the external author).

---

## 1. What MixFrag is, and why it needs a spec section

MixFrag is **TKF92 with the scalar fragment-extension `r` promoted to a per-fragment
categorical latent** ("fragtype") `f ∈ {1..F}`, weight `w_f`, extension `r_f`. The Pair
HMM grows 5 → `3F+2` states; **emissions and the substitution model are
fragtype-independent**; at `F=1,w=[1]` it is exactly TKF92. On held-out Pfam a trained
`F=2` MixFrag beats matched TKF92 by ~9,900 nats, **entirely on the indel side** (it
learns a short-fragment `r≈0.41` and a long-fragment `r≈0.86` class — one geometric can't
be both). It is supplement §A.3 of the TKF-DP work already cited here
(`\cite{LargeHolmes2026tkfdp}`).

**Scope: scoring only.** MixFrag has a Pair HMM and a Singlet HMM but **no WFST** — the
fragtype is latent and a transducer respecting fragment indivisibility would have to
expose it in the interface alphabet (mixfrag.tex §"Singlet HMM and Pair HMM
Representations") — so there is **no triad HMM**. Proposals stay TKF92-Triad; MixFrag
overrides only the indel *target* factor. Valid M-H (proposal ≠ target; the H-R
corrects). The spec says this so no one attempts fragtype-aware node moves.

**Why a spec section is required.** The project rule is "LaTeX is the definitive spec." A
new indel model with a new fixed-alignment scoring algorithm cannot be added code-first,
and the gap DP in particular is non-obvious load-bearing content.

---

## 2. Placement — new Appendix C, before the TKF-DP appendix

Per your directive ("an alternative target likelihood … at the end, as with the TKF-DP
stuff; right before that; a new Appendix C displacing TKF-DP to Appendix D"). The
appendix structure (`\appendix` at line 4777) is currently:

| | line | title |
|---|---|---|
| App. A | 4778 | Initial alignment and tree … (FSA warm-start) |
| App. B | 5461 | Maximum-expected-accuracy consensus alignment … |
| App. C | 5519 | Coevolutionary column clustering — cap-2 … TKF-DP (`\secref{tkfdp}`) |

**Insert the new `\section` immediately before line 5519**, so it becomes Appendix C and
TKF-DP becomes Appendix D. The anchor:

```
5518: 
5519: \section{Coevolutionary column clustering — cap-2 approximation to the TKF-DP}
5520: \seclabel{tkfdp}
```

The MixFrag appendix references but does not modify: \secref{tkf91jointmatrix} (TKF91
matrix it builds on), \secref{tkfjointmatrix} (TKF92, the `F=1` reduction),
\secref{tkfeqmlen} (length distribution it generalises), \secref{gapprob} +
`\pairaligngapprob` (the gap machinery it generalises), \secref{likelihood} (the target
it overrides), \secref{tkftriad} (the triad it cannot form).

**No preamble / macro changes** (uses existing macros + inline math for `F, r_f, w_f,
\mat_f`). If you'd prefer dedicated macros, say so and I'll submit a small preamble
proposal alongside.

---

## 3. Proposed new text (in full)

> Insert at line 5519 (before `\section{Coevolutionary column clustering …}`).

```latex
\section{The MixFrag indel model}
\seclabel{mixfrag}
\index{MixFrag model}

The MixFrag model \cite{LargeHolmes2026tkfdp} is an alternative indel model that
generalises TKF92 by promoting the single fragment-extension probability \fragext\ to a
per-fragment categorical latent variable (the \emph{fragtype}).  When a fragment is
created it is independently assigned a fragtype $f \in \{1,\ldots,F\}$ with probability
$w_f$ (with $w_f \geq 0$ and $\sum_{f=1}^F w_f = 1$), and then extends geometrically with
its own probability $r_f \in [0,1)$, so a fragment of fragtype $f$ has length
$\ell_{\mathrm{frag}} \sim \mbox{Geom}(r_f)$.  The birth/death/insertion process
($\insrate,\delrate$) and the substitution process are shared across fragtypes; the only
parameters beyond TKF91 are the $F$ extension probabilities $r_f$ and the $F$ weights
$w_f$.  A single geometric fragment-length distribution is thereby replaced by a mixture
of $F$ geometrics.  Setting $F=1, w_1=1, r_1=\fragext$ recovers TKF92 exactly.

Because the fragtype is latent and never enters the interface alphabet, MixFrag admits a
Pair HMM and a Singlet HMM but no conditional WFST, and hence no triad HMM
(\secref{tkftriad}): a transducer respecting fragment indivisibility across a branch
would have to expose the fragtype in its interface alphabet.  We therefore use MixFrag as
an indel \emph{scoring} model — it replaces the TKF92 indel factor in the target
distribution (\secref{likelihood}) — while alignment and topology proposals continue to
use the TKF92 triad machinery.  This is a valid Metropolis--Hastings configuration (the
proposal need not equal the target; the Hastings ratio corrects), at a possible cost in
acceptance.  Like TKF92 and unlike the triad HMM, MixFrag introduces no null states.

\subsection{The MixFrag joint pair HMM transition matrix}
\seclabel{mixfragmatrix}
\index{MixFrag model}

The MixFrag joint pair HMM has $3F+2$ states,
\[
\states = \{\sta\} \;\cup\; \{\mat_f,\ins_f,\del_f : 1 \leq f \leq F\} \;\cup\; \{\fin\},
\qquad
\statetype(\mat_f)=\mat,\ \statetype(\ins_f)=\ins,\ \statetype(\del_f)=\del,
\]
with $\statetype(\sta)=\sta$, $\statetype(\fin)=\fin$.  We index them $\sta=0$, the
$\mat_f$ block at $1+f$, the $\ins_f$ block at $1+F+f$, the $\del_f$ block at $1+2F+f$
(for $f=0,\ldots,F-1$), and $\fin=3F+1$.

Write $\tau^{91}_{XY} = \left[\tkfonejointpairmatrix(\insrate,\delrate,\ell)\right]_{XY}$
for $X,Y \in \smide$ (\secref{tkf91jointmatrix}).  The MixFrag transition matrix
$\tau^{(F)}$ is built from $\tau^{91}$ by the rule, for emitting types
$X,Y \in \{\mat,\ins,\del\}$ and fragtypes $f,g$:
\begin{eqnarray*}
\tau^{(F)}_{\sta,\, Y_g} & = & w_g\, \tau^{91}_{\sta Y}
  \qquad\text{(open the first fragment, of type $g$)} \\
\tau^{(F)}_{\sta,\, \fin} & = & \tau^{91}_{\sta\fin} \\
\tau^{(F)}_{X_f,\, Y_g} & = & (1-r_f)\, w_g\, \tau^{91}_{XY}
  \;+\; r_f\, [X{=}Y]\,[f{=}g]
  \qquad\text{(extend; or end and open a type-$g$ fragment)} \\
\tau^{(F)}_{X_f,\, \fin} & = & (1-r_f)\, \tau^{91}_{X\fin}
  \qquad\text{(end the fragment and finish)} \\
\tau^{(F)}_{\fin,\, \cdot} & = & 0 .
\end{eqnarray*}
The factor $(1-r_f)$ accompanies every transition that leaves the current fragment, the
factor $w_g$ every transition that opens a new fragment of type $g$, and the diagonal
$r_f\,[X{=}Y]\,[f{=}g]$ is the fragment-extension self-loop.  Each emitting row sums to
one: using $\sum_g w_g = 1$ and the unit row sums of $\tau^{91}$,
$(1-r_f)\sum_Y \tau^{91}_{XY} + r_f = (1-r_f) + r_f = 1$.  At $F=1, w_1=1$ the rule is the
uniform self-loop substitution $t_{XX} \leftarrow r + (1-r)\tau^{91}_{XX}$,
$t_{XY} \leftarrow (1-r)\tau^{91}_{XY}$ that defines $\jointpairmatrix$
(\secref{tkfjointmatrix}), so MixFrag reduces to the TKF92 joint pair HMM matrix-for-matrix.

Emissions are inherited unchanged from the TKF92 joint pair HMM (\secref{tkfjoint}) and
are fragtype-independent: every $\mat_f$ emits an aligned residue pair under
$e_\mat(\omega,\omega') = \eqm_\omega \exp(\submat\ell)_{\omega\omega'}$, every $\ins_f$
emits $e_\ins(\omega') = \eqm_{\omega'}$, every $\del_f$ emits $e_\del(\omega) = \eqm_\omega$.

\subsection{The MixFrag equilibrium length distribution}
\seclabel{mixfrageqmlen}
\index{MixFrag model}

The MixFrag equilibrium length distribution generalises the TKF92 form $\rootlengthprob$
(\secref{tkfeqmlen}); in the joint likelihood it is the per-internal-node degree
correction, exactly as $\rootlengthprob$ is for TKF92.  Applying the construction rule of
\secref{mixfragmatrix} to the TKF91 singlet (a geometric chain with parameter
$\kappa = \insrate/\delrate$) gives the Singlet HMM on states
$\{\sta\}\cup\{\ins_f\}\cup\{\fin\}$ with
\[
s_{\sta,\ins_g} = w_g\,\kappa,\quad s_{\sta,\fin}=1-\kappa,\quad
s_{\ins_f,\ins_g} = (1-r_f)\,w_g\,\kappa + r_f\,[f{=}g],\quad
s_{\ins_f,\fin} = (1-r_f)(1-\kappa),
\]
whose length distribution is the matrix-geometric (phase-type) law
\begin{eqnarray*}
P_{\mbox{MixFrag}}(0) & = & 1-\kappa \\
P_{\mbox{MixFrag}}(k) & = & \kappa\; \mathbf{w}^{\!\top} S^{\,k-1}\, \mathbf{c}
  \qquad (k>0),
\end{eqnarray*}
where $\mathbf{w}=(w_g)$, $S \in \mathbb{R}^{F\times F}$ has
$S_{fg} = (1-r_f)\,w_g\,\kappa + r_f\,[f{=}g]$, and $\mathbf{c}_f = (1-r_f)(1-\kappa)$.  At
$F=1$ this collapses to $\kappa\,\nu^{k-1}(1-\nu)$ with $\nu = \fragext+(1-\fragext)\kappa$,
i.e. $\rootlengthprob$.

\subsection{Gap probabilities for the MixFrag model}
\seclabel{mixfraggapprob}
\index{MixFrag model}

Scoring a \emph{fixed} pairwise alignment under MixFrag requires summing the indel
transition probability over three latent quantities within each gap region: (i) the
unobserved interleaving of insertions and deletions, (ii) the fragment boundaries inside
a run of like columns, and (iii) the fragtype label of every fragment.  For TKF92, (i)
and (ii) are summed in closed form by the hypergeometric gap probability $\gapprob$ of
\secref{gapprob}.  A mixture of geometrics has no such closed form, so we compute the
generalised gap probability by an explicit forward recursion that performs all three
marginalisations at once.  (The hypergeometric is precisely the closed-form solution of
this recursion when each indel type has a single fragtype.)

Let $X$ be a left boundary state ($X \in \{\sta\}\cup\{\mat_f\}$) and $Y$ a right boundary
state ($Y \in \{\mat_g\}\cup\{\fin\}$).  Define $\gapprob^{(F)}_{XY}(i,j)$ as the sum of
path probabilities over all paths $X \to (\text{any interleaving of $i$ states
$\del_\bullet$ and $j$ states $\ins_\bullet$, with any fragtype labels}) \to Y$ under
$\tau^{(F)}$.  For $i=j=0$, $\gapprob^{(F)}_{XY}(0,0) = \tau^{(F)}_{XY}$.  For $i+j>0$ it
is computed by the two-dimensional forward recursion over the $(i{+}1)\times(j{+}1)$
lattice carrying the $2F$ indel states.  Writing $W(a,b) \in \mathbb{R}^{2F}$ for the
forward weight in each indel state after consuming $a$ deletions and $b$ insertions (with
$W(a,b)=0$ if $a<0$ or $b<0$), and $s$ ranging over the $2F$ indel states
$\{\ins_h,\del_h\}$:
\begin{eqnarray*}
W(a,b)_{\del_g} & = & [a{=}1\wedge b{=}0]\;\tau^{(F)}_{X,\del_g}
  \;+\; \sum_{s} W(a{-}1,b)_s\; \tau^{(F)}_{s,\del_g} \\
W(a,b)_{\ins_g} & = & [a{=}0\wedge b{=}1]\;\tau^{(F)}_{X,\ins_g}
  \;+\; \sum_{s} W(a,b{-}1)_s\; \tau^{(F)}_{s,\ins_g} \\
\gapprob^{(F)}_{XY}(i,j) & = & \sum_{s} W(i,j)_s\; \tau^{(F)}_{s,Y} .
\end{eqnarray*}
The indicator terms inject the boundary state $X$ at the first indel step only (a delete
sets $(a,b){=}(1,0)$, an insert $(0,1)$); thereafter the path moves among indel states,
and the switch terms $\tau^{(F)}_{\ins_h,\del_g}$, $\tau^{(F)}_{\del_h,\ins_g}$ carry the
interleaving.  Only the scalar $\gapprob^{(F)}_{XY}(i,j)$ is read off (no traceback), so
the recursion needs a single rolling lattice row — $O(\min(i,j)\,F)$ space, $O(i\,j\,F)$
time.  Setting $F=1$ recovers the scalar $\gapprob^M_{XY}(i,j)$ of \secref{gapprob}.

The fixed-alignment indel likelihood generalises the TKF92 pairwise-alignment gap
probability $\pairaligngapprob$, which composes the $\gapprob$ factors of \secref{gapprob}
along the match anchors.  Because consecutive match columns belong to a shared fragment
whose fragtype couples them, the boundary fragtype must be carried as an $F$-vector along
the alignment rather than summed independently per gap.  For an ordered pairwise alignment
$\pairwise_{mn} = \{(i_k,j_k): 1\leq k\leq K\}$, define the $1\times F$ row vector,
$F\times F$ matrices, and $F\times 1$ column vector
\begin{eqnarray*}
\left[\Gamma_{\sta}\right]_g & = & \gapprob^{(F)}_{\sta,\mat_g}(i_1,j_1), \\
\left[\Gamma_k\right]_{fg} & = & \gapprob^{(F)}_{\mat_f,\mat_g}(i_{k+1}-i_k,\, j_{k+1}-j_k),
  \qquad 1\leq k \leq K-1, \\
\left[\Gamma_{\fin}\right]_f & = & \gapprob^{(F)}_{\mat_f,\fin}(\len_m-i_K,\, \len_n-j_K),
\end{eqnarray*}
where each $F\times F$ matrix $\Gamma_k$ is the gap-region forward run from every source
fragtype $f$ (i.e. $W$ carrying an extra source-fragtype index).  Then
\begin{eqnarray*}
\pairaligngapprob^{(F)}(\pairwise_{mn},\len_m,\len_n)
& = & \left\{ \begin{array}{ll}
  \gapprob^{(F)}_{\sta\fin}(\len_m,\len_n) & \mbox{if $K=0$} \\[2pt]
  \Gamma_{\sta} \left( \prod_{k=1}^{K-1} \Gamma_k \right) \Gamma_{\fin} & \mbox{if $K>0$.}
\end{array} \right.
\end{eqnarray*}
This is the fragtype-marginalising forward along the match anchors; at $F=1$ every factor
is a scalar and the expression is identical to the TKF92 product form for
$\pairaligngapprob$, with $\gapprob^{(F)}\to\gapprob$.  The emission factor $\pairemitprob$
and the assembled $\pairprob$ are unchanged (fragtype-independent), so the MixFrag
per-branch indel score is $\pairaligngapprob^{(F)} \times \pairemitprob$.
```

---

## 4. Why this is necessary

1. **New, more expressive indel model with a large measured benefit** — entirely on the
   indel side (the part this project models with TKF92), and a low-surface-area extension
   of existing machinery (one bigger transition matrix + one new scoring DP).
2. **The scoring algorithm is genuinely new and load-bearing.** The `₂F₁` of
   \secref{gapprob} does not generalise (mixture-of-geometrics ⇒ the path generating
   function gains poles; the coefficient sequence stays holonomic but is not a single
   hypergeometric). Its replacement — a 2D forward over the fragtype-augmented states per
   gap region — belongs in the definitive spec, not only in code.
3. **Reductions anchor correctness.** Every piece reduces at `F=1` to an existing spec
   object (`\jointpairmatrix`, `\rootlengthprob`, `\gapprob`), which is both the
   conceptual check and the `F=1` reduce-check the TypeScript will gate on.

## 5. Downstream artifacts to update on approval (TypeScript, tests, docs)

Per `doc/archive/mixfrag-indel-plugin.md` (an `'indel-pairhmm'` factor override; no new
framework surface):

- **`ts/substmodels/mixfrag.ts`** (new): `mixfragPairTrans(λ,μ,t,{r_f},{w_f})` (the
  \secref{mixfragmatrix} rule on `buildTKF91JointMatrixLog`) + state index map;
  `logMixFragPairGapProb(...)` (the \secref{mixfraggapprob} matrix-chain of per-gap 2D
  forwards); `mixfragMarginalLengthLogProb(L,params)` (the \secref{mixfrageqmlen}
  phase-type length, replacing `tkf92MarginalLengthLogProb` in the degree correction);
  `mixfragIndelTarget(opts)` (the `LogTargetTerm` registering the `'indel-pairhmm'`
  override `= Σ_branches logMixFragPairGapProb − Σ_internal (deg−1)·mixfragMarginalLengthLogProb`).
- **`ts/term-codec.ts`**: a `mixfrag` `LogTargetTermSpec` variant (worker transport).
- **CLI** (`ts/cli/evolmoves.ts`): `--mixfrag <params.json>`; bundle the trained `F=2`
  params (`λ=0.0339242, μ=0.0346904, r=[0.4139631,0.8603085], w=[0.7008607,0.2991393]`, LG).
- **Tests**: `mixfragPairTrans(λ,μ,t,[r],[1]) ≡` TKF92 5×5 (bit-for-bit);
  `mixfragIndelTarget(F=1) ≡` base `logIndel` to ~1e-10 (DP-vs-`₂F₁`, the load-bearing
  validation); `F=2` end-to-end under the replica machinery (tempers on `'indel'`).
- **`CLAUDE.md` cross-reference table**: MixFrag rows
  (`\secref{mixfrag}`/`\secref{mixfraggapprob}` ↔ `ts/substmodels/mixfrag.ts`).

No changes to existing TKF92 / triad / proposal code: MixFrag is additive and default-off
(only `--mixfrag` activates it).

---

## 6. Open question for the reviewer

**Dedicated macros?** I kept the new symbols inline (no preamble edit). The canonical
source uses `\ext` (=`r`), `\nfrag` (=`F`), `\fragdist` (=`w`), `\frag` (=fragtype) — but
several clash with evolmoves conventions (`\fragext` is the scalar `r` here). If you want
a MixFrag macro set, I'll fold it into a small separate preamble proposal; otherwise the
inline notation above stands. (Placement is settled: Appendix C before TKF-DP.)
