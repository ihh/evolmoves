# LaTeX amendment proposal — data-informed block-Gibbs for site-class mixtures (HR-P1)

**Status:** proposed, awaiting author approval (2026-06-24).
**Scope:** `doc/tex/main.tex` only; *additive* (one new `\subsubsection` inserted
after `\secref{subparamgibbs}`; no existing text changed).
**Purpose:** the spec for the mixture-aware Holmes–Rubin E-step that the reusable
C-mixture block sampler (#193–197; LG+C10/C20/C60 profile mixtures) is built on.
The current `\secref{subparamgibbs}` covers only a single reversible generator; this
generalises it to the immutable site-class mixture already defined in
§"Blockwise matrix exponential for immutable site classes" (`\submat^{(c)}`,
`\eqm^{(c)}`, weights `w_c`, per-class column likelihood `L^{(c)}`, column
likelihood `\sum_c w_c L^{(c)}`).

Per the project rule, this proposes the LaTeX **first**; the TS implementation
(`holmes-rubin.ts` mixture E-step + the three conditionals) and its DB/SBC tests
follow only after approval, and are written to match the approved text.

---

## 1. Passage(s) to change

**No existing passage is modified.**  One new `\subsubsection` is **inserted**
immediately after the end of `\secref{subparamgibbs}` (after the "Block size"
paragraph, line ~3775) and immediately before `\subsubsection{Tree-scaling move}`
(`\seclabel{treescale}`, line ~3777).

The insertion relies only on notation already in the document:
- from §"Blockwise matrix exponential for immutable site classes" (line ~918):
  the per-class blocks `\submat^{(c)}`, their equilibria `\eqm^{(c)}`, the mixing
  weights `w_c` (\(\sum_c w_c = 1\)), the per-class Felsenstein column likelihood
  `L^{(c)}`, and the finite-mixture column likelihood \(\sum_c w_c L^{(c)}\);
- from `\secref{subparamgibbs}`: the single-class endpoint-conditioned integral
  \(I^{ab}_{ij}(t)\), the inside/outside vectors \(\alpha,\beta\), and the Gamma /
  uniformization-Dirichlet block conditionals;
- the class count macro `\nclasses`.

For reference, the single-class statistics being generalised are (quoted verbatim
from `\secref{subparamgibbs}`):

> \[
>    T_i=\frac1Z\!\sum_{\mathrm{cols}}\sum_{\mathrm{branches}}\sum_{a,b}\alpha_a\beta_b\,I^{ab}_{ii}(t),
>    \quad
>    N_{ij}=\sum_{\mathrm{cols}}\sum_{\mathrm{branches}}\frac{\submat_{ij}}{Z}\sum_{a,b}\alpha_a\beta_b\,I^{ab}_{ij}(t),
> \]

and the two block conditionals
> \(\rho_{ij}\mid(N,T)\sim\mbox{Gamma}(a_\rho+N_{ij}+N_{ji},\,b_\rho+T_i\eqm_j+T_j\eqm_i)\)
> \(\eqm\mid(N,T)\sim\mbox{Dirichlet}(a_\pi+r_x+N_{\cdot x}+\eqm_x(M-G_x))\).

---

## 2. Proposed amendment (new text in full)

```latex
\subsubsection{Data-informed block-Gibbs for site-class mixtures}
\seclabel{subparamgibbsmix}

When the substitution model is the immutable site-class mixture of
\secref{felsenstein} --- $\nclasses$ classes with per-class blocks $\submat^{(c)}$,
equilibria $\eqm^{(c)}$, mixing weights $w_c$ ($\sum_c w_c=1$), and column
likelihood $\sum_c w_c L^{(c)}$ --- the Holmes--Rubin move of \secref{subparamgibbs}
generalises by marginalising the (latent, per-column) class assignment, in the
manner of the EM E-step for a finite mixture.  A site never changes class along the
tree, so each column is generated under a single block; the E-step is therefore a
soft (Rao--Blackwellised) average of the per-block statistics, weighted by the
columns' posterior class responsibilities.

\paragraph{Class responsibilities.}  For a column with per-class Felsenstein
likelihoods $L^{(c)}$ and mixture likelihood $Z_{\mathrm{mix}}=\sum_{c'} w_{c'}
L^{(c')}$, the posterior probability that the column belongs to class $c$ is
\[
   \gamma_c \;=\; \frac{w_c\,L^{(c)}}{Z_{\mathrm{mix}}},
   \qquad \sum_c \gamma_c = 1 .
\]

\paragraph{Per-class expected statistics.}  Run the endpoint-conditioned recursion
of \secref{subparamgibbs} under each block $\submat^{(c)}$ separately, with that
block's symmetrised generator, eigenbasis, integrals $I^{ab,(c)}_{ij}(t)$, and
inside/outside vectors $\alpha^{(c)},\beta^{(c)}$ (column normaliser $L^{(c)}$), and
accumulate each column's contribution weighted by its responsibility $\gamma_c$:
\[
   T^{(c)}_i=\sum_{\mathrm{cols}}\gamma_c\,\frac1{L^{(c)}}\!\sum_{\mathrm{branches}}\sum_{a,b}\alpha^{(c)}_a\beta^{(c)}_b\,I^{ab,(c)}_{ii}(t),
   \quad
   N^{(c)}_{ij}=\sum_{\mathrm{cols}}\gamma_c\,\frac{\submat^{(c)}_{ij}}{L^{(c)}}\!\sum_{\mathrm{branches}}\sum_{a,b}\alpha^{(c)}_a\beta^{(c)}_b\,I^{ab,(c)}_{ij}(t),
\]
with the per-class root occupancy $r^{(c)}_x$ accumulated likewise.  Because
$\gamma_c/L^{(c)}=w_c/Z_{\mathrm{mix}}$, the per-class column normaliser cancels and
the responsibility weighting is equivalently the column's mixture likelihood in the
denominator and the class weight in the numerator,
\[
   N^{(c)}_{ij}=\sum_{\mathrm{cols}}\frac{w_c}{Z_{\mathrm{mix}}}\sum_{\mathrm{branches}}\submat^{(c)}_{ij}\sum_{a,b}\alpha^{(c)}_a\beta^{(c)}_b\,I^{ab,(c)}_{ij}(t),
\]
so the E-step costs $\nclasses$ single-block passes (the $O(\nclasses A^2)$ per
column/branch of the mixture pruning), one extra factor over the single-class move.
At $\nclasses=1$, $\gamma_1=1$ and $Z_{\mathrm{mix}}=L^{(1)}$, recovering the
statistics of \secref{subparamgibbs} exactly.

The expected mass assigned to class $c$ over the $M$ alignment columns is
\[
   n_c=\sum_{\mathrm{cols}}\gamma_c,\qquad \sum_c n_c=M .
\]

\paragraph{Block conditionals.}  The mixture exposes three parameter groups, each
resampled from the data-informed conditional built from the statistics above; all
reduce to \secref{subparamgibbs} at $\nclasses=1$.

\emph{Mixing weights.}  Under a symmetric $\mbox{Dirichlet}(\alpha_w)$ prior on
$\mathbf{w}$, the complete-data conditional is the finite-mixture weight posterior
\[
   \mathbf{w}\mid\{\gamma_c\}\;\sim\;\mbox{Dirichlet}\!\big(\alpha_w+n_c\big),
\]
the pseudocounts being the expected per-class assignment masses $n_c$.

\emph{Per-class frequencies (profiles).}  Each class equilibrium $\eqm^{(c)}$ is
resampled from the uniformization-Dirichlet conditional of \secref{subparamgibbs}
evaluated with that class's statistics $(N^{(c)},T^{(c)},r^{(c)})$ and exchangeabilities
$\rho^{(c)}=\submat^{(c)}/\eqm^{(c)}$,
\[
   \eqm^{(c)}\mid(N^{(c)},T^{(c)})\;\sim\;\mbox{Dirichlet}\!\big(a_\pi+r^{(c)}_x+N^{(c)}_{\cdot x}+\eqm^{(c)}_x(M^{(c)}-G^{(c)}_x)\big),
\]
$G^{(c)}_x=\sum_i T^{(c)}_i\rho^{(c)}_{ix}$, $M^{(c)}=\sum_i T^{(c)}_i\sum_j\rho^{(c)}_{ij}$,
with the same $K<|\alphabet|$ sub-block restriction and $S$-concentration as the
single-class frequency move.

\emph{Shared exchangeabilities.}  We take the classes to share a single
exchangeability matrix and to differ only in their equilibria, the empirical
profile-mixture form $\submat^{(c)}_{ij}=\rho_{ij}\eqm^{(c)}_j$.  This is the
structure of the LG${+}$C$\nclasses$ models \cite{LeGascuelLartillot2008,LeGascuel2008},
whose C$\nclasses$ empirical component distributions are combined with a single
fixed (LG) exchangeability matrix, and of the profile-mixture / CAT framework more
broadly \cite{LartillotPhilippe2004}.  The Gamma conditional then pools the dwell
times and counts over classes, each contributing its flux at its own $\eqm^{(c)}$,
\[
   \rho_{ij}\mid\{N^{(c)},T^{(c)}\}\;\sim\;\mbox{Gamma}\!\Big(a_\rho+\textstyle\sum_c(N^{(c)}_{ij}+N^{(c)}_{ji}),\;b_\rho+\sum_c(T^{(c)}_i\eqm^{(c)}_j+T^{(c)}_j\eqm^{(c)}_i)\Big).
\]
Were the classes instead to carry independent exchangeabilities $\rho^{(c)}$, this
single pooled conditional would split into $\nclasses$ per-class Gamma conditionals.

\paragraph{Acceptance.}  As in \secref{subparamgibbs} the conditionals are
data-informed (their statistics use the mixture E-step at the \emph{current} state),
so each move is Metropolis--Hastings with kernel-side Hastings ratio
$[g_{\theta'}(\theta)/g_\theta(\theta')]\cdot[\prob{\history'}/\prob{\history}]$, the
reverse density $g_{\theta'}$ recomputing the mixture E-step at the proposed state;
this makes the move detailed-balance--exact for the mixture target.  The weight and
profile moves change only the substitution likelihood (the indel pair-HMM is
unchanged); a profile move additionally re-roots the affected class's pruning.
```

---

## 3. Why this is necessary

- The reusable data-informed block sampler (#193–197) is intended as the reference
  exemplar for "build a kernel that resamples any target", with the LG+C10/C20/C60
  profile mixtures as its first non-trivial consumer.  Those plugins need to resample
  **per-class profiles, mixing weights, and shared exchangeabilities** from the
  data-informed conditional — and the conditional requires **per-class** expected
  counts/dwell, which the single-generator `\secref{subparamgibbs}` E-step does not
  provide.
- The generalisation is not a new algorithm but the standard Rao–Blackwellised EM
  E-step for a finite mixture: soft per-column responsibilities $\gamma_c$ times the
  per-block Holmes–Rubin statistics.  Stating it in the spec keeps the
  code/spec correspondence the project requires (the existing single-class move was
  specced before it was coded, in `\secref{subparamgibbs}` / #156).
- It is faithful to the model already in the spec: the immutability of site classes
  (no class change along the tree) is exactly what makes the per-column class a
  single latent variable to marginalise, giving the soft-responsibility form rather
  than a per-branch CTMC over classes.
- The reduction to `\secref{subparamgibbs}` at `\nclasses=1` is exact, so the new
  text strictly extends (does not alter) the validated single-class move.

## 4. Downstream TS / tests / docs to update (after approval)

- **`ts/substmodels/holmes-rubin.ts`** — a mixture E-step returning per-class
  `{Nij, Ti, rootOcc}` plus the responsibility masses `n_c`, built on the
  `RateMatrix` seam opened by R5 (so it accepts a `BlockyRateMatrix` and runs one
  per-class pass). The single-class `holmesRubinEStep` becomes the `\nclasses=1`
  special case (bit-identical).
- **The reusable block-sampler facility (#194)** — consumes the per-class stats; the
  GTR move is the `\nclasses=1` instantiation.
- **New C-mixture term + operators (#196–197)** — `mixtureWeightBlockGibbs`
  (Dirichlet from `n_c`), `mixtureProfileBlockGibbs` (per-class uniformization
  Dirichlet), `mixtureExchBlockGibbs` (pooled Gamma); CLI flags via the OptionSpec
  registry; a `term-codec` variant via the C5 `buildTerm` registry.
- **Validation** — per-operator Jacobian/conditional unit tests; a MC cross-check of
  the per-class E-step against simulated class-labelled data (as #165 did for the
  single-class E-step); SBC on the mixture parameters (weights + a low-class-count
  profile set) for the gold-standard DB check.
- **`doc/plugin-author-guide.md`** — note the mixture E-step + the three conditionals
  as the worked "resample any target" example.
- **`doc/archive/site-class-mixtures.md`** — cross-reference the new `\seclabel{subparamgibbsmix}`.

No change to any other LaTeX section, to the single-class move, or to the indel side.
```
