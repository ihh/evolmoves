# Proposed `main.tex` amendment: the MixDom generalised Phylo-HMM (target-likelihood plugin)

**Status:** PROPOSAL — awaiting Ian's approval (LaTeX-first per CLAUDE.md). No `main.tex` edit, no
spec-bearing TS code until approved.

**Decisions confirmed (this session):** (1) main.tex gets a SELF-CONTAINED MixDom appendix section
(this proposal), citing the upstream `partition-recon.tex` for derivation; (2) v1 targets **plain
d3f1** (`ndom=3, nfrag=1, nclasses=1`); (3) a single named **`mixdom`** tempering axis.

---

## 1. Where it goes

A NEW appendix `\section` titled **"The MixDom generalised Phylo-HMM"** inserted in `main.tex`
**after the TKF-DP appendix** (which ends at ~line 6504, `\subsection{Separable tempering of the
coupling factor}`), i.e. as the next sibling of `\seclabel{mixfrag}` (§5612) and the TKF-DP section
(§5812). Like both of those, MixDom is a **factor-override plugin** specified in its own appendix.
Label `\seclabel{mixdom}`.

## 2. Why

MixDom is a new joint substitution+indel target: it partitions an alignment into **contiguous
domains**, each domain class carrying its OWN TKF92 indel model and its OWN substitution model, and
**marginalises the domain segmentation** via a one-dimensional `O(L^2)` Forward. It is the third
EvolMoves target-likelihood plugin (after MixFrag and TKF-DP) and the first that owns BOTH the
substitution and indel factors (they are coupled inside the partition sum, so it is non-separable —
hence the single tempering axis). It needs a self-contained EvolMoves spec because: (a) it is the
authoritative reference for the EvolMoves TS implementation (the definitive correctness tier); (b)
the EvolMoves realisation differs from the upstream `partition-recon.tex` in two material ways — it
reads ancestral presence from the sampled alignment (no Fitch) and it composes with the indel-
ordering plugin for joint alignment sampling.

The numerical reference is the JAX implementation in `~/tkf-mixdom`
(`partition_recon_forward_backward_jax`); the TS port is validated against it to f64 (confirmed
runnable: `log_Z_forward = -45.188194714767285` on the canonical 3-leaf/7-column fixture with JAX
x64 enabled).

## 3. One material correction vs the upstream text (please confirm)

The upstream `partition-recon.tex` defines the per-branch TKF state `S_tkf(r,i,j)` as a function of
column `j`'s presence, with the sole degenerate case "all-zero over `i..j` ⇒ `sta`". This is
**ambiguous for an interior column where a given branch has BOTH endpoints absent** (a column present
elsewhere in the tree but not touching branch `r`): `(absent, absent)` maps to no `{mat,ins,del}`
state. The JAX reference resolves this by the **last-touched-state carry** convention
(`_compute_branch_types`: such a column is `type = -1`, "untouched, no transition"; the per-branch
TKF91 transition product runs over the *subsequence of touched columns only*, seeded at `\sta` and
closed at `\fin`). The amendment below specifies the **oracle-matching last-touched-carry**
semantics, which is the correct one. I flag this because it differs from a literal reading of the
current upstream equation `T_tkf = \prod_r B_tkf(S(j-1), S(j))` (which would insert spurious
self-transitions on carried states).

---

## 4. The proposed LaTeX (new text in full)

```latex
\section{The MixDom generalised Phylo-HMM}
\seclabel{mixdom}

MixDom is a target-likelihood plugin (like \secref{mixfrag} and the cap-2 TKF-DP of the previous
appendix) that scores substitutions and indels \emph{jointly}.  It partitions the alignment columns
into contiguous \emph{domains}, each drawn from one of $\ndom$ classes; each class carries its own
TKF92 indel process and its own substitution model (optionally a per-domain fragment-length Markov
chain and site-class mixture).  The target marginalises over the latent domain segmentation by a
one-dimensional $O(L^2)$ Forward.  The construction follows the partition-reconstruction algorithm of
the companion MixDom manuscript (\texttt{partition-recon.tex}); this appendix states it in EvolMoves
notation and records the two EvolMoves-specific realisations (presence read from the sampled
alignment; composition with the indel-ordering auxiliary).

\subsection{The vanishing-top-level-indel limit}

Tractability requires the top-level (domain-level) TKF91 indel rates to vanish,
$\insrate_\main,\delrate_\main\to 0^+$, at fixed ratio $\kappa_\main=\insrate_\main/\delrate_\main$.
In this limit the top-level chain has no births or deaths: the same ordered list of domains sits on
every branch, and the top-level transition matrix collapses to
$\sta\to\mat^{B}\to\fin$ with probability $\kappa_\main^{B}(1-\kappa_\main)$ for $B$ domains.
Equivalently the number of domains is geometric, $B\sim\geom(\kappa_\main)$.  (Single- and
double-event relaxations $n_{\mathrm{top,indel}}=1,2$ are possible at $O(R)$, $O(R^2)$ cost in the
number of branches $R$; they are out of scope here.)

\subsection{Partition and likelihood}

A partition $\partition=(b_1,\dots,b_B)$ cuts the $L$ columns into contiguous blocks
$b_i=[l_{i-1}+1,l_i]$, $0=l_0<l_1<\dots<l_B=L$, each block assigned a domain class
$d_{b_i}\in\{1,\dots,\ndom\}$.  The MixDom likelihood marginalises the partition:
\begin{equation}
  \prob(\msa\mid\tree,\params)
  \;=\; \sum_\partition \prob(\partition\mid\params)\prod_{i=1}^{B} G(l_{i-1}+1,\,l_i,\,d_{b_i}),
  \qquad
  \prob(\partition\mid\params) = (1-\kappa_\main)\,\kappa_\main^{B}\prod_{i=1}^{B}\domdist_{d_{b_i}},
  \eqlabel{mixdom-partition-sum}
\end{equation}
where $\domdist$ is the domain-class distribution and $G(i,j,d)$ (\eqref{mixdom-block}) is the block
likelihood of columns $i..j$ under domain class $d$.

\subsection{Presence profile (read, not reconstructed)}

For each column $j$ and tree node $v$ let $A_v(j)\in\{0,1\}$ indicate whether $v$ has a residue at
column $j$.  The upstream algorithm infers internal $A_v$ by Fitch parsimony from a leaf-only MSA;
EvolMoves instead reads $A_v(j)$ directly for \emph{every} node from the sampled history (the MSA
built by \buildmsa\ ranges over all tree nodes, so ancestral presence is part of the state, not
inferred).  No Fitch step is required.

\subsection{Per-branch TKF state and transition (last-touched carry)}

Order the branches $r=0,1,\dots,R$, where $r=0$ is a virtual edge above the root (modelling the root
row's residues as insertions on an infinitely long branch).  For a finite branch $r$ with parent $u$
and child $w$, the per-column branch type is
\begin{equation}
  \tau_r(j) \;=\;
  \begin{cases}
    \mat & A_u(j)=1,\ A_w(j)=1,\\
    \del & A_u(j)=1,\ A_w(j)=0,\\
    \ins & A_u(j)=0,\ A_w(j)=1,\\
    \varnothing & A_u(j)=0,\ A_w(j)=0\quad(\text{untouched}),
  \end{cases}
  \eqlabel{mixdom-branchtype}
\end{equation}
and for the virtual root edge $\tau_0(j)=\ins$ wherever the root is present, else $\varnothing$.
A branch contributes a TKF transition only at the columns it \emph{touches} ($\tau_r(j)\neq
\varnothing$); untouched columns are skipped and the branch carries its last-touched state.
Concretely, for a block $[i,j]$ and domain $d$ define the per-branch \emph{last-touched} state
$s_r(i,c)$ as $\tau_r$ at the most recent touched column $\le c$ within the block (and $\sta$ before
the first touch).  The block's per-column TKF increment at column $c$ is
\begin{equation}
  \Delta_{\mathrm{tkf}}(d,i,c) \;=\; \sum_{r\,:\,\tau_r(c)\neq\varnothing}
    \log B^{(d)}_r\bigl(s_r(i,c^-),\,\tau_r(c)\bigr),
  \eqlabel{mixdom-tkfinc}
\end{equation}
where $c^-$ is the previous touched column (or block start), and $B^{(d)}_r$ is the TKF91 conditional
transition matrix on the $\{\sta,\mat,\ins,\del,\fin\}$ states for branch $r$ under domain $d$'s
indel rates, evaluated at \emph{zero fragment-extension} (the TKF92 fragment-extension factor is
applied at the column level, \eqref{mixdom-intra}, not double-counted in $B$).  The block-end factor
closes every branch from its last-touched state to $\fin$:
$T_{\mathrm{end}}(d,i,j)=\sum_r \log B^{(d)}_r(s_r(i,j),\fin)$.

\subsection{Emission and intra-block fragment Forward}

Let $U(j,c)$ be the Felsenstein column likelihood of column $j$ under site class $c$ (computed once
per (column, class) over the present subtree; the only place the phylogenetic substitution likelihood
is evaluated, $O(L\,\nclasses\,R\,|\seqalph|)$).  The class-averaged emission for domain $d$,
fragment state $f$ is $E(d,j,f)=\sum_c \classdist_{d f c}\,U(j,c)$.  The intra-block Forward over
fragment states, with extension permitted only across columns of identical presence profile
($\delta[A(c\!-\!1)=A(c)]$), is
\begin{align}
  F_{i,i,d,f} &= e^{\Delta_{\mathrm{tkf}}(d,i,i)}\,\fragdist_{d f}\,E(d,i,f),\\
  F_{i,c,d,g} &= E(d,c,g)\sum_{f} F_{i,c-1,d,f}\Bigl[\delta[A(c\!-\!1)=A(c)]\,\ext^{(d)}_{f g}
                 + \notext^{(d)}_{f}\,e^{\Delta_{\mathrm{tkf}}(d,i,c)}\,\fragdist_{d g}\Bigr],
  \eqlabel{mixdom-intra}
\end{align}
with $\notext^{(d)}_f = 1-\sum_g \ext^{(d)}_{f g}$.  The block likelihood marginalises the final
fragment state and closes the block:
\begin{equation}
  G(i,j,d) \;=\; e^{T_{\mathrm{end}}(d,i,j)}\sum_{f} F_{i,j,d,f}\,\notext^{(d)}_{f}.
  \eqlabel{mixdom-block}
\end{equation}

\subsection{Inter-block Forward}

The partition marginal \eqref{mixdom-partition-sum} is computed by a one-dimensional Forward over
block right-boundaries:
\begin{equation}
  F(l,d) = \kappa_\main\,\domdist_{d}\sum_{k=0}^{l-1}\bar F(k)\,G(k\!+\!1,l,d),\qquad
  \bar F(0)=1,\ \ \bar F(k)=\sum_{d} F(k,d),
  \eqlabel{mixdom-forward}
\end{equation}
and the total likelihood is $\prob(\msa\mid\tree,\params)=(1-\kappa_\main)\sum_d F(L,d)$.  With the
$G(k\!+\!1,l,d)$ computed by the incremental left-to-right intra-block pass, the cost is
$O\!\bigl(L^2(\nfrag^2+R)\,\ndom\bigr)$ arithmetic plus the $O(L\,\nclasses\,R\,|\seqalph|)$ cached
Felsenstein.  For plain d3f1 ($\nfrag=\nclasses=1$) this is $O(L^2 R\,\ndom)$ with
$E(d,j,\cdot)=U(j)$.

\subsection{Integration as an EvolMoves target}

MixDom registers a likelihood-factor override (\secref{...factor override...}) that claims BOTH the
substitution-felsenstein and indel-pairhmm factors and returns the joint
$\log\prob(\msa\mid\tree,\params)$ of \eqref{mixdom-forward} on a single factor (zero on the other);
claiming both makes it mutually exclusive with the TKF-DP and MixFrag overrides.  Because the
substitution and indel scores are multiplied \emph{inside} the partition sum, the result is not
separable into the usual two tempered addends; MixDom therefore tempers on a single named axis
$\Tmixdom$ (replica exchange swaps on this one coupling temperature).

The forward of \eqref{mixdom-tkfinc} scores one indel \emph{ordering} (a specific assignment of the
within-gap insertion/deletion order), whereas the EvolMoves alignment moves marginalise orderings.
Joint alignment sampling under MixDom therefore carries the ordering as the auxiliary
$\psi$ of the indel-ordering plugin (\secref{...indel-ordering...}): the auxiliary is carried on
unchanged gaps and resampled on realigned ones, with the matched dimension-matching Hastings term,
so the chain marginalises $\psi$ and targets the homology-level MixDom likelihood.  At a fixed
alignment no ordering auxiliary is needed (the ordering is determined and the target is a pure
evaluation).
```

(Macro names like `\geom`, `\domdist`, `\Tmixdom`, `\main`, `\ndom`, `\nfrag`, `\nclasses` would be
added to the preamble; cross-refs to the factor-override and indel-ordering sections filled at apply
time. Final macro/style harmonisation with the existing TKF-state and pair-HMM notation is part of
the apply step, after approval.)

## 5. TS code / tests this implies (P0, post-approval)

- `ts/substmodels/mixdom.ts` — `MixDomParams`/`MixDomDomainParams`; `sTkf` last-touched-carry state;
  `precomputeLogBtkf` (TKF91 cond matrices at ext=0, incl. virtual root edge); intra-block `G`
  fragment Forward; inter-block `O(L^2)` Forward; the `factorOverrideTerm` (both factors) + single
  `mixdom` tempering axis (Extension A). Reuses (confirmed): `felsenstein.ts:ColumnLogProb` for
  `U(j,c)`, `tkf.ts` TKF91 cond-matrix builders, `BuildMSA` presence over all nodes, the F5.10
  column cache, `submat.ts` for per-domain `Q`.
- `ts/io/mixdom-d3f1.ts` — npz→TS loader (keys `dom_Qs (3,20,20)`, `dom_pis (3,20)`, `dom_ins/del
  (3,)`, `main_ins/del`, `dom_weights (3,)`, `ext_rates (3,1,1)`, `frag_weights (3,1)`;
  `kappa_main = main_ins/main_del`). Checkpoint `pfam/svi_bw_d3f1_postfix_best_val.npz`.
- Oracle parity: `scripts/mixdom-oracle-dump.py` (uv venv `/home/yam/tkf-mixdom/python/.venv`,
  `JAX_ENABLE_X64=1`, `parse_newick` from `tkfmixdom.jax.util.io`) dumps golden (fixture+model,
  `log_Z_forward`) to f64 → `ts/__tests__/__data__/mixdom-oracle.json`; a TS parity test asserts
  agreement to ~1e-9. (Pipeline already confirmed runnable; f64 `log_Z=-45.188194714767285`.)
- Increments, each gated: (E1) `ndom=1` reduces to a single-domain TKF92+Felsenstein forward
  (hand-rolled reduce-check); (E2) JAX f64 parity on plain-d3f1 fixtures; (E3) the
  `factorOverrideTerm` at a FIXED alignment + `mixdom` axis; (E4 = P2) wrap in `withIndelOrdering`
  for joint alignment sampling, gated by the indel-ordering end-to-end joint-(H,ψ) DB gate (#237).

## 6. Open question for Ian

Confirm the §3 last-touched-carry correction is the intended semantics (it matches the JAX oracle;
it resolves the upstream all-gap-interior-column ambiguity). If you'd rather I also propose a fix to
`partition-recon.tex` upstream, say so — but that's a separate repo and not required for the
EvolMoves port.
