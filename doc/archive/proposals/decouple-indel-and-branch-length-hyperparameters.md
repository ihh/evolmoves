# LaTeX amendment proposal — decouple the indel-rate and branch-length hyperparameters

**Status:** ✔ APPROVED (Ian, 2026-12-15) and APPLIED. ⚠ BUILD-UNVERIFIED — `doc/tex/` does not compile here (`algpseudocodex.sty` absent; `tlmgr` fails `verify_checksum: -5`). The edit was verified by inspection + a `\secref{tkfeqmlen}` label check only.  Target: `doc/tex/main.tex` (MAIN BODY — not
covered by any standing exemption, so this needs per-change approval).

**Owner's direction (2026-12-15):** *"The spec currently says that the indel rate and the
tree branch length should share the same prior. That's wrong … The correct thing is just
to have a simple prior on the indel rate and a simple prior on the branch length. And
those are separate things."*

---

## 1. The passages to change

**(a) `main.tex:361`** — the macro block:

```latex
\newcommand\treehyper{\hyperparam_{\tree}}
```

**(b) `main.tex:3826-3828`** — `\secref{treeprior}`:

```latex
\prob{\branch \in d\branch|\tree,\treehyper} & = & \treehyper^{2\nseqs-3} \exp\left(-\treehyper \sum_{b\in \tree} \branch_b \right) d\branch
\end{eqnarray*}
where $\treehyper>0$ is a hyperparameter controlling the branch length distribution
```

**(c) `main.tex:3865-3870`** — `\secref{paramprior}`, the indel block:

```latex
The indel parameters are given priors
\begin{eqnarray*}
    \insrate & \sim & \mbox{Exp}(\treehyper) \\
    \insrate / \delrate & \sim & \uniform(0,1) \\
    \fragext & \sim & \uniform(0,1)
\end{eqnarray*}
```

## 2. The proposed amendment, in full

**(a)** add one macro beside the existing one:

```latex
\newcommand\treehyper{\hyperparam_{\tree}}
\newcommand\indelhyper{\hyperparam_{\insrate}}
```

**(b)** `\secref{treeprior}`'s prose gains a cross-reference (the displayed equation is
UNCHANGED):

```latex
where $\treehyper>0$ is a hyperparameter controlling the branch length distribution.
It is independent of the indel-rate hyperparameter $\indelhyper$ of
\secref{paramprior}.
```

**(c)** `\secref{paramprior}`'s indel block takes its own hyperparameter and states why:

```latex
The indel parameters are given priors
\begin{eqnarray*}
    \insrate & \sim & \mbox{Exp}(\indelhyper) \\
    \insrate / \delrate & \sim & \uniform(0,1) \\
    \fragext & \sim & \uniform(0,1)
\end{eqnarray*}
where $\indelhyper>0$ is a hyperparameter controlling the insertion-rate distribution,
independent of the branch-length hyperparameter $\treehyper$ of \secref{treeprior}.
The two govern quantities in different units --- $\treehyper^{-1}$ is an expected number
of substitutions per site, $\indelhyper^{-1}$ an indel rate per unit branch length ---
so tying them would make one prior's scale an artifact of the other's.  Both are
intended to be weak.
```

## 3. Why

The shared `\treehyper` is a modelling error, not a notational economy.  The two
quantities are in different units, so no single value is weakly informative for both:
at the shipped protein defaults ($\insrate = 0.01$) the shared reading forces
$\treehyper = 100$, i.e. a mean branch length of $0.01$ --- against a MEASURED posterior
mean of $0.70$ on BB11020 (3 chains, 600 s each, `--bl-prior-rate 18`).  A prior
~70x tighter than the posterior is not weak; it is the dominant term.

The implementation already diverges from the shared reading
(`ts/run-analysis.ts:665` defaults the indel prior mean to the model's own
$\insrate$, not to $1/\treehyper$), so this amendment also removes a live
spec/code disagreement rather than creating one.

## 4. Scope of the change --- what is NOT being amended

- The displayed branch-length density `main.tex:3826` is UNCHANGED.
- `\treehyper`'s other uses (`main.tex:4144-4148`, the tree-scaling move's
  $\mbox{Gamma}(n,\treehyper)$ marginal) are all branch-length uses and are UNCHANGED.
- **The Mode-2 replacement needs no amendment.**  `main.tex:4679` already states that in
  Mode 2 the prior factorises *"instead"* as a tree prior x a clock prior, so a tree-prior
  plugin already supersedes the Mode-1 branch-length prior in the spec.  The fact that
  the CLI currently accepts `--time-tree --bl-prior-rate` together (MEASURED: both tiers
  exit 0, no warning, triple-counting the same quantity) is an IMPLEMENTATION gap.

## 5. Code, tests and docs that must follow

| | |
|---|---|
| `ts/run-analysis.ts`, `rust/src/bin/evolmoves/commands/mcmc.rs` | ERROR when an `ownsTreePrior` term is active and `--bl-prior-rate` is given; ERROR when an `ownsIndel` term is active and `--indel-rate-prior-mean` is given |
| `ts/options-spec.ts` | `--bl-prior-rate` default `0` (off) -> `10` (MrBayes `brlenspr = unconstrained:exp(10.0)`) |
| `rust/tests/golden/cells/mcmc/*` | 7 Mode-1 cells re-baseline |
| `ts/__tests__/native-cli-*.test.ts` | 44 Mode-1 CLI suites re-baseline |
| library gates (`engine-logsub-parity` 215 describes, 16 cargo STAT) | UNAFFECTED --- they build configs directly and the engine sentinel `bl_prior_rate <= 0 => None` keeps them off |
| `CLAUDE.md`, `README.md`, `doc/plans/roadmap.md` | default-change landmark |

⚠ The default flip is the largest re-baseline this project has run.  It is proposed as a
SEPARATE increment from the error clause, which is free (it only refuses a composition
that is measurably wrong today).
