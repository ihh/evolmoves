# Proposal: add a §"Tempered MCMC and replica exchange" subsection to main.tex

## Motivation

The TypeScript implementation carries a model-wide temperature parameter
`params.temperature` (see `ts/tkf.ts:TKF92Params`, applied in `tkf.ts:270-275`
for the TKF92 joint pair HMM transition matrix, `tkf.ts:761-771` for the
triad, `mcmc.ts:1170-1176` for Felsenstein column likelihoods, and
`tkf92RootLengthLogProb` for the marginal-length term).  In addition,
`ts/replica-mcmc.ts` implements a parallel-tempering / replica-exchange
("MC³") wrapper that runs `N` chains at temperatures
`T_1=1 < T_2 < ... < T_N`, swaps adjacent chains every `swapInterval`
iterations under the standard MC³ acceptance criterion, and reports the
`T_1=1` (cold) chain's trace.

None of this is currently described in `doc/tex/main.tex`.  An
implementer reading only the spec would have no way to know tempering or
replica exchange exist, much less how to do them correctly.

This proposal adds a new subsection §"Tempered MCMC and replica
exchange" under §3.10 ("MCMC kernel for undirected trees"), defining
model-wide tempering and the parallel-tempering swap criterion at the
algorithm level.  Per the project's standing rule "LaTeX is reference
not implementation", the proposed text references no source files,
fixture names, or implementation paths.

## Where to insert

After §"Branch-sliding move" (currently near line 3222) and before
§"Full MCMC kernel" (line 3238).

## Proposed new content

Quoted in full so it can be transcribed verbatim if approved.

````latex
\subsection{Tempered MCMC and replica exchange}
\seclabel{tempering}

The target distribution \targetdistribution{} concentrates probability
mass on histories that are mutually consistent across all branches:
across-branch alignments must compose, branch lengths must be
plausible under the GGI prior on indel rates, and substitution paths
must be Felsenstein-likely.  At long branch lengths and large numbers
of leaves the modes are deep and well-separated, and single-chain
MCMC can fail to bridge between them.

We address this by running a parallel-tempering / replica-exchange
ladder of $N$ chains at temperatures $T_1 < T_2 < \dots < T_N$ with
$T_1 = 1$.  Each chain targets a tempered copy of
\targetdistribution{} obtained by raising every per-step probability
in the model to the power $1/T_c$:

\begin{itemize}
\item Each entry of the joint pair HMM transition matrix
  $\jointpairmatrix(\branchlen)$ is replaced by its $1/T_c$ power.
\item Each entry of the substitution matrix $\submat$ is replaced by
  its $1/T_c$ power (equivalently, every column profile in
  \columnprofile{} is taken to that power).
\item Each marginal-length contribution
  $\rootlengthprob(\seqlen{n} \mid \branchlen, \insrate, \delrate,
  \fragext)$ is raised to the $1/T_c$ power.
\end{itemize}

We call this \emph{model-wide tempering}: every term that contributes
to \targetdistribution{} is tempered consistently, so the resulting
chain still targets a coherent probability distribution
$\targetdistribution_{T_c}(\history) \propto \targetdistribution(\history)^{1/T_c}$
on the same state space.  Hot chains ($T_c > 1$) explore more freely
because the modes are flatter; the cold chain ($T_1 = 1$) is the
target chain and its trace is "the answer".

\paragraph{Tempered proposals.}  The same temperature $1/T_c$ applies
to the per-step probabilities of the \emph{proposal} kernels as well
as the target — specifically the joint pair HMM transition matrix
used by \samplepaths{} and \alignnodes{}, and the triad HMM used by
\samplemidpoint{}.  This is the natural choice because those HMMs
are derived from $\jointpairmatrix(\branchlen)$ and inherit the
$1/T_c$ scaling automatically: the proposal distribution
\proposal{} on chain $c$ is the tempered target's natural Pair-HMM
forward sampler, not the cold proposal applied to a tempered target.
The Metropolis-Hastings acceptance ratio on chain $c$ is therefore
computed with the tempered proposal density on both numerator and
denominator,
\[
  \log \alpha
  = \log \targetdistribution_{T_c}(\history')
  - \log \targetdistribution_{T_c}(\history)
  + \log \proposal_{T_c}(\history \mid \history')
  - \log \proposal_{T_c}(\history' \mid \history),
\]
and each chain remains detailed-balanced for its own tempered target
$\targetdistribution_{T_c}$.  Hot chains therefore propose
substantially more-diverse alignments and topologies — the flatter
tempered transition matrix has higher I, D, and short-fragment
escape probabilities — which is exactly the mechanism by which hot
chains bridge modes that the cold chain cannot.

\paragraph{Swap proposals.}  Every \texttt{swapInterval} iterations
we attempt all adjacent swaps $(c, c{+}1)$ for $c = 1, \dots, N{-}1$.
Each swap exchanges the current states of chains $c$ and $c{+}1$ and
is accepted with log-probability

\begin{equation*}
  \log \alpha_{\text{swap}}
  = \left( \frac{1}{T_c} - \frac{1}{T_{c+1}} \right)
    \bigl( \log\targetdistribution(\history_{c+1}) - \log\targetdistribution(\history_c) \bigr),
\end{equation*}

where \targetdistribution{} is the \emph{untempered} ($T=1$) target
log-probability.  This is the standard MC³ criterion (Geyer 1991): the
swap proposal is symmetric, so the acceptance ratio reduces to the
cross-product of inverse temperatures and untempered targets.  Detailed
balance for the cold chain is preserved because (i) the swap step is
detailed-balanced for the joint distribution $\prod_c
\targetdistribution_{T_c}$, and (ii) marginalising over hot chains
recovers $\targetdistribution_{T_1} = \targetdistribution$.

\paragraph{Recommended ladders.}  Geometric ladders
$T_c = T_1 \cdot \rho^{c-1}$ with $\rho \in [2, 4]$ are a common
default.  The cost is linear in $N$; with $N = 4$ rungs and $\rho = 2$
each iteration costs $4\times$ a single-chain iteration, in exchange
for an exponentially better mixing rate across deep modes.  The
\texttt{swapInterval} should ideally divide both the
\texttt{thinning} and any other observation interval to avoid trace
records landing at block boundaries.
````

## TypeScript that this would canonicalise

The text above is the spec; the corresponding code is the existing
implementation in `ts/tkf.ts` (per-step temperature) and
`ts/replica-mcmc.ts` (ladder + swap rule).  No code changes are
implied by adopting this LaTeX amendment — it is a documentation-only
change.

## Citations

The MC³ swap acceptance criterion is Geyer (1991): "Markov chain
Monte Carlo maximum likelihood".  The bibtex key already exists in
the project if a citation is desired; add `\cite{Geyer1991}` after
"This is the standard MC³ criterion (Geyer 1991)" or remove the
in-line citation if not appropriate.
