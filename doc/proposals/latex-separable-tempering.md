# Proposal: separable sub/indel tempering in §"Tempered MCMC and replica exchange"

## Motivation

The model-wide tempering scheme adopted in commit `f6c0160` raises every
per-step probability in the model to the power $1/T_c$.  Empirical
diagnostics from a 4-leaf DNA replica-MC³ run with ladder $T=[1,2,4,8]$
on $\lambda{=}0.49, \mu{=}0.5, r{=}0.5$ (extreme indel rates) revealed
a catastrophic failure mode:

- T=1 chain: total ancestor length 270, max 55. Normal.
- T=2 chain: total 270, max 58. Normal.
- T=4 chain: total ~4,000, max ~1,500. **~25x cold.**
- T=8 chain: total ~28,000, max ~13,000. **~200x cold.**

The hot chains produce ancestral sequences that are 200x longer than
leaves, which inflates Pair-HMM DP cost (O(L_anc x L_desc)) by roughly
70,000x per move and crashes swap acceptance to 0/20 between
(T=2, T=4) and (T=4, T=8) pairs.  The hot chains burn CPU on
pathologically inflated alignments while contributing nothing to
cold-chain mixing.

This is intrinsic to the "tempered indel HMM" component of model-wide
tempering: the joint pair HMM transitions $t_{\textrm{IM}}, t_{\textrm{MI}},
t_{\textrm{MD}}$ all rise toward $t_{\textrm{MM}}$ under power scaling, so the
expected geometric tail of insertions and deletions grows
super-exponentially in $T_c$.  At $T_c = 8$ with our parameters the
process is no longer a sensible indel model -- it spends almost all of
its time in I/D states.

The TKF92 likelihood factorises conditionally on the alignment:
\[
  \log \targetdistribution(\history)
  = \log P(\textrm{tree}, \textrm{branches})
  + \log P(\textrm{align} \mid \textrm{tree}, \textrm{branches}, \insrate, \delrate, \fragext)
  + \log P(\textrm{sequences} \mid \textrm{align}, \textrm{tree}, \textrm{branches}, \submat)
\]
The second and third terms are independent (given the alignment), so
they can be tempered with separate temperatures $T_{\textrm{indel}}$ and
$T_{\textrm{sub}}$ without breaking any detailed-balance machinery.
Setting $T_{\textrm{indel}} = 1$ on every chain eliminates the sequence-length
inflation; ramping $T_{\textrm{sub}}$ alone still gives the desired
substitution-mode-bridging.

## Where to edit

Replace the existing §"Tempered MCMC and replica exchange"
(currently at `\seclabel{tempering}`, in §3.10 after §"Branch-sliding
move" and before §"Full MCMC kernel") with the rewritten version below.

## Proposed new content

The structure is unchanged at the section/paragraph level; the changes
are:

1. Introduce two temperatures $T_{\textrm{sub}}^c, T_{\textrm{indel}}^c$
   per chain.
2. Reword the per-component bullets to associate each with its
   temperature.
3. Update the M-H and swap-criterion display equations.
4. Note that the special case $T_{\textrm{sub}} = T_{\textrm{indel}}$ recovers the
   former "model-wide" form.
5. Note in "Recommended ladders" that holding $T_{\textrm{indel}} = 1$ on
   every chain is the natural choice when alignment-length inflation
   is a concern.

```latex
\subsubsection{Tempered MCMC and replica exchange}
\seclabel{tempering}

[See main.tex for the final wording.]
```

## TypeScript that this would canonicalise

`TKF92Params.temperature` (single field) is replaced by two optional
fields:

- `temperatureSub?: number` -- exponent applied to substitution-side
  probabilities ($\submat$, $\columnprofile$, joint pair HMM
  emissions, Felsenstein column likelihoods).  Default 1.
- `temperatureIndel?: number` -- exponent applied to indel-side
  probabilities (joint pair HMM transitions, triad HMM transitions,
  marginal-length distribution).  Default 1.

The replica-MC³ runner's per-chain config sets both per rung; the
two-component swap criterion is applied at swap-block boundaries.

The legacy `temperature` field is retained as a convenience meaning
"set both to this" (backward compatibility).

## Implementation notes

The current MCMC kernel never proposes substitutions directly (they
are integrated out by Felsenstein), so $T_{\textrm{sub}}$ affects only
target evaluation, not proposal sampling.  $T_{\textrm{indel}}$ affects
both the proposal kernels (joint pair HMM, triad HMM are tempered)
and the target's indel-likelihood factor.

The prior $P(\textrm{tree}, \textrm{branches})$ does not enter
either tempering and remains at $T=1$.

## Citations

No new citations needed; the construction is a straightforward
two-temperature extension of the Geyer 1991 MC³ criterion already cited
in the section.
