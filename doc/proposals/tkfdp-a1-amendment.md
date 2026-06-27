# Proposed `main.tex \secref{tkfdp}` amendment — A1 (marginal-consistent pair stationary)

**Status:** PROPOSED, awaiting explicit approval before any `doc/tex/main.tex` edit.
Full motivation and proofs: `doc/tex/tkfdp-reversibility-note.tex` (standalone note).

## Why

The cap-2 pair stationary `π_ab ∝ π_a·π_b·exp(−H)` is **marginal-inconsistent**
for `H≠0`: its marginal over one site ≠ the per-class background `π^(c)` used on
indel (partial-presence) branches. The augmented birth–death+substitution
process is therefore **non-reversible**, and the per-pair Felsenstein likelihood
is **root-dependent** on partial-presence coupled pairs (production fixture: the
same pair scores −3.0452 at roots present in both columns but −2.4401/−2.5831 at
gapped-leaf roots; the order-dependent cluster root then gives the *same physical
state* two log-densities ~1.25 nat apart, breaking detailed balance of the
column-changing move).

Reversibility ⟺ marginal-consistency (necessary **and** sufficient; note §2).
A1 imposes it via the per-class-pair **side potentials already defined in the
math paper** (`rem:side-potentials`), turning them from free sampled parameters
into a deterministic Sinkhorn/IPF map of `(π, H)`. This is the minimal change:
it keeps full per-class marginal asymmetry (different-class partners keep
different marginals), preserves the coupling `H` exactly (the scaling cancels in
every odds-ratio), and keeps unrooted (Mode-1) trees well-defined. The
impossibility triangle (note §5) shows the only thing given up — per-*pair*
(partner-context) marginal shift — is unattainable alongside reversibility +
table-independence regardless.

## Change 1 — `eq:tkfdp-pair-stationary`

**Current:**
```latex
\eqm_{ab}^{\classpair} \propto
\eqm_a^{(\siteclass_1)} \cdot \eqm_b^{(\siteclass_2)} \cdot
\exp\bigl( -\pottsmat[a, b] \bigr).
```

**Proposed (add marginal-consistent side potentials):**
```latex
\eqm_{ab}^{\classpair} \;=\; \frac{1}{Z_\classpair}\,
  \eqm_a^{(\siteclass_1)}\,\eqm_b^{(\siteclass_2)}\,
  \exp\!\bigl(-\sidepot^{\classpair}_1(a)-\sidepot^{\classpair}_2(b)-\pottsmat[a,b]\bigr),
```
with `(\sidepot^{\classpair}_1,\sidepot^{\classpair}_2)` the unique (up to the
additive gauge `\sidepot_1\!+\!\kappa,\ \sidepot_2\!-\!\kappa`) potentials for
which the marginals are the per-class backgrounds,
```latex
\sum_b \eqm_{ab}^{\classpair} = \eqm_a^{(\siteclass_1)},
\qquad
\sum_a \eqm_{ab}^{\classpair} = \eqm_b^{(\siteclass_2)} .
```
i.e. `(\sidepot_1,\sidepot_2)` solve the Sinkhorn/IPF scaling of the strictly
positive kernel `\eqm^{(\siteclass_1)}\eqm^{(\siteclass_2)}e^{-\pottsmat}` onto
those marginals (existence + uniqueness by Sinkhorn's theorem). The Potts
coupling `\pottsmat` is unchanged by the scaling — it cancels in every
log-odds-ratio — so it carries correlation only. (At `\pottsmat\equiv0`,
`\sidepot\equiv0` and the form reduces to the independent product.)

## Change 2 — partial-presence paragraph

After the existing sentence "...the present column evolves under its singleton
CTMC ... exactly as a singleton column would.", add:

> A residue inserted into a pair on a branch where its partner is present is
> drawn from the conditional `\eqm_{ab}^{\classpair}(\cdot\mid\text{partner})`
> (the conditional-Boltzmann inserted-residue rule), not the bare per-class
> equilibrium. Together with the marginal-consistency constraint above — which
> makes a partner-absent member evolve under exactly its per-class singleton
> stationary — the cap-2 substitution process is reversible, so the per-pair
> likelihood is independent of the node chosen to root the pruning recursion.

## TS code / tests to update once the amendment lands

- `ts/felsenstein-paired.ts:buildPairRateMatrix` (≈L53–65): build the joint with
  the Sinkhorn side potentials; F81 destination factor → effective
  `π^eff ∝ π·e^{−h}`.
- `ts/felsenstein-paired.ts:pairColumnLogProbPartial` (≈L225): inserted-column
  factor → conditional-Boltzmann when the partner is matched (the lone case
  already uses per-class `π`, which now equals the joint marginal).
- `ts/cluster/cluster-likelihood.ts:buildClusterContext` (L58–60): under A1 the
  result is root-invariant, so the insertion-order-dependent root is no longer a
  *correctness* bug; still worth pinning deterministically for caching hygiene.
- New regression: `pPmarg` identical across all roots for a partial-presence
  pair; then re-run the DP-6a / exact-oracle DB gate (the ~1.25-nat swing should
  vanish).
- Side potentials are a deterministic Sinkhorn readout, not sampled params (no
  prior/operator needed; EvolMoves currently hardcodes `h=0`, so this is purely
  additive). A near-degenerate `H` wants a Sinkhorn convergence guard.

## Sister project

`~/tkf-dp` needs the same correction (its free-sampled-`h` and released LG08
pair-background checkpoint are A3-type = non-reversible). Set aside for now per
IHH; keep an open mind to the latent-field redesign (note §8) rather than only
porting A1.
