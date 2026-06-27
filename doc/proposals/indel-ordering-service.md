# The indel-ordering (state-path) service — a core auxiliary layer for order-sensitive targets

**Status:** design / proposal. Prepared 2026-06-26; grounded in the repo's
existing gap/traceback machinery (`main.tex` §gapprob / §gaptrace /
§PairwiseTraceback; `hmm.ts`).
**Scope:** factor the indel-ordering auxiliary out of the MixDom design
(`mixdom-phylohmm-target.md` §3.3) into a **reusable core service**, since any
order-sensitive target likelihood needs it. MixDom is the first client.

---

## 0. TL;DR

EvolMoves already has every primitive this needs:

- a **pairwise alignment encodes only homology** $H$ (which residues align); the
  **within-gap ordering** of insertions/deletions is *not* in it;
- the **order-marginal** per-branch indel likelihood is the closed-form 2F1 sum
  over orderings — `\gapprob` / `\pairaligngapprob` (`main.tex` §gapprob;
  `hmm.ts:GapProb`, `logGapProb`, `logPairAlignGapProb`) — and is what today's
  target uses;
- a **specific** ordering's probability is `\pathtransprob` (`hmm.ts:logPathTransProb`);
- a specific ordering is **sampled** from its exact conditional by
  `\gaptraceback` per gap, composed by `\aligntraceback` (`main.tex` §gaptrace,
  §PairwiseTraceback; `hmm.ts:GapTraceback`, `AlignTraceback`), which returns the
  path **and** its density $p=\pathtransprob/\pairaligngapprob$;
- the per-branch path set $\pathset$ (`BranchPaths = Map<BranchKey,
  SmideStatePath>`) is the first-class $\psi$ object; `SamplePaths` /
  `logSampledPathsProb` (`mcmc.ts`) are the augmented-MH path auxiliaries.

So "order-marginal vs order-specific" is exactly `\pairaligngapprob` vs
`\pathtransprob`, and $\psi$ is sampleable with a known density. An
**order-sensitive** target (MixDom; future context-dependent indel models)
scores a *specific* ordering. The service **persists the otherwise-transient
ordering auxiliary**, exposes it to such a target, resamples it via the existing
`GapTraceback`, and handles carry + joint-MH so the chain marginalises the
ordering — recovering the homology-level target. It is mostly wiring around
existing primitives plus one DB derivation (the path stops being integrated out).

---

## 1. Two routes to the homology-level marginal (pick per target)

For an order-sensitive likelihood $\ell(H,\psi)$, the target you want is the
homology marginal $\ell^\star(H)=\sum_\psi \ell(H,\psi)$.

- **(A) Analytic marginalisation.** If $\ell$'s ordering-sum has a closed form —
  a 2F1-analogue of `\gapprob` — compute $\ell^\star$ directly: **no auxiliary,
  no new moves.** This is exactly how the standard target works
  (`\pairaligngapprob` *is* $\sum_\psi$). Prefer it whenever available.
- **(B) Auxiliary sampling.** When no closed form exists — e.g. **MixDom**, whose
  domain partition couples the ordering-sum across columns so it does not
  factor per gap — **persist $\psi$ as state** and let the chain marginalise it:
  state $(H,\psi)$, target $\pi(H,\psi)\propto p(H)\,\ell(H,\psi)$, marginal over
  $\psi$ = $\ell^\star$. This service is the (B) machinery.

(Same marginalise-vs-sample fork as elsewhere in the project; here it is settled
per target by whether the ordering-sum closed-forms.)

---

## 2. The service (route B), on existing primitives

### 2.1 Capability facet

Add `OrderSensitiveTerm` + `isOrderSensitive` guard alongside
`isFactorOverriding` / `isMoveWeighting` … (`priors.ts:856–883`). The term's
likelihood **reads $\psi$** (the persisted path set) and scores the specific
ordering — a `logPathTransProb`-style quantity for a per-branch model, or the
term's own coupled forward (MixDom). Optional: a term-guided
`proposeRegionOrdering` / `logRegionOrderingProb` (else the default
`GapTraceback`).

### 2.2 $\psi$ = the persisted within-gap ordering (no new representation)

$\psi$ is the per-gap insertion/deletion ordering — a `SmideStatePath` segment,
**already** what `GapTraceback` samples and `logPathTransProb` scores. It is
*not* in the `History` (whose pairwise alignments carry homology only), and today
it is sampled **transiently** by the augmented-MH moves (`SamplePaths` /
`AlignTraceback`) and integrated out by the order-marginal target. The service's
job is to **keep it** — persist the path set in a canonical slot
(`'indel.ordering'`, a `BranchKey→SmideStatePath` map; the path codec already
exists) so an order-sensitive term can read it. That is the whole representation
question — settled by `main.tex`, not a thing to "verify."

### 2.3 Resample / carry — `GapTraceback` + the `onHistoryProposed` hook

- **Resample on a changed region.** `GapTraceback` on the affected gaps
  (`main.tex` §gaptrace) — and the move's own `AlignTraceback` already produces
  the new $\psi$ there, returning its density $p$. Per-gap decomposition is
  exactly `AlignTraceback`'s gap-by-gap structure (§PairwiseTraceback).
- **Carry on untouched gaps.** Keep their path-set entries (local moves don't
  touch them; involutive identity → no logHR contribution).
- **Hook.** `onHistoryProposed(oldState, proposedHistory, rng, realignedRegion)`
  (`priors.ts:440`; the runner already passes `realignedRegion`,
  `mcmc-runner.ts:899`) is where the service patches the `'indel.ordering'` slot
  and contributes the path-density `logHR` — the same hook TKF-DP already uses
  for its column-changing repair (`mcmc-runner.ts:1399`).

### 2.4 Dedicated $\psi$-mixing operator

`indel.resampleOrdering` (`Operator`, `kind:'mh'`): fixed $H$, pick one gap,
`GapTraceback` a fresh ordering (proposal density from the traceback), accept by
MH against the order-sensitive target. Default proposal ∝ standard TKF
(`GapTraceback`), MH-corrected; a **term-guided** traceback (∝ the term's own gap
conditional) is the lower-rejection alternative, and a $K$-try **MTM** the other.
Needed for ergodicity over $\psi$ where alignment moves don't reach.
(*This move is a no-op under the order-marginal standard target — which is why it
doesn't exist today.*)

### 2.5 Correctness — a derivation, not a guess

- **Order-specific target-ratio is automatic** via the term's
  `likelihoodFactorOverride` (recomputes $\ell(H,\psi)$, including globally-coupled
  cases like MixDom).
- **The one genuinely new derivation:** the path auxiliary now **persists**
  instead of being integrated out, so the alignment-move DB must be stated on
  $(H,\psi)$ jointly. This is *answerable from the existing spec*, not open-ended:
  it reuses `SamplePaths` / `logSampledPathsProb` and the **matched-reverse
  involution** the AlignSubtree augmented-MH already rests on (`main.tex`
  §samplepaths; CLAUDE.md σ-invariance note). The precise question — "what in the
  current Hastings ratio assumed the path was marginalised, and what does keeping
  it change" — is derivable from there. The involutive carry across column-set
  changes is the same trap as `ais-partition-reinstantiation.md` R.3.

---

## 3. Client interface (MixDom, and the next one)

```ts
const mixdomTerm = factorOverrideTerm({
  name: 'mixdom',
  overrides: new Map([[ 'substitution-felsenstein', mixdomJointOrderedLogL ]]), // reads ψ, scores one ordering
}) satisfies OrderSensitiveTerm & { orderSensitive: true };
```

Declare `orderSensitive`, register a likelihood that reads the persisted ψ and
scores the specific ordering (MixDom's coupled forward), optionally supply a
guided `proposeRegionOrdering`. The term inherits the persisted slot, the
carry/resample protocol, the mixing operator, and the DB derivation. **MixDom
§3.3 reduces to "consume the service."** Other prospective clients: any
context-/neighbour-dependent indel model, or phylo-HMM whose per-column process
is non-exchangeable over the gap arrangement — *unless* its ordering-sum
closed-forms (route A), in which case it skips the service entirely.

---

## 4. Positioning

- **A new F5.5 extension** (next free letter **I**; H is the prospective envcoords
  proposer in `nn-mcmc-proposal-plan.md`). Add to `doc/plugin-author-guide.md`
  when landed.
- **Rides existing infrastructure:** `GapTraceback` / `AlignTraceback` /
  `logPathTransProb` / `logPairAlignGapProb` / `SamplePaths` (the orderings, their
  densities, and the marginal — all in `hmm.ts` / `mcmc.ts`), the
  `onHistoryProposed(realignedRegion)` hook, the facet/type-guard pattern,
  `Operator.kind:'mh'`, and the existing path codec for the new slot.
- **Composability:** order-sensitivity is orthogonal to factor ownership; the
  service composes with single-owner factor validation and is not itself a factor.

---

## 5. Phased plan

- **P0 — persist + expose (≈1 wk).** Add the `'indel.ordering'` slot
  (`BranchKey→SmideStatePath`); have the runner populate it from the move
  tracebacks the augmented-MH already runs; expose it to terms. DB-check on a toy
  order-sensitive term (a likelihood that simply up-weights one arrangement) by
  exact small-state enumeration.
- **P1 — the service (≈1.5 wk).** `OrderSensitiveTerm` facet + guard; the
  `indel.resampleOrdering` operator (wrapping `GapTraceback`); the
  `onHistoryProposed` carry/resample adapter; the persistent-path DB derivation
  grounded in `main.tex` §samplepaths.
- **P2 — MixDom as first client** (folds into its plan): declare the facet, supply
  the coupled ordered forward + (if mixed-I/D acceptance is poor) a guided
  traceback; SBC with alignment moves on.

**To service + first client: ~2.5–3 person-weeks**, the bulk being the
persistent-path DB derivation (§2.5) — which is a *derivation from `main.tex`*,
not a research question.

---

## 6. Known limitations / open questions

1. **`onHistoryProposed` + MTM `K>1` is not DB-validated** (`mcmc-runner.ts:1864`
   throws). MTM ordering proposals through the hook need that lifted first; the
   dedicated operator (§2.4) and the `K=1` hook path avoid it.
2. **Route A vs B per target** — always prefer analytic marginalisation when the
   ordering-sum closed-forms; the service is only for the genuinely-coupled cases.
3. **Naming** — `indel.ordering` / "state-path auxiliary" / "ordered-alignment";
   pick one before it sprawls.
