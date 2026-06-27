# The indel-ordering (state-path) service — a core auxiliary layer for order-sensitive targets

**Status:** design / proposal. Prepared 2026-06-26.
**Scope:** factor the indel-ordering auxiliary machinery out of the MixDom design
(`mixdom-phylohmm-target.md` §3.3) into a **reusable core service**, so any
future order-sensitive target likelihood gets it for free. MixDom is the first
client, not the last.

---

## 0. TL;DR

EvolMoves' standard indel target is **order-marginal** — `logGapProb` sums over
indel orderings (`hmm.ts:162`), so it sees only the *homology* of an alignment.
Some target likelihoods are **order-sensitive**: they score a *specific* indel
state path (MixDom; plausibly future context-dependent indel models, profile/HMM
indel emitters, or any model whose per-column process is non-exchangeable across
the gap arrangement). To sample alignments under such a target, the indel
ordering $\psi$ must become an **explicit auxiliary the chain marginalises**
(carry on untouched gap regions, resample on touched ones, joint MH).

That machinery is generic. This proposal makes it a **core service** behind a
one-line capability (`OrderSensitiveTerm` / `isOrderSensitive`), so a client term
declares order-sensitivity + registers its order-sensitive likelihood override
and inherits: the $\psi$ representation, the carry/resample protocol (riding on
the existing `onHistoryProposed(…, realignedRegion)` hook), a dedicated
$\psi$-mixing operator, and the correctness contract. MixDom §3.3 then collapses
to "consume the service."

---

## 1. The problem, generically

For an alignment with homology structure $H$ and indel ordering $\psi$:

- **Order-marginal target** (today's TKF92): likelihood depends only on $H$
  (`logIndel = Σ_branches logPairAlignGapProb`, per-branch homology, ordering
  summed). Moves never need to sample $\psi$.
- **Order-sensitive target**: likelihood depends on $(H,\psi)$. The homology-level
  (order-marginal) target you actually want is $\sum_\psi
  P(\text{MSA}[H,\psi])$, obtained by treating $\psi$ as an auxiliary the MCMC
  marginalises: state $(H,\psi)$, target $\pi(H,\psi)\propto p(H)\,
  P(\text{MSA}[H,\psi])$, marginal over $\psi$ = the homology target.

$\psi$ **decomposes per gap region** (the arrangement of unaligned residues
between two consecutive match columns is independent of the others given the
match columns). This is the structural fact the whole service is built on:
carry/resample is *per region*.

This will recur. Anything that scores a *specific* gap arrangement rather than a
homology summary needs the same auxiliary — so the machinery belongs in the core,
not in MixDom.

---

## 2. The service

### 2.1 Capability (mirrors the F5.5 facet pattern)

Add a facet + type-guard alongside `FactorOverridingTerm` / `MoveWeightingTerm`
(`priors.ts:856–883`):

```ts
interface OrderSensitiveTerm {
  /** This term's likelihood reads the indel ordering ψ, not just the homology. */
  readonly orderSensitive: true;
  /** Optional: a term-guided ψ proposal for a gap region (else the default
   *  stochastic-traceback proposal is used). */
  proposeRegionOrdering?(history: History, region: GapRegion, rng): { psi: RegionOrdering; logQ: Real };
  logRegionOrderingProb?(history: History, region: GapRegion, psi: RegionOrdering): Real;
}
function isOrderSensitive(t: LogTargetTerm): t is LogTargetTerm & OrderSensitiveTerm { … }
```

When the runner sees an `isOrderSensitive` term, it activates the service:
enables the $\psi$-mixing operator (§2.4), routes the order-sensitive likelihood
through the factor-override path, and asserts no order-marginal shortcut is in
play (§2.5).

### 2.2 The central design decision the service encapsulates: how is $\psi$ represented?

**Verify first (blocking):** does EvolMoves' current MSA representation
*distinguish* orderings, or **canonicalise** them? `logGapProb` is order-summed,
which suggests the alignment is treated as a homology structure with the ordering
either canonicalised or marginalised — i.e. $\psi$ may **not** be a freely-varying
part of the current state.

- **If the MSA already carries an arbitrary (non-canonical) arrangement** → $\psi$
  is *implicit* in the MSA. The service is lean: capability + decomposition +
  $\psi$-mixing operator + contract; reject reverts the MSA (hence $\psi$) for
  free; carry on untouched regions is automatic (local moves don't touch them).
- **If the MSA canonicalises the ordering** → $\psi$ is pinned and must be made
  explicit: either de-canonicalise the arrangement, or add a canonical
  `'indel.ordering'` slot (a per-region arrangement, `StringMap`/`RealMap` codec)
  that the order-sensitive likelihood reads and the service carries/resamples.

The service **owns this choice** so clients don't see it. Recommended path:
verify the representation; prefer *implicit* if arrangements are already free,
else an explicit per-region slot. Either way the client interface (§3) is
identical.

### 2.3 Decomposition utility (core)

`gapRegions(history) → GapRegion[]` — split the MSA at match (homology-anchor)
columns into maximal gap regions; for each, expose the set of unaligned
residues/columns and a sampler/enumerator over its arrangements. This is the one
new piece of pure machinery; everything else is protocol around it.

### 2.4 Carry/resample protocol + the $\psi$-mixing operator

Two entry points, both core-provided:

1. **On a core alignment/topology move** — ride the existing hook
   `onHistoryProposed(oldState, proposedHistory, rng, realignedRegion)`
   (`priors.ts:440–452`; the runner already passes `realignedRegion`,
   `mcmc-runner.ts:899`). The service, registered once on behalf of all
   order-sensitive terms: **carries $\psi$ on regions outside `realignedRegion`**
   (involutive identity → no logHR) and **takes the resampled $\psi$ the move's
   traceback already produced inside it**, returning the proposal-density delta as
   `logHR`. (TKF-DP already uses this hook for its column-changing repair —
   precedent: `mcmc-runner.ts:1399`.)
2. **A dedicated `indel.resampleOrdering` operator** (`Operator`, `kind:'mh'`):
   fixed $H$, pick one gap region, resample its arrangement (§2.6), accept by MH
   against the active order-sensitive target. Needed for ergodicity over orderings
   in regions the alignment moves don't happen to touch.

### 2.5 Correctness contract (the service enforces / asserts)

- **Order-sensitive target-ratio is automatic** via the term's
  `likelihoodFactorOverride` — every move's target-ratio recomputes the full
  $P(\text{MSA}[H,\psi])$ (also handles globally-coupled targets like MixDom,
  where untouched regions' contribution shifts with the partition).
- **Per-ordering proposal density.** The augmented-MH alignment moves sample a
  *specific* path by stochastic traceback, so their `q` is already per-ordering;
  the augmented-MH involution is on the auxiliary trajectory and is
  **target-agnostic**, so swapping in an order-sensitive target *should* preserve
  DB. **Verify** that no move (or the MSA representation) bakes in an
  order-marginal canonicalisation that would silently re-marginalise $\psi$;
  if any does, gate it off when `isOrderSensitive` is active.
- **Involutive carry across column-set-changing moves** — "untouched region $g$"
  must map unambiguously $H\!\to\!H'$ so $\psi_g$ carries and carries back
  identically (the same non-involution trap as `ais-partition-reinstantiation.md`
  R.3). The service centralises this check so each client doesn't re-derive it.

### 2.6 Proposal abstraction

`proposeRegionOrdering` / `logRegionOrderingProb`: default = stochastic traceback
over the region (∝ the standard pair-HMM; MH corrects to the term's target);
**MTM** $K$-try over tracebacks (the `reattachMtm` pattern) and **term-guided**
proposals (a term that can sample $\psi$ from its own conditional supplies its
own pair) are drop-in alternatives. The service exposes the hook; the term
optionally overrides it (§2.1). **Only needed where it pays** — mixed I/D
(overlapping-indel) regions; pure-insertion/deletion runs have a forced ordering.

---

## 3. Client interface (what MixDom — or any future term — implements)

```ts
const mixdomTerm = factorOverrideTerm({
  name: 'mixdom',
  overrides: new Map([[ 'substitution-felsenstein', mixdomJointLogL ]]),  // joint, order-sensitive
}) satisfies OrderSensitiveTerm & { orderSensitive: true };
```

That's it: declare `orderSensitive`, register the order-sensitive likelihood (it
reads $(H,\psi)$ from the ordered MSA), optionally supply a guided
`proposeRegionOrdering`. The term gets the $\psi$ representation, the
carry/resample protocol, the mixing operator, and the correctness checks from the
service. **MixDom §3.3 reduces to "consume the service + (optionally) a guided
proposal."**

Other prospective clients: context-dependent / neighbour-dependent indel models;
profile-HMM indel emitters; any phylo-HMM whose column process is
non-exchangeable over the gap arrangement.

---

## 4. Positioning

- **A new F5.5 extension** (next free letter; H was used for the prospective
  envcoords proposer in `nn-mcmc-proposal-plan.md`, so this is **I**). Add to
  `doc/plugin-author-guide.md` once landed.
- **Rides existing infrastructure:** the `onHistoryProposed(realignedRegion)`
  hook (no new hook needed), the facet/type-guard pattern, `Operator.kind:'mh'`,
  and — if $\psi$ is explicit — the `StringMap`/`RealMap` slot codecs.
- **Composability:** order-sensitivity is orthogonal to factor-ownership, so the
  service composes with the existing single-owner factor validation; it is *not*
  itself a factor.

---

## 5. Key verification items (do before building)

1. **$\psi$ representation (§2.2)** — does the MSA distinguish or canonicalise
   orderings? Determines implicit vs explicit; the biggest unknown.
2. **Augmented-MH order-agnosticism (§2.5)** — confirm the existing AlignSubtree /
   PGA / reattach HR stays DB-correct when the likelihood is order-sensitive
   (likely yes — traceback `q` is per-path, involution is target-agnostic — but
   it is the load-bearing correctness claim).
3. **`onHistoryProposed` + MTM `K>1`** is currently *not* DB-validated
   (`mcmc-runner.ts:1864–1867,1905` throws). If the $\psi$ resample wants MTM
   through the hook, that limitation must be lifted first; the dedicated operator
   (§2.4.2) and `K=1` hook path avoid it.

---

## 6. Phased plan

- **P0 — representation spike (≈3 d).** Settle §2.2 (read the MSA/gap code);
  decide implicit vs explicit; build `gapRegions` + a region arrangement
  sampler/enumerator.
- **P1 — the service (≈1.5 wk).** `OrderSensitiveTerm` facet + guard; the
  `indel.resampleOrdering` operator; the `onHistoryProposed` carry/resample
  adapter; the correctness assertions (§2.5). Unit-test on a hand-built
  order-sensitive toy term (e.g. a likelihood that simply rewards a particular
  arrangement) with an exact small-state DB check.
- **P2 — MixDom as first client (folds into its plan).** MixDom declares the
  facet; its §3.3 machinery deletes; SBC with alignment moves on validates the
  service end-to-end.

**To a reusable service + first client: ~2.5–3 person-weeks**, most of which is
the representation decision (P0) and the DB verification (§5.2).

---

## 7. Open questions

1. **Implicit vs explicit $\psi$** (§2.2) — the gating decision.
2. **Is the service a term or a runner capability?** Leaning runner-capability
   activated by the facet (it owns a *core* concern — the alignment representation
   — not term state), with the operator registered by the runner when any
   `isOrderSensitive` term is present.
3. **Globally-coupled vs per-branch targets.** MixDom couples branches via the
   partition, so its acceptance pays a global $O(L^2)$ forward; a *per-branch*
   order-sensitive target could support cheaper local acceptance. The service
   interface should not assume locality, but can expose an optional
   `localLikelihoodDelta` fast path for terms that have one.
4. **Naming.** `indel.ordering` / "state-path auxiliary" / "ordered-alignment" —
   pick one before it sprawls.
