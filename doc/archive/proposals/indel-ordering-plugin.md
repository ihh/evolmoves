# A reusable indel-ordering plugin for order-sensitive target likelihoods

**Status:** design / proposal. Prepared 2026-06-26 (revised: it is a **plugin
that samples extra state**, not a bespoke "service"). Grounded in `main.tex`
§gapprob / §gaptrace / §PairwiseTraceback and the F5.5 plugin framework.
**Scope:** factor the indel-ordering state-path machinery out of MixDom
(`mixdom-phylohmm-target.md` §3.3) into a **reusable F5.5 plugin**, since any
order-sensitive target needs it. **TKF-DP is the shape precedent** — it samples
its `'column.partition'` extra-state and repairs it on alignment changes via
`onHistoryProposed`; this does the same for indel orderings.

---

## 0. TL;DR

The repo already has every primitive (§1): a pairwise alignment encodes homology
only; the within-gap insertion/deletion ordering $\psi$ is a separate, sampleable
state path; `logPairAlignGapProb` is the order-marginal 2F1 sum (today's target);
`logPathTransProb` scores one ordering; `GapTraceback`/`AlignTraceback` sample
$\psi$ with a known density.

An **order-sensitive** target (MixDom; future context-dependent indel models)
scores a *specific* ordering. To sample alignments under it, $\psi$ must persist
as extra-state the chain marginalises. That is **exactly an F5.5 plugin** — a
stateful term that owns a slot, samples it via an operator, and reacts to core
alignment moves via `onHistoryProposed`. So this is a **reusable plugin**, not a
new core mechanism; the kernel is untouched (§5).

---

## 1. What the repo already has (`main.tex` §gapprob, §gaptrace, §PairwiseTraceback)

- **Order-marginal** per-branch indel likelihood = the closed-form 2F1 sum over
  orderings: `\gapprob` / `\pairaligngapprob` (`hmm.ts:GapProb`, `logGapProb`,
  `logPairAlignGapProb`). Today's target.
- **Order-specific** likelihood of one ordering = `\pathtransprob`
  (`hmm.ts:logPathTransProb`).
- **Sample $\psi\mid H$:** `AlignTraceback` (gap-by-gap `GapTraceback`) returns a
  state path $\sim P(\statepath\mid a)$ and its density
  $p=\pathtransprob/\pairaligngapprob$ (`hmm.ts`).
- **$\psi$ object:** the per-branch path set $\pathset$ (`BranchPaths`);
  `SamplePaths`/`logSampledPathsProb` (`mcmc.ts`) are the augmented-MH path
  auxiliaries the moves already sample and **discard** (the order-marginal target
  integrates them out).

---

## 2. Two routes to the homology-level marginal (pick per target)

For an order-sensitive $\ell(H,\psi)$ the target you want is
$\ell^\star(H)=\sum_\psi \ell(H,\psi)$.

- **(A) Analytic.** If $\ell$'s ordering-sum closed-forms (a 2F1-analogue of
  `\gapprob`), compute $\ell^\star$ directly — no plugin, no extra state. This is
  how the standard target works. **Prefer it whenever available.**
- **(B) Sample.** When it does not — **MixDom**, whose partition couples the
  ordering-sum across columns so it does not factor per gap — persist $\psi$ as
  extra-state and let the chain marginalise it. **This plugin is route B.**

---

## 3. The plugin (route B)

A **stateful `LogTargetTerm` that contributes nothing to the target**
(`logProb: () => 0` — the minimum-viable-term template + state), TKF-DP-shaped:

- **slot** `'indel.ordering'` — `BranchKey → SmideStatePath` (the within-gap
  orderings; the path codec already exists). `sampleInitial` seeds it by
  `AlignTraceback` on the start history.
- **operator** `indel.resampleOrdering` (`kind:'mh'`) — fixed $H$, pick a gap,
  `GapTraceback` a fresh ordering (proposal density returned), MH against the
  active order-sensitive target. Default proposal ∝ standard TKF; a term-guided
  traceback (∝ the term's own gap conditional) or $K$-try MTM are drop-in. Mixes
  $\psi$ where alignment moves don't reach. (A **no-op** under the order-marginal
  standard target — hence it doesn't exist today.)
- **`onHistoryProposed(oldState, proposedHistory, rng, realignedRegion)`** —
  reconciles the slot by **diffing old vs proposed**: carry $\psi_b$ on branches
  whose pairwise alignment is unchanged (involutive, no logHR), **re-sample**
  $\psi_b$ (via `AlignTraceback`/`GapTraceback`) on branches whose alignment
  changed, drop entries for branches that no longer exist; return the path-density
  `logHR`. `realignedRegion` is a *hint* that localises the diff for realignment
  moves; **topology moves need the full tree diff (§3a).** Same hook TKF-DP uses
  for its column-changing repair (`priors.ts:440`; `mcmc-runner.ts:899,1399`).

**Two factorings, both pure-plugin:**

- **(a)** a separate companion plugin the target *depends on* (a light "MixDom
  requires indel-ordering registered" check; cross-plugin slot reads are already
  fine — `extra` is shared).
- **(b)** a **`withIndelOrdering(targetTerm)` construction helper** that mixes the
  slot+operator+hook into any order-sensitive term, mirroring the existing
  `factorOverrideTerm` (R1) helper.

Order-sensitive targets are **mutually exclusive** (they own both likelihood
factors, so only one is ever active) ⇒ exactly one consumer at a time ⇒
**recommend (b), the helper.** The target's likelihood override reads
`extra.get('indel.ordering')` and scores the specific ordering.

```ts
const mixdomTerm = withIndelOrdering(factorOverrideTerm({
  name: 'mixdom',
  overrides: new Map([[ 'substitution-felsenstein', mixdomOrderedForward ]]), // reads ψ from extra
}));
```

### 3a. Topology moves — the branch-set diff (the harder case)

$\psi$ is **branch-keyed**, so a topology move (SPR / NNI / reattach) changes the
key set itself: it destroys branches (the merged degree-2 node, the split edge),
creates branches (graft point + reattached path), and re-keys survivors. The slot
reconciliation is the column-set-change problem one level up — the same
**drop / carry / fresh** bookkeeping TKF-DP already runs through
`onHistoryProposed` on topology moves, but over **branches + per-branch
alignments** instead of columns:

- **carry** $\psi_b$ iff branch $b$ survives **and** its pairwise alignment is
  unchanged — survivor-*with*-realignment is not enough;
- **fresh** $\psi_b$ via `AlignTraceback` on every new branch *and* every
  realigned survivor (the proposed `History` supplies their homology regardless of
  which move produced it);
- **drop** $\psi_b$ for destroyed branches.

The diff is computed from `oldState` + `proposedHistory` (both passed to the
hook), localised by `realignedRegion` where available. The order-sensitive
**target** side just works — the override recomputes its global $O(L^2)$ forward
over the proposed $(\tree, H, \psi)$.

**Two real constraints, neither new to this plugin:**

1. **`onHistoryProposed` + multiple-try reattach (`K>1`) is not DB-validated**
   (`mcmc-runner.ts:1864,1905` *throw*). So — exactly as for TKF-DP — topology
   under the plugin runs through `K=1` reattach / NNI / PG / PGA (which support
   the hook); composing with the **MTM** topology workhorse at `K>1` needs that
   limitation lifted first.
2. **The DB involution now spans a branch-set change** (§4), not just a
   column-set change — branches appear/disappear under the carry. Same
   `ais-partition-reinstantiation.md` R.3 non-involution trap, over branches
   rather than columns. TKF-DP got the column-analogue right under the same hook,
   so it is a derivation-with-a-template, not open research.

---

## 4. Correctness — a derivation, not a guess

- **Order-specific target-ratio is automatic** via the term's
  `likelihoodFactorOverride` (recomputes $\ell(H,\psi)$, including coupled cases
  like MixDom).
- **The one genuinely new derivation:** the path auxiliary now **persists** rather
  than being integrated out, so the alignment-move DB is on $(H,\psi)$ jointly.
  This is *answerable from the spec*, not open-ended: the core move discards the
  ordering it sampled, so the plugin's `onHistoryProposed` **re-samples** $\psi$ on
  the proposed homology (a fresh `GapTraceback`) and contributes its `logHR`;
  whether that composes with the move's existing (path-marginalising) Hastings
  ratio to give joint DB is derivable from `main.tex` §samplepaths + the
  matched-reverse involution the AlignSubtree augmented-MH already rests on
  (CLAUDE.md σ-invariance note) — exactly the way TKF-DP's hook composes with the
  core move. The involutive carry across the changed
  region — column-set for realignment, **branch-set for topology (§3a)** — is the
  same trap as `ais-partition-reinstantiation.md` R.3.

### 4a. The decoupled-realign base subtraction (joint-(H,ψ) DB fix, #237)

The "derivation, not a guess" above had **one subtlety the first implementation
missed**, caught by the end-to-end joint-(H,ψ) DB gate (#237,
`ts/__tests__/_stat_indel_ordering_joint_db.test.ts` /
`ts/experiments/stat-indel-ordering-joint-db.ts`):

Because the term sets `realignDecoupledFactors`, the alignment move scores its
realign **decoupled** — the owned factors (`orderedFactorKey` + `ownedZeroFactors`)
fall back to their **base TKF92 defaults**, and the realign's `logHR_align(base)` is
reversible w.r.t. that base.  So the `onHistoryProposed` correction must add the
order-sensitive $\ell$ as an **excess over the owned-factor base**, not the raw
$\ell$:

$$\tilde\ell(H,\psi)\;=\;\ell(H,\psi)\;-\;\sum_{f\in\text{owned}}\text{base}_f(H),\qquad
\text{logHR}_{\text{hook}}\;=\;\psi\text{-dim-matching}\;+\;[\tilde\ell(H',\psi')-\tilde\ell(H,\psi)].$$

The composed accept then telescopes to the steady state
$\pi(H,\psi)\propto\exp\!\big(\ell(H,\psi)+\sum_{f\notin\text{owned}}\text{base}_f(H)\big)$
— i.e. $\ell$ **replaces** (does not stack on) the base TKF92 of the factors it
owns.  A term that owns BOTH factors (MixDom) therefore targets $\exp(\ell)$ alone,
the intended posterior.

Without the subtraction the correction is $\Delta\ell$, and the chain is DB-clean
but to the **wrong** target — it carries a spurious $\text{base TKF92}(H)$ weight
(for MixDom, double-counts the whole indel factor).  This is exactly the TKF-DP
pattern (its `onHistoryProposed` adds only the coupling *excess* over the decoupled
base); the difference is that TKF-DP's owned base IS part of its target whereas an
order-sensitive $\ell$ replaces it.  Empirically (toy $\ell=$ base TKF92 indel +
$\theta\cdot$#D-before-I): TV(empirical, intended) drops from $0.92$ (no
subtraction) to $0.035$ (with subtraction), while TV to the spurious target moves
the opposite way.  Cold-target ($T=1$) exact; hot-rung tempering deferred (single
MixDom axis).

---

## 5. Why a plugin, not kernel surgery (the option we considered and deferred)

The tighter alternative: make the path auxiliary first-class — `SamplePaths` reads
its paths *from* `'indel.ordering'` at the start of a move, and the sampled paths
are *stashed back* rather than discarded. It is **deep kernel surgery for marginal
gain; deferred.** Three reasons, not just effort:

1. **Blast radius vs. additivity.** The plugin touches only itself + the existing
   `onHistoryProposed` hook. The kernel version touches `SamplePaths` and every
   move that calls it (AlignSubtree, PGA, PG, alignBranch/Node, the
   midpoint/subtree samplers) plus the augmented-MH DB — the *validated* core, for
   a feature with no clients yet. The plugin is additive and reversible
   (unregister → kernel exactly as before); the surgery is one-way.
2. **It taxes the *standard* case for no benefit.** With a persistent path slot,
   an order-*marginal* chain conditions its proposal on the carried path instead
   of fresh-sampling — a different proposal distribution, different mixing, hence
   re-validating the whole SBC/DB suite, for zero gain in the common case. Making
   it conditional ("read the slot only if order-sensitive") smuggles
   order-sensitivity awareness back into the core — the coupling we removed.
3. **Marginal gain.** It only saves the plugin re-tracing $\psi$ on the changed
   gaps — a `GapTraceback` negligible next to the $O(L^2)$ forward the move already
   pays for acceptance; and reusing the move's internal path would just relocate
   the same accounting.

**Trigger to revisit** (so the decision is revisitable, not taken on spec):
profiling shows the `onHistoryProposed` re-sample dominates (unlikely), **or**
order-sensitive targets become the common case rather than a niche.

---

## 6. Positioning & plan

- **A new F5.5 extension** (next free letter **I**; H is the prospective envcoords
  proposer in `nn-mcmc-proposal-plan.md`). Add the `withIndelOrdering` helper +
  the facet to `doc/plugin-author-guide.md` when landed.
- **Rides existing infrastructure:** `GapTraceback`/`AlignTraceback`/
  `logPathTransProb`/`logPairAlignGapProb`/`SamplePaths`, the
  `onHistoryProposed(realignedRegion)` hook, the slot codec, `Operator.kind:'mh'`.
- **Plan.** P0 (~1 wk): the `'indel.ordering'` slot + `sampleInitial` +
  `indel.resampleOrdering` operator + a DB check on a toy order-sensitive term by
  exact small-state enumeration. P1 (~1.5 wk): the `onHistoryProposed`
  carry/resample adapter (realignment *and* topology tree-diff, §3a) + the
  `withIndelOrdering` helper + the persistent-path DB derivation (§4). P2: MixDom as first client (folds into its plan).
- **Known limitation:** `onHistoryProposed` + MTM `K>1` is not DB-validated
  (`mcmc-runner.ts:1864` throws); MTM ordering proposals through the hook need that
  lifted first — the dedicated operator and `K=1` path avoid it.

---

## 7. Open questions

1. **Route A vs B per target** — prefer analytic marginalisation whenever the
   ordering-sum closed-forms; the plugin is only for the coupled cases.
2. **Helper (b) vs companion plugin (a)** — recommend (b); revisit only if two
   order-sensitive targets ever coexist (they can't today — mutual factor
   ownership).
3. **Naming** — `indel.ordering` / "state-path auxiliary"; pick one before it
   sprawls.
