# MixDom domain lifecycle — sampling domain birth/death via boundary-token auxiliaries

**Status:** design / proposal. Prepared 2026-07-01.
**Scope:** a relaxation of the MixDom target (`doc/proposals/mixdom-phylohmm-target.md`,
`\secref{mixdom}`) that lets domains be **born and die along the tree** — dropping the
"domains frozen in time" assumption of the vanishing-top-level-indel limit — by sampling
an explicit **domain-boundary auxiliary** (a set of "ghost"/boundary tokens) alongside the
residue alignment.
**Relationship to spec:** design-only. Nothing here edits `doc/tex/main.tex`. Some of this
will eventually want a `body-mixdom.tex` / `\secref{mixdom}` amendment (propose-first, per
the LaTeX rules); this document is the pre-amendment design record and does **not** assume
approval.

This proposal is unusually long on *derivation* because the design space has several
plausible-looking encodings that turn out to be wrong, and the reasons they fail are what
pin down the one that works. §2 records that path deliberately; a reader who trusts it can
skip to §3.

---

## 0. TL;DR

Frozen MixDom marginalises the domain segmentation by an $O(L^2)$ Forward, tractable **only**
in the vanishing-top-level-indel limit: no domain births/deaths, one contiguous partition
shared across the whole tree (`mixdom.ts:8`; `mixdom-phylohmm-target.md` §1, hiccup #6).
Relaxing that limit analytically re-introduces the $O(3^T L)$ per-column presence-vector HMM
it was avoiding.

**The relaxation this proposal makes: sample the domain-presence latent instead of
marginalising it.** Concretely, augment the sequence alphabet with a single **boundary
token** — a symbol that is never observed and only aligns with itself — and place **one
boundary token at the start of every domain**. A boundary token's presence subtree across
the tree **is** its domain's presence subtree; its own indel history is the domain's
birth (top-level insertion) and deaths (top-level deletions); residues nest under it. The
number of domains, their extent, and their lifecycles then become an ordinary alignment
object the existing MSA machinery can carry, and domain birth/death becomes ordinary indel.

The construction is a fourth client of the F5.5 stateful-auxiliary seam (like
`indel.ordering` ψ and `ancestral.sequences`): a new slot `mixdom.boundaries`, dedicated
resample operators, a likelihood override that scores the augmented structure with domain/
fragment **types** still summed out by the phylo-HMM, and an `onHistoryProposed` reconcile.

The one irreducible piece is a **covering constraint** — a residue may be present only
where its boundary token is present (residue presence $\subseteq$ boundary presence), and
boundary presence is connected. Covering is the two-level nesting; it cannot be encoded
into a flat unconstrained TKF92, so the augmented pair HMM is a **constrained** process
(= the MixDom two-letter pair HMM re-notated), and the boundary auxiliary buys reuse of
**data structures and moves**, not an unconstrained rerun of vanilla TKF92.

**Identity golden:** send the top-level indel rates $\to 0$ and every boundary token is a
Match (all domains persist everywhere, no births/deaths) — the augmented structure collapses
and the target reduces exactly to today's frozen $O(L^2)$ MixDom.

---

## 1. Background: what "frozen in time" means, and why relaxing it is hard

MixDom partitions alignment columns into contiguous **domains**, each domain class carrying
its own TKF92 indel process and its own substitution model; the target marginalises the
segmentation by a 1-D $O(L^2)$ Forward (`mixdom.ts`; `\eqref{eq:mixdom-forward}`). This is
tractable **only** in the vanishing-top-level-indel limit: top-level TKF91 indel rates
$\to 0$ at fixed $\kappa_\main$, so *every branch preserves the same ordered domain list*
— one contiguous partition shared across the whole tree, no domain births or deaths
(`mixdom-phylohmm-target.md` §1). That shared, tree-invariant partition is exactly what
"domains are frozen in time" means.

Relaxing it — letting a domain be **born** on one branch and **die** on another — makes the
set of domains vary across the tree. The naive marginal is then the $O(S^N L) = O(3^T L)$
per-column state-vector HMM the $O(L^2)$ Forward was introduced to avoid: the domain-
presence pattern across $T$ taxa is a latent that couples all branches. The `n_top,indel =
1,2` analytic relaxations (`mixdom-phylohmm-target.md` hiccup #6) trade a little of this at
$O(R), O(R^2)$ cost, but the general lifecycle is intractable to marginalise.

**This proposal takes the sampling route instead** — the same Rao-Blackwellise-vs-sample
trade the project already made for the indel-ordering auxiliary ψ (`indel-ordering.ts`):
when a latent has no closed-form marginal, carry it as sampled auxiliary state and let the
chain integrate it by MCMC.

---

## 2. Why boundary tokens — the encodings that fail, and what they teach

The layering we want to preserve is the project's existing one, extended by one level:

1. sample the residue alignment (homology $H$) — business as usual;
2. sample residue SMIDE state paths $\mid H$ — the `indel.ordering` ψ plugin, business as usual;
3. sample the **domain structure** $\mid$ residue paths — **new**.

Step 3 needs an encoding of the domain structure that is (a) in **one-to-one** correspondence
with the extra information a MixDom path carries over the residue paths, (b) consistent across
the tree, and (c) samplable without a global rejection filter. The MixDom two-letter pair
HMM (`body-mixdom.tex`; states $\{\mat\mat,\mat\ins,\mat\del,\ins\ins,\del\del\}$ indexed by
domain/fragment) already *is* such an object, but we wanted a flat encoding that reuses
existing indel/MSA machinery. Several attempts fail instructively:

**Attempt A — free ghost tokens (interleave a boundary symbol, run vanilla TKF92).**
Fails bijectivity both ways: (i) *over-generation* — a free augmented alignment can insert a
ghost (domain born) and then *Match* a residue inside it, i.e. a residue existing at a parent
where its domain does not; (ii) *under-specification* — a ghost floating in an all-gap region,
or no ghost at the sequence start, needs an arbitrary convention, and any convention makes the
map many-to-one or one-to-many.

**Attempt B — a per-column "domain starts here" Bernoulli flag on residues, ghosts only for
empty domains (alphabet $A \to 2A+1$).** The idea: mark non-empty domain starts cheaply on
their first residue, spend a real ghost column only on fully-empty domains. **Fails** for a
sharp reason: *there is no rule that a domain's first observed residue is on the branch the
domain was inserted on.* A domain is born as an empty top-level link; its first residue can
arrive several branches later. So the flag marks a column-order boundary, never the birth,
and the birth-to-first-residue gap is silent structure the flag cannot carry. A domain born
empty and gaining a residue later forces either "two domains where the path has one" or a
"continue-after-ghost" transition — the very thing Attempt A's fix banned. The contradiction
is not patchable: a boundary **cannot be attached to a residue**, because the boundary's
presence subtree (birth → deaths) is not the presence of any single residue.

**What the failures teach.** The surplus a MixDom path carries over the residue paths is
(i) the segmentation, (ii) each domain's presence extent beyond its residues (born-early /
die-late fringe), and (iii) fully-empty domains. Parts (ii)-fringe and (iii) are **silent
structure with no residue to anchor to** — and every attempt to anchor them to residues, or
to sum them away cheaply, breaks. (Marginalising the fully-empty domains is itself the
$O(3^T)$ explosion — unbounded count, unpinned subtree, all orders. A *single* non-empty
domain's presence subtree, by contrast, marginalises by a tame $O(T)$ two-state tree pruning
given its residues; the two sums are not the same, and conflating them is a trap.)

The only object with a **free presence subtree** — able to represent birth, silent nodes and
deaths independent of residues — is a first-class boundary token carried on **every** domain,
not just empty ones. That is Attempt C, and it works.

---

## 3. The design: universal boundary tokens (alphabet $A+1$)

Augment the residue alphabet with **one** boundary token $\bnd$ (never observed; only aligns
with itself; identity "substitution"). Place exactly one $\bnd$ at the **start of every
domain**, empty or not.

- A boundary token's **presence subtree is its domain's presence subtree.** Its own indel
  history is the domain lifecycle: a top-level **insertion** is a domain **birth**, a
  top-level **deletion** is a domain **death**, a top-level **match** is retention.
- **Residues are continues** nested under the boundary token that heads their run. An **empty
  domain** is a boundary token with no continues below it (at a node). A **born-early** domain
  is a boundary token present up at its birth and at silent internal nodes, with residue
  continues present only lower down.
- **Domains are their own MSA columns.** Cross-branch consistency of the domain count and
  extent is ordinary homology reconciliation (`BuildMSA` over boundary-token columns) — your
  requirement that "the hidden markers line up parent-to-child like residues do" is just
  homology of boundary tokens.
- **Adding/removing a domain is adding/removing a boundary column** — the same indel
  dimension-change the alignment moves already perform on residues.

### 3.1 The one irreducible constraint: covering

The augmented structure is legal iff:

> **Covering:** every residue is present only where its boundary token is present
> (residue presence $\subseteq$ boundary presence), and each boundary token's presence is
> **connected** (a valid top-level link).

Covering *is* the two-level nesting. It cannot be pushed out of the state space into a flat,
unconstrained per-column TKF92, because subtree containment between two different column-sets
is not something a memoryless per-column process enforces. Consequences:

- The **augmented pair HMM is constrained** — its transition/emission structure forbids
  covering violations by construction. A constrained HMM enforcing "residues nest under their
  boundary token's presence" is precisely the MixDom two-letter pair HMM (`body-mixdom.tex`)
  re-notated, with the first letter carried by the boundary token instead of by a doubled
  state. The boundary encoding therefore buys reuse of **data structures and moves**, not the
  ability to rerun vanilla TKF92.
- **Structural illegals are transition-structure zeros, not rejections.** "A segment must open
  on a boundary token" and "boundary presence is connected" are boundary conditions baked into
  the augmented process, so illegal configs have probability zero *by construction* — never
  proposed, never filtered. The `mixdom-phylohmm-target.md`-style inefficient "reject at the
  phylo-HMM level" is avoided.

### 3.2 What is sampled vs summed

- **Sampled** (carried in state): the boundary tokens — their homology and their SMIDE
  indel histories (= domain count, extent, birth/death). The residue alignment + ψ are
  sampled as today.
- **Summed** (inside the likelihood): the per-domain/per-fragment **types**, marginalised by
  the phylo-HMM Forward exactly as in frozen MixDom. Once the boundaries are fixed the Forward
  no longer sums the *segmentation*; it sums types per fixed domain, which factorises
  (roughly $O(\#\text{domains}\cdot\ndom)$).

Nothing *structural* is marginalised, so the $O(3^T)$ empty-domain sum never appears — it is
replaced by MCMC over boundary tokens.

---

## 4. Integration: the F5.5 auxiliary seam

This is a fourth client of the stateful-auxiliary composition seam (`indel-ordering.ts`,
`ancestral-target.ts`; `doc/plugin-author-guide.md`), so the wiring is familiar:

| Seam element | This proposal |
|---|---|
| New slot | `mixdom.boundaries` — the boundary-token columns + their SMIDE paths (a `BranchPaths`-shaped object over the augmented alphabet). Codec + `sampleInitial` mirror `INDEL_ORDERING_SLOT` (`indel-ordering.ts:51`). |
| Likelihood override | The MixDom term (`\secref{mixdom}`) reads the slot and scores the **augmented** structure with types summed. Owns **both** `substitution-felsenstein` and `indel-pairhmm` factors (the MixDom pattern; `factorOverrideTerm`), single `'mixdom'` tempering axis (non-separable, per `mixdom-phylohmm-target.md` §3.2). |
| Resample operators | The domain-structure moves of §5. |
| `onHistoryProposed` reconcile | When a residue move changes columns, reconcile covering (assign a new residue column to a domain; repair connectivity), with an rjMCMC dimension-matching density — the same hook `withIndelOrdering`/`withAncestralSeqs` already ride (`ancestral-target.ts:24`). |

The seam's DB contract (independence-sampler flux symmetry for the Gibbs ops; telescoping of
the reconcile density) transfers unchanged; what is new is the specific operators and the
covering-aware proposals.

---

## 5. The moves

Four dedicated operators plus one joint operator. Two architectural choices for transdimensional
correctness are noted after the list.

1. **Presence-resample** (change one domain's birth/death; count fixed). Given residues fixed,
   redraw a boundary token's presence subtree **constrained to cover its residues**: an $O(T)$
   two-state (present/absent) tree pruning — residue-bearing nodes forced present, the rest
   free-but-connected — drawn from the exact conditional. A **Gibbs** op (always-accept,
   `Operator.kind: 'gibbs'`). This is where born-early / die-late timing is sampled.

2. **Split / merge** (change the count by repartitioning residues). Split inserts a boundary
   mid-domain, dividing its residues into two domains, each drawing a covering presence
   subtree; merge removes a boundary, fusing two adjacent domains. Transdimensional → Hastings
   ratio. **Caveat:** merge is legal only when the two presence subtrees have a **connected
   union** (a domain's presence must be connected); the move's support is constrained
   accordingly.

3. **Empty-domain birth/death** (change the count with no residues). Insert/delete a boundary
   token present on an internal subtree with no continues below it. Pure top-level TKF91 indel;
   no covering to check. This is the operator that mixes the domain **count** in residue-quiet
   regions — without it a silent fringe over a quiet region is never revisited.

4. **Slide** (re-segment; count fixed). Move a boundary in column space, reassigning a run of
   columns between adjacent domains.

5. **Joint boundary + realign** (mixing). Reposition a boundary token *relative to* residues,
   co-proposing the residue realign across the moved boundary. Needed because moving a residue
   across a domain edge otherwise requires an uncoordinated boundary-move + realign that
   separately do not improve the target — a mixing valley (the edge coupling first noted when
   we considered realigning an edge branch). Structurally the same reason `AlignSubtree`
   co-proposes paths and midpoints rather than nudging one residue at a time.

**Transdimensional correctness — inherit or derive:**

- *Ride the augmented pair HMM.* If boundary tokens are emitted by the **top-level indel
  states** of the constrained MixDom pair HMM, the existing path-sampling moves (`alignBranch`,
  `AlignSubtree`, `SampleMidpoint`) add and remove them during stochastic traceback, and the
  **existing path-density Hastings ratio dimension-matches them for free**, exactly as it
  already does for residue indels. Cost: the per-branch forward is the type-summed phylo-HMM,
  not a linear SMIDE, and each alignment move becomes a larger joint resample.
- *Standalone conditional operators.* Ops 1–4 each carry their own (mostly simple) RJ ratio,
  matching the "boundaries $\mid$ residues" layering, with tunable weights.

Expected practical answer: **both** — ride the pair HMM for the joint moves (covering + RJ for
free), plus lightweight standalone ops (2 and 3 especially) to mix the count cheaply.

**Silent domains and the triad.** A born-and-died silent domain is a boundary token
**inserted then deleted with no residues** — the ordinary insert-then-delete **null state**
(`tkf.ts:1753`, `TriadElim`/`TriadRestoreNullState`), one level up. So `SampleMidpoint`-site
moves that create a shared internal node handle silent domains by the *existing* triad null-
state machinery applied to boundary tokens; no bespoke "MixDom triad HMM" is needed — it is
the ordinary triad carrying an extra token class.

---

## 6. Correctness anchors

- **Identity golden (collapse to frozen).** Send the top-level indel rates $\to 0$: every
  boundary token becomes a Match (all domains persist everywhere, no births/deaths), the
  augmented structure has a fixed shared segmentation, and the target reduces **exactly** to
  today's frozen $O(L^2)$ MixDom Forward. This is a machine-precision regression (as with the
  ψ and ancestral identity goldens), not a stochastic TV gate.
- **Per-operator DB.** Presence-resample is exact-conditional Gibbs (always-accept). Split/
  merge, empty-domain birth/death, slide, and the joint move are MH with the seam's flux-
  symmetry / telescoping contract; validate each on a small fixture by exact enumeration
  (the `indel-ordering.test.ts` pattern) before any stat gate.
- **Covering invariant.** A cheap structural check (residue presence $\subseteq$ boundary
  presence; boundary presence connected) asserted after every move — a `LogTargetTerm.
  isValidHistory?` (F5.5 Extension G) hook, so an illegal state is a loud throw, not a silent
  mis-score.

---

## 7. Open questions (genuinely not settled)

1. **Efficiency of covering-preserving proposals.** Split/merge must draw two covering subtrees;
   presence-resample must draw from the type-summed conditional. Whether these stay near the
   $O(T)$-pruning ideal once fragment types are folded in is unproven and is the main
   algorithmic risk. (Correctness is not in doubt; tractability is.)
2. **The edge coupling / mixing.** How much the joint move (op 5) is needed vs. the independent
   ops, and whether the chain mixes across domain-boundary repartitions at realistic $L$.
3. **Empty domains at leaves.** Should a boundary token be allowed present at a leaf (an empty
   domain at an observed sequence)? Forbidding it (ghosts absent at all leaves ⇒ pure internal
   null states) is cleaner and more identifiable; allowing it is more general but leaves the
   leaf-level count unconstrained by data. Decide before fixing the observation model.
4. **Identifiability.** Born-then-silent vs. never-born is weakly distinguished from residues
   alone; the payoff needs the per-domain models to be informative enough to separate a
   present-but-silent domain from an absent one. (Adjacent prior art: the
   `multifamily-sharedtree.ts` family gain/loss machinery.)
5. **Ride-the-pair-HMM feasibility.** Whether a type-summed phylo-HMM forward admits an
   efficient per-branch forward-filter / backward-sample that emits boundary tokens through its
   top-level indel states — the prerequisite for inheriting RJ dimension-matching for free.
6. **Spec.** If this is pursued, which parts need a `body-mixdom.tex` / `\secref{mixdom}`
   amendment (the covering constraint, the boundary-token formalisation, the operators), to be
   proposed and approved **before** any implementing TypeScript, per the LaTeX rules.

---

## 8. Relationship to existing code (reuse vs new)

| Need | Status |
|---|---|
| Stateful-auxiliary slot + codec + reconcile hook | **EXISTS** — F5.5 seam (`indel-ordering.ts`, `ancestral-target.ts`, `priors.ts`) |
| MSA reconciliation of boundary-token columns across the tree | **EXISTS** — `BuildMSA` (`history.ts`) treats them as columns |
| Insert/delete-column (transdimensional) alignment machinery | **EXISTS** — the alignment moves already dimension-change over indel columns |
| Silent-domain null-state elim/restore | **EXISTS** — `TriadElim` / `TriadRestoreNullState` (`tkf.ts`), applied to boundary tokens |
| Phylo-HMM type marginalisation (fixed boundaries) | **EXISTS (adapt)** — the MixDom Forward (`mixdom.ts`) with segmentation fixed by boundaries rather than summed |
| Dual-factor ownership + `'mixdom'` tempering axis | **EXISTS** — `factorOverrideTerm`, Extension A |
| **Constrained augmented ($A+1$) pair HMM enforcing covering** | **NEW** — the MixDom two-letter pair HMM re-notated with a boundary-token class |
| **The five operators (§5)** | **NEW** — presence-resample (Gibbs pruning), split/merge, empty-domain birth/death, slide, joint |
| **Covering `isValidHistory` invariant** | **NEW (small)** — F5.5 Extension G |

---

## 9. Phasing (indicative, not committed)

- **P0 — the constrained augmented pair HMM + identity golden.** Define the $A+1$ boundary-token
  process and its covering constraint; verify the collapse-to-frozen golden against `mixdom.ts`
  at top-level rates $\to 0$. Pure function of (augmented structure, params); zero runner risk.
- **P1 — the slot + presence-resample (Gibbs) only.** Fixed count, fixed segmentation; sample
  only birth/death timing of existing domains. Gate: DB on the $O(T)$ pruning by exact
  enumeration on a small tree.
- **P2 — count-changing ops.** Split/merge + empty-domain birth/death + slide, with either
  standalone RJ or ride-the-pair-HMM. Gate: per-op DB; SBC on MixDom-lifecycle-simulated data.
- **P3 — joint move + mixing study + (if pursued) the LaTeX amendment.**

Fixed-count lifecycle (P0–P1) is the small, safe first increment; the count-changing ops (P2)
are the real engineering, exactly as the ordering auxiliary was the real cost for the frozen
MixDom target.
