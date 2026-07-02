# Proposal — Pluggable attachment-candidate policy (F5.5 **Extension I**)

**Status:** PROPOSAL — awaiting approval before any `doc/tex/` edit or implementation
(spec-first). **Date:** 2026-07-01. **Revised** after reviewing the existing NN-MCMC docs.
**Relates to:** task #24 F3.3 (monophyly = first consumer); `nn-mcmc-proposal-{design,plan}.md`
(the neural regraft proposal = second consumer, whose P1 wire-in this surface unblocks).

> **Revision note.** A first draft proposed a general async *term-supplied* `Proposal`
> returning `{proposed, logQForward, logQReverse}`. Reviewing `nn-mcmc-proposal-plan.md`
> showed that is the **wrong shape**: the neural proposal integrates as a **candidate-logit
> residual inside `reattachMTM`** (the kernel keeps the DB-exact reverse density), trains
> **offline then freezes**, and needs exactly the seam monophyly needs — a pluggable
> **attachment-candidate policy**. This revision re-scopes Extension I to that seam. The
> general term-Proposal is neither needed by either concrete consumer nor on the roadmap, so
> it is dropped from v1 (noted as a hypothetical superset in §7).

---

## 0. The one insight

Both concrete consumers on the roadmap — the **monophyly-preserving regraft** (F3.3) and the
**neural regraft** (`nn-mcmc-proposal-plan.md`) — need the *same* framework change, and it is
small: make the **attachment-candidate policy of `reattachMTM` pluggable**, while the kernel
retains ownership of the DB-exact forward/reverse partition functions and the Hastings ratio.

- **Monophyly** injects a candidate **filter** (drop regraft edges that break a required clade).
- **The neural proposal** injects a candidate **scorer** (`logitᵢ = scoreEdgeᵢ + f_θ`,
  zero-init ⇒ starts identical to today's likelihood-weighted policy).
- **Likelihood-weighting** is already such a policy (`likelihoodWeightedAttachmentProposal`);
  this just makes the injection first-class instead of a closed built-in union.

"MH owns correctness; the injected policy only affects mixing" — the firewall the NN plan
relies on and this project already lives by (the existing β·logSub attachment weights are
exactly a non-learned instance).

## 1. Reconciliation with the existing NN-MCMC plan

`nn-mcmc-proposal-plan.md` is a detailed, codebase-reconciled, phased plan (P0–P3, ~7–9
person-weeks to a measured ESS/second go/no-go). Extension I is **only the framework seam its
P1 wire-in plugs into** — it does *not* re-plan the net, the Mamba encoder (`selectssm`), the
offline REINFORCE loop, the reward, or the features; those are that plan's scope. Concretely:

| NN-plan element | Owned by | Extension I's role |
|---|---|---|
| DB-exact MTM reverse density (`logZF`/`logZR`/`selectionLogQ`) | already exists in `reattachMTM` | **unchanged** — kernel keeps it |
| Regraft anchor `sᵢ^subst` (`scoreEdge`, β·logSub) | already exists | the base the injected scorer residual sits on |
| Learned residual `f_θ`, Mamba encoder, offline REINFORCE, reward, features | `nn-mcmc-proposal-plan.md` P0–P2 | **out of scope here** |
| **A way to inject a custom candidate policy into `reattachMTM`** | **nothing today** (`opts.attach` is a closed union) | **← this proposal** |
| Trajectory logging for offline training | partial (`--diagnostics-json`) | a small logging hook (§4) |
| Online adaptation during sampling | NN-plan **P3, deferred** | **not** in v1 (so: no diminishing-adaptation machinery now) |

So Extension I is the **P0/P1 framework prerequisite**, shared with F3.3. The net, its
training, and the ESS/second bet remain the NN plan's job.

## 2. The gap (from the `proposal-extension-surface-audit`)

`reattachMTM` (the unified Mode-1 + Mode-2 regraft kernel) is fully polymorphic over an
**already-exported `AttachmentProposal` interface** (`sample` + `logHRContribution`, both
already allowed to be `async` — so a WASM `net.forward` fits). It has four implementations
(uniform / nn / distance-weighted / likelihood-weighted). But **a caller cannot hand it a
custom one**: `opts.attach` is the closed union `'uniform' | 'nn' | DistanceWeightConfig |
LikelihoodWeightConfig`, mapped to a concrete `AttachmentProposal` *inside* the kernel; and the
Mode-2 candidate filter is an inline `.filter` on `timeValidEdges`. That single closed seam is
the whole gap. The candidate enumerators (`enumerateAttachmentCandidates`, `timeValidEdges`)
apply identically to the forward and reverse sets, so any restriction/reweighting done through
them is **DB-correct by construction**.

## 3. Proposed API (`ts/mcmc-runner.ts` + `ts/priors.ts`)

Two additive changes; both reuse the existing exported `AttachmentProposal` machinery.

**(a) Open the candidate policy — `ReattachOpts`:**

```ts
export interface ReattachOpts {
  // ...existing fields...
  /** Restrict the regraft candidate support (applied IDENTICALLY to forward + reverse sets,
   *  so DB is preserved automatically — the support-restriction lemma). Monophyly's hook. */
  candidateFilter?: (cand: OrientedCandidate, ctx: AttachCtx) => boolean;
  /** Add a log-weight residual to each candidate's selection logit (kernel still computes
   *  logZF/logZR/selectionLogQ over the reweighted set). The neural residual f_θ's hook;
   *  zero residual ⇒ bit-identical to the chosen base policy. May be async (WASM net). */
  candidateScorer?: (cands: OrientedCandidate[], ctx: AttachCtx)
      => Real[] | Promise<Real[]>;
  // (equivalently: allow `attach?: ... | AttachmentProposal` — the interface is exported;
  //  the filter+scorer pair is preferred because it COMPOSES with all four base densities.)
}
```

The filter is applied in the two enumeration sites (Mode-1 `enumerateAttachmentCandidates`
output; Mode-2 the `timeValidEdges` `.filter`); the scorer adds to the selection logits before
`pickProportionalLog`/`selectionLogQ` — which already compute the forward/reverse selection
densities, so the reverse residual is scored symmetrically and the Hastings term stays exact.

**(b) Terms declare these via a small hook — `LogTargetTerm`:**

```ts
/** F5.5 Extension I: a term may contribute a regraft candidate policy (filter and/or scorer),
 *  threaded into reattachMTM by the runner (like clockHyper / realignDecoupledFactors are).
 *  The kernel owns the DB-exact Hastings; the policy only shapes/restricts the candidate set. */
attachmentPolicy?: {
  candidateFilter?: (cand: OrientedCandidate, ctx: AttachCtx) => boolean;    // monophyly
  candidateScorer?: (cands: OrientedCandidate[], ctx: AttachCtx) => Real[] | Promise<Real[]>; // f_θ
};
```

At most one term may own each of `{filter, scorer}` per chain (a start-of-run validator, like
`validateLikelihoodOverrideOwnership`). Absent on every term ⇒ **bit-identical** to today.

**(c) Trajectory logging (for the offline REINFORCE loop, `nn-mcmc-proposal-plan.md` P0b):** an
optional runner callback `onProposalRecord?(rec)` emitting `(candidate features supplied to the
scorer, chosen index, per-sibling windowed reward)` — the reward computed from the existing
`diagnostics.ts` metrics. This is logging only; it never enters acceptance.

## 4. Proposed LaTeX amendment (`doc/tex/main.tex`)

Two correctness contracts (the API is plugin-guide material). Suggested anchor: after the
regraft/attachment move derivation. New macros via a local `\providecommand` block.

```latex
\subsection{Pluggable attachment policies: two correctness contracts}
\seclabel{pluggableattach}

\providecommand{\attachcand}{\mathcal{C}}
\providecommand{\candweight}{w}
\providecommand{\feasible}{\mathrm{feas}}

The subtree-prune-regraft kernel (\secref{timevalidspr}) selects an attachment edge $c$ from a
candidate set $\attachcand(\history)$ by a multiple-try weight $\candweight(c\mid\history)$, and
computes an exact Hastings ratio from the forward and reverse selection partition functions
$Z_F=\sum_{c\in\attachcand(\history)}\candweight(c\mid\history)$ and $Z_R$ at the proposed
$\history'$.  A plugin may supply the weights $\candweight$ (e.g.\ a data-informed or learned
score) and/or restrict the candidate set; two contracts keep this exact.

\paragraph{Injected weights affect mixing, not correctness.}
For {\em any} strictly positive weights $\candweight(\cdot\mid\history)$ --- including the
output of a learned network --- the multiple-try acceptance
$A=\min(1,\,W\!/\widetilde W)$ with $W=\targetdistribution_{\rm aug}/\proposal$ and the
reverse reference weight $\widetilde W$ (\cite{LiuLiangWong2000}) leaves $\targetdistribution$
invariant, because the selection densities enter $A$ only through the exactly-computed ratio
$Z_R/Z_F$ and the per-try importance weights.  The weights are therefore an efficiency knob:
a mis-specified or untrained scorer costs mixing rate, never the stationary distribution
(the existing likelihood-weighted attachment, $\candweight\propto e^{\beta\,\ell^{\rm subst}}$,
is the non-learned instance).

\paragraph{Support restriction preserves detailed balance.}
Restricting the candidate set to a feasible subset
$\attachcand_{\feasible}(\history)=\{c\in\attachcand(\history):\feasible(\history_c)\}$ and
renormalising the weights over it leaves $A$ a valid Metropolis--Hastings update {\em on the
feasible set} $\{\history:\feasible(\history)\}$, {\em provided the same predicate restricts the
reverse set} $\attachcand_{\feasible}(\history')$.  No normalising constant of the constrained
target is needed: $Z_F,Z_R$ recompute over the restricted supports, which the kernel enumerates
by the {\em same} filter forward and reverse.  This realises the monophyly constraint of
\secref{nodecalibration} ``at proposal construction'' --- the same support-filtering already
used for time-validity (\secref{timevalidspr}), with $\feasible$ additionally requiring each
constrained taxon set to remain a clade.
```

## 5. New `refs.bib` entries

`LiuLiangWong2000` is already cited by the MTM sections. No new entries are required for the v1
LaTeX (the adaptive-MCMC citations — Roberts–Rosenthal 2007, Andrieu–Thoms 2008, Gabrié 2022 —
belong with **online** adaptation, which is deferred to the NN plan's P3; add them then).

## 6. First consumers

- **Monophyly (F3.3).** A `monophylyConstraintTerm` supplies `attachmentPolicy.candidateFilter`
  = "regrafting here keeps every required clade a clade" (built on new `tree.ts` `mrca` /
  `isMonophyletic` helpers). The audit's clade-feasibility predicate; DB-correct by the
  support-restriction lemma. Also declares `isValidHistory` as a cheap backstop + the
  start-of-run initial-tree conformity check. **This lets F3.3 enforce monophyly at proposal
  construction — the original `\secref{calibration}` wording — so F3.3's item-2 revision A is
  withdrawn** (see §8).
- **Neural regraft (`nn-mcmc-proposal-plan.md` P1).** The policy net supplies
  `attachmentPolicy.candidateScorer` = `f_θ` (async WASM `net.forward`), added onto
  `scoreEdge`; **zero-init ⇒ the P1 bit-identical gate passes by construction**. Everything else
  in that plan (encoder, features, offline training, reward, ESS/second evaluation) is unchanged
  and out of scope here.

## 7. Scope: v1 vs deferred

**v1 (this increment):** `ReattachOpts.candidateFilter` + `candidateScorer`; the
`LogTargetTerm.attachmentPolicy` hook + ownership validator + runner threading into
`reattachMTM` (both Mode-1 and Mode-2 sites); the `onProposalRecord` logging callback; and the
two DB gates of §8. `tree.ts` `mrca`/`isMonophyletic` (shared with F3.3).

**Deferred (named):** the NN net itself, `selectssm` wrapping, features (marginals/Fitch/∂ℓ/∂t),
offline REINFORCE, ESS/second evaluation — **all `nn-mcmc-proposal-plan.md` P0–P2**. Online
adaptation during sampling (diminishing adaptation) — that plan's **P3**. Move-type / source /
continuous-length neural heads — that plan's **P3** (they need injection at other seams + the
Jacobian bookkeeping of its §3). A **general async term-`Proposal`** returning whole
`{proposed, logQ}` densities — *not on the roadmap* (neither consumer needs it; the
candidate-policy seam covers both); revisit only if a proposal ever needs to act entirely
outside the regraft/align/param kernels.

## 8. DB / correctness validation

- **Bit-identical when off:** a chain with no `attachmentPolicy` reproduces today's trajectory
  exactly (golden-trace pattern). With a **zero** `candidateScorer` residual, also bit-identical
  (the NN plan's P1 gate, proven here at the framework level).
- **Injected-weights firewall (§4 lemma):** a chain run with an arbitrary *fixed* nonsense
  scorer must still pass **SBC** (correctness is weight-agnostic) — the θ-agnostic regression the
  NN plan mandates.
- **Support-restriction (§4 lemma):** the monophyly filter must (a) never leave the constrained
  tree space and (b) satisfy DB *on it* (per-state flux on a small constrained fixture, or
  MH-vs-exact-enumeration of the constrained posterior).

## 9. Open questions for the reviewer

1. **Seam shape:** `candidateFilter` + `candidateScorer` pair (composes with all four base
   densities — my recommendation), or open `opts.attach` to accept a full custom
   `AttachmentProposal` (more general, but the plugin reimplements a density)? I lean the pair.
2. **main.tex scope:** the two-lemma `\secref{pluggableattach}` (contracts only; API in the
   plugin guide) — right amount, matching A–H?
3. **Sequencing within this increment:** land the seam + **monophyly** first (unblocks F3.3
   immediately), then the `candidateScorer` + logging half (unblocks the NN plan's P1)? Or both
   halves together?
