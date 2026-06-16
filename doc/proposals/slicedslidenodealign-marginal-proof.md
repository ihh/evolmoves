# Proof: the SlicedSlideNodeAlign realign-marginal scorer and its detailed balance

**Claim (to prove, then verify independently, before any experimental test).**
The slice scorer `g^aln_e(δ)` for `\slicedslidenodealign` must be the *full*
alignment-marginal log-target of the candidate history — which decomposes into
(i) the **midpoint indel accounting** `(l,m)/(m,n)`, (ii) the **x–m log-Forward
marginal**, and (iii) the **rest of the tree** — and the resulting Gibbs move
leaves the posterior `π` invariant. Using the x–m Forward total *alone* (dropping
(i) and (iii)) gives the wrong slide density and breaks the move.

Throughout, "alignment" means the indel/homology structure (which columns each
node occupies); residue identities are integrated out by Felsenstein, so the
substitution likelihood `logSub` is a deterministic function of the alignment +
branch lengths. The TKF92 target factorises as
`logTarget(H) = logIndel(H) + logSub(H)` (indel geometry × substitution given the
alignment) — this is exactly `makeTKFLogLikelihoodComponents`.

---

## 1. Setup: state, target, and the move

Fix a degree-3 internal node `m` with neighbours `{l₀, n₀, x}`; `x` roots the
pendant subtree `X`. Deleting `(m,x)` and contracting `m` yields the **reduced
tree `T′`** — note `T′` is a function of the rest of the tree and `X` *alone*; it
does not depend on where `m` currently sits (contracting `m` removes that
information). Each branch `e=(u,v)` of `T′` carries a fixed pairwise alignment
`a_e` (the `(u,v)` homology).

The move resamples the **attachment of `X`**:

> **A := ( e, δ, σ )**, where `e` is a branch of `T′`, `δ ∈ (0, ℓ_e)` the offset
> splitting `e` into `(u,m)` of length `δ` and `(m,v)` of length `ℓ_e − δ`, and
> `σ := (a_{um}, a_{mv}, a_{mx})` the three local alignments around the new node
> `m`, subject to `a_{um} ∘ a_{mv}` being a valid split of the carried `a_e`.

Everything else — `T′`'s topology and per-branch alignments, `X`'s internal
structure, all leaf data — is **held fixed**. Write `R` for that fixed remainder.
The target restricted to the move is the conditional

  π(A | R) ∝ exp( logTarget(H_{A,R}) ),   H_{A,R} = the full history with `X`
  attached per `A`.

The move is a **Gibbs update of the block `A`**: draw `A ~ π(A | R)`. We realise
it in two stages — slice-sample `(e,δ)` from the σ-**marginal**, then sample `σ`
from its conditional — and must show (a) the marginal scorer is correct and (b)
the two-stage draw is exactly `π(A|R)`.

---

## 2. The σ-marginal scorer (what the slice samples over)

The slice runs over `(e,δ)`; its per-sheet density must be the **σ-marginal**

  g^aln_e(δ) := log Σ_σ exp( logTarget(H_{(e,δ,σ),R}) ).            (1)

### 2.1 The Bayes cancellation identity

Let `q(σ | e,δ,R)` be the **exact conditional** of `σ` under the marginal, i.e.
`q(σ | e,δ,R) = exp(logTarget(H_{(e,δ,σ),R})) / exp(g^aln_e(δ))`. Then for **any**
single `σ`,

  g^aln_e(δ) = logTarget(H_{(e,δ,σ),R}) − log q(σ | e,δ,R).           (2)

This is just `marginal = joint / conditional`, rearranged; `σ` cancels because
the right-hand side is independent of which `σ` we plug in. (2) is the engine of
the whole proof: it converts an intractable sum (1) into one likelihood
evaluation **plus** an exact conditional density — provided we can name `q`.

### 2.2 `q` is `SplitAndAlign`'s proposal density (chain rule)

`SplitAndAlign` proposes `σ` in two exact conditional steps:

* **`SampleMidpoint(l,m,n)`** splits the carried `a_e`-path into `(a_{um},a_{mv})`
  by an exact forward DP on the eliminated triad HMM + the RestoreNull identity;
  its density is `logProbMid := logSampledMidpointPathProb(...)`. This is exactly
  `P(a_{um},a_{mv} | e,δ,R)` — the midpoint conditional.
* **`AlignNodes(m,x)`** then samples `a_{mx}` by an exact forward DP (SMIDE
  Forward over `m`'s Felsenstein profile vs `x`'s) and stochastic traceback; its
  density is `logProbAlign := logAlignNodesProb(...) = P(a_{mx} | e,δ,R,
  a_{um},a_{mv})` — the x–m conditional **given** the midpoint.

By the chain rule the joint proposal density is the joint conditional:

  log q(σ | e,δ,R) = logProbMid + logProbAlign =: **logProbSplit(σ)**.        (3)

(The keystone identity `_diag_gibbsspr_marginal_keystone` already established to
machine precision that `q` is the *exact* conditional — the sampled `a_{mx}`
cancels in `π/q`; the same holds for the midpoint factor. This proof re-derives
*why*, and the experiment re-confirms it.)

Substituting (3) into (2):

  ┌─────────────────────────────────────────────────────────────────────┐
  │  g^aln_e(δ) = logTarget(H_{(e,δ,σ),R}) − logProbMid(σ) − logProbAlign(σ) │   (4)
  └─────────────────────────────────────────────────────────────────────┘

for any single `σ` — in particular `σ = ` the MSA projection `(GetPair(M,u,m),
GetPair(M,m,v), GetPair(M,m,x))`, making (4) **deterministic and rng-free**. This
is precisely `pruneGraftAlignForward`'s `logLHPrime − logProbSplit` (its
`logLHPrime = logTarget(h_prime)`, `logProbSplit = logProbMid + logProbAlign`) —
the validated "reuse PGA accounting" route.

### 2.3 Why all three components appear (and why the Forward total alone is wrong)

Expand `logTarget = logIndel + logSub` in (4) and group:

  logTarget(H_{(e,δ,σ)}) =
      [ logIndel(a_{um},δ) + logIndel(a_{mv},ℓ_e−δ) ]      ← midpoint indel
    + [ logIndel(a_{mx},ℓ_{mx}) ]                          ← x–m indel
    + [ logIndel(rest of T′ and X) ]                       ← rest (indel)
    + [ logSub(full tree) ].                               ← rest+coupling (sub)

Now subtract `logProbMid(σ) + logProbAlign(σ)`. Two clean cancellations occur:

* **x–m → Forward marginal.** Collect the `a_{mx}`-dependent pieces of
  `logTarget` (its x–m indel term and `x`'s contribution to `logSub` through the
  `(m,x)` branch) and subtract `logProbAlign(σ)`. Because `logProbAlign =
  logPathProb(a_{mx}) − logFwdMarginal` (a normalised SMIDE path probability),
  this collection equals **`+ logFwdMarginal`** — the x–m log-Forward total,
  independent of which `a_{mx}` we used. *(component ii)*

* **midpoint → marginalised, but still present.** Subtracting `logProbMid(σ)`
  converts the specific `(a_{um},a_{mv})` indel+sub contribution into its
  marginal over splits of `a_e`. The result is **not** zero and **not** absorbed
  into the Forward: it is the δ-dependent midpoint indel accounting
  `logIndel(a_{um},δ)+logIndel(a_{mv},ℓ_e−δ)` (marginalised over the split) plus
  the `(l,m)/(m,n)` substitution contribution. *(component i)*

* **rest of the tree survives untouched.** `logIndel(rest)` and the `T′`/`X`
  portion of `logSub` have no `σ`-dependence, so nothing subtracts them; they
  remain in `g^aln_e(δ)`. *(component iii)*

Hence `g^aln_e(δ) = (i) midpoint indel marginal + (ii) x–m log-Forward marginal
+ (iii) rest of tree`. **Dropping (i) and (iii)** — i.e. setting `g^aln_e(δ) =
logFwdMarginal` — discards the entire `δ`-dependence carried by the midpoint
branch lengths `δ, ℓ_e−δ` and the whole rest-of-tree factor, so the slice would
sample `(e,δ)` from the wrong density. **This is the user's assertion, proved.**

### 2.4 No double counting (Felsenstein normalisation)

A natural worry: does adding `logSub(rest)` (inside `logTarget`/the "rest" term)
and `logFwdMarginal` (which uses `m`'s Felsenstein profile, itself built from the
rest) count `m`'s root contribution twice? No — identity (4) never *adds*
`logFwdMarginal` to a separately-computed `logL(H_m)`; it **subtracts an exact
conditional from one coherent `logTarget`**. `logFwdMarginal` and the `−logProbAlign`
term arise from the *same* SMIDE matrix (`logProbAlign = logPathProb −
logFwdMarginal`), so `m`'s profile normalisation enters once with a `+` (in
`logFwdMarginal`) and is not re-added. The only inputs are `logTarget(H_{full})`
(one call) and `logProbMid+logProbAlign` (two deterministic path-prob calls). The
`logL(H_m) + logFwdMarginal` phrasing is a *reading* of (4) after the
cancellations, not a second computation — there is exactly one likelihood
evaluation and one subtracted conditional, so no factor is doubled.

---

## 3. Detailed balance of the move

### 3.1 Two-stage draw = exact block-Gibbs

The move draws `A=(e,δ,σ)` as:

1. `(e,δ) ~ ` slice over `exp(g^aln_e(δ))` = the exact σ-marginal `π(e,δ | R)`
   (by §2 and the exactness of `sliceSampleMulti`, validated in
   `_stat_slice_engine`);
2. `σ ~ q(σ | e*,δ*,R)` via `SplitAndAlign` = the exact conditional (§2.2).

By the chain rule `π(e,δ|R)·q(σ|e,δ,R) = π(e,δ,σ|R) = π(A|R)`. So the move draws
`A ~ π(A|R)` exactly. A block-Gibbs update that replaces a block by a draw from
its exact full conditional leaves `π` invariant (standard Gibbs; equivalently,
detailed balance holds because the proposal *is* the conditional and the M–H
ratio is identically 1). ∎ for a fixed `(m,x)`.

### 3.2 The reach-∞ sheet set is reversible

The slice's sheet set is **all** branches of `T′`. `T′` is a function of `R`
alone (§1), identical from the source position and from any destination position
— it is the `\slicedslidenodealign` analogue of `\prunegraft`'s deterministic
`B′`. Thus the support of the `(e,δ)` Gibbs update is state-independent, so no
reach-selection Hastings term arises. (Locality is supplied by the slice
geometry — a bumpy `g^aln` yields short/empty far slices — not by truncating the
support, which would make it state-dependent and break §3.1.)

### 3.3 The outer `(m,x)` selection is a random scan

Picking `(m,x)` uniformly (internal node × neighbour) selects *which* block `A`
to update; each selection yields an exact block-Gibbs update (§3.1). A
random-scan over Gibbs blocks leaves `π` invariant. The scan is symmetric
(uniform), so it contributes no acceptance factor. ∎

---

## 4. What a failed experiment would implicate

If the `_stat_db` test (topology+alignment flux balance) fails, the proof
localises the bug:

* **systematic skew correlated with branch length** → the **midpoint indel /
  rest-of-tree** terms (component i/iii) are missing or mis-signed in the scorer
  (i.e. someone used `logFwdMarginal` alone) — §2.3.
* **skew independent of branch length, ~constant offset per pair** → a
  **normalisation double-count** (§2.4): `logFwdMarginal` added to a separate
  `logL(H_m)` instead of realised via the single-`logTarget` identity (4).
* **`q` not exact** (sampled `σ` does not cancel) → §2.2 fails; check that the
  *same* envelope/band is used in `SplitAndAlign` and in the deterministic
  `logProbSplit` rescore, else the conditional density mismatches.
* **flux balance fails only for far topology jumps** → §3.2: the sheet set is not
  actually `T′`-determined (a stray finite-reach cutoff leaked in).

Each is a concrete line in the eventual `slicedSlideNodeAlignMove`, so the proof
is the debugging map, per the instruction to "get ahead of the test."

---

## 5. INDEPENDENT VERIFICATION (2026-06-16) — §2.2 / eq. (4) REFUTED; core claim vindicated

Three independent adversarial verifiers (with numerical checks against the live
kernel) examined this proof. Result: **the marginalise-the-midpoint construction
of §2.2/eq. (4) is wrong**, but the user's underlying assertion — that the scorer
needs the midpoint indel + rest-of-tree, not the Forward total alone — is
**confirmed**. Corrected understanding:

**(a) `logProbMid + logProbAlign` is a STATE-PATH density, not the alignment
conditional.** It equals `P(φ_lm, φ_mn, φ_mx | φ_ln)` — conditioned on an
auxiliary state path `φ_ln`, and finer than the alignment by the state-path
*lift* entropy. Numerically (4-leaf TKF92, fixed `(e,δ)`, fixed `φ_ln`, 400
draws): `within-σ spread(logTarget − logProbMid − logProbAlign) = 1.48 nat ≠ 0`;
adding `LIFT = logSampledPathsProb({(l,m),(m,n),(m,x)})` restores machine-zero
(7e-15). So eq. (4) is false for the *alignment* marginal, and worse,
`logProbMid+logProbAlign` is not a function of `(e,δ,R)` alone (it depends on
`φ_ln`) — fatal for a deterministic slice coordinate. The keystone test validates
the cancellation **only for the x–m (AlignNodes) factor**; the midpoint (triad)
factor has genuine lift degeneracy and does NOT cleanly cancel.

**(b) The literal `logL(H_m) + logFwdMarginal` is also wrong** — off by a large,
non-constant amount (+6.48 nat on a keystone fixture). `getLogForward()` carries
m's joint-pair-HMM equilibrium (π(m)) normalisation that Felsenstein already
counts (~1.2 nat), plus the degree-3→2 `(deg−1)·marginalLength` term is
mishandled. (Consistent with memory `gibbsspr-piq-already-marginal.md`:
`getLogForward ≠ marginal`, drops rest-of-tree norm.)

**(c) The clean, keystone-validated realign-marginal is the x–m marginal at a
FIXED midpoint:**

  g^aln_e(δ) = logTarget(H_{e,δ}; a_{um},a_{mv} FIXED from MSA, a_{mx})
               − logProbAlign(a_{mx}),                                    (4′)

with **only `a_{mx}` marginalised** (the midpoint `a_{um},a_{mv}` carried, as in
`\slicedslidenode` #94). The x–m cancellation in (4′) IS the keystone-validated
identity (machine-eps). Crucially (4′) **still contains all three components the
user named** — the midpoint indel `logIndel(a_{um},δ)+logIndel(a_{mv},ℓ_e−δ)` and
the rest-of-tree terms live inside `logTarget(H_{e,δ})`, and the x–m Forward
marginal appears via `−logProbAlign`. So **"Forward total alone is wrong; you
need the midpoint indel + rest" is proved correct** — the error was *how* to get
them (one coherent `logTarget` minus the x–m conditional), not *whether* they
belong.

**(d) DEEPER OPEN ISSUE — the realign slice may not be pure Gibbs.** Verifiers 1
and 3 note that `\prunegraftalign`/`\gibbsspr` correctness rests on the
**augmented-MH / matched-reverse** structure (it subtracts BOTH the source-path
lift `logProbSampledPaths = p_2` AND `logProbSplit`), not on a plain "σ cancels"
Gibbs marginal. Two unresolved obstructions to a pure-Gibbs realign slide:
 - *Marginalising the midpoint* re-introduces the lift term (a), so it is not a
   clean conditional;
 - *Fixing the midpoint to the MSA projection* (form 4′) makes it depend on the
   current MSA `M`, which changes when `a_{mx}` is resampled — so the reverse
   move projects from `M' ≠ M` and may not reconstruct the forward midpoint,
   threatening §3.1's reversibility.
Therefore `\slicedslidenodealign` is **not** established as a pure-Gibbs,
no-Hastings move. It is likely either (i) essentially `\gibbsspr` with a slice
proposal in place of MTM (needing the augmented-MH acceptance — a real Hastings
ratio), or (ii) a slice *proposal* feeding `\prunegraftalign`'s validated
augmented-MH accept. The `\slicedslidenode` (#94, fixed-MSA) pure-Gibbs result is
unaffected — there `a_{mx}` is also fixed, so no realignment and no augmented-MH
is needed.

**Disposition:** do not implement/test `slicedSlideNodeAlignMove` as a pure-Gibbs
move on eq. (4). The scorer (4′) is correct and reusable; the move's
DB *structure* needs an augmented-MH formulation (or a proof that 4′'s
M-dependence is benign) before testing.
