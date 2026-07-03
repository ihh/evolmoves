# reattachMtm forward-density NaN at extreme branch lengths — root cause & fix

**Date:** 2026-07-03
**Status:** DIAGNOSED (fix recommended, not applied — awaiting review)
**Repro:** `ts/__tests__/_diag_reattachmtm_forward_density_nan.test.ts` (unit-level, millisecond-scale — NO MCMC replay)

## The observed failure

```
Error: [runMCMC iter 2254 move reattachMtm] logSampledPathsProb returned NaN; 4 branches in subtree
    at logSampledPathsProb (ts/mcmc.ts:377)
    at pruneGraftAlignForward (ts/mcmc.ts:2539)
    at async reattachWeight (ts/mcmc-runner.ts:2395)
    at async reattachMTM (ts/mcmc-runner.ts:2473)
```

The throw is the deliberate NaN guard at `ts/mcmc.ts:376-378`. It fires after heavy topology
displacement (15 stacked SPRs on a 6-leaf DNA tree) pushes a subtree branch length to a
pathological value.

## (1) The exact NaN source

The NaN is **NOT** produced inside `logPathTransProb`, `logPairAlignGapProb`, `logGapProb`, the
₂F₁ hypergeometric, or by a NaN branch length. All of those return clean finite / −∞ values
across the whole swept range (1e−6 … 1e300) for a valid model (κ = λ/μ < 1). The ₂F₁ helpers are
polynomials in non-positive-integer `a,b` and never diverge; `z = h·q/(g·r) ≥ 0` always, so
`log(z)` is never `NaN`; the `z=0` extreme-length limit is handled (`2F1(·,0)=1`).

The NaN arises **one level up**, in the accumulation loop at `ts/mcmc.ts:372-373`:

```ts
logProb += safeLogSub(logPathTransProb(jointHMM, statePath),          // a
                      logPairAlignGapProb(jointHMM, alignment, ...));  // b
```

This computes, per branch, the **conditional path density** `log P(path | alignment) = log[ P(path)
/ P(alignment marginalised over indel orderings) ] = a − b`, which is a conditional log-probability
and is **mathematically ≤ 0** (the marginal `b` dominates the single-path joint `a`).

The bug is an **underflow-point asymmetry** between `a` and `b`:

- `a = logPathTransProb` reads the **log-form** transition entries (`buildTKF91JointMatrixLog`,
  built directly from log-space identities per `\secref{logspace}`). These stay **finite** deep
  into the tail (e.g. `log γ = −168` at t=1e3, still representable).
- `b = logPairAlignGapProb → logGapProb` **re-exponentiates** those same log entries back to real
  form (`g = Math.exp(logT[I][I])`, `q = Math.exp(logT[D][I])`, …) and then takes `Util.log(...)` of
  products. The real-form factor `q = exp(log γ)` **underflows to 0** while `log γ` is still a finite
  −large. Then `Util.log(… c·q·f …) = Util.log(0) = −∞`, so the whole marginal `b = −∞`.

When a branch's alignment requires that underflowed gap block, we hit `a` finite and `b = −∞`, so:

```
safeLogSub(finite, −∞)  =  finite − (−∞)  =  +∞
```

`safeLogSub` only intercepts the `(−∞) − (−∞)` case; it passes `finite − (−∞) = +∞` through
(see the comment at `mathutil.ts:88-90`, which asserts this "cannot occur for a true conditional
probability, since the marginal dominates the joint" — true in exact arithmetic, **false**
numerically because of the underflow-point asymmetry above).

`logSampledPathsProb` sums this over the subtree's branches. Any **other** branch whose sampled
path has an underflowed transition (`logPathTransProb` returns `−∞`, the routine outcome for a
zero-probability path) contributes `−∞`. The sum is then:

```
(+∞)  +  (−∞)  =  NaN    →  the guard at mcmc.ts:377 throws.
```

**Verified end-to-end** by the second `it()` in the repro (`ROOT CAUSE: …`): at DNA params
λ=0.05, μ=0.08, r=0.4 and **t = 1e4**, `logPathTransProb = −1607.8` (finite), `logPairAlignGapProb
= −∞`, their `safeLogSub` = `+∞`, and `(+∞) + (−∞) = NaN`.

## (2) The threshold and the math

Trigger regime (valid model, κ = λ/μ < 1 — the common case):

- `α = exp(−μt)`, `β → κ`, `γ → 0` as `t → ∞`.
- The **real-form** factors that `logGapProb` needs — `γ = t_{D→I}` and the interleaving product
  `h·q` — underflow to 0 in IEEE double once `log γ ≲ −745` (subnormal floor). For these DNA
  params (μ−λ = 0.03) that is `γ ≈ exp(−0.03·t·…)`, reached around **t ≈ 4000–10000**
  (`γ = 3.5e−14` at t=1e3; `γ = 0` exactly at t≈1.8e3 in the full computation; `logGapProb` interior
  → −∞ by t≈1e4). The **log-form** `log γ` used by `logPathTransProb` stays finite far beyond that.
- The precise per-fixture threshold depends on (μ−λ) and which gap blocks the sampled alignment
  contains, but the phenomenon is generic: **any branch length large enough that a needed indel
  factor underflows to 0 in real form while its log-form counterpart is still finite.**

So the `+∞` appears whenever a heavily-displaced move drives one subtree branch into this tail
and the accompanying sampled alignment has a gap block routed through the underflowed transition.

## (3) Bug or numerical limit?

**A real bug** — specifically a mis-handled numerical guard, not an unavoidable limit and not a
wrong algorithm.

- `log P(path | alignment) ≤ 0` in exact arithmetic; a `+∞` summand is **impossible** and is a
  pure floating-point artifact of the two computations underflowing at different points.
- It is reachable by a legitimate (if extreme) MCMC state — a displaced chain can and does put a
  branch into this tail — so it is not "a length no sane chain reaches." The MH-correct behaviour
  when the forward-proposal marginal `b` is a numerical zero (`−∞`) is a **clean reject**
  (`logHR = −∞`), i.e. the summand should be `−∞`, never `+∞`/`NaN`.

## (4) Recommended fix

**Extend `safeLogSub` so that a `−∞` marginal (`b`) yields `−∞` regardless of `a`.** One line:

```ts
export function safeLogSub(a: Real, b: Real): Real {
  // b is always a log MARGINAL and a a log JOINT/PATH at every call site
  // (logSampledPathsProb, GapTraceback posterior, SamplePaths, logAlignNodesProb):
  // the result log[P(path)/P(marginal)] is a CONDITIONAL log-prob, mathematically ≤ 0.
  // A numerically-zero marginal (b = −∞) means the whole event underflowed to
  // probability 0 ⇒ −∞ (clean M-H reject), never finite−(−∞)=+∞ (which then combines
  // with another branch's −∞ to NaN — the reattachMtm iter-2254 crash).
  if (b === -Infinity) return -Infinity;
  if (a === -Infinity) return -Infinity;
  return a - b;
}
```

**Why this is correct and safe:**

- All **four** call sites pass `(log joint/path, log marginal)` and consume a conditional
  log-probability ≤ 0: `logSampledPathsProb` (mcmc.ts:372), `logAlignNodesProb` (mcmc.ts:743),
  `SamplePaths` (mcmc.ts:567), and `GapTraceback`'s posterior density (hmm.ts:658). For all of them,
  a `−∞` marginal is a zero-probability forward-proposal event whose MH-correct contribution is
  `−∞` (reject), so returning `−∞` is right at every site.
- **Byte-identical** for every non-degenerate case (normal conditionals, both-`−∞` underflow, and
  `a=−∞`/`b` finite are all unchanged), so no golden trace shifts — verified numerically.
- Turns the one pathological `finite − (−∞) = +∞` path into `−∞`, so the subtree sum can never
  produce `NaN` from a `(+∞)+(−∞)` cancellation.
- The existing "a GENUINE NaN summand still trips the caller's guard" contract is **narrowed**: an
  `a = NaN` with `b = −∞` would now be masked to `−∞` instead of surfacing. This is acceptable —
  when the marginal is a numerical zero the branch is a legitimate clean reject regardless of `a`;
  and the two throwing guards (`mcmc.ts:377`, `mcmc.ts:745`) still catch any NaN arising from a
  **finite** `a`/`b`, which is where a real kernel bug would live.

**Alternatives considered (rejected):**

- *Clamp the per-branch conditional at 0* (`Math.min(0, a − b)`): also removes the `+∞`, but it
  silently converts a numerical-zero forward proposal into `log P = 0` (accept-with-certainty)
  instead of a reject — the **wrong** MH direction. Rejected.
- *Reject/clamp pathological branch lengths upstream* (in the proposal or `ComputeTKFProbs`):
  heavier, touches move semantics, and doesn't address that the real fault is a guard that lets
  `+∞` through. A branch length this large is a legitimately near-zero-probability state that the
  target likelihood already down-weights; the numerical layer should reject it cleanly, not throw.
- *Make `logGapProb` fully log-space* (never re-exponentiate the log entries — the true root of the
  underflow asymmetry): the most principled long-term fix and the one most in the spirit of
  `\secref{logspace}`, but it is a non-trivial rewrite of the ₂F₁ gap machinery (the hypergeometric
  is currently evaluated on real-form `a…z`), higher-risk, and unnecessary for correctness once
  `safeLogSub` rejects the underflowed marginal. Worth filing as a follow-up hardening, not the fix
  for this crash.

**LaTeX-amendment implication: NONE.** The fix is purely a numerical-guard change. `log P(path |
alignment)` is unchanged as an algorithm; `\secref{gapprob}` defines the gap probability
mathematically and `\secref{logspace}` already mandates log-space computation (this bug is in fact
a *symptom* of `logGapProb` partially violating `\secref{logspace}` by re-exponentiating — but the
recommended `safeLogSub` fix restores correct behaviour without changing any spec-level formula).
No `doc/tex/` edit is needed.

## (5) Reproduction

`ts/__tests__/_diag_reattachmtm_forward_density_nan.test.ts` (runs in the fast suite; ms-scale):

1. `finds the first branch length …` — sweeps t = 1e−6 … 1e300 at realistic 6-leaf DNA params,
   probing `logPathTransProb`, `logPairAlignGapProb`, `logGapProb`, `z`, `midArg`, `logHypergeom2F1`.
   Shows all of them return finite/−∞ (no NaN inside them), and that at t≈1e4 `logPairAlignGapProb`
   underflows to −∞ while `logPathTransProb` is still finite (−1607.8).
2. `ROOT CAUSE: …` — reproduces the exact fatal combination end-to-end: `finite − (−∞) = +∞`, then
   `(+∞) + (−∞) = NaN`. This is the assertion-backed pin of the mechanism.
3. `probes logGapProb self-loop underflow directly` — confirms `logGapProb` itself returns a clean
   `−∞` (not NaN) once the real-form self-loop/interleaving factors underflow.

To re-run: `DISABLE_WGSL=1 npx jest ts/__tests__/_diag_reattachmtm_forward_density_nan.test.ts`.
(All millisecond-scale — safe to run alongside the timing-sensitive `nn-measure.ts`.)
