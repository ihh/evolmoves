# The symmetrised-basis peel is REFUTED; Padé-on-Q is the uniformly accurate formulation (2026-11-19)

**Status: my own proposed fix for #190 is wrong, twice over, and the measurement that killed it also
found the replacement.** Written before any code was converted. Task #190's approved scope ("all CPU
peels, both tiers") was premised on a derivation of mine that does not survive contact with a tree.

## What was proposed

Tasks #187 (tiny branch length `t`) and #189 (tiny equilibrium frequency `π`) are one pathology —
fixed absolute round-off against a vanishing signal — so I proposed one reformulation to close both,
per Ian's standing instruction to prefer a uniformly accurate formulation over a threshold branch
([[no-invisible-clamps-reformulate-instead]]):

* **(a)** peel in the symmetrised basis. With `L̃[i] = √π_i · L[i]`, Felsenstein becomes
  `L̃_node[i] = Σ_j P_sym[i][j] · L̃_child[j]`, so `1/√π` leaves the recursion entirely.
* **(b)** form `P_sym` identity-explicitly: `exp(S·t) = I + U·diag(expm1(λ_k t))·Uᵀ`, so no O(t)
  entry is obtained by cancelling O(1) terms.

## Refutation 1 — (a) is algebraically wrong for every node with ≥2 children

The recursion I wrote is the **single-message** form. Felsenstein multiplies one message *per child*.
With `P_sym[i][j] = √π_i P[i][j] / √π_j`, one child message is

```
Σ_j P[i][j] L_c[j]  =  (1/√π_i) · (P_sym L̃_c)[i]
```

so a node with `k` children gives

```
L̃_node[i]  =  π_i^((1-k)/2) · Π_c (P_sym L̃_c)[i]
```

Correct at `k = 1`; wrong for every `k ≥ 2`. **Measured** (F81, 4 states, π = (.1,.2,.3,.4), t = 0.3,
k leaves each observing state 0; likelihood ratio to an exact reference):

| children | truth | my recursion | ratio | with `π^((1-k)/2)` |
|---|---|---|---|---|
| k = 1 | 1.000000000000e-01 | 1.000000000000e-01 | 1.000000 | ratio 1.000000000000 |
| k = 2 | 5.939304724846e-02 | 1.893095141566e-02 | **0.318740** | ratio 1.000000000000 |
| k = 3 | 4.509092967586e-02 | 4.512575084885e-03 | **0.100077** | ratio 1.000000000000 |

Factors of 3× and 10× in the likelihood — not a rounding question. The compensator restores exactness
to 12 digits, but `π^((1-k)/2)` is a **negative power of π**: a division by the small quantity at
*every internal node*, strictly worse than the status quo, where the division happens once per branch
matrix.

**There is a general reason no per-state rescaling can work.** A rescaling `f(i)` commutes with a
k-fold product only if `f(i) = f(i)^k` for all `i`, i.e. only `f ≡ 1`. The obstruction is live in the
code at `engine/topology/carried_clv.rs:850,977` and `ts/carried-clv.ts:225,270`, which combine
**three** messages and would need `π^-1`.

## Refutation 2 — (a) would not have helped route π anyway

The whole premise was that `1/√π_i` in the de-symmetrisation `P_ij = (1/√π_i) P_sym_ij √π_j`
*amplifies* the error. It does amplify the absolute error, but **not the relative error, which is
what the peel consumes.** Measured on a 20-state CAT/F81 generator at `t = 0.1`, worst relative error
against an 80-digit reference:

| `π_min` | eigensolve | expm1 form | **Padé-on-Q** |
|---|---|---|---|
| 8.3e-04 | 6.615e-13 | 6.939e-14 | **7.473e-16** |
| 1.3e-09 | 7.214e-10 | 1.605e-10 | **1.028e-15** |
| 9.4e-22 | 3.845e-04 | 8.510e-05 | **6.036e-16** |
| 8.9e-42 | 3.593e+06 | 9.073e+05 | **6.922e-16** |
| 3.6e-62 | 5.595e+16 | 1.756e+16 | **9.801e-16** |

and, directly comparing the two bases at `π_min = 2.7e-62`: `P_sym` relative error **1.657e+17**,
`P` relative error **1.657e+17** — *identical*. De-symmetrisation contributes **nothing**; the damage
is already in `P_sym`, and peeling in that basis merely feeds the peel an already-wrong matrix.

**Mechanism — a degenerate eigenspace, not the `1/√π` factor.** For the F81/Poisson generator that
`--sample-cat` builds (uniform exchangeabilities) the symmetrised `S` has only **2 distinct
eigenvalues of 20**: a 19-fold degenerate `−1` plus `0`. `symmetric_eigen` returns an *arbitrary*
orthonormal basis of that 19-dimensional eigenspace, whose rows at the small-π state are O(1), so the
true tiny `P_sym` entry is reconstructed by cancellation of O(1) summands. ★ **`expm1` cannot help
here**, because the cancellation is *within the degenerate block*, not against the identity — which
is why (b) improves route π by less than one order of magnitude while leaving it 1.8e+16 wrong.

## What survives, and what replaces it

**(b) survives intact, and is excellent.** Route-t relative error, well-conditioned π:

| t | eigensolve | **expm1 form** | Padé-on-Q |
|---|---|---|---|
| 1e-01 | 9.848e-15 | **1.539e-15** | 3.733e-16 |
| 1e-05 | 8.322e-11 | **1.480e-15** | 3.335e-16 |
| 1e-09 | 8.711e-07 | **1.589e-15** | 1.303e-16 |
| 1e-13 | 8.161e-03 | **1.376e-15** | 2.147e-16 |
| 1e-17 | 8.121e+01 | **1.370e-15** | 5.051e-17 |

Flat at ~1.4e-15 across sixteen decades, versus an eigensolve that is 0.8% wrong at `t = 1e-13` and
**8100% wrong** at `1e-17`. It retires #187 entirely and touches **zero CLV consumers**, because
`exp_at`'s contract (return `exp(Q·t)` in the probability basis) is unchanged.

**★ Padé-on-Q is the formulation that satisfies the standing instruction.** It is ~1e-15 relatively
accurate at **every** `π_min` *and* every `t` — one expression, no threshold, no branch, no magic
constant, uniformly accurate through both degenerate limits. That is the "small-epsilon
approximation" the instruction asks for, and it is the *only* candidate measured here that is
accurate in both routes at once. Cost, as a first indication only: 112 vs 95 µs/call for a 20×20
(1.18×) — but that comparison is **unfair to the eigensolve in the real code**, where the
decomposition is CACHED per `(Q, π)` and amortised over many branch lengths while Padé must redo the
work per `t`. The in-situ cost is unmeasured and is the open question.

Independent corroboration already in the tree: `rust/src/fsa/` is an **eighth** CLV family that
never touches `ReversibleExp` — its transition matrices come from `fsa/derivatives.rs:197
expm_pade13`, i.e. Padé on Q directly. Padé-on-Q is therefore already a trusted production route
here, not a novelty.

## Consequences for #190, stated plainly

* **`PI_COND_FLOOR` should NOT be retired as the task instructed.** On this evidence its Padé arm is
  *doing the right computation*; removing it reintroduces the measured `logL = +4817`. The honest
  criticism of it is not that it is wrong but that it is a **threshold**, and that it covers **1 of
  the 7 independent de-symmetrisations** in the tree.
* **There is a LIVE, unguarded #189 instance.** `grep` for the arithmetic (`sqrt(pi[b]/pi[ai])`,
  `dInvHalf`, `/ sq[i]`) finds seven de-symmetrisation sites; `PI_COND_FLOOR` appears in exactly one
  file. The Holmes-Rubin E-step has **two** unguarded copies (`rust/src/kernels/holmes_rubin.rs:104`,
  `:441`) plus `ts/submat.ts:ensureEig`, reached by the CAT-GTR / cmixture / mixdom E-step paths.
  This is the same silent-wrong-answer class as #189, still shipping.
* **`logPi` cannot be redefined in place.** It is a shared field with non-peel readers: the
  root-length sequence prior (`ts/mcmc.ts:1489`, a genuine `ln π` over observed residues, which would
  silently *halve*), `invariable_column_logl`, and the pair-HMM match-emission table
  (`ts/tkf.ts:1120`). This alone makes (a) not a peel-local change.

## Method note

The consumer enumeration that produced the refutation did so because it was told to **verify the
derivation, not implement it**, and because the de-symmetrisation sites were found by grepping the
**arithmetic** (`sqrt(pi[b]/pi[ai])`) rather than any name — none of the two unguarded Holmes-Rubin
copies contains the word `CLV`, `peel`, or `felsenstein`, so no name-based search would have returned
them. Every number above I re-measured myself against mpmath at 80 digits before recording it,
because the result overturns a plan that had already been approved.
