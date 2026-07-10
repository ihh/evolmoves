# Default TKF-DP Potts / site-class model (K_c = 8, K_H = 1)

**Status:** bundled, inert data + documentation (2026-06-11). Nothing in the
MCMC kernel reads it yet — its consumer (F2.5b) is LaTeX-spec'd but not yet
implemented in TypeScript. This note records what the asset is and the exact
steps to make it the default when that consumer lands.

## What it is

A trained default for the *substitution side* of the TKF-DP coevolution
model of the sibling project **[ihh/tkf-dp](https://github.com/ihh/tkf-dp)**
(Holmes & Large 2026, "Cherry-trained, indel-aware Potts coevolution model"):

- **8 amino-acid site-class equilibrium profiles** `piClass` (`[8][20]`), and
- **one shared symmetric Potts coupling matrix** `H` (`[20][20]`).

These are the MAP estimates from the checkpoint:

| field | value |
|---|---|
| release | `results/K8-KH1-top16000-2026-05-22` |
| array | `_best_chkpt/state.npz` (`pi_class`, `potts_atoms`) |
| source commit | `00c4025cf33afb73afc5bebc7909fb5dc6d14348` |
| best val-LL | −49699.31 at iter 42 |
| K_c (site classes) | 8 |
| K_H (Potts atoms) | 1 → a single shared `H` (`potts_assignments` all-zero) |
| training set | Pfam top-16000 (7824 families), per-cherry composite-LL |
| hyperparameters | α_c = 10, α_H = 1 |

This is precisely the trained instance of the F2.5b generative model, which
introduces "a single shared `k×k` symmetric Potts matrix `H`" with site
classes "inherited from the host `+Γ`/CAT plugin" (see
`doc/archive/f25b-dp-column-clustering.md` and `\secref{tkfdp}` Appendix B).

## Where it lives

| file | role |
|---|---|
| `ts/io/potts-model.ts` | types, validated accessor `getDefaultPottsModel()`, integration notes |
| `ts/io/potts-model.data.ts` | **auto-generated** embedded numeric constants (browser-safe; no disk I/O) |
| `ts/__tests__/potts-model.test.ts` | structural validation + in-CI amino-acid-order proof |
| `scripts/extract_potts_default.py` | regenerates the data module from a tkf-dp checkpoint |

## Parameter semantics

- **`piClass[c]`** — equilibrium AA distribution of site-class `c` (sums to 1).
  Per-class single-site rate matrix is the F81/GTR form `Q^(c) = S · piClass[c]`
  on the shared **LG08** exchangeability `S` (the model was trained with LG08
  fixed for `S`).
- **`H[a][b]`** — symmetric Potts coupling. Convention (identical in both
  projects): `π_pair(a,b) ∝ π_a π_b · exp(−H[a][b])`, so **negative `H`
  favours** the pair `(a,b)`. Diagonal entries are meaningful and retained.
- **`classWeights[c]`** — operative mixture weights. Default **uniform 1/8**:
  the checkpoint stores no weight vector because column-class labels are drawn
  from a symmetric Dirichlet-Multinomial(α_c) prior and *marginalised* in the
  target, so the marginal class weight is uniform.
- **`empiricalClassFreq[c]`** — *informational only*: usage of each class
  across the checkpoint's 897,396 persisted per-column training assignments
  (`[0.132, 0.085, 0.289, 0.073, 0.276, 0.065, 0.044, 0.036]`). Offered in case
  a data-informed weighting is wanted instead of the uniform default; it is
  **not** the model's class prior.

## Amino-acid ordering — the one subtlety, and how it's proven

tkf-dp stores arrays in **alphabetical** order `ACDEFGHIKLMNPQRSTVWY` (the
order `lg08.get_lg08()` returns and that the per-class emission build
multiplies against). EvolMoves uses **PAML** order `ARNDCQEGHILKMFPSTWYV`
(its `lg.json` alphabet `arndcqeghilkmfpstwyv`). The extraction script remaps
every array alphabetical → PAML, so the bundled arrays are already in
EvolMoves's native order and need no further reordering.

Two independent checks guard the remap:

1. **Generation-time (decisive).** `scripts/extract_potts_default.py` lays LG08
   π out in alphabetical order, applies the same remap, and asserts it
   reconstructs the raw PAML `_LG_PI` exactly (error `0.0e+00`). It aborts
   otherwise. LG π is a reference vector whose ordering is independently known
   in *both* conventions, and `piClass`/`H` share the checkpoint's index space.
2. **CI.** `potts-model.test.ts` re-derives the permutation from scratch and
   checks that remapping alphabetical-order LG π reproduces the committed
   `lg.json` π (to 1e-6).

(Note: tkf-dp's `inspect_params.py` labels these arrays with PAML letters,
which mislabels them for display — do not use it as the ordering authority.)

## How to wire it as the F2.5b default (checklist for when the consumer lands)

F2.5b (`doc/archive/f25b-dp-column-clustering.md`, `\secref{tkfdp}`) is the only
component that consumes a Potts `H`. When it is implemented:

1. **Potts matrix `H`.** Seed the sampled `H` slot (the `N(0, σ_H²)`-prior
   parameter of §B.1.3) from `getDefaultPottsModel().H` rather than a
   zero/random init — it is the MAP estimate under exactly that model.
2. **Site classes.** F2.5b inherits its `N` site classes from the host
   `+Γ`/CAT plugin. To reproduce the trained model, register an **8-class CAT
   plugin** whose per-class equilibria are `piClass` and whose mixture weights
   are `classWeights` (uniform) — a fixed empirical-CAT profile set, *not* Γ
   rate-scaling of a single matrix. (EvolMoves today ships `+Γ` and
   `+invariable` site-class plugins; a per-class-π CAT plugin is the missing
   host piece.)
3. **Exchangeability.** Keep the shared LG08 `S`; `Q^(c) = S · piClass[c]`.
4. **Hyperparameters.** `α_H = 1`, `α_c = 10` (in `provenance`) are the training
   values, useful if the F2.5b priors are themselves sampled.

Until those exist, importing this asset is inert — it changes no sampler
behaviour.

## Regenerating

```bash
gh release download 'results/K8-KH1-top16000-2026-05-22' --repo ihh/tkf-dp --pattern '*.tar.gz'
tar xzf K8-KH1-top16000-2026-05-22.tar.gz
python3 scripts/extract_potts_default.py \
    --checkpoint K8-KH1-top16000-2026-05-22/_best_chkpt/state.npz \
    --out ts/io/potts-model.data.ts
```

Requires only `numpy` (no JAX, no tkf-dp import).
