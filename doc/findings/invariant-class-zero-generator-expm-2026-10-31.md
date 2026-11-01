# The +I invariant-class zero-generator `expm` round-trip — native-vs-TS canary CLOSED to exactly 0.00e+0 (2026-10-31)

**Status:** CLOSED. The fix is TS-side (`ts/submat.ts`); the Rust engine is UNCHANGED and was correct
throughout. Gates: `ts/__tests__/native-cli-invariable-zero-generator.test.ts` (15) and the
`P2 (+I) BLINDNESS REPAIR` describe in `ts/__tests__/engine-logsub-parity.test.ts` (7).

## The canary as reported

Native (`--reproducible`) vs TS CLI, 4-taxon protein fixture, `--gtr --invariable --gamma 4 --seed 42
--iterations 200 --thinning 1`: **3 differing trace rows (iterations 94/95/96), max |Δ| 1.421085e-14,
`-o` identical**; while `--gtr --gamma 4` and `--gtr --invariable` each read 0. The conjunction looked
like the discriminator.

## ★ PLAN CORRECTION 1 — the discriminator is `p_inv > 0` ALONE; the conjunction was a horizon artefact

Measured at HEAD `5062e913`, native `--reproducible` vs `npx tsx ts/cli/evolmoves.ts`, differing trace
rows / first differing iteration:

| config | rows (pre-fix) | first iter | `-o` |
|---|---|---|---|
| `--gtr` @400 | 0 | — | same |
| `--gtr --gamma 4` @400 | 0 | — | same |
| `--gamma 4` @400 | 0 | — | same |
| base @200 | 0 | — | same |
| **`--invariable` @400** | **23** | **3** | same |
| `--invariable --gamma 4` @400 (no `--gtr`) | 17 | 51 | same |
| `--gtr --invariable` @**200** | **0** | — | same |
| `--gtr --invariable` @**400** | **17** | 226 | same |
| `--gtr --invariable` @400, seed 11 | 113 | 102 | same |
| `--gtr --invariable --gamma 4` @200 s42 (the canary) | 3 | 94 | same |
| `--gtr --invariable --gamma 4` @**60** s42 | **0** | — | same |
| `--gtr --invariable --gamma 4` @200 s7 | 5 | 54 | same |
| `--gtr --invariable --gamma 4` @400 s11 | 57 | 30 | same |
| gapped fixture, canary flags, @200 s42 / s7 | 7 / 11 | 46 / 17 | same |

So: **every** non-`+I` config is exactly 0 at 400 iterations, and **every** `+I` config diverges —
with or without `--gtr`, with or without `--gamma`. `--gtr` plays no causal role; it only reshapes the
move stream. The two cells quoted as "controls that must stay 0" (`--gtr --invariable` at 200
iterations, the canary at 60) are **window artefacts**: both go nonzero by iteration 400 / 200. The
briefing's reasoning about the s=0 class "coexisting with four nonzero ones" was therefore built on a
discriminator that does not exist — `--invariable` alone, 2 classes, diverges at iteration 3.

### Minimal reproduction (pre-fix)

```
# fixture FIX.sto: ((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;  +  A arndcqeghi / B ardcqeghik
#                  C arndqeghik / D arndcqehik      (lowercase 20-aa ⇒ the modelless LG08 default)
rust/target/release/evolmoves --reproducible mcmc -i FIX.sto --seed 42 --iterations 400 \
    --thinning 1 --invariable --trace nat.tsv -o nat.sto
npx tsx ts/cli/evolmoves.ts          mcmc -i FIX.sto --seed 42 --iterations 400 \
    --thinning 1 --invariable --trace ts.tsv  -o ts.sto
#  pre-fix : 23 of 401 trace rows differ, first at iteration 3, max|Δ| 1.421085e-14, `-o` identical
#  post-fix: 0 rows, 0.000000e+00, `-o` identical
```

Note the flags: **no `--gtr`, no `--gamma`** — `--invariable` alone is sufficient and is the earliest
diverging config of all.

## The mechanism

TS folds the `+I` class into `params.sub` as `buildZeroRateMatrix` (`ts/tkf.ts:580`) — an identically
**ZERO** `DenseRateMatrix` — and then read its transition matrix through the generic reversible
eigensolve like any other generator (`DenseRateMatrix.logExpBlocks` → `ensureWasmExp()` →
`ReversibleExp::log_exp_at`). With `Q ≡ 0`:

* the symmetrised `S = D^½ Q D^{−½}` is also `0`, so `symmetric_eigen` + the detgemm matmul return
  `P_sym` **exactly `I`** (measured: 0 of 380 off-diagonals nonzero);
* the de-symmetrisation's final step (`rust/src/numerics/matexp.rs:145-147`)
  `P_ii = d_inv_half[i] · P_sym_ii · d_half[i]` degenerates into a **`√π` multiply-divide ROUND-TRIP**,
  `(1/√π_i) · 1 · √π_i`.

That is `1 − 2⁻⁵³` for every state whose `π_i` makes the round-trip lossy in IEEE. Measured on the
CLI's default protein model LG08 — **3 of 20 states (9, 10, 16; π = 0.062157, 0.099081, 0.053287)**:

```
t = 0.1 / 0.25 / 0.35 / 0.6   (IDENTICAL at every t — a property of π, not of the branch length)
  exp diagonal  3fefffffffffffff  = 1 − 2⁻⁵³
  log diagonal  bca0000000000000  = −1.1102230246251565e-16     (should be exactly 0)
  off-diagonals exactly 0 / −∞ on BOTH tiers
  and for all 20 states:  exp(0·t)_ii  ==  (1/√π_i)·√π_i  bit-for-bit
```

The Rust engine never paid it: `PeelSpec::block_rev(PeelBlock::Invariant)` returns `None`, and both the
target peel (`build_felsenstein_params_spec`, `engine/likelihood.rs:683-690`) and the carried-CLV
attachment scorer (`mixture_logexp_blockdiag`, `engine/topology/carried_clv.rs:435-440`) write the EXACT
identity instead. So the invariant class's log-transition diagonal differed by 1 ULP at those states, at
every node of every column, for every branch — and the `p_inv`-weighted `logSumExp` carried ~1e-16 of
pure noise that occasionally crossed a representable boundary.

**Which side was right:** Rust. `exp(0·t) = I` is exact mathematics with no modelling content, and the
`+I` class's defining property is that no substitution occurs over any branch length. There is no spec
reading under which a transition diagonal below 1 is correct. This was a TS-side rounding bug against a
quantity the spec fixes exactly — not a port gap — so the repair direction is TS → exact.

## The fix

`ts/submat.ts` `DenseRateMatrix`: a lazily-computed `zeroGen` predicate (every entry exactly `0`;
`-0 === 0`, so the `-0` diagonal `setNegativeDiagonal` writes is covered) short-circuits

* `logExpBlocks(t)` → exactly `{0 on the diagonal, −∞ off}` — the Felsenstein peel (`ts/felsenstein.ts`);
* `exp(t)`/`expBlocks(t)` → exactly `I` — **required separately**, because the carried-CLV attachment
  scorer reads `expBlocks()` + `Util.log` (`ts/carried-clv.ts logExpMatrixBlocks`), deliberately NOT the
  reversible-WASM log path. Covering only `logExpBlocks` would have left the proposal scorer carrying
  `1 − 2⁻⁵³`.

Keyed on the matrix's **STRUCTURE**, not on `pInv > 0`: TS inserts the zero block whenever the
`rates.pInv` SLOT is present while Rust's `MixtureCfg::blocks()` inserts it only when the VALUE is
positive, so a value-keyed guard would miss the pre-`sampleInitial` window. `buildZeroRateMatrix` is the
only production producer of an identically-zero generator (`scaleDenseRateMatrix` would need a rate
scale of exactly 0, which `yangGammaRates` never returns — and identity would still be exact there).
Strictly cheaper too: the zero block no longer runs an eigensolve, a wasm crossing or a per-`t` cache
entry.

## After: 15 of 15 configs at exactly 0.00e+0

Every row of the table above goes to **0 differing rows, max |Δ| = 0.000000e+00, `-o` identical** —
including all four non-`+I` controls, both seeds, the 60-iteration window, the gapped fixture, and the
two previously-hidden cells (`--gtr --invariable` @400: 17 → 0; seed 11: 113 → 0; `--invariable` alone:
23 → 0).

## Provenance triple — ★ PLAN CORRECTION 2: INVERTED, because the fix is TS-side

The requested triple (TS byte-unchanged, native changed, post-fix native == pre-fix TS) presupposes a
Rust-side fix. The repair is TS-side, so the equally-conclusive inverted triple applies. Measured over
all 15 configs:

1. **the NATIVE trace is byte-UNCHANGED pre vs post — 15 of 15** (nothing under `rust/` was touched; no
   rebuild occurred);
2. **the TS trace CHANGED in exactly the 8 configs that were divergent**, and is byte-UNCHANGED in the
   other 7 — the 4 non-`+I` controls (no zero block is folded ⇒ the short-circuit is never taken ⇒
   byte-identical by construction) *and* the 2 window-artefact `+I` cells, whose ULP never crossed a
   boundary inside their horizon;
3. **post-fix TS == pre-fix NATIVE, byte-for-byte — 15 of 15.**

That excludes "both legs moved together". It also settles the blast radius: **no currently-passing
config moved bytes.** The only TS trajectories that changed are ones that were already divergent from
the engine, and the two `+I` logHR goldens are unaffected (both
`branch-length-migration-bit-identical` and `attachment-proposal-bit-identical` pass unchanged — no
re-baseline was performed or needed).

## ⛔ Why every existing gate was blind — TWO independent layers, both measured

**(1) FIXTURE blindness.** The round-trip's lossiness is a pure function of π, and *every* rate matrix
in the 1012-test / 93-minute `engine-logsub-parity` backstop has a π for which it is EXACT at every
state:

| fixture | π | lossy-√π states |
|---|---|---|
| `protGtr` (`'gapped protein (uniform pi)'`) | uniform 1/20 | **0 of 20** |
| `dnaGtr` (`'gapped DNA (non-uniform pi)'`) | [0.3, 0.2, 0.25, 0.25] | **0 of 4** |
| **LG08 — the CLI's actual default protein model** | empirical | **3 of 20** |

A hand-written "nice-π" generator cannot express a π-DEPENDENT float defect. New entry in this port's
blindness catalogue, alongside two-hop legs (both sides the same Rust fn), one array fed to both sides,
and `-o`-only assertions.

**(2) SCALE blindness — the deeper layer, and the one that matters most.** Fixing (1) is **not
sufficient**. Re-running `engine_log_sub_invariable` / `engine_log_sub_gamma` on LG08 over a
`(p_inv, α, K)` grid, on 4- and 8-taxon histories, reports **maxErr = 0.00e+0 WITH THE FIX REVERTED**
(verified by `git stash`). A ~1e-16 perturbation of one `logSumExp` term is two orders of magnitude
below 1 ULP of a column logL of magnitude ~70 (1.4e-14), so it rounds away. **No direct-value
likelihood comparison, on any fixture, can see this defect.** It becomes observable only after accept
decisions AMPLIFY it over a chain.

Consequences for the gates, both landed:

* the chain-level gate is `native-cli-invariable-zero-generator.test.ts` — native vs TS CLI, DEFAULT
  move weights (no `--weight-*` overrides), `--trace --thinning 1` compared byte-for-byte **and** `-o`,
  per-iteration max |Δ| asserted `=== 0`, with the four non-`+I` controls in the SAME describe so a
  future change cannot close one mixture axis and open another. Each cell records its MEASURED pre-fix
  divergence, and both window-artefact cells are labelled as such so a short-horizon pass is not
  mistaken for a real one. Non-vacuity is read off TS stderr (the native prints only the
  `Auto-detected alphabet:` note on success): `Subtree realignment` must have been proposed, and for a
  `+I` cell `pInvSlide` must have been proposed **and accepted**. Verified non-vacuous: with the fix
  reverted `I-only-s42-400` FAILS while `ctl-gtr-G-s42-400` still passes.
* the backstop repair had to be **bit-level on the operand**, not on anything summed into it: the
  `P2 (+I) BLINDNESS REPAIR` describe asserts the folded `+I` class's log-transition is EXACTLY
  `{0, −∞}` and its `exp` exactly `I`, through **both** accessors, at six branch lengths, over five
  `(p_inv, α, K)` configurations. Verified non-vacuous: 5 of 5 cells fail with the fix reverted
  (`|logDiag|max = 1.11e-16`) and pass with it. Both files also carry an **anti-blindness assertion**
  that the fixture's π still *has* a lossy-√π state, and the backstop one additionally asserts that
  `protGtr`/`dnaGtr` do **not** — documenting the old blindness so it cannot silently return. The
  aggregate-value cell is retained but explicitly labelled a no-regression floor, **not** the gate.

## Named, not fixed — the class-level follow-up (cost makes it Ian's call)

The underlying defect is the **lossy `√π` multiply-divide round-trip on the diagonal** of
`ReversibleExp`'s de-symmetrisation (`rust/src/numerics/matexp.rs:145-147`) — the third instance of the
round-trip canary class this port has hit. It is exactly removable for *every* generator, not just the
zero one, by taking `p[(i,i)] = p_sym[(i,i)]` directly (mathematically identical, since
`d_inv_half[i] = 1/d_half[i]`). **Deliberately NOT done here:** TS reaches that same Rust code, so it
would shift `exp(Q·t)` by up to 1 ULP for every model on BOTH tiers simultaneously — a broad,
deliberate re-baseline of the goldens and of every `engine-logsub-parity` family, which the
"stop and report if bytes move for a passing config" rule puts outside this change. Recorded here as a
named follow-up with its cost. Note it would **not** subsume the engine's `PeelBlock::Invariant`
shortcut, which should stay: that is both exact and skips an eigensolve.

Also noted and unchanged: TS inserts the zero block on SLOT presence while Rust's `blocks()` keys on
`pv > 0.0`, so at exactly `p_inv = 0` TS peels `C = K+1` blocks where Rust peels `K`. Inert (the block's
weight is 0 ⇒ `log(0·π) = −∞` ⇒ it drops out exactly, and the pinned reduction
`engine_log_sub_invariable(p_inv=0) == engine_log_sub` still holds), and the structural keying of the
fix covers it regardless.
