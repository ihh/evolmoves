# The realign × `mixProfileGibbs` C-mixture canary — the mixture Holmes-Rubin OUTSIDE pass folded `ov[a]` into the sibling product (2026-10-30)

## Status: CLOSED. Exactly `0.00e+0` on the canary and on all four amplified siblings, including the 2.3e-06 one.

This is the SECOND of the two 1-ULP C-mixture residuals found on 2026-10-30. The first was the
`mix.weights` SEED (`rust-port-cmixture-class-weight-seed-1ulp-2026-10-30.md`, RESOLVED); after that fix a
residual remained whose trigger was exactly **`alignSubtree` (or `alignNode`) × `mixProfileGibbs`** — every
component in isolation was exactly 0. It was carried for a day as an `OPEN CANARY` describe block pinned at
its measured size rather than guessed at, because two false causes had already been retracted in this area.

```
# reproduce (pre-fix); 4-taxon protein, ts/__tests__/__data__/lg-c10.json, seed 42
evolmoves --reproducible mcmc -i in.sto -m lg-c10.json --sample-cmixture --iterations 60 --seed 42 \
  --thinning 1 --weight-scale 0 --weight-slide 0 --weight-branch 0 --weight-node 0 \
  --weight-spra-pendant-mtm 0 --weight-align 1 \
  --weight-cmixture-weights 0 --weight-cmixture-profiles 1 --trace nat.trace -o nat.sto
npx tsx ts/cli/evolmoves.ts mcmc  (same flags)  --trace ts.trace -o ts.sto
# -o:    byte-identical
# trace: 19 of 60 rows differ, first at iteration 38, max |Δ| = 1.4210854715202004e-14
```

## Root cause — one f64 expression, two groupings, in the OUTSIDE pass of the mixture E-step

`rust/src/kernels/holmes_rubin.rs column_eig_contribs` computes the outside message into child `c` as the
parent's outside vector times the product of the SIBLING inside messages. TS
`ts/substmodels/holmes-rubin.ts columnEigContribs:273` writes it as

```ts
let oi = ov.map((x, a) => x * kids.filter(s => s !== c).reduce((p, s) => p * msg.get(s)![a], 1));
//              ^^^^^^^^   the sibling product is built SEPARATELY, seeded at 1, and `ov[a]` enters LAST
```

i.e. `ov[a] · (1·m_{s1}·m_{s2}·…)`. Rust instead seeded the accumulator WITH the outside value:

```rust
let mut prod = ov[ai];                       // ⇠ the defect
for &s in &kids { if s != c { prod *= msg[s as usize][ai]; } }
```

i.e. `((ov[a]·m_{s1})·m_{s2})`. Floating-point multiplication is not associative, so the two are different
f64s **as soon as a node has TWO siblings** — i.e. ≥3 induced children. With ≤1 sibling they agree exactly,
because `1.0 * m == m` in IEEE, which is why the defect is invisible on a chain or a strictly-binary
rooted column.

**Why ≥3 children is the COMMON case here, not an edge case.** `chooseRoot`
(`ts/substmodels/holmes-rubin.ts:75`, ported verbatim) picks the MAXIMUM-degree node. The CLI merges out the
degree-2 root of an input Newick (`Un-rooted (untimed) tree: merged out 1 degree-2 node(s)`), so the 4-taxon
fixture is an unrooted degree-3 topology and the E-step's root has **three** induced children whenever the
column is full. Each of those three children therefore has two siblings.

### Propagation to the symptom

```
oi[a]  (1 ULP)  → the normalised outInto + its log-scale
               → Ot/It per induced branch → the per-class dwell Ti / transition Nij / rootOcc
               → classMass  → α = α_w + n_c  → sampleDirichlet  → the resampled per-class π
               → cur_ll (the C-mixture target reads the per-class π)
```

### Why the trigger needed BOTH a realign and a profile move

The symptom is a **carried-`cur_ll`** difference, not a chain desync: both tiers stayed in exact lockstep on
`tree_height` / `total_tree_length` / `alignment_length` / `tree_distance` / `alignment_distance` on every
row, and `-o` was byte-identical in every configuration, before and after.

- With the mixture FROZEN the E-step never runs, so no occupancy is ever drawn ⇒ 0.
- With `mixProfileGibbs` alone (all structural moves zeroed) the E-step runs on the INPUT alignment only;
  the induced trees never change and the ULP never crossed a rounding boundary in 200 iterations ⇒ 0.
- A realign CHANGES the column set, hence the per-column induced trees (which nodes are present, therefore
  how many induced children the root has), so it feeds the E-step inputs it had not seen — and a later
  profile draw lands on the other side of a representable boundary. The first divergent row (38) is an
  accepted subtree realignment; the realign at 29 — also after the first profile accept — is clean.
- At DEFAULT move weights it is MASKED: `branchSlide` and `reattachMtm` RECOMPUTE `cur_ll` from the current
  state and heal the drift. Replace them with moves that only CARRY it and it amplifies through accept flips
  (6.0e-08 with `treeScale`, 1.9e-07 with `alignBranch`, 2.3e-06 at seed 1 over 200 iterations).

## The fix

One hunk in `rust/src/kernels/holmes_rubin.rs column_eig_contribs`: build the sibling product from `1.0`
and multiply `ov[ai]` in last, reproducing TS's expression operand-for-operand and operation-for-operation.

```rust
let mut sib_prod = 1.0f64;
for &s in &kids { if s != c { sib_prod *= msg[s as usize][ai]; } }
oi[ai] = ov[ai] * sib_prod;
```

There is no residual term left to differ: the operand LIST was already measured bit-identical on both tiers
(the isolation phase pinned `piCur`, `qclsC`, `in_v`/`It`, `log_scale_in`, `msg`, the branch order, `terms`,
`logZ_c` and `rootOcc`), so the grouping was the whole of the difference — which is why the result is
exactly `0.00e+0` and not merely smaller.

### ⛔ SCOPE — three consumers, TWO different authorities (documented in the code)

| Rust entry | TS counterpart | who is the reference | consequence for this fix |
|---|---|---|---|
| `holmes_rubin_mixture_estep` ← `engine/submodels/cmixture.rs` | `holmesRubinMixtureEStep`, called DIRECTLY (pure TS) by `ts/substmodels/cmixture.ts` | **TS** | the fix is REQUIRED |
| `holmes_rubin_mixdom_estep` ← `engine/mixdom.rs` | `holmesRubinMixDomEStep`, pure TS (`ts/substmodels/mixdom-train.ts`) | **TS** | the fix moves Rust ONTO TS (gate §A0-MixDom-3b) |
| `engine_holmes_rubin_estep_gtrmix` ← `engine/likelihood.rs` | reached via `holmesRubinGtrMixtureEStepAuto` over **WASM** | **Rust** | a RE-BASELINE: both tiers move together, and only stay cross-tier identical if `rust/pkg` is rebuilt in the same change |

**★ PLAN CORRECTION — the single-class `holmes_rubin_estep` must NOT get the same edit**, even though the
TS twin `holmesRubinEStep:167` has the identical `ov.map(… reduce(…, 1))` shape. TS **delegates** the
single-class E-step to this very Rust kernel over WASM (`holmesRubinEStepAuto`,
`ts/wasm/holmes-rubin-wasm.ts`); the pure-TS function is only the module-absent fallback. So Rust is the
authority there, the association is not a parity question, and re-associating would RE-BASELINE every
`--gtr` answer on BOTH tiers at once (TS's leg moves with it, through the wasm) for no parity gain. Left
alone, with the reason stated inline at the site. ⚠ A native-only A/B of that edit was reported as "178
trace rows / 5.2e-10 vs TS" — that is the stale-wasm trap below, not evidence of a defect, and it is NOT
re-measured here.

**★ PLAN CORRECTION — the "the fix breaks `--gtr --gamma 4`" report was a STALE-WASM artifact.** One
isolation pass measured `--gtr --gamma 4` going from exactly 0 to 39 rows / 4.88e-08 under the patch and
concluded the fix could not be right for both paths. That measurement compared a FIXED native binary
against a TS leg still loading the PRE-FIX `rust/pkg` — and TS reaches that path through WASM, i.e. through
the very function being changed. With `npm run build:wasm` in the same change the two legs move together
and `--gtr --gamma 4` is native == TS byte-identical again (verified below). **The lesson: any change under
`rust/src/` that TS reaches over WASM cannot be A/B'd by rebuilding the native binary alone.**

## Measured before / after

Native `--reproducible` (Audit tier) vs `npx tsx ts/cli/evolmoves.ts mcmc`, same flags, 4-taxon protein,
comparing the **`--trace --thinning 1` trace (every column) as well as `-o`**. Both legs rebuilt from the
same source in each column: BEFORE = clean HEAD native + HEAD `rust/pkg`; AFTER = fixed native + rebuilt
`rust/pkg`. `-o` was byte-identical in EVERY row of EVERY case, before and after.

### The canary family (`-m lg-c10.json --sample-cmixture`, `--weight-cmixture-profiles 1 --weight-cmixture-weights 0`)

| configuration | seed | iters | BEFORE (rows, first it, max \|Δ\|) | AFTER |
|---|---|---|---|---|
| **alignSubtree × profiles (the canary)** | 42 | 60 | 19, it 38, **1.4210854715202004e-14** | **0 — trace byte-identical** |
| alignNode × profiles | 42 | 60 | 1, it 60, 1.42e-14 | **0** |
| + `treeScale` (amplified) | 42 | 60 | 40, it 21, **6.018596820922539e-08** | **0** |
| + `alignBranch` (amplified) | 42 | 60 | 28, it 33, **1.9403735507239617e-07** | **0** |
| alignSubtree × profiles, seed 1 | 1 | 200 | 193, it 8, **2.2885025856567154e-06** | **0** |

### ★ BONUS, MEASURED — the MixDom parameter-training path was ALSO divergent, and is now exactly 0

`holmes_rubin_mixdom_estep` shares `column_eig_contribs`, and its TS counterpart
`holmesRubinMixDomEStep` is pure TS ⇒ TS is the reference there too. That path had an UNDIAGNOSED
native-vs-TS residual nobody had looked for, and the same one-hunk fix closes it:

| configuration (4-taxon protein, built-in LG, seed 13, 120 iters) | BEFORE | AFTER |
|---|---|---|
| **`--sample-mixdom`** (per-domain param training — calls the E-step) | **65 rows, first it 34, max 2.5579538487363607e-13** | **0 — trace byte-identical** |
| `--mixdom` (FIXED per-domain params — never calls the E-step) | 68 rows, first it 12, max 5.684341886080802e-14 | 68 rows, first it 12, max 5.684341886080802e-14 — **native byte-identical pre vs post** |

The `--mixdom` row is a FOURTH, SEPARATE, PRE-EXISTING residual: the pre-fix and post-fix native traces
for it are byte-identical (verified against a `git worktree` build of clean HEAD), so this fix neither
causes nor touches it, and the fixed-parameter MixDom path does not reach the E-step at all. Named here,
NOT guessed at.

> **★ ROOT-CAUSED (2026-10-31) — the `--mixdom` residual is the native d3f1 wire's `exch` round-trip, and
> it is NOT the E-step.** Isolated to `rust/src/models/mixdom_d3f1.rs mixdom_d3f1_term_wire`, which pushes
> `exch[a][b] = (sExch[a][b]·π_b)/π_b` and lets `build_gtr_q` recompute `Q_ab = exch·π_b`, i.e. the engine
> evaluates `((S·π_b)/π_b)·π_b` where TS's plain `--mixdom` evaluates `S·π_b` in ONE multiplication
> (`ts/io/mixdom-d3f1.ts mixDomParamsFromRaw`: `Q.setRate(a, b, S[a][b] * pi[b])`). That multiply-divide
> -multiply round-trip is lossy on **57 of 1140** d3f1 off-diagonal entries (5.0%, max rel 2.58e-16), so
> the two tiers peel against per-domain Q matrices differing by 1 ULP in 57 places. The wire comment's
> claim that the round-trip is "byte-for-byte with the TS CLI" holds for **`--sample-mixdom`** only —
> there TS seeds the `mixdom.*` slots via `mixDomSlotsFromParams` → `extractExchFlat` (the same `Q/π_b`
> round-trip) and rebuilds through `buildGtrRateMatrix`, so both tiers round-trip and agree. With plain
> `--mixdom` no slot is set, `mixDomParamsFromSlots` returns `base` unchanged, and TS never round-trips.
> Note the consequence: **TS itself returns two different values for the same model** depending on the
> flag, so a single native wire cannot match both. Confirmed with `engine_mixdom_forward_logz_ordered`
> (see `doc/findings/rust-port-mixdom-exch-roundtrip-2026-10-31.md`). All other d3f1 constants
> (κ_main, ν, λ/μ, ext, frag, π, sExch) are bit-identical across the two tiers.

### No other configuration moved

| configuration | BEFORE | AFTER |
|---|---|---|
| `--sample-cmixture` DEFAULT weights, 40 iters, seed 42 | 0 | 0 |
| `--sample-cmixture` DEFAULT weights, 200 iters, seed 42 | 0 | 0 |
| `--sample-cmixture` DEFAULT weights, 600 iters, seed 42 | 0 | 0 |
| `mixWeightGibbs` only, 200 iters | 0 | 0 |
| `mixProfileGibbs` only, 200 iters | 0 | 0 |
| `--sample-tkfdp` (the RAW class-weight convention guard) | 0 | 0 |
| plain TKF92, 200 iters | 0 | 0 |
| `--gamma 4`, 200 iters | 0 | 0 |
| `--gtr` (single-class — the kernel left alone) | 0 | 0 |
| **`--gtr --gamma 4`** (the re-baselined gtrmix path) | 0 | 0 |

Byte-level provenance of the re-baseline (pre-fix trace vs post-fix trace, each leg separately):
`gtr_plain` / `g4_only` / `plain` **byte-identical on BOTH legs**; `gtr_g4`, `gtr_i`, `gtr_ig4` **changed
on both legs together** (8398 / ~10217 / 1737 differing bytes) — i.e. the native and the WASM-backed TS leg
moved in lockstep, which is what makes `--gtr --gamma 4` still exactly 0.

## ⚠ A THIRD, SEPARATE residual — found at BASELINE, NOT caused by this fix; `--gtr --invariable` is now CLOSED, the `--gamma 4` variant is still OPEN

`--gtr --invariable` and `--gtr --invariable --gamma 4` are native-vs-TS divergent **on their own, at clean
HEAD, before this fix**, at the same 1-ULP scale:

| configuration | seed | iters | BEFORE | AFTER |
|---|---|---|---|---|
| `--gtr --invariable` | 42 | 200 | 17 rows, first it 41, 1.4210854715202004e-14 | **0 rows — CLOSED** |
| `--gtr --invariable --gamma 4` | 42 | 200 | 9 rows, first it 32, 1.4210854715202004e-14 | **3 rows (94/95/96), 1.4210854715202004e-14 — still open** |

> **★ CORRECTION (2026-10-31) — `--gtr --invariable` is CLOSED; the `--gamma 4` variant is DOWN to one
> state, not closed.** Re-measured at HEAD `59cd4fdc` (this fix landed), native `--reproducible` vs
> `npx tsx ts/cli/evolmoves.ts`, 4-taxon gapless protein, seed 42 × 200 iterations, `--thinning 1`:
> * **`--gtr --invariable` → 0 differing trace rows, `-o` byte-identical.** This residual is CLOSED by
>   the outside-association fix; the "still OPEN" framing of this section is STALE for it.
> * **`--gtr --invariable --gamma 4` → 3 differing rows (94, 95, 96 — one state), Δ = 1.4210854715202004e-14
>   = exactly 1 ULP at logL ≈ −69.627, every other trace column and `-o` byte-identical.** Still open,
>   but one state rather than nine, so the `p_inv = 0`-seed-window hypothesis above is NOT settled and
>   the 9-row figure must not be requoted.
>
> **★ CONFIRMED INDEPENDENTLY (2026-10-31, second measurement, during the `--mixdom` fix pass.)** Same
> fixture / seed 42 / 200 iterations / `--thinning 1`, native `--reproducible` vs `npx tsx`, with wasm and
> native rebuilt together: **`--gtr --invariable` → 0 differing rows, `-o` identical**;
> **`--gtr --invariable --gamma 4` → 3 differing rows (94, 95, 96), max |Δ| 1.4210854715202004e-14,
> first row 94 native `-69.62715001461602` vs TS `-69.62715001461603`, every other trace column and `-o`
> byte-identical.** Controls in the same batch, all **0** rows: plain TKF92, `--gamma 4`, `--gtr`,
> `--gtr --gamma 4`.
>
> ⚠ **A relayed claim that BOTH variants are "exactly 0 at seed 42 × 200 iterations" is WRONG for the
> `--gamma 4` variant** and must not be propagated — two independent measurements at this HEAD put it at
> 3 rows. Only the `--invariable`-without-`--gamma` cell is closed. (Recorded explicitly because the
> under-correction and the over-correction send the next investigator to opposite wrong places.)
>
> The 1-ULP scale and the single affected state make a 94-iteration GTR block-Gibbs accumulation at
> least as plausible as the trivial-mixture seed window. **Discriminating experiment nobody has run:**
> compare the two tiers' `(exch, freq)` vectors bit-for-bit at every accepted `freqBlockGibbs` /
> `exchBlockGibbs` iteration and find the first iteration at which they diverge; if they agree at
> iteration 94 the defect is in the +I peel, if they diverge earlier it is in the pooled E-step.

`--gtr` alone and `--gtr --gamma 4` are both exactly 0, so the discriminator is the INVARIANT class, not
the GTR block-Gibbs or the rate mixture as such. A plausible first place to look — explicitly a HYPOTHESIS,
not a finding — is the `p_inv = 0` seed window already named in CLAUDE.md (`MixtureCfg::is_trivial()` is
`p_inv <= 0 && gamma_k <= 1`, while the gaps-as-missing CSR is built with `C = block_count` from the
STRUCTURE flags), which makes the two tiers disagree about whether the mixture is trivial for exactly the
`--invariable` seed. It gets its own ticket and its own isolation pass, not a guess here.

## Verification tiers run

| tier | result |
|---|---|
| `npx jest native-cli-cmixture-class-weight-seed --runInBand` | **10/10 pass** (the inverted pin) |
| `npx jest native-cli- --runInBand` | **69 suites / 656 tests, 0 failures** |
| `npx jest engine-logsub-parity` (the engine backstop — the engine artifact changed) | see the commit message |
| `cargo test --release --features cli` | **246 pass / 0 fail** (200 in the lib) |
| `cargo clippy --features cli -- -D clippy::disallowed_methods` | clean |
| T4.2 golden fixtures | none covers GTR × a rate mixture (`mcmc/{base-dna,gtr,gamma4,gy94-codon}`) ⇒ no re-freeze |

## Gates

- `ts/__tests__/native-cli-cmixture-class-weight-seed.test.ts` — the `OPEN CANARY` describe is DELETED and
  its config, plus the four amplified siblings, are now ordinary parity cells asserting **exactly 0** rows /
  `max |Δ| === 0` / full-trace byte-identity / `-o` byte-identity, with the non-vacuity assertions kept
  (both the realign AND `mixProfileGibbs` must have ACCEPTED, read off TS's stderr acceptance table because
  the native prints nothing on a successful run). Full-trace byte-identity strictly subsumes the old
  lockstep-column assertion.
- `rust/src/kernels/holmes_rubin.rs` — the association is now documented as load-bearing at BOTH sites (the
  mixture one that must match TS, and the single-class one that must NOT be changed), and
  `column_eig_contribs`'s header carries the three-consumer authority table.
