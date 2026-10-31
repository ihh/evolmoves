# `--mixdom` native-vs-TS residual — ROOT-CAUSED **and FIXED**: the d3f1 wire's lossy `exch = (S·π_b)/π_b` round-trip

**Date** 2026-10-31 · **Isolated at HEAD** `59cd4fdc` · **FIXED** in the follow-up commit
(`rust/src/models/mixdom_d3f1.rs`, one expression) · **Status CLOSED at exactly `0.00e+0`** on 9
configurations — see "The fix, measured" below.

## Verdict

The plain `--mixdom` native-vs-TS trace divergence is a **static per-state evaluation difference**, caused
by **one structural asymmetry in how the two tiers construct the per-domain d3f1 rate matrix**:

| tier | per-domain `Q_ab` (a≠b) |
|---|---|
| TS (`ts/io/mixdom-d3f1.ts` `mixDomParamsFromRaw`) | `Q.setRate(a, b, S[a][b] * pi[b])` — **one multiplication** |
| native (`rust/src/models/mixdom_d3f1.rs` `mixdom_d3f1_term_wire` → `build_gtr_q`) | `exch = (S[a][b]·π_b)/π_b`, then `Q_ab = exch·π_b` — **multiply, divide, multiply** |

That round-trip is lossy in IEEE-754 on **57 of 1140** d3f1 off-diagonal entries (**5.0%**, max relative
error **2.576e-16** ≈ 1 ULP; `S` is exactly symmetric, 0 violations, so both triangles and the
`setNegativeDiagonal` row sums inherit the perturbation). The two tiers therefore peel the MixDom
substitution emission `logU(l,d)` against per-domain Q matrices that differ by 1 ULP in 57 places.

**Scope — this is a plain-`--mixdom`-only defect.** The wire comment's claim that the round-trip is
"byte-for-byte with the TS CLI (which builds Q then extracts exch the same way)" is true for
**`--sample-mixdom`**: there TS seeds the `mixdom.*` slots via `mixDomSlotsFromParams` →
`extractExchFlat` (the identical `Q[a][b]/pi[b]` round-trip) and rebuilds via `buildGtrRateMatrix`, so
both tiers round-trip and agree exactly. With plain `--mixdom` no slot is set, `mixDomParamsFromSlots`
returns `base` unchanged, and TS never round-trips.

⚠ **A consequence the fix must confront: TS itself returns two different values for the same model**
depending on the flag. On fixture `v2` below, TS plain `--mixdom` = `-85.09648931563106` while TS
`--sample-mixdom` = `-85.09648931563092` (the native value). One native wire cannot match both, so the
fix is a genuine fork — either make the wire conditional on `train`, or remove the asymmetry on the TS
side so `--mixdom` and `--sample-mixdom` agree with each other.

**RESOLVED as the conditional wire** (see "The fix, measured"): the native reproduces, per path, exactly
which expression the TS reference evaluates. **Unifying TS's two producers is deliberately NOT done here**
— it would re-baseline whichever TS path changed, and no bit-identity goal requires it. It is left as a
named open question for Ian (`\secref{mixdom}`'s spec says `Q^{(d)} = S^{(d)}π^{(d)}`, RAW, i.e. the plain
path is the spec-faithful producer; the sampled path's round-trip is an artifact of routing a
given-as-`(S,π)` model through a GTR `(exch, freq)` slot encoding, and it is inert once the slides move).

## Reproduction (first-hand, at HEAD `59cd4fdc`)

Fixture `fx.sto` (4-taxon gapless protein):

```
# STOCKHOLM 1.0
#=GF NH ((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;
A arndcqeghi
B ardcqeghik
C arndqeghik
D arndcqehik
//
```

```
rust/target/release/evolmoves --reproducible mcmc -i fx.sto --mixdom --seed 42 \
    --iterations 200 --thinning 1 --trace nat.trace -o nat.sto
npx tsx ts/cli/evolmoves.ts          mcmc -i fx.sto --mixdom --seed 42 \
    --iterations 200 --thinning 1 --trace ts.trace  -o ts.sto
```

Independently reproduced three times (isolation pass, orchestrator, fix pass) to the last digit:
**181 of 200 trace rows differ, first at iteration 7, max |Δ| = 2.273737e-13. `-o` byte-identical, and
every non-`log_likelihood` trace column byte-identical** (tree height / tree length / alignment length /
both distances) — the trajectories are in exact structural lockstep.

### ULP scale — an ACCUMULATION, not one rounding

logL ranges `-160.56 … -84.57`, so 1 ULP ≈ 1.42e-14 (exponent 6). The divergence is an exact integer
multiple of the ULP at every row: **first divergence = 1 ULP (it 7); maximum = 16 ULP** (it 41, logL
`-97.682083759217036`). Histogram of per-row ULP counts: `{1:45, 2:32, 3:18, 4:17, 5:6, 6:6, 8:7, 9:8,
10:8, 12:8, 14:11, 15:10, 16:5}`.

### It is NOT a monotone carried drift, and NOT move-type-specific

19 rows are **exactly equal** (1–6, 104–105, 111–113, 170–172, 196–200), including rows reached by
accepted moves — so the difference is not an accumulating carried `cur_ll`. TS recomputes `currentLL`
fully on every accept (`ts/mcmc-runner.ts:4784` `currentLL = await evalLL(current)` for the realign
family; `:4679` `currentLL = proposal.newLL` for treeScale/branchSlide), so each traced value is a fresh
full evaluation of that state. The "accumulation" is therefore **within one evaluation** (57 perturbed Q
entries × a 20-letter peel over every column), not across iterations; whether it survives the final
rounding is state-dependent, which is why some rows read exactly 0.

Iteration 7 is a **Node realignment (Redelings-Suchard)** — the first *accepted* move that changes the
MSA (the 2 earlier `alignBranch` accepts at iterations ≤6 were MSA no-ops: `alignment_length` stays 40
and logL is unchanged). So "first divergent iteration 7" marks **the first state change**, not the first
appearance of the defect: the pristine state's evaluation happens to round identically.

## The decisive experiments

### 1. Static, not move-path

Restarting **both** tiers from an evolved state with zero moves reproduces the divergence at trace row 1
(the initial evaluation):

| restart state | native row 1 | TS row 1 |
|---|---|---|
| it 7 | `-100.7337974518095` | `-100.73379745180964` |
| it 10 | `-98.26558202245673` | `-98.26558202245687` |
| it 18 | `-98.032308546609` | `-98.0323085466092` |
| it 41 | `-97.68208375921704` | `-97.68208375921726` |

### 2. MixDom-owned, not the base likelihood

The same evolved state **without** `--mixdom` is byte-identical: `st10.sto` plain gives
`-98.17562624722402` on both tiers; `w1.sto` plain gives `-63.869349238624004` on both.

### 3. Causality — the `exch` encoding alone flips it

`ts/experiments/_probe_mixdom_exch.ts` (temporary instrumentation, since deleted) called the existing
wasm export `engine_mixdom_forward_logz_ordered` with the **same** history, ψ and leaf names, varying
only the `exch` encoding, against TS `mixdomForwardLogZForOrdering` on `loadMixDomD3f1()`:

| fixture | TS | engine, `exch = RAW S` | engine, `exch = (S·π_b)/π_b` |
|---|---|---|---|
| `x3` (3 leaves, 2 cols) | `-17.725203261943822` | **identical** | `-17.725203261943825` (Δ 3.55e-15) |
| `st10` (4 leaves, gapped) | `-98.26558202245687` | **identical** | `-98.26558202245673` (Δ 1.42e-13) |
| `v2` (4 leaves, gapless) | `-85.09648931563106` | **identical** | `-85.09648931563092` (Δ 1.42e-13) |
| `w1` (3 leaves, deg-3 root) | `-75.57806887725472` | **identical** | `-75.5780688772546` (Δ 1.28e-13) |

With the raw `S` the engine is **bit-identical to TS on every fixture**; with the round-trip it
reproduces the **native CLI's exact bits** (compare `st10`/`v2`/`w1` against the CLI numbers above).

### 4. Predicted scope confirmed

`--sample-mixdom` — where TS round-trips too — is byte-identical on all three fixtures, and TS's value
*moves to* the native one (`v2`: both `-85.09648931563092`; `w1`: both `-75.5780688772546`).

### 5. No second asymmetry in the wire

Every other d3f1 constant is bit-for-bit equal between `ts/io/mixdom-d3f1.data.ts` and
`rust/src/models/mixdom_d3f1.rs`: `kappaMain`, `domWeights`, `domIns`, `domDel`, `extMatrix`,
`fragWeights`, `pi`, and all 1200 `sExch` entries.

## Ruled out

Experiment 3 holds the history, ψ, leaf names and all other wire fields fixed, so the following are
**positively excluded** as contributors to this residual (the engine is bit-identical to TS once `exch`
matches): the MixDom block-G sweep and inter-block Forward association; the per-domain Felsenstein
emission peel (`column_log_prob_probspace` vs TS `ColumnLogProb`); the TKF91 conditional matrices and the
virtual root-edge singlet; `logExt`/`logNotext`/`logFrag`; the column ordering and `profile_id`
same-profile test; the ψ-reconcile and its Hastings term; the prior fold / `sumPrior` order; the move
path (experiment 1 uses zero moves); and the MixDom parameter-training E-step
(`holmes_rubin_mixdom_estep`) — plain `--mixdom` never reaches it, and `--sample-mixdom`, which does, is
already exactly 0.

Also retracted en route, so it is not repeated: **root degree is not the discriminator.** A 3-leaf
degree-2-root fixture initially matched, which looked like a signal, but an equal-sized degree-2 fixture
(`x1`) differs. Matching rows are rounding luck, and any hypothesis keyed on which fixtures match is
unsound.

## The fix, measured

`rust/src/models/mixdom_d3f1.rs` `mixdom_d3f1_term_wire`, one expression, gating on the `train: bool` the
function already takes:

```rust
exch.push(if train { (s[a * A + b] * pi[b]) / pi[b] } else { s[a * A + b] });
```

**Why this is exactly `0`, not merely smaller.** With `exch = S_ab`, `build_gtr_q(exch, freq, false)`
computes `q[a][b] = fl(S_ab·π_b)` and `q[b][a] = fl(S_ab·π_a)`; TS's `Q.setRate(a, b, S[a][b]*pi[b])` over
all ordered `a≠b` computes `fl(S_ab·π_b)` and `fl(S_ba·π_a)`, and `S` is **bitwise exactly symmetric**
(0 violations in 1200 entries), so `S_ba ≡ S_ab` and the two tiers' off-diagonal Q arrays are *the same
bits*, not merely close. `setNegativeDiagonal` then sums identical summands in the identical `j`-ascending
order. Feeding identical Q into a pipeline that experiment 3 already proved bit-identical gives identical
bits. The `train` arm is the *same expression* the old code evaluated (`let q = s*pi; q/pi`), so the
`--sample-mixdom` path is bit-identical by construction, not by luck.

**Measured after the fix** (native `--reproducible` vs `npx tsx ts/cli/evolmoves.ts`, DEFAULT move weights,
`--thinning 1`, wasm + native rebuilt together, `find rust/src -newer rust/pkg/evolmoves_bg.wasm -name
'*.rs'` empty). `uniqLL` = distinct logL values in the trace (the per-case non-vacuity: the chain moved).

| configuration | fixture | seed | iters | differing rows | max \|Δ\| | trace bytes | `-o` | uniqLL |
|---|---|---|---|---|---|---|---|---|
| `--mixdom` (the canary) | `fx` | 42 | 200 | **0** (was 181) | **0.00e+0** (was 2.273737e-13) | identical | identical | 53 |
| `--mixdom` | `fx` | 42 | 60 | **0** | 0.00e+0 | identical | identical | 15 |
| `--mixdom` | `fx` | 7 | 200 | **0** | 0.00e+0 | identical | identical | 77 |
| `--mixdom` | `fx` | 11 | 400 | **0** | 0.00e+0 | identical | identical | 115 |
| `--mixdom` | `gp` (gapped, deg-3 root) | 3 | 150 | **0** | 0.00e+0 | identical | identical | 47 |
| `--mixdom` | `gp` | 42 | 300 | **0** | 0.00e+0 | identical | identical | 80 |
| `--sample-mixdom` | `fx` | 42 | 120 | **0** | 0.00e+0 | identical | identical | 47 |
| `--sample-mixdom` | `fx` | 42 | 200 | **0** | 0.00e+0 | identical | identical | 77 |
| `--sample-mixdom` | `gp` | 11 | 120 | **0** | 0.00e+0 | identical | identical | 58 |

`gp` = `((A:0.5,B:0.7)P:0.3,(C:0.6,D:0.9)Q:0.4,E:0.8)R;` over 5 gapped 12-column protein rows.

**Provenance, so "the legs moved together" cannot be the explanation.** Pre-fix vs post-fix, same command:
the **TS** trace and `-o` are **BYTE-IDENTICAL** (no TS re-baseline, and the wasm rebuild changed nothing on
that leg); the **native** trace **DIFFERS** (the fix is non-vacuous); and the post-fix **native** trace is
**BYTE-IDENTICAL to the PRE-fix TS trace** — i.e. the native moved onto TS, which is the only direction a
faithful-port fix may move.

**No other configuration moved** (same fixture, seed 42 × 200 iterations, `--thinning 1`): plain TKF92 0,
`--gamma 4` 0, `--gtr` 0, `--gtr --gamma 4` 0, `--gtr --invariable` 0. The one remaining divergent cell in
the neighbourhood is `--gtr --invariable --gamma 4` (3 rows at iterations 94/95/96, Δ 1.4210854715202004e-14,
`-o` identical) — unrelated to MixDom and tracked in
`rust-port-cmixture-holmes-rubin-outside-association-2026-10-30.md`.

## The gate, and the two blind spots it closes

`ts/__tests__/native-cli-mixdom-exch-parity.test.ts` (7 tests, all green): native binary vs the **TS CLI**,
DEFAULT move weights, comparing `--trace --thinning 1` byte-for-byte **and** asserting the per-iteration
logL max \|Δ\| is exactly 0, plus `-o`; 6 cases (4 × `--mixdom` incl. two seeds / two fixtures / a 60-iter
short run, 2 × `--sample-mixdom`) and a non-vacuity backstop read off the TS acceptance table (the native
prints nothing on success) requiring all three realign moves **and** `mixdom.resampleOrdering` to be both
proposed and accepted.

Why the existing gates could not see this:
* **`native-cli-parity.test.ts` N9-mixdom** is a TWO-HOP (native binary vs `engine_run_mcmc_native` — both
  legs the same Rust engine) fed a TS-built reference wire that *itself* round-tripped, and it asserts only
  on `-o`, where a 1-ULP `cur_ll` shift flips no accept at N=60. It passed with **and** without the fix.
  ⇒ repaired here to build `exch` from the RAW `MIXDOM_D3F1_RAW.sExch` when `train=false`, so it now pins
  the correct wire per path.
* **`engine-logsub-parity` §A0-MixDom-2a** feeds the SAME `exch` array to both `buildGtrRateMatrix` and the
  wire, so the encoding can never disagree there. Left as-is (it gates the forward kernel, not the asset);
  31 MixDom parity tests re-run green.

## Verification tiers run

| tier | result |
|---|---|
| `npx jest native-cli-mixdom-exch-parity --runInBand` | **7/7 pass** (the new gate) |
| `npx jest native-cli-parity -t "N9-mixdom"` | **2/2 pass** (repaired per-path reference wire) |
| `npx jest native-cli-resume-mixdom native-cli-resume-cross-tier native-cli-owner-caps native-cli-combination-matrix native-cli-summed-out --runInBand` | **131/131 pass** |
| `npx jest mixdom` (TS tier, `_stat_`/native-cli excluded) | **48/48 pass, 7 suites** |
| `npx jest engine-logsub-parity -t "MixDom"` | **31/31 pass** |
| `npm run typecheck` | clean |
| `cargo test --release --features cli` | **246 passed / 0 failed** (sum over all test binaries) |

The full ~93-min `engine-logsub-parity` backstop is a **formality for this diff** and was not re-run:
`mixdom_d3f1_term_wire` is referenced only by `rust/src/bin/evolmoves/` (grep: `models/mod.rs`,
`bin/evolmoves/main.rs`, `bin/evolmoves/commands/mcmc.rs`), has no wasm export and no cargo test, and the
backstop builds its own `MixDomParams` in TS — so no engine kernel and no wasm-reachable path changed. The
31-test MixDom subset was run instead.
