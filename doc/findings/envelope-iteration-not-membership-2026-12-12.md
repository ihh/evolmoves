# The alignment envelope was MASKED per cell, never ITERATED — measured 3-17 % occupancy

2026-12-12.  Prompted by Ian: *"visits?  The alignment envelopes are designed so as to be fast to
iterate over.  They shouldn't need to be calling visits all the time."*

That reading is correct, and the code says so in its own comments.

## 1.  What the enveloped Forward actually did

`rust/src/kernels/smide_probspace.rs build_probspace_forward_matrix_enveloped` — the DP every banded
/ minimal-realign / local realign goes through — sized BOTH of its loops at the full
`(lx+1) × (ly+1)` rectangle and masked each cell:

```rust
for i in 0..=lx {
    for j in 0..=ly {                                  // ← the FULL rectangle
        if i > 0 && j > 0 && env.visits(iu, ju, STATE_M) { … }
        if j > 0          && env.visits(iu, ju, STATE_I) { … }
        if i > 0          && env.visits(iu, ju, STATE_D) { … }
        if f[base]     > row_max { row_max = f[base]; }         // ← also full-rectangle
        …
    }
    …
    for j in 0..=ly { f[base] *= inv; … }                       // ← also full-rectangle
}
```

`env` is `&dyn Envelope`, so each `visits` is a VIRTUAL call that cannot inline.  Three of them per
cell, plus a 3-way row-max compare and a 3-way rescale multiply, on every cell of the rectangle.

## 2.  The band is 3-17 % occupied — MEASURED

Instrumented build, BB12029 (12 taxa, LG), `--weight-nnia 1 --minimal-realign-envelope`, the first
twelve enveloped Forwards of the chain:

```text
  lx   ly     rect     live   occupancy
 375  339   383520    16756      4.37 %
 338  339   345780    10264      2.97 %
 475  489   699720    70214     10.03 %
 487  489   717360    72024     10.04 %
 414  485   605070   103923     17.18 %
 476  485   695466    44706      6.43 %
```

So ~83-97 % of the loop iterations were on cells that are never written and carry no mass.

## 3.  ⛔ A per-row `[jlo, jhi)` hull does NOT fix it — also MEASURED

The obvious repair is to bound the inner loop by each row's first and last live column.  That was my
first plan, and the measurement REFUTED it:

```text
  occupancy   hull_occupancy   hull_tightness   non-contiguous lanes
     4.37 %          94.39 %           4.63 %                  1128
     2.97 %          94.39 %           3.14 %                  1017
    10.03 %          97.79 %          10.26 %                  1428
    17.18 %          93.30 %          18.41 %                  1245
```

The hull covers **93-98 %** of the rectangle.  ★ The reason is structural: `CoordEnvelope` stores
per-`y` ranges over `x`, so the band is contiguous along **i per j** and a sparse scatter along **j
per i** — 1000-1500 non-contiguous lanes per call.  ⇒ the band has to be TRANSPOSED, not hulled.

## 4.  The accessor already existed, on both tiers, with no consumer

`ts/envelope.ts` carries `coordBounds?: { xbegin, xend, xreach }` with the comment that it is
exposed *"to the band-compact / accelerated Forward"*.  ✔ MEASURED: its ONLY consumer is
`requireFullEnvelope`, an assertion.  The Rust port dropped the field from the trait entirely, and
`grep` for any read of `params_begin` outside `envelope.rs` returns NOTHING.  The Rust kernel's own
header meanwhile asserts *"A genuinely banded envelope is the band-compact path (it loops the
contiguous `xbegin[j]..xend[j]` band directly)"* — **that path did not exist**.  Pattern 8: a comment
asserting a property the code does not have.

## 5.  The fix

`Envelope::coord_band() -> Option<CoordBandRef>` (default `None`; `CoordEnvelope` returns its three
row vectors).  The enveloped Forward transposes the band into a per-`i` CSR of live `j` ONCE, in
O(live) integer work with no virtual call, then iterates it — compute, row-max and rescale alike.
The per-lane predicate is `CoordEnvelope::visits` inlined verbatim as plain integer compares.

✔ **BYTE-IDENTICAL by construction, not by measurement**: a cell outside the band is never written
either way, so it keeps its `vec![0.0]` init — it cannot raise `row_max` (a strict `>` from `0.0`)
and `0.0 * inv == 0.0` for the finite positive `inv` the guard admits.

⚠ **SCOPE, stated rather than implied.**  `band_env` returns `None` at the default
`band_width = Infinity` with no pins, so the DEFAULT full-envelope chain takes
`build_probspace_forward_matrix` and never called `visits` at all.  **This fix does not speed up the
default chain.**  It applies to `--minimal-realign-envelope`, to a finite `--band-width`, and (via
the unchanged generic arm) not at all to `--local-envelope`, whose `LocalAlignmentEnvelope` is a
banded inner + a `HashSet` MPSP outer and exposes no single band.

⚠ Two SIBLING full-rectangle sweeps are NAMED, not fixed, and the reason is their call graph rather
than a judgement.  The log-space `SmideForwardMatrix` masks a full rectangle too, but it is already
GENERIC over the envelope (so its predicate at least inlines) and ✔ `grep`: its only callers are
`wasm_api.rs` and tests.  The linear-space traceback's `scan_lane` pays **3 × O(rect) virtual
`visits` at ctx-build time** — the same defect moved out of the hot loop rather than removed — and
✔ `grep`: its only caller is `wasm_api.rs`.  Neither is on the native align path, so neither was
costing a chain anything; both become worth doing if the wasm tier is ever profiled.

## 6.  Gates

**✔ BYTE-IDENTICAL, MEASURED: 8 of 8 configurations**, HEAD binary vs §X4 binary, `-o` AND the full
`--trace --thinning 1`, 40-60 iterations, seed 7, all non-vacuous (12-13 distinct `logL`):

```text
  full-default        out=SAME  trace=SAME    (no band ⇒ the §X4 arm is not even entered)
  minenv              out=SAME  trace=SAME
  band20              out=SAME  trace=SAME
  band20-minenv       out=SAME  trace=SAME
  band8               out=SAME  trace=SAME
  localenv            out=SAME  trace=SAME    (LocalAlignmentEnvelope ⇒ the generic arm)
  localenv-band20     out=SAME  trace=SAME
  nnia-only-minenv    out=SAME  trace=SAME
```

**✔ IN-CRATE BITWISE GATE** `probspace_band_compact_is_bit_identical_to_the_masked_sweep`: runs the
SAME inputs through BOTH arms and compares the WHOLE retained state — every `f` cell, every
`cum_scale` entry, `log_forward_internal` — by `to_bits()`, over 48 fixtures (2 alphabets × 7 sizes
incl. `lx=0`/`ly=0` × up to 4 band shapes incl. the §X2 minimal-realign band).  A test-only
`MaskOnly` wrapper, whose sole effect is not to expose `coord_band()`, forces the generic arm.
⚠ It carries its OWN non-vacuity floor — at least 8 fixtures must confine to under half the
rectangle — so it cannot pass by comparing two full sweeps.

### ✔ PROVEN TO BITE — three perturbations of the band-compact arm, each turns the gate RED

```text
  A. the span drops the trailing-D staircase (`hi = e` instead of `e.max(reach)`)   FAILED
  B. the D lane loses its staircase clause   (`vis_d = in_be`)                       FAILED
  C. the CSR rows are filled in DESCENDING j (breaks the I lane's `j-1` read)        FAILED
```

C is the one worth keeping: the I lane reads `f[i][j-1]` of the SAME row, so each row's `j` list
must be SORTED.  It is, because the transpose walks `j` ascending — but nothing about the CSR
*shape* forces that, so the ordering is a property the gate has to pin.
All three were restored BYTE-EXACT (`cmp` clean) before any gate was run.

### Cross-tier: the wasm digests are UNMOVED

Engine source moved and `wasm_api.rs` calls the changed function, so this owes — and carries — a wasm
rebuild + `WASM-PROVENANCE.json` regenerated in the SAME commit.  ✔ `npm run test:wasm-tier`:
**4 of 4 digest-bearing cells verified against the FROZEN values, 0 failures**
(`base-dna 3596ac42a66ac461`, `gtr 7d3889835a8ff161`, `gamma4 b7433192cb17366e`,
`gy94-codon fafbebd36331e822`; the 3 refusal cells run no chain and are skipped by name).
★ That is the strongest available cross-tier evidence that the transpose moved no bit.

### Other gates

cargo FAST **848 passed / 0 failed** (+1 over the 847 baseline = the new cell) · `golden verify` exit 0
`KNOWN DEFECT=3 OK=41` **unmoved** · both clippy det-math seam-gates 0 errors · typecheck 0.

## 7.  Measured effect

Callgrind, HEAD binary vs §X4 binary, BB12029, `nniAlign`-only, 12 iterations, seed 7.  Ir is a
deterministic instruction count, so these need no CPU isolation.

```text
  minimal-realign envelope        HEAD            X4           ratio
    Envelope::visits           110,349,460        46,044        2396×
    enveloped Forward (self)   187,257,339    74,097,083         2.53×
    the two together               297.6 M        74.1 M         4.02×
    whole process            2,586,005,977 2,363,057,807        −8.62 %

  --band-width 20                 HEAD            X4           ratio
    Envelope::visits            82,111,973        32,828        2501×
    enveloped Forward (self)   132,565,758    95,398,000         1.39×
    the two together               214.7 M        95.4 M         2.25×
    whole process            2,281,335,720 2,164,635,426        −5.12 %
```

⚠ The two configurations run DIFFERENT chains, so their absolute Ir is not comparable to each other
— only HEAD-vs-X4 within a configuration is.

★ `visits` does not go to zero, and the residual is the right SHAPE — ✔ CHECKED, not assumed.
After this change exactly TWO native call sites remain, both in `engine/align/kernels.rs`, and
NEITHER walks a grid: `:647` is the §X1 reverse-path membership guard, which iterates the state path
`phi_mx` (O(path length)), and `:1296` is a per-step successor check inside a traceback.  ~46 K /
~33 K is what per-path work costs.  ⚠ A ZERO there would have meant the reverse-path guard had been
lost, which is a DB-relevant regression, not a win.

⚠ Per attempt that is **18.6 M Ir** off a minimal-envelope `nniAlign` attempt previously measured at
~193.6 M — about **9.6 %** of the attempt.  Real, and not transformative: the alignment DP's
remaining gap to BAli-Phy is arithmetic on the live cells, which this does not touch.

## 8.  ★★ The F2.10 pin was buying NOTHING — measured, and now it buys 8.6 %

The reason this matters more than the speedup.  Four cells, same binary pair, `nniAlign`-only,
12 iterations, seed 7 — the pin OFF (full envelope) against the pin ON:

```text
              full envelope     minimal envelope      the pin saves
    HEAD      2,586,483,133       2,585,614,478          0.034 %   (     868,655 Ir)
    FIXED     2,586,063,641       2,363,252,374          8.616 %   ( 222,811,267 Ir)
```

⛔⛔ **At HEAD the F2.10 pin saved 0.034 % — nothing.**  The earlier figure of −3 % was measured on
the full move mix; isolated to the move the pin actually governs it is ~zero.  So the pre-§X4
position was not "a cost win offset by a mixing loss": it was a **3× RFdist/sec LOSS
([[minimal-envelope-topology-mixing-loss]]: 0.34×) in exchange for nothing measurable**.  The
enveloped DP kernel's 43 % saving never reached the bottom line, because the masked sweep paid
full-rectangle overhead to find a 3-17 % band.

★ The `full envelope` column is the CONTROL and it behaves: HEAD 2,586,483,133 vs FIXED
2,586,063,641 is **0.016 %** on a path the change does not touch (`band_env` returns `None` at
`band_width = ∞` with no pins ⇒ the non-enveloped builder).  That is code-layout noise, an order of
magnitude below the signal.

⚠ **THE VERDICT ON F2.10 DOES NOT FLIP, and should not be reported as if it had.**  8.6 % cheaper
per attempt against 0.34× RFdist/sec is still a bad trade — the standing rule is that a move-proposal
change is judged on RFdist/sec, never on cost ([[minimal-envelope-topology-mixing-loss]]).  What
changed is that the cost side is now REAL, so a pin variant that recovers most of the mixing would be
a genuine net win where before it could not have been.

## 9.  What this says about the DISCRIMINATING-PIN follow-up

The pin set confines the realign DP to **3-17 % of the rectangle**.  That is the same fact, seen
from the cost side, as the mixing loss already measured for the minimal envelope (acceptance
halving; `RF/accept` collapsing to the NNI-scale 2.00): the pins leave the realign almost no
freedom, which is why it both runs cheap and mixes badly.

⇒ the DISCRIMINATING-PIN proposal (pin only columns whose substitution log-odds clear a threshold,
releasing the ambiguous ones) now has a measured budget: occupancy could rise three- to fivefold and
the enveloped DP would still sit well under the full-envelope cost — the more so now that it no
longer pays full-rectangle overhead to iterate a 5 % band.
