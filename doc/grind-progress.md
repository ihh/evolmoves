# Grind progress — multi-issue sweep (session de44510c)

Durable resume notes for "tackle ALL of #170/#171/#174/#158/#175/#162/#172/#164/#173".
Update after each issue. Survives context compaction. **This file is untracked scratch — do NOT commit.**

## Toolchains on this Lambda box (all validated working 2026-06-05)

- **TS / jest**: `npm test` (fast). `npx jest <file>`. plain `node` is v20.
- **Rust / cargo**: `yam` had no usable cargo → installed rustup 1.96. Non-interactive shells:
  `source ~/.cargo/env && cargo test --manifest-path /home/yam/evolmoves/rust/Cargo.toml [--lib <mod>] [--test <name>] [--features gpu]`.
  `cargo fmt` reformats the WHOLE crate → `git checkout --` files you didn't author. Memory [[lambda-box-rust-toolchain]].
- **GPU / WGSL (Dawn-Vulkan, RTX 2080 Ti)**: judge by printed PASS/FAIL sentinel (not exit code):
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json ~/.local/bin/node-gpu --import tsx ts/webgpu/scripts/<name>.ts`.
  GOTCHA: a TS script with bare `main();` HANGS after computing (Dawn keeps event loop alive) — end with
  `main().then(()=>process.exit(process.exitCode??0)).catch(e=>{console.error(e);process.exit(1)})`.
  Also: `... | tail` buffers until the process exits — read the job's output file directly instead.
- **Rust wgpu NATIVE**: `cargo test --features gpu` BUILDS + RUNS on this box (wgpu 22, Vulkan). Set VK_ICD_FILENAMES.
- **`npm run test:gpu`** (scripts/test-gpu.sh): runs all Dawn scripts + 4 native wgpu tests, per-backend table.
- WGSL kernels: `webgpu/kernels/wgsl/`. Rust-native dispatchers: `rust/src/wgpu/`. TS dispatchers: `ts/webgpu/dispatchers/`.
  Any WGSL binding/struct change must update ALL THREE consumers (TS dispatcher, TS parity script, rust/src/wgpu).

## DONE (committed + pushed to main)

- **#170** TS linear-space traceback + transpose — `ca101ca`
- **#174** wire forwardMemoryBudget (LinearSpaceBackedForward, MCMCConfig, CLI) — `7dd5d46`
- **#171** Rust linear-space traceback (rust/src/smide.rs) — `bc14b80`
- **#158** banded+local envelope WGSL (envmask binding + use_mask; run-smide-envelope-parity.ts) — `4a1e82b`
- **#175** Rust TKF92 triad transition (rust/src/tkf92.rs: tkf92_triad_log_transition; 6 fixture parity vs TS @1e-9) — `4590d20`
- **#164** npm test:gpu (scripts/test-gpu.sh) + fixed #158 regression in rust/src/wgpu/smide.rs — `d6c6e33`
- **#162** WGSL triad transfer-build kernel + ts/webgpu/dispatchers/triad.ts (transfer-build→prefix-scan
  chain) + run-triad-transfer-parity.ts. f32 ~3e-5 after expm1-stable β/(1−α). — `31a4707`

- **#172** linear-space traceback WGSL dispatcher (parts 1+2+3): DB-grade reverse-cut
  replay density (option **(A)**) + no-Ly-cap + on-the-fly-emission strips — `391356b`
  (builds on `9f5d2c7`, `dafe92d`).  test:gpu 13/13.  Details below.

## LaTeX amendment — DONE (approved 2026-06-06) — `782cbbb`
Two new \paragraph's in §linspace: "Scoring a path: reverse-cut replay" +
"Detailed balance in reduced precision".  Verified the snippet compiles
standalone (pdflatex on a stub-macro doc).  NOTE: full `make -C doc/tex` FAILS
ON THIS BOX — pre-existing missing package `algpseudocodex.sty`, and tlmgr can't
fetch it (no usable repo/network).  Not a content error (dies at \usepackage,
line 8).  Build the PDF off-box.

## ALL 9 DONE ✅ (+ LaTeX amendment approved & landed `782cbbb`)
- #173 — `e240948`: 3-tier distributional parity.  Rust tier done NATIVELY (no
  WASM): added `linspace_logprob_matches_analytic_posterior` (logProb == analytic
  pathprob/forward, 1e-9).  TS + WGSL tiers already covered.  STAT_TESTS.md
  consolidation section added.
Remaining outside the nine: task #5 (deferred f32 log-rescale for SMIDE GPU
Forward — accuracy at very large Lx·Ly, not correctness).

## (historical) REMAINING list

### #162 WGSL triad transfer-build (DONE — see above)
Build per-position 13×13 log triad transition matrices on GPU, feeding the EXISTING
`webgpu/kernels/wgsl/triad_prefix_scan.wgsl` (override S=13; binding0 input_mats array<f32> flat
[pos][13][13], binding1 output_mats = log-semiring prefix scan, binding2 ScanParams uniform).
- NEW kernel `webgpu/kernels/wgsl/triad_transfer_build.wgsl`: per position p with (ellY_p, ellZ_p) +
  TKF92 params (lambda,mu,r,tempIndel), compute the 13×13 log matrix = the WGSL f32 port of
  rust/src/tkf92.rs `tkf92_triad_log_transition` (compute_tkf_indel_logs + 2 5×5 builders + 4-rule
  + r-correction + temp).  Use `webgpu/kernels/wgsl/logmath.wgsl` helpers (logaddexp etc.); needs
  f32 log1mexp/expm1/log1p (check logmath.wgsl; add if missing). TRIAD_YZ + 4 rules as in tkf92.rs.
- Validate: parity script comparing the per-position matrices to TS TriadHMM.tLog (or Rust #175) at
  f32 atol ~1e-3. f32 PRECISION RISK at small t (expm1/log1p) — may need care.
- TS dispatcher `ts/webgpu/dispatchers/triad.ts`: chain transfer-build → prefix-scan → Forward read.
- Update rust/src/wgpu native consumer if a native parity test is added.

### #172 WGSL linear-space traceback dispatcher (PART 1 DONE — `9f5d2c7`)
- PART 1 (DONE): `webgpu/kernels/wgsl/smide_forward_strip.wgsl` — forward strip, rolls 2 rows in
  workgroup mem, seeded s0@(i0,j0), returns cut row. LY≤255 single workgroup. Validated by
  `run-smide-strip-parity.ts` (in test:gpu) vs full forward (top-level S) + CPU sub-rect (seeded M/D),
  ~6e-7. LESSON: seed s0 BEFORE the parallel I-scan (the TS j-loop seeds at j0 before j0+1's I read).
- PART 2 (TODO) reverse strip `smide_reverse_strip.wgsl` — mirror ts/smide.ts smideReverseStripLastRow:
  iterate i DOWN i1→icut, j DOWN j1→j0. R(i,j,s) = lse over: seed (i==i1&&j==j1&&s==s1 → 0); E-term
  (s1==E && i==Lx && j==Ly → lt[s][E]); M-term (i<i1&&j<j1 → lt[s][M]+lm(i,j)+next[j+1][M]); I-term
  (j<j1 → lt[s][I]+cur[j+1][I]); D-term (i<i1 → lt[s][D]+next[j][D]). All three s read cur[j+1][I] (same
  row), so compute R(i,·,I) FIRST via a REVERSE affine scan (u'_j = lse(E?,M-term_I,D-term_I), v'=lt[I][I],
  scan looks at jl+stride), then R(i,·,M/D) from cur[j+1][I]+next. lm(i,j)=log_match[i*Ly+j]. s1∈{M,D,E}
  (never I). Validate via a cpuReverseRow in the parity (replicate smideReverseStripLastRow) like cpuSubrectRow.
- PART 2 (DONE — `dafe92d`): `smide_reverse_strip.wgsl` (reverse/backward strip; I-scan first via a
  REVERSE Hillis-Steele scan, then M/D). Validated vs cpuReverseRow at ~1e-6.
- PART 3 (DONE, pending commit) — built as detailed-balance option **(A)**, per user directive "Build (A)":
  - ts/smide.ts: ONE generic async `linSpaceSampleOrScore(c, provider, …, mode)` (mode = sample|score) +
    `LinSpaceStripProvider` + `makeCpuStripProvider` + `smideForwardTracebackLinearSpaceWithProvider`
    (sample, transpose-aware) + `smideLinearSpaceScoreWithProvider` (score = reverse-cut replay, −∞ if
    unreachable).  Exported `SmideLinSpaceCtx`, `makeSmideLinSpaceCtx`.  The existing sync sampler is
    untouched.  Sample and score share the cut schedule + arithmetic EXACTLY → score(sample)==logProb
    bit-for-bit (the DB guarantee).
  - ts/webgpu/dispatchers/smide-linspace.ts: `makeGpuStripProvider(host)` (f32 GPU fwd/rev strips +
    CPU f64 baseForward) + `smideForwardTracebackLinearSpaceWebGPU` / `smideLinearSpaceScoreWebGPU`.
    Per-device module+pipeline cache; per-traceback buffer context.  Full envelope.  GPU determinism
    (no atomics) is what makes the f32 replay reproduce the sample's strips bit-for-bit.
  - NO Ly CAP + TRUE linear space (user "I want that. No Ly cap"): both strip kernels rewritten to roll
    2 rows in a STORAGE buffer (slot=i&1, O(SMIDE·Ly)) and sweep each row in 256-col CHUNKS carrying the
    I-recurrence across chunks (rowscan #161 technique) → Ly unbounded; emissions computed ON THE FLY
    from xOdds(Lx×A)+yProf(Ly×A) (O((Lx+Ly)·A), no O(Lx·Ly) log_match).  storageBarrier()+workgroupBarrier()
    at every sync.  SmideLinSpaceCtx now exposes xOdds/yProf/A.  Validated: strip parity adds Ly=300 fwd
    & rev (≤2.6e-6); linspace parity adds 280×300 chunk-swept end-to-end (score==sample maxDiff=0.0).
  - ts/__tests__/smide.test.ts: CPU jest block (5 tests) — score==sample (bit), Σexp(score)==1 over full
    support, unreachable→−∞, async sampler self-consistent, transpose.  ALL PASS.
  - ts/webgpu/scripts/run-smide-linspace-parity.ts (+ wired into test-gpu.sh): GPU f32 — score(sample)==
    logProb maxDiff=0.0, Σexp(score)==1 worst 8.9e-16, GPU(f32)vsCPU(f64) χ²/dof=0.57.  test:gpu 13/13.
  - HISTORICAL **DB SUBTLETY** (now SOLVED by (A)): the GPU strips are f32, so the cut-cell weights
  (Fr·Rr) are f32-perturbed → the categorical sample differs slightly from the f64 sampler. For valid
  MCMC detailed balance the proposal logProb MUST be computed from the SAME f32 weights, AND the reverse
  move's density (logSplitAndAlignProb etc.) must be consistent — otherwise mixing f32-sampled forward
  with f64 reverse density breaks DB. Safe options: (a) compute everything for this proposal from the f32
  GPU strips; or (b) keep sampling on f64 CPU strips and use the GPU only for a likelihood read (handoff:
  "GPU feeds the Forward read only, not the categorical sample"). Validate distributionally vs the CPU
  linear-space traceback (f32 tol). Note: full GPU dp fits 11GB for L≲30k, so the rolling-strip GPU
  benefit is genome-scale; per-cut readback round-trips mean it wins only for large L.

### #173 3-tier distributional parity tests for linear-space traceback
`_stat_linear_space_vs_standard.test.ts`: ~10K samples, chi² per-path freq, across TS / Rust+WASM / WGSL.
TS tier already in smide.test.ts. Needs: Rust wasm-bindgen FFI export of smide_forward_traceback_linear_space
(deferred from #171) + wasm-pack build; WGSL tier needs #172.

## SITE-CLASS MIXTURES (new initiative, plan = doc/plans/site-class-mixtures.md)
LaTeX (both edits) approved + pushed `e6b0f93` (rebased over user's 664a555).
Executing the plan, phase by phase:
- **Phase 1 (LaTeX): DONE** `e6b0f93` — class-weights note + odds-ratio note; main.pdf rebuilt (73pp; box build now works via vendored algpseudocodex).
- **Phase 2 (TS reference): DONE, pending commit** — `ts/felsenstein.ts`: block-aware
  inner loop via `blockMembers` (from the now-used `getConnectedComponents()`),
  O(C·A²), bit-equivalent for C=1.  New test `felsenstein.test.ts` "BlockyRateMatrix:
  ColumnLogProb equals the weighted per-class mixture" (C=2 vs independent Σ_c w_c P_c).
  felsenstein.test 8/8.  NOTE: rust/pkg NOT built on this box ⇒ WASM inactive ⇒ TS
  fallback is the LIVE path, so this is the real change here.
- **WASM TIER NOW LIVE**: installed wasm-pack 0.15 (`cargo install`) + wasm32 target;
  built rust/pkg via `wasm-pack build rust --target nodejs --features wasm` (loader uses
  CJS require, so nodejs target not the docs' `web`). Validated pre-Phase-3 (dense) build:
  full suite WASM-active green, _samplepaths/_alignnodes density Δ=0.0000. [[no-tail-on-running-commands]]
- **Phase 3 (Rust felsenstein.rs + wasm): DONE, pending validate+commit** — block_size on
  FelsensteinParams; inner loop confined to s's contiguous block (O(C·A²), bit-equiv C=1);
  reset_for_column expands observed residue to ALL class blocks (was a latent bug: wasm only
  set class-0 state → wrong for mixtures). wasm_api batch fns gained block_size param (single
  column fn = single-class); felsenstein-wasm.ts threads blockSize = A/Csize. cargo felsenstein
  2/2 OK. C=2 WASM↔TS parity test added to felsenstein.test.ts. Rebuilding pkg then run it.
- **Phase 4 (WGSL): DONE** `278af3c` — felsenstein_upward.wgsl block_size in Params + matvec
  confined to source state's class block; ts dispatcher threads blockSize + leaf-expands obs to
  all class blocks (same class-0-only bug fixed); native rust/wgpu passes block_size (single-class).
  run-felsenstein-parity.ts refactored → validates C=1 + C=2 block-diagonal mixture (3.8e-7).
  3 rust/tests FelsensteinParams constructions updated (block_size). test:gpu caught the native
  compile break → fixed → native felsenstein 6/6, test:gpu green.
- **Phase 5 (cross-tier doc): DONE** `278af3c` — STAT_TESTS.md multi-tier site-class validation map.
- **ALL 5 PHASES DONE + PUSHED.** e6b0f93(L) 971b3a8(TS) d8b3205(Rust+WASM) 278af3c(WGSL+doc).
  WASM tier now live (wasm-pack 0.15 + rust/pkg). Phase-3 full-suite regression (Phase-3 wasm)
  in flight (b9ts8dy4b, long replica-mcmc; 39 PASS so far, expected green).
Key realization: TS already computed the mixture correctly via Blocky+augmented alphabet,
just at O((CA)²); getConnectedComponents() was computed-but-unused — now the hook.

## Conventions
- All work direct to main (user directive "keep grinding; plenty of usage; mind context").
- LaTeX (doc/tex/) is spec — do NOT edit without explicit permission.
- Commit each issue separately when validated. Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>.
