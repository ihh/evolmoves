# Session handoff — Lambda Labs (lambda.biowiki.org)

**Purpose.** Continue the WebGPU port (#161, #158, #162, #164) and the new
linear-space stochastic-traceback algorithm (#170–#174) on a Linux box with
NVIDIA GPU access, which should sidestep the Dawn-Metal flakiness that
blocked progress on the macOS dev box.

## Setup

```bash
cd ~/evolmoves
git pull origin main          # picks up 12 new commits up to 77a02e0
npm install                    # in case package-lock changed
cd rust && cargo build --release && cd ..
npm run test:webgpu            # baseline parity (should be all PASS under NVIDIA/Vulkan)
```

If `npm run test:webgpu` is all green, the Dawn-on-Linux/Vulkan path is
solid and we can push past the macOS-imposed MAX_LEN=100 cap on SMIDE.

## What's done (Phase 4 of the WebGPU port)

- `runMCMCAsync` + `runReplicaMCMCAsync` at full feature parity with the
  sync runners (all seven move types, snapshot/resume, prior terms,
  length/wall-clock caps, full trace, env-coords proposer, callbacks).
- CLI (`ts/cli/evolmoves.ts`) and SBC harness (`ts/experiments/sbc.ts`)
  migrated to async.
- WGSL dispatchers wired into production for SMIDE, Felsenstein,
  gap-block.  Triad prefix scan has a parity script + Rust dispatcher but
  no TS dispatcher (blocked on #162's transfer-build).
- LaTeX `§3.5.4 Linear-space stochastic Forward sampling` added (algorithm
  with M/D-only cut, configurable memory budget, Hirschberg + Miklós/Meyer
  citations).  Implementation tasks are #170–#174.

## Open work, in efficient-completion order

1. **#161 — Multi-workgroup SMIDE Pattern B for Ly > 255.**
   - On macOS Dawn-Metal: kernel segfaults flakily above max(Lx, Ly) ≈ 115
     even at the original 256-thread workgroup size.  Defensive cap
     `MAX_LEN = 100` in `ts/webgpu/dispatchers/smide.ts`.
   - On Linux NVIDIA/Vulkan: try lifting `MAX_LEN` first.  If the existing
     single-workgroup kernel handles L up to 255 cleanly, the cap is purely
     a Dawn-Metal artefact; document and lift.
   - For Ly > 255: implement block-scan kernel.  Sketch:
     - Split row scan into blocks of 256.  Each block runs Hillis-Steele
       internally.
     - Emit per-block carry pair `(u_block, v_block)` to a row-carry buffer.
     - Second pass: each block reads carry from preceding blocks (or a
       prefix-scan over the carries) and applies it to its scan output.
     - Inter-block synchronisation: separate dispatch per block-pass, or a
       single workgroup processing all blocks sequentially.
   - Validate via `run-smide-protein-parity.ts` at Lx = Ly = 300, 500, 1000.

2. **#158 — Banded + local envelope WGSL kernels.**
   - Add per-row `band_begin[]` / `band_end[]` storage buffer.
   - Gate per-thread cell writes on `j ∈ [begin_i, end_i)`.  Out-of-band
     cells stay at the NEG_INF init; scan still runs over all threads with
     out-of-band `u_j = NEG_INF` acting as identity.
   - For local envelope: per-(i, j, state) set-membership.  Pass an
     `envelope_mask[]` bit-array (or a sorted list of in-envelope cells per
     row).  Bit-array is simpler.
   - Production dispatcher in `ts/webgpu/dispatchers/smide.ts`: drop the
     `K !== Infinity ⇒ return null` and `envCoords !== null ⇒ return null`
     early-bails; instead, route to the banded/local variant when those
     are present.

3. **#175 — Rust port of TKF92 transition construction.**
   - Per `doc/plans/rust-port.md §13 step 2`: port the `TriadHMM`
     constructor (TKF91 base + r-correction → 13-state log-matrix) to
     `rust/src/tkf92.rs`.
   - This is the gate for #162.
   - Validate via existing TS↔Rust parity infrastructure (use a few oracle
     fixtures).

4. **#162 — WGSL triad transfer-build kernel.**
   - Inputs: per-position branch length pairs (i.e. an alignment-derived
     schedule), TKF92 model parameters.
   - Output: per-position 13×13 transition matrices, suitable input for
     the existing `triad_prefix_scan.wgsl`.
   - Pair with a TS dispatcher (`ts/webgpu/dispatchers/triad.ts`) that
     chains transfer-build + prefix-scan + Forward read.

5. **#170 — Linear-space traceback: TS implementation.**
   - `smideForwardTracebackLinearSpace` in `ts/smide.ts`.
   - `SmideForwardMatrix.traceback(rng, { memoryBudget?: number })` opt-in.
   - Default `memoryBudget = Infinity` ⇒ legacy behaviour.
   - LaTeX spec: §3.5.4 in `doc/tex/main.tex`.  M/D-only cuts (not I).
   - Envelope-aware via the existing `MakeEnvelope`.

6. **#171 — Linear-space traceback: Rust.**
   - Mirror of #170 in `rust/src/smide.rs`; wasm-bindgen export.

7. **#172 — Linear-space traceback: WGSL dispatcher.**
   - Forward + reverse strip DPs on GPU.  Recursion + cut sampling stays
     on f64 CPU (M-H acceptance is DB-sensitive).
   - Reverse strip kernel: either a new shader file, or run the forward
     kernel on the transposed alignment.  Decide during impl.

8. **#173 — Distributional parity tests.**
   - `_stat_linear_space_vs_standard.test.ts`: N ≈ 10K samples from
     both linear-space and standard tracebacks on small fixtures.
   - Chi² uniformity test on per-path empirical frequencies.
   - Three-tier (TS / Rust+WASM / WGSL).

9. **#174 — Wire memoryBudget through MCMC call sites.**
   - Surface through `SmideForwardMatrix.traceback` callers
     (`AlignNodes`, `AlignSubtree`, `PruneGraftAlign`, etc.).
   - Optional `MCMCConfig.forwardMemoryBudget` propagates to all SMIDE
     call sites; default Infinity preserves current chains.
   - CLI flag `--forward-memory-budget`.

10. **#164 — `make test-gpu` target.**
    - Single Make/npm target that runs all WebGPU parity scripts under
      both Dawn (Node) and Rust+wgpu native.
    - Reports pass/fail per kernel × per backend.

## Notes for the agent on Lambda

- **WGSL kernel source files** are at `webgpu/kernels/wgsl/`.  Same files
  consumed by TS-in-Node (Dawn), TS-in-browser, and Rust (`wgpu` crate).
- **Workload-size heuristics + defensive caps** live in
  `ts/webgpu/dispatchers/`.  Lift caps as the Linux GPU proves itself.
- **Verify tier:** TS f64 reference ↔ Rust+WASM f64 (atol=1e-9) ↔ WGSL f32
  (atol=1e-3).  Per-row max rescaling stabilises f32 in the Felsenstein
  kernel; NEG_INF saturation handles SMIDE.
- **M-H acceptance ratios stay on f64 CPU.**  GPU paths feed the final
  Forward log-likelihood read only — not the categorical sampling that
  determines accept/reject.
- **MEMORY** — the user's auto-memory directory is at
  `~/.claude/projects/-Users-yam-evolmoves/memory/`.  The Linux box won't
  have my macOS-side memory; pertinent context lives in:
  - `doc/plans/{rust-port,webgpu-port,competitive-platform-roadmap}.md`
  - `CLAUDE.md` (project conventions)
  - this file
  - the existing parity scripts in `ts/webgpu/scripts/` — read them
    before writing new ones; they have buffer-layout patterns the
    new kernels should reuse.
- **AWS creds** — the `tkf-gpu` profile is configured on Lambda for
  resuming SBC / oracle work after the WGSL port is done.  Do NOT use
  env-var credentials.  `aws sts get-caller-identity` to verify profile.

## How the macOS dev session is leaving things

- 24 tasks closed in the previous session (Phase 4 stages 5a–5j plus
  cleanup).  Task list is up-to-date as of commit `77a02e0`.
- 9 tasks pending: #161 (in_progress), #158, #162, #170–#175 (new), #164.
- LaTeX is built and ships at 71 pages, 614 kB.

## Smoke check after `git pull`

```bash
npm run test:webgpu      # all parity scripts
npm test                 # Jest suite (skip _stat_, _diag_, _ultrastat_)
```

If both green, you're good to start on #161.
