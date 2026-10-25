# INC-O6 — GPU-resident native engine: increment ladder

*Phase-2 perf, native-only. Companion to `rust-port-optimization-phase.md` (item 27). Every GPU increment is
the **ledger-GPU / throughput tier** (f32, never audit); DB is re-proven directly against the Rust engine's
own move loop via `--sample-histories` flux-balance, NOT inherited from the 0.00e+0 native↔wasm parity proof.
Produced by the `gpu-resident-engine-scoping` workflow (wf_d6958f58), grounded in the live source 2026-10-25.*

---

## 0. Ground truth: what is and isn't ready

**The stated gate for INC-O6 (P2 engine-in-Rust + P3 runner-in-Rust) IS satisfied.** The engine and native
runner are fully Rust: `engine_move_chain_inner` (`run.rs:1041`) → `step` (`state.rs:1589`) → `run_move`
(`state.rs:2063`) → `apply_score_accept` (`target.rs:382`), single value-consumption point
`log_accept = hr + (new_ll−cur_ll) + (new_prior−cur_prior)`, `accept_draw = rng.random().ln() < log_accept`
(`target.rs:405-409`). `new_ll = engine_likelihood = substitution-Felsenstein + indel + trait`
(`target.rs:244-249`). So INC-O6 is unblocked by its stated dependency — but the end-to-end wiring is greenfield.

**Exists and value-correct:** a real native wgpu host (`wgpu_host.rs:29-61`, `--features gpu`, `wgpu_host()`
→`None` on no-GPU); 5 native dispatchers (`rust/src/wgpu/{felsenstein,smide,mixdom,dynfield,triad_prefix_scan}.rs`,
upload→dispatch→readback→upcast, parity-tested atol 1e-3 in `rust/tests/wgpu_*_parity.rs`); **`wgpu/felsenstein.rs`
already batches over `n_columns` and returns per-column logProb — exactly `log_sub_history`'s shape**
(`felsenstein.rs:52,76`); a shared 20-shader WGSL corpus (`webgpu/kernels/wgsl/*.wgsl`) consumed identically by
browser / Node-Dawn / Rust via `include_str!`.

**NOT ready (the real prerequisites to build):**
1. **No engine↔GPU call seam** — zero `wgpu`/`wgpu_host` refs in `src/engine|runner|kernels|models` (one doc
   comment); dispatchers invoked only from `tests/`.
2. **`ExecMode::GpuF32` is a dead enum variant** (`exec_mode.rs:38-41`) — never `set_mode`'d; CLI sets only
   Audit/Throughput via `set_reproducible` (`main.rs:45-55`); no reader branches on it.
3. **No Rust-side gpu-policy** — `neither/felsenstein/both` lives only in TS (`ts/gpu-policy.ts`).
4. **No GPU-resident state** — every dispatcher is per-call upload→dispatch→readback-scalar; no persistent
   device buffer across moves (`webgpu-port.md §11` deferred).
5. **No up-down/outside-sweep WGSL** — kernel #2 (the ~80%-of-a-reattach-move sweep) has only its INSIDE pass
   (`felsenstein_upward.wgsl`); the preorder/outside pass + per-edge directional read-out is unwritten.
6. Dispatch-size heuristic hardcoded (no measured crossover).
7. `ExecMode`→ledger tier not threaded (deferred P3; only matters once native runs post ledger blocks).

---

## 1. Honest Amdahl ceiling + crossover (expectations)

- **Move-mix-dependent:** reattach ≈80% up-down sweep (kernel #2); joint-align ≈80% Forward+Felsenstein
  (#1+#3); param-slide ≈100% CPU bookkeeping + ONE cheap re-score. GPU-accelerable fraction ~70–80%
  reattach/align-heavy, **<25% slide-heavy** (`webgpu-port.md §8`, `kernel-perf-profile-2026-07-13.md:41`).
- **End-to-end ceiling: ~2× at small-tree → 5–20× only at protein scale** (L≥300, M≥500, |T|≤30).
- **Crossover: CPU wins below C≈500 columns / Lx,Ly<64** (per-dispatch overhead ~5–20µs native). **The
  existing `engine_chain.rs` benches sit BELOW this — O6 shows no win there; protein-scale fixtures required.**
- **Instruction-count Amdahl overstates it** — the ~80%/483M-Ir sweep figures are callgrind Ir; the sweep is
  dense-FP, high-IPC, cache-resident ⇒ instruction-share ≫ cycle-share. **Budget against measured wall-clock.**
- **O6a bottom line:** offloading kernel #1 alone moves branch-length/param-slide/joint-align re-scores at
  protein scale but **barely touches a reattach-heavy chain** (kernel #2, untouched until O6c/d). O6a is the
  *seam-proving* milestone with a modest measurable win — NOT the headline number.

---

## 2. Increment ladder

### O6-PRE — GPU scaffolding (the ONLY bit-neutral increment) — ★ SHIPPED (47536434, 2026-10-25)
- Shipped INERT: `is_gpu()` + `GpuPolicy{Neither,Felsenstein,Both}` global (default Neither) + readers in
  `numerics/exec_mode.rs`; CLI `--gpu` (default neither) in `dispatch()` sets the policy + `ExecMode::GpuF32`
  + refuses `--gpu …--reproducible` (contradictory). grep-confirmed NO engine consumer ⇒ byte-identical; gates
  = cargo 160/160 + CLI smokes (bad-token/contradiction/accept). Decision locked: GPU-f32 throughput tier
  (full win; GPU values may feed the accept; DB re-proven by flux-balance; kernels deterministic-for-fixed-input).
- **Scope:** thread `ExecMode::GpuF32` through `set_mode`/`mode()`; add Rust `GpuPolicy{Neither,Felsenstein,Both}`
  mirroring `ts/gpu-policy.ts`, **`Neither` (CPU-pin) default**; `is_gpu()` reader + a `GpuProvider` trait seam
  near `engine_likelihood` (`target.rs:244`) defaulting to CPU; CLI `--gpu <neither|felsenstein|both>` (default
  neither) + reuse `wgpu_host()`. No kernel wired.
- **Risk:** bit-neutral (default Neither ⇒ collapses to the existing CPU branch).
- **Gate:** full engine-logsub-parity backstop **1012/1012 @ 0.00e+0**; cargo; `--gpu neither` byte-identical.
- **Dependency:** none.

### O6a — ★ FIRST MEASURABLE WIN: Felsenstein-peel offload for the full-tree substitution re-score
- **Why first:** kernel #1 `log_sub_history` (`likelihood.rs:742`, loop `:756-769`) is the only hot kernel whose
  shader + native dispatcher + column-batching + 1e-3 parity test ALL already exist. No new shader, no resident
  state.
- **Scope:** behind `is_gpu()`, replace the per-column `column_log_prob_probspace` loop with ONE batched
  `felsenstein_log_col_prob` dispatch over all columns → per-column f32 logProb → **upcast f64 → sum on CPU**.
  Inputs assembled CPU-side as today. CPU fallback when no GPU or C below crossover.
- **Risk:** **changes-numerics — genuine-target-change (GPU-f32).** f32 perturbs `new_ll` ~1e-3 ⇒ the sampled
  posterior is the GPU-f32 tier's target, not bit-identical. The real DB threat is **reduction
  NON-DETERMINISM** (same state → two f32 sums ⇒ broken reversibility) ⇒ the dispatcher MUST be deterministic
  for a fixed input (fixed shader reduction order).
- **Gate:** kernel |Δ|<1e-3 vs the f64 oracle (A=4 & A=20) + a determinism check (same input twice ⇒
  bit-identical f32) + chain DB flux re-proof under `--gpu felsenstein --sample-histories` (maxDev<0.5).
- **Dependency:** O6-PRE.

### O6b — Resident invariant inputs (cut per-move upload)
Keep move-invariant device buffers resident (leaf init, topology, `log_pi`); re-upload only branch-matrix block
+ column indices. Lowers the C-crossover. changes-numerics (same GPU-f32 target; validate resident==fresh f32).
Dep: O6a.

### O6c — ★ Up-down / outside-sweep WGSL shader (the big greenfield piece)
Write + validate the NEW outside/preorder shader completing kernel #2 (inside reuses `felsenstein_upward.wgsl`;
new shader = preorder walk `felsenstein_probspace.rs:478-541` emitting per-node `down`/`restAtP` prob+scale via
`pull_up_prob_into`). Unlocks the #1 reattach kernel + realign edge-peel — the real protein headline.
changes-numerics. Gate: per-column `(down,restAtP)` vs f64 oracle |Δ|<1e-3 + determinism (no chain/DB yet).
Dep: O6b.

### O6d — Wire the up-down sweep into the carried-CLV reattach scorer + realign edge-peel
Behind `is_gpu()`, replace the sweep in `score_edge`'s `up_down_cache` fill (`carried_clv.rs:830-834`) + the
rayon-column edge-peel closures (`align/kernels.rs:301/362`). Dispatch once per reattach direction (candidate
fan-out = cheap O(cols) CPU combine; BMTR N-candidates = nested column≫candidate batch). `pick_proportional_log`
/ `attach_log_hr_likelihood` / accept stay CPU. **The 5–20× protein reattach/align win.** changes-numerics.
Gate: inherited kernel parity + reattach-heavy DB flux re-proof under `--gpu both` (4/6/8 × DNA/protein,
maxDev<0.5, non-vacuous). Dep: O6c.

### O6e — SMIDE 2D Forward offload for align/realign proposal
Route `align_nodes`' Forward through the existing SMIDE dispatcher (`wgpu/smide.rs:48`,
`smide_forward_rowscan.wgsl`). **Constraint:** native dispatcher is full-envelope, `ly+1<=256` ⇒ banded/local/
long falls back to CPU. Traceback + Hastings stay CPU. changes-numerics. Gate: parity (full-env, ly≤255) + DB
re-proof on an align-heavy run. Dep: O6b.

### O6f — Mixture / augmented-alphabet (C·A) coverage
Extend Felsenstein + up-down shaders to the block-diagonal augmented layout (+Γ/+I, CAT, codon; A→C·A).
changes-numerics. Gate: parity across {+Γ,+I+Γ}×codon + sampled-mixture DB re-proof. Dep: O6d.

### O6g — Resident engine state across moves (single submit/move)
`webgpu-port.md §11`'s deferred step: CLVs/scratch on device across moves, one submit/move, read back only the
M-H scalar. Hardest correctness surface (device-state coherency across history surgery). changes-numerics.
Gate: parity + full mixed-move DB re-proof + resident==per-move value-equivalence. Dep: O6d+O6e. **See Decision 2.**

### O6h — Multi-GPU: one chain per device (DECISION-GATED, deferred)
Native device-selection to pin one chain/rung per RTX 2080 Ti (Dawn can't — always PCI 68). Orchestration-risk
(per-chain numerics unchanged). **Explicit Phase-2 NON-GOAL / open decision — needs Ian (Decision 3).** Dep: O6g.

---

## 3. Open DECISION points for Ian

1. **f32-accept-flip DB posture (BLOCKS O6a shipping a chain).** A `--gpu` run is the **GPU-f32 throughput
   tier** sampling a ~1e-3-perturbed posterior, DB re-proven by flux-balance against the GPU chain's own move
   loop — NOT bit-identical to the CPU audit chain, NEVER audit-ledger-eligible. The non-negotiable technical
   requirement: **GPU kernels must be deterministic for a fixed input** (the DB threat is reduction
   non-determinism, not f32 bias). **Decide:** accept a perturbed-target throughput tier as the contract, OR
   force the accept re-score back to f64-on-CPU (which guts the win for param-slide-heavy chains whose entire
   cost IS that re-score)?
2. **Resident-CLV vs per-move-dispatch (gates O6g scope).** Stop at per-move dispatch (ship O6a–O6f, measure,
   decide) or commit to resident state now?
3. **Multi-GPU device selection (gates O6h).** Build it at all? (Default rec: keep replica-PT on CPU, one GPU
   per single chain only if wanted.)
4. **GpuF32→ledger threading scope.** Only needed if native GPU runs will POST ledger blocks. If GPU is
   throughput-only-for-local-speed, defer the `ExecMode`→`RunSummary.tier` wire-format entirely.

---

## 4. Web-path guardrail (holds across the whole ladder)

Every native-GPU increment sits behind `cfg(not(target_arch="wasm32"))` + `--features gpu`; **wasm never links
it.** The shared `webgpu/kernels/wgsl/*.wgsl` semantics must not change — the new up-down shader (O6c) is
ADDITIVE; any native-only variant (push constants, SHADER_F64, subgroups, raised limits) must keep a WGSL
baseline twin passing the shared fixture packs at ~1e-3, else it silently diverges EvolBrew's browser path.
New `required_features`/`limits` go on the NATIVE `DeviceDescriptor` only, never the wasm/browser device
request. wgpu 22.1 pinned; native caps bumps widen the Tint/Dawn/wgpu skew hazard — keep native extras opt-in.
