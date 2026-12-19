//! INC-O0c (Phase-2 gate) — the engine's SEMANTIC execution mode.
//!
//! `ExecMode` is the 3-value semantic mode the Phase-2 optimization plan (`rust-port.md §6`,
//! `rust-port-optimization-phase.md` INC-O0c) pins the parity gate to:
//!   - [`ExecMode::Audit`] (the DEFAULT): every numeric path reproduces the TS expression tree
//!     bit-for-bit — the reversible-exp matmul uses the deterministic `detgemm::matmul_abt_rowmajor`
//!     (wide::f64x4, fixed combine, no FMA ⇒ native⇔wasm bit-identical, ledger-safe).  The
//!     `engine-logsub-parity` suite + the INC-O0b cross-engine trajectory hash MUST stay exactly
//!     0.00e+0 on this mode.
//!   - [`ExecMode::Throughput`]: CPU-f64 but the audit-build's op order MAY be reassociated / SIMD-
//!     horizontally-reduced for speed (INC-O3+).  A reordered CPU-f64 run is no more cross-engine
//!     reproducible than a GPU run, so the ledger projects it to the STATISTICAL trust class.
//!     ★ **This is the native CLI's DEFAULT** since the #154 flip; `--reproducible` (alias `--ledger`)
//!     is what selects `Audit`.  The LIB default stays `Audit`, so wasm/TS and every non-CLI embedder
//!     are unaffected — `main.rs` is the sole `set_reproducible` caller.
//!     ⚠ Throughput is NO LONGER "≡ Audit's matmul": INC-O2c/O3 landed real `!is_audit()` numeric
//!     branches (e.g. `dot_fast_reassoc` in the up-down sweep).  MEASURED 2026-11-05 on the four
//!     frozen golden cells: the per-move trajectory digest differs 4/4, `trace.tsv` differs 2/4
//!     (first divergence at rows 31-32, max |ΔlogL| 1.42e-14), and `out.sto` differs 0/4 — i.e. the
//!     tiers disagree in `log_hr` bits WITHOUT flipping an accept on short chains.  Do not infer
//!     tier equivalence from an identical `out.sto`; the instruments are strictly ordered
//!     digest > trace > `out.sto`.  (`--fast` is a DEPRECATED PARSE-ONLY NO-OP and selects nothing.)
//!   - [`ExecMode::GpuF32`]: f32 on-device, throughput-only, NEVER the audit tier (INC-O6).
//!     ⚠ It IS settable from the native CLI (`main.rs` sets it whenever `--gpu` is not `neither`) —
//!     the previous claim here that it is "unreachable in the native CLI today" is STALE and misled a
//!     tier audit.  But SETTING the mode is not OFFLOADING: on a `--features cli` (non-`gpu`) build
//!     the only consumer is `#[cfg(feature = "gpu")]`-compiled-out, so `--gpu` is accepted with exit 0
//!     and empty stderr and is byte-identical to plain Throughput.  Offload additionally requires
//!     `msa.len() >= GPU_FELS_MIN_COLS` (pinned at 500; its setter has no caller and no CLI flag),
//!     a single-class `block_size == a`, an identity obs table, and a live `wgpu_host()` — and only
//!     `gpu_felsenstein()` has a call site (`gpu_smide()` has none, so `--gpu both` ≡
//!     `--gpu felsenstein`).  A GPU measurement taken with the canonical binary is a guaranteed
//!     FALSE NULL that looks like a successful run.
//!
//! **This module is the SINGLE SOURCE** of the reversible-exp matmul mode: `detgemm::is_reproducible()`
//! derives `mode() == Audit`, so there is one authority (not two drifting booleans).  At the default
//! `Audit` the sole mode-dependent path (`matexp::ReversibleExp::exp_at`) takes exactly today's
//! reproducible branch ⇒ O0c is **bit-neutral by construction** (nothing NEW branches on the mode; the
//! detgemm branch already existed and is unchanged).  The 2-value ledger-trust projection lives TS-side
//! (`ts/ledger/exec-mode.ts` `execModeToLedgerTier`); `LedgerTier` stays binary (audit→wasm-f64,
//! throughput/gpu-f32→gpu-f32) — this is a many-to-one map, NOT a widening of `LedgerTier`.

use std::sync::atomic::{AtomicU8, Ordering};

/// The engine's semantic execution mode.  `Default` = [`ExecMode::Audit`] (bit-identical, ledger-safe).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ExecMode {
    /// Bit-identical to the TS spec + native⇔wasm reproducible.  The parity gate pins here.
    #[default]
    Audit,
    /// CPU-f64, speed over cross-engine bit-reproducibility (INC-O3+).  The native CLI's DEFAULT
    /// (#154); genuinely differs from `Audit` in `log_hr` bits (INC-O2c/O3 `!is_audit()` branches).
    Throughput,
    /// f32 on-device (INC-O6); throughput-only, never the audit tier.  Settable from the native CLI
    /// via `--gpu`, but offload needs a `gpu`-feature build + a ≥500-column single-class fixture.
    GpuF32,
}

impl ExecMode {
    #[inline]
    fn as_u8(self) -> u8 {
        match self {
            ExecMode::Audit => 0,
            ExecMode::Throughput => 1,
            ExecMode::GpuF32 => 2,
        }
    }
    #[inline]
    fn from_u8(v: u8) -> ExecMode {
        match v {
            1 => ExecMode::Throughput,
            2 => ExecMode::GpuF32,
            _ => ExecMode::Audit,
        }
    }
    /// Whether this mode keeps the bit-identical (native⇔wasm reproducible, ledger-safe) numeric
    /// order.  Only `Audit` does; `Throughput`/`GpuF32` are the statistical/non-reproducible class.
    #[inline]
    pub fn is_audit(self) -> bool {
        self == ExecMode::Audit
    }
}

static MODE: AtomicU8 = AtomicU8::new(0); // ExecMode::Audit as u8

/// Set the global execution mode.  Call once at startup (the native CLI does this from `--fast` /
/// `--reproducible`).  Drives `detgemm::is_reproducible()` (= `mode().is_audit()`) as the single source.
pub fn set_mode(m: ExecMode) {
    MODE.store(m.as_u8(), Ordering::Relaxed);
}

/// The current global execution mode.  Defaults to [`ExecMode::Audit`].
pub fn mode() -> ExecMode {
    ExecMode::from_u8(MODE.load(Ordering::Relaxed))
}

/// `true` iff the engine is in the GPU-f32 tier ([`ExecMode::GpuF32`]) — i.e. GPU kernels may supply
/// Felsenstein/Forward VALUES to the move loop.  The M-H accept / Hastings / RNG / history surgery stay on
/// the deterministic CPU engine regardless; this only gates where the VALUES come from.
#[inline]
pub fn is_gpu() -> bool {
    mode() == ExecMode::GpuF32
}

// ===== INC-O6 GpuPolicy (the native mirror of ts/gpu-policy.ts) =====
//
// Which kernels may offload to the GPU, independent of (but coupled at the CLI to) `ExecMode`.  The NATIVE
// engine default is `Neither` (CPU-pin — GPU is strictly OPT-IN via `--gpu`); the browser/web path sets its
// own policy through `ts/gpu-policy.ts` (TS default `both`) and never reads this Rust global.  `Felsenstein ⊂
// Both` (both ⇒ felsenstein kernels AND the SMIDE Forward), matching the TS semantics.

/// Which kernels may use the GPU (mirror of the `ts/gpu-policy.ts` `GpuPolicy` union).  `Neither` = all-CPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum GpuPolicy {
    /// All CPU — no engine kernel touches the GPU.  The native default; set via `set_gpu_policy` from the
    /// CLI `--gpu` boundary only (an in-memory global, NOT an environment variable).
    #[default]
    Neither,
    /// The Felsenstein peel (+ the triad-gap block DP) may use the GPU; the SMIDE Forward stays CPU.
    Felsenstein,
    /// Additionally the SMIDE Forward uses the GPU.
    Both,
}

impl GpuPolicy {
    #[inline]
    fn as_u8(self) -> u8 {
        match self {
            GpuPolicy::Neither => 0,
            GpuPolicy::Felsenstein => 1,
            GpuPolicy::Both => 2,
        }
    }
    #[inline]
    fn from_u8(v: u8) -> GpuPolicy {
        match v {
            1 => GpuPolicy::Felsenstein,
            2 => GpuPolicy::Both,
            _ => GpuPolicy::Neither,
        }
    }
    /// Parse the CLI token (`neither|felsenstein|both`); `None` on an unknown token.
    pub fn parse(s: &str) -> Option<GpuPolicy> {
        match s {
            "neither" => Some(GpuPolicy::Neither),
            "felsenstein" => Some(GpuPolicy::Felsenstein),
            "both" => Some(GpuPolicy::Both),
            _ => None,
        }
    }
}

static GPU_POLICY: AtomicU8 = AtomicU8::new(0); // GpuPolicy::Neither as u8

/// Set the global GPU policy (the native CLI does this from `--gpu` once at startup).  Default `Neither`.
/// What the GPU Felsenstein gate actually DID, recorded on its first evaluation.
///
/// ⛔ **Because "asked for the GPU and silently got the CPU" is the same defect as "asked for the GPU
/// on a build that has none", one layer down — and it is the one that survives on a machine that DOES
/// have a GPU.**  ✔ MEASURED on 2× RTX 2080 Ti with a `--features 'cli gpu'` binary: `--gpu
/// felsenstein` produced output BYTE-IDENTICAL to a plain run at 10 columns AND at 600, exit 0,
/// stderr 0 bytes, while the wgpu device demonstrably comes up (`wgpu_host_can_run_an_identity_kernel`
/// passes).  Four preconditions can decline the offload and the user was told about none of them.
///
/// The engine's job here is to RECORD (one relaxed atomic, set once); the CLI's job is to REPORT.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GpuOffload {
    /// The gate was never reached — no peel ran, or the policy was off.
    NotTried,
    /// The device ran the peel.
    Offloaded,
    /// The obs table is not the identity (IUPAC / extended alphabet): the device kernel's
    /// `init_likelihood` is a plain one-hot and cannot express an ambiguity expansion.
    NonIdentityObsTable,
    /// A rate/profile MIXTURE (`block_size = C·A`): the dispatcher is the single-class kernel.
    Mixture,
    /// Fewer columns than the crossover — the dispatch would cost more than it saves.
    BelowCrossover,
    /// No wgpu adapter/device could be opened.
    NoDevice,
}

static GPU_OFFLOAD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Record the gate's outcome.  FIRST writer wins, so one line describes the run rather than the last
/// peel; a later success does not erase an earlier decline, which is the direction that matters (the
/// user wants to know the offload was not universal).
pub fn note_gpu_offload(v: GpuOffload) {
    let code = match v {
        GpuOffload::NotTried => 0,
        GpuOffload::Offloaded => 1,
        GpuOffload::NonIdentityObsTable => 2,
        GpuOffload::Mixture => 3,
        GpuOffload::BelowCrossover => 4,
        GpuOffload::NoDevice => 5,
    };
    let _ = GPU_OFFLOAD.compare_exchange(
        0,
        code,
        std::sync::atomic::Ordering::Relaxed,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// The recorded outcome, as a user-facing sentence — or `None` when the gate was never reached.
pub fn gpu_offload_note() -> Option<&'static str> {
    match GPU_OFFLOAD.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Some("the GPU ran the Felsenstein peel"),
        2 => Some(
            "the CPU ran it: this alignment needs an EXTENDED observation table (IUPAC / ambiguity \
             codes), and the device kernel's init_likelihood is a plain one-hot",
        ),
        3 => Some(
            "the CPU ran it: this is a rate/profile MIXTURE (block_size = C·A) and the device \
             dispatcher is the single-class kernel",
        ),
        4 => Some(
            "the CPU ran it: the alignment is below the column crossover, where the dispatch costs \
             more than it saves",
        ),
        5 => Some("the CPU ran it: no wgpu adapter/device could be opened"),
        _ => None,
    }
}

/// The column crossover above which a Felsenstein peel is dispatched to the device.
///
/// ⚠ Exposed so the CLI can REPORT it (a number in a message a user can act on beats a number only
/// the source knows).  Its SETTER still has no caller and no flag — a separate, named gap.
pub const GPU_FELS_MIN_COLS_DEFAULT: usize = 500;

/// Was this binary compiled with the GPU host (`--features gpu`)?
///
/// ⛔ **The single source for "can this build actually offload?", so the CLI cannot answer it with a
/// drifting copy.**  Every GPU consumer is `#[cfg(feature = "gpu")]`, so on a plain `--features cli`
/// build `--gpu felsenstein|both` sets a policy nothing reads — MEASURED: the output is
/// BYTE-IDENTICAL to a run with no flag at all, exit 0, **stderr 0 bytes**.  That is a silent
/// fallback, which this project forbids, and it is worse than a slow run: a GPU measurement taken
/// with the canonical binary is a guaranteed FALSE NULL that looks like a successful run.
///
/// ⚠ It lives HERE rather than in `main.rs` because the `[[bin]]` and the lib are the same package
/// and would each have their own `cfg!`, i.e. two answers that agree only by habit.  The consumers
/// are in this crate, so the answer is too.
pub fn gpu_compiled_in() -> bool {
    cfg!(feature = "gpu")
}

pub fn set_gpu_policy(p: GpuPolicy) {
    GPU_POLICY.store(p.as_u8(), Ordering::Relaxed);
}

/// The current global GPU policy.  Defaults to [`GpuPolicy::Neither`] (CPU-pin).
pub fn gpu_policy() -> GpuPolicy {
    GpuPolicy::from_u8(GPU_POLICY.load(Ordering::Relaxed))
}

/// `true` iff the Felsenstein peel may offload to the GPU (`Felsenstein` or `Both`).  Consumers ALSO require
/// a live `wgpu_host()` + an above-crossover problem size; this is just the policy gate.
#[inline]
pub fn gpu_felsenstein() -> bool {
    matches!(gpu_policy(), GpuPolicy::Felsenstein | GpuPolicy::Both)
}

/// `true` iff the SMIDE Forward may offload to the GPU (`Both` only).
#[inline]
pub fn gpu_smide() -> bool {
    gpu_policy() == GpuPolicy::Both
}

// A process-wide lock serializing the tests that MUTATE the global ExecMode atomic against the
// reproducibility-sensitive engine tests that READ it (e.g. `engine_move_chain_runs_natively`, which runs
// the engine twice and asserts an identical trajectory digest).  Without it, cargo's parallel test runner
// can interleave a `set_mode(Throughput)` between the two engine calls ⇒ a spurious digest mismatch.
// Any test that depends on the default-Audit global must hold the process-global lock.
//
// ★ That "any test must…" sentence was a HAND-MAINTAINED DISCIPLINE, and it had already drifted: the
// `updown_sweep_throughput_db_neutral_vs_audit` test in `kernels/felsenstein_probspace.rs` mutated the
// mode WITHOUT taking the lock, so it raced the four engine tests that DID take it.  A lock only works if
// every party takes it, and the race was latent — it surfaced only when two unrelated tests were added
// and cargo's scheduling shifted (digest `7c42cce0c62e9fcf` vs `730b7f7c2ae8bfef`).  Use
// [`ExecModeGuard`] instead of a bare `set_mode` in tests: it takes the lock AND restores `Audit` on
// drop, so neither obligation can be forgotten.
#[cfg(test)]
pub(crate) static PROCESS_GLOBAL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// ⛔⛔ **THE lock is for EVERY mutable PROCESS global, not just this one — and the generalisation is
/// what the incident above was missing.**  ✔ MEASURED (I11): `src/` holds **16** module-level mutable
/// globals, and for a long time exactly ONE of them — [`ExecMode`] — had an RAII guard.  Its sibling
/// `EDGE_PEEL_PAR_MODE` (`engine/topology/carried_clv.rs`) is also a `static AtomicU8`, is also mutated
/// by a test, and restored with a BARE call whose line sits before the assert, in the SAME FILE where
/// six tests take this lock.  ⇒ a panic in either of its two chains leaked a non-default scheduling
/// mode into every later test on that thread, and nothing serialised it against them.
///
/// ⇒ a test that mutates ANY process global takes THIS lock, through that global's own RAII guard.
/// The name says so, so the next global cannot read the sentence as being about `ExecMode` alone.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn process_global_test_lock() -> std::sync::MutexGuard<'static, ()> {
    PROCESS_GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// RAII test guard for the process-global [`ExecMode`]: holds [`PROCESS_GLOBAL_TEST_LOCK`] for its whole
/// lifetime and restores [`ExecMode::Audit`] on drop.
///
/// This is the ONLY way a test should touch the global mode.  A bare `set_mode` in a test is a race
/// against every reproducibility-sensitive reader (and a leak of a non-default mode into whatever runs
/// next); the guard makes both obligations structural instead of a comment.  A reader test that merely
/// needs the Audit default takes [`ExecModeGuard::audit`].
#[cfg(test)]
pub(crate) struct ExecModeGuard(std::sync::MutexGuard<'static, ()>);

#[cfg(test)]
impl ExecModeGuard {
    /// Hold the lock at the DEFAULT Audit mode — for a test that only READS the global (the engine
    /// trajectory/digest tests).
    pub(crate) fn audit() -> Self {
        Self::new(ExecMode::Audit)
    }

    /// Hold the lock and set `m` — for a test that deliberately exercises a non-default mode.
    pub(crate) fn new(m: ExecMode) -> Self {
        let g = process_global_test_lock();
        set_mode(m);
        Self(g)
    }

    /// Switch the mode WHILE holding the lock (an A/B comparison inside one test).
    pub(crate) fn set(&self, m: ExecMode) {
        set_mode(m);
    }

    /// Switch the global GPU POLICY while holding the lock.
    ///
    /// ⛔ The guard covers this module's OTHER mutable process global, because the three
    /// `#[cfg(feature = "gpu")]` tests that drive it did so with a BARE
    /// `set_gpu_policy(Neither) … set_gpu_policy(Felsenstein) … set_gpu_policy(Neither)` trio —
    /// nine mutations whose final restore a panic in between would skip, leaking a GPU policy into
    /// every later test.  ⚠ Milder than the `EDGE_PEEL_PAR_MODE` instance: all three already held
    /// this lock (for `ExecMode`), so they were serialised, and all three are gpu-feature-gated so
    /// the leak cannot reach the canonical `--features cli` test run.  It is the same defect one
    /// build flag away, and the fix is to make the restore structural rather than remembered.
    ///
    /// ★ A SECOND guard type over this same lock would DEADLOCK (`std::sync::Mutex` is not
    /// reentrant) — which is why the policy rides on the guard those tests already hold.
    #[allow(dead_code)] // only the `gpu`-feature tests call it
    pub(crate) fn set_gpu_policy(&self, p: GpuPolicy) {
        crate::numerics::exec_mode::set_gpu_policy(p);
    }
}

#[cfg(test)]
impl Drop for ExecModeGuard {
    fn drop(&mut self) {
        // Restore EVERY mutable process global this module owns, before releasing the lock.
        set_mode(ExecMode::Audit);
        set_gpu_policy(GpuPolicy::Neither);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_audit_and_bit_neutral() {
        let g = ExecModeGuard::audit(); // serialize the global mutation + restore Audit on drop
        // The default mode is Audit ⇒ the reversible-exp matmul stays on the reproducible detgemm path
        // (today's exact behaviour) ⇒ O0c is bit-neutral until INC-O3 wires a Throughput numeric branch.
        assert_eq!(ExecMode::default(), ExecMode::Audit);
        assert!(ExecMode::Audit.is_audit());
        assert!(!ExecMode::Throughput.is_audit());
        assert!(!ExecMode::GpuF32.is_audit());
        // Round-trip through the atomic store (no reliance on test ordering: set then read then restore).
        g.set(ExecMode::Throughput);
        assert_eq!(mode(), ExecMode::Throughput);
        assert!(!crate::numerics::detgemm::is_reproducible()); // single-source: detgemm derives from the mode
        g.set(ExecMode::Audit);
        assert_eq!(mode(), ExecMode::Audit);
        assert!(crate::numerics::detgemm::is_reproducible());
    }
}
