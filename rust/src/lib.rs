//! evolmoves Rust port
//!
//! Hot-kernel implementations matching the TypeScript reference in
//! `ts/` of this repo, bit-for-bit at f64 precision.  The TS
//! implementation is the **definitive correctness reference**; this
//! crate validates against it via JSON-fixture parity tests.
//!
//! Scope of the initial port (this build):
//! - `math`    : log-sum-exp + small numeric utilities.
//! - `sequence`: alphabet types, observation function.
//! - `submat`  : rate matrix trait + dense + matrix exponential.
//! - `tree`    : interned `Node` (u32) + packed `BranchKey` (u64) +
//!               directed adjacency cache.
//! - `hmm`     : Pair-HMM trait + state-type function + helpers.
//! - `envelope`: full / banded / local alignment envelopes.
//! - `smide`   : SMIDE 5-state Pair HMM with the **odds-ratio
//!               emission convention** Forward DP and stochastic
//!               traceback.  THE primary hot kernel.
//! - `felsenstein`: substitution-side column likelihoods (Felsenstein
//!               pruning) + root PSWM.  THE secondary hot kernel.
//! - `triad_gap_block`: triad gap-block 2D Forward DP — same O(L²)
//!               shape as SMIDE with a smaller state set and a dummy
//!               alphabet (no PSWM emissions).  THE tertiary hot
//!               kernel.  Caller supplies the log-form transition
//!               matrix + per-state-type table (which the
//!               `buildTriadGapHMM` construction would produce on the
//!               TS side); the DP itself doesn't depend on the triad
//!               HMM construction details.
//!
//! Out of scope for this build (per `doc/plans/rust-port.md` §13 the
//! ordering puts these after kernels 1 + 3 + 4):
//! - TKF92 / Triad transition construction (the `buildTriadGapHMM`
//!   wrapper that produces the input to `triad_gap_block`).
//! - History bookkeeping, MCMC moves, simulator, replica MC³, CLI.

pub mod envelope;
pub mod felsenstein;
pub mod fsa;
pub mod hmm;
pub mod math;
pub mod sequence;
pub mod smide;
pub mod submat;
pub mod tkf92;
pub mod tree;
pub mod triad_gap_block;

#[cfg(feature = "wasm")]
pub mod wasm_api;

#[cfg(feature = "gpu")]
pub mod wgpu_host;

#[cfg(feature = "gpu")]
pub mod wgpu;
