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
//!
//! Out of scope for this build (per `doc/plans/rust-port.md` §13 the
//! ordering puts these after kernels 1 + 3 + 4):
//! - TKF92 / Triad transition construction.
//! - History bookkeeping, MCMC moves, simulator, replica MC³, CLI.

// The entire crate is SAFE Rust — no raw pointers/transmutes/`unsafe` blocks.  Enforce it at
// compile time so a future edit can't silently introduce `unsafe` (any `unsafe` is now an error).
// `deny` (not `forbid`) so a scoped `#[allow(unsafe_code)]` remains possible if a generated binding
// ever needs it.
#![deny(unsafe_code)]

pub mod block_gibbs;
pub mod codon;
pub mod decimal_year;
pub mod detm;
pub mod dynfield;
pub mod engine;
pub mod envelope;
pub mod felsenstein;
pub mod felsenstein_paired;
pub mod felsenstein_probspace;
pub mod fsa;
pub mod gamma;
pub mod hmm;
pub mod holmes_rubin;
pub mod io;
pub mod iupac;
pub mod math;
pub mod matexp;
pub mod matexp_pade;
pub mod detgemm;
pub mod exec_mode;
pub mod mixdom;
pub mod mixdom_d3f1;
pub mod mixfrag;
pub mod model_finder;
pub mod msa_score;
pub mod newick;
pub mod protein_matrices;
pub mod raser;
pub mod rng;
pub mod runner;
pub mod sequence;
pub mod simulator;
pub mod calibrate_weights;
pub mod consensus;
pub mod consensus_alignment;
pub mod smide;
pub mod smide_probspace;
pub mod stepping_stone;
pub mod stockholm_annotations;
pub mod smide_probspace_traceback;
pub mod submat;
pub mod tkf92;
pub mod trace_diag;
pub mod tree;
pub mod validate_composition;
pub mod options_spec;
pub mod plugin_descriptors;
pub mod manifest_builder;
pub mod launch;
pub mod beast_xml;
pub mod beast_import;

#[cfg(feature = "wasm")]
pub mod wasm_api;

#[cfg(feature = "gpu")]
pub mod wgpu_host;

#[cfg(feature = "gpu")]
pub mod wgpu;
