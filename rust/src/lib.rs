//! evolmoves Rust port
//!
//! The Rust tier of EvolMoves: the hot kernels AND the full MCMC engine, compiled to WASM (for the
//! TS host / browser) and to a native CLI (`src/bin/evolmoves/`, `--features cli`).  The TypeScript in
//! `ts/` is the **definitive correctness reference**; this crate is validated against it
//! bit-for-bit (the `engine-logsub-parity` + `native-cli-*` gates).
//!
//! ## Layout
//! | Module | Contents |
//! |---|---|
//! | `tree`, `sequence`, `iupac` | primitives: interned nodes + packed branch keys, alphabets, IUPAC codes |
//! | `numerics` | log-space math, the det-math libm seam, deterministic matmul, exec mode, RNG, matrix exponentials |
//! | `kernels` | pair-HMM / SMIDE Forward + traceback, envelopes, TKF92, Felsenstein pruning, Holmes-Rubin, block-Gibbs |
//! | `models` | rate matrices, codon tables, built-in protein matrices, RASER, MixFrag, MixDom, dynfield |
//! | `engine` | the MCMC engine: history, target, moves, `EngineState` (see `engine/mod.rs`) |
//! | `runner` | native runner shell: assembles the TS `MCMCResult` shape from the engine trace |
//! | `io` | tree/MSA parsing, Newick, Stockholm annotations, BEAST XML, decimal dates |
//! | `analysis` | trace diagnostics, stepping-stone, consensus, MSA scoring, model-finder, weight calibration, simulator |
//! | `cli` | embedded options spec + plugin descriptors, manifest builder, launch, BEAST import, composition checks |
//! | `fsa` | the FSA (fast statistical alignment) port |
//! | `wasm_api` / `wgpu_host`, `wgpu` | the WASM bindings (`--features wasm`) / the wgpu GPU host (`--features gpu`) |

// The entire crate is SAFE Rust — no raw pointers/transmutes/`unsafe` blocks.  Enforce it at
// compile time so a future edit can't silently introduce `unsafe` (any `unsafe` is now an error).
// `deny` (not `forbid`) so a scoped `#[allow(unsafe_code)]` remains possible if a generated binding
// ever needs it.
#![deny(unsafe_code)]

pub mod engine;
pub mod fsa;
pub mod io;
pub mod numerics;
pub mod kernels;
pub mod models;
pub mod analysis;
pub mod cli;
pub mod iupac;
pub mod runner;
/// ⛔ TEST-TIER ONLY: the I11 census of the crate's module-level mutable globals.  Its job is
/// VISIBILITY — a new hidden global cannot land unnoticed — so it has no production consumer
/// by design.  ★ Declared `#[cfg(test)] mod <ident>;`, the shape port-debt I-5 names.
#[cfg(test)]
pub(crate) mod global_state;

#[cfg(test)]
pub(crate) mod stat_harness;
#[cfg(test)]
mod test_tiers;
pub mod sequence;
pub mod tree;

#[cfg(feature = "wasm")]
pub mod wasm_api;

#[cfg(feature = "gpu")]
pub mod wgpu_host;

#[cfg(feature = "gpu")]
pub mod wgpu;
