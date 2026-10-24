//! Pair HMM trait + helpers.
//!
//! The TS reference defines `PairHMM` as an interface that produces
//! a log-form transition matrix, an emission function over (state,
//! ancestor-symbol, descendant-symbol), and a `getNumStates()` /
//! `getAlphabet()` introspection layer.  For the initial Rust port
//! we accept the **precomputed log-emission tables** directly so the
//! SMIDE Forward kernel does not have to call back through a trait.
//! This keeps the hot inner loop free of indirect calls.

/// Log-space form of a pairwise alignment profile.  Indexed
/// `[position][alphabet_symbol]`, with `position` 0-indexed.
pub type LogProfile = Vec<Vec<f64>>;

/// SMIDE log-form transition matrix (5 × 5).
pub type LogTrans5 = [[f64; 5]; 5];
