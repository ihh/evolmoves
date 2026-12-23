//! P2 engine layer (doc/plans/rust-port.md §5) — `History` + `BuildMSA` + the
//! target log-likelihood, assembled on top of the leaf kernels
//! (`felsenstein_probspace`, `matexp`).  This is the start of moving the ENGINE
//! (not just the kernels) into Rust so the TS↔WASM boundary is crossed once per
//! move (P2), instead of per-kernel.
//!
//! Slice 1a-i: `BuildMSA` + the substitution half `logSub` — the Rust port of
//! `ts/history.ts` `BuildMSA` + `ts/mcmc.ts` `computeLogSub`.  Validated to ~1e-9
//! against the TS reference (`engine-logsub-parity.test.ts`).  The indel half
//! `logIndel` and the moves follow in later slices.
//!
//! ## Layout
//! This was one 28k-line `engine.rs`; it is now split by subsystem (pure code motion — every item
//! keeps its body, so the engine is bit-identical).  Plans/findings that cite `engine.rs` refer to
//! the pre-split file; find the item by name here.
//!
//! | Module | Contents |
//! |---|---|
//! | `history` | `History`/`HistoryData`, `build_msa` |
//! | `likelihood` | substitution likelihood: Felsenstein params, rate/profile mixtures, Holmes-Rubin E-step |
//! | `indel` | gap probabilities, `engine_log_indel`, MixFrag indel score |
//! | `target` | priors, `SubFactor`/`IndelFactor`, `engine_likelihood`/`engine_prior` |
//! | `submodels/` | substitution-model config + wires, site/branch class mixtures, CAT, partitions, C-mixture, TKF-DP |
//! | `timetree/` | Mode-2 state, tree-prior densities, tree-prior dispatch |
//! | `trait_ctmc` | discrete-trait (phylogeography) likelihood + prior |
//! | `mixdom`, `summed_out` | the two owner-of-both-factors targets |
//! | `align/` | alignment kernels, triad + SampleMidpoint, realign moves (+ `MoveCtx`, length caps) |
//! | `topology/` | attachment policies, regraft weight, carried-CLV scorer, topology moves |
//! | `basic_moves`, `surgery`, `coord_keys` | branch-length moves, history surgery, per-column keys |
//! | `adapt` | move-weight adaptation + X5 config |
//! | `move_classes` | the declarative substitution-owner capability table (`OWNER_CAPS`) |
//! | `state` | `EngineState` + the `step`/`run_move` dispatch |
//! | `run` | `run_mcmc_native`, `engine_move_chain`, trajectory hash |
//! | `postproc`, `readouts` | posterior-predictive, Rate4Site, model-finder guide, ancestral sampling |
//!
//! Privacy: items are `pub(crate)` (or `pub` where they were already public); every submodule
//! starts with `use crate::engine::*;` and this file glob re-exports them all.

use crate::numerics::detm::DetMath;
use crate::kernels::felsenstein::{column_log_profile_into, FelsensteinParams, FelsensteinScratch};
use crate::kernels::felsenstein_probspace::{
    column_log_prob_probspace, column_log_profile_probspace_into, updown_column_probspace_prob_into,
    FelsensteinProbspaceScratch, ProbspaceBranchMatrices,
};
use crate::kernels::envelope::{make_alignment_banded_envelope, make_minimal_realign_band, Envelope, LocalAlignmentEnvelope, StatePathEnvelope, STATE_D, STATE_E, STATE_I, STATE_M, STATE_S};
use crate::analysis::trace_diag::{mixed_adapt_scores, windowed_structure_ess, HistSig};
use crate::numerics::math::{log_1m_exp, log_add_exp, log_hypergeom_2f1, log_sum_exp, NEG_INF};
use crate::numerics::matexp::{ReversibleExp, reversible_exp_cached};
use crate::numerics::rng::MersenneTwister;
use crate::kernels::smide_probspace::{
    build_probspace_forward_matrix, build_probspace_forward_matrix_enveloped, ProbspaceForwardMatrix,
};
use crate::kernels::tkf92::{tkf92_joint_log_transition, tkf92_root_length_log_prob, tkf92_triad_log_transition};
use crate::tree::{
    anc, canonical_root, degree, desc, directed_topology, get_tree_nodes, make_branch_key,
    parse_branch, postorder, BranchKey, Directed, Node, Tree,
};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::VecDeque;

// ---- submodules (split out of the former 28k-line engine.rs; pure code motion) ----
// Every submodule does `use crate::engine::*;`, so the imports above and every sibling item
// are in scope everywhere; the glob re-exports keep `crate::engine::X` paths unchanged.
mod history;
mod postproc;
mod likelihood;
mod submodels;
mod timetree;
mod readouts;
mod mixdom;
mod align;
mod topology;
mod surgery;
mod indel;
mod summed_out;
mod coord_keys;
mod basic_moves;
pub mod checkpoint;
pub mod residents;
pub mod linkage;
pub mod slots;
mod target;
mod trait_ctmc;
mod adapt;
mod move_classes;
mod state;
mod run;
/// ⛔ TEST-TIER ONLY: the shared source-census reader (I9) — the engine walk + the
/// production-only truncation, so a census's POPULATION is the filesystem rather than a
/// hand-written list of seven.  ★ Declared `#[cfg(test)] mod <ident>;` deliberately: that is
/// the shape port-debt I-5 names, and the corrected predicate inside is what keeps the lines
/// below this one visible to every census.
#[cfg(test)]
pub(crate) mod source_census;
#[cfg(test)]
mod deferral_census;
#[cfg(test)]
mod reform_census;

pub use self::history::*;
pub use self::postproc::*;
pub use self::likelihood::*;
pub use self::submodels::*;
pub use self::timetree::*;
pub use self::readouts::*;
pub use self::mixdom::*;
pub use self::align::*;
pub use self::topology::*;
pub use self::surgery::*;
pub use self::indel::*;
pub use self::summed_out::*;
pub use self::coord_keys::*;
pub use self::basic_moves::*;
pub use self::target::*;
pub(crate) use self::trait_ctmc::*;
pub(crate) use self::adapt::*;
pub(crate) use self::move_classes::*;
// The capability table itself stays crate-private; these DERIVED predicates are `pub` because the
// native binary is a SEPARATE crate and must ask the table its questions ("is this owner's latent state
// carried across a `--replica` block / a `--checkpoint` resume?", "does its target compose with the trait
// factor?", "do its capability rows refuse these move weights?") instead of re-spelling a hand list of
// owner names — the four ways the hand lists had drifted.
pub use self::move_classes::{extended_leaf_obs_uncomposed_owner, gaps_as_missing_uncomposed_owner, owner_caps_refusal, replica_uncarried_owner, resume_uncarried_owner, trait_uncomposed_owner};
pub use self::state::*;
pub use self::run::*;

#[cfg(test)]
mod tests;

/// ⚠ A TEST-ONLY re-export: `likelihood` is a private module, but `rust/src/models/codon.rs`'s
/// `omega_recovery_tests` needs the production `log_sub_history` as its grid reference — comparing a
/// chain against a RE-IMPLEMENTED likelihood would test two of my own functions against each other.
#[cfg(test)]
pub(crate) use self::likelihood::log_sub_history as likelihood_log_sub_history_for_tests;
