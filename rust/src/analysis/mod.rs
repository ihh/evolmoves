//! Post-run analysis + standalone tools: trace diagnostics (ESS/R-hat), stepping-stone marginal likelihood, consensus tree/alignment, MSA scoring, model-finder, move-weight calibration, forward simulator.

pub mod trace_diag;
pub mod stepping_stone;
pub mod consensus;
pub mod consensus_alignment;
pub mod msa_score;
pub mod sample_params;
pub mod model_finder;
pub mod calibrate_weights;
pub mod simulator;
// W5-2: the flux harness state lumping, ported so the one shipped stat instrument has no TS leg.
pub mod state_lumping;
