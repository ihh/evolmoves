//! The hot DP / likelihood kernels: pair-HMM framework, SMIDE Forward + traceback, envelopes, TKF92 transitions, Felsenstein pruning, Holmes-Rubin E-step, block-Gibbs.

pub mod hmm;
pub mod envelope;
pub mod smide;
pub mod smide_probspace;
pub mod smide_probspace_traceback;
pub mod tkf92;
pub mod felsenstein;
pub mod felsenstein_paired;
pub mod felsenstein_probspace;
pub mod holmes_rubin;
pub mod block_gibbs;
