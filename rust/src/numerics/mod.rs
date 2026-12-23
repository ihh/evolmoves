//! Deterministic numerics: log-space math, the det-math libm seam, deterministic matmul, execution mode, RNG, matrix exponentials, Γ helpers, content hashing.

pub mod math;
pub mod sha256;
pub mod detm;
pub mod detgemm;
pub mod exec_mode;
pub mod rng;
pub mod matexp;
pub mod matexp_pade;
pub mod desym;
pub mod time_grid;
// O5 / W11-1: the Audit tier's canonical fold order, stated normatively and gated without TypeScript.
pub mod audit_order;
pub mod gamma;
