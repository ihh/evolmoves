//! Resumable native checkpoint (`--checkpoint`/`--resume`) snapshot types.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion).

#[allow(unused_imports)]
use crate::*;

/// §I3 — a resumable native checkpoint (base TKF92, native→native).  Mirrors the fields of TS
/// `MCMCSnapshot` (ts/mcmc-runner.ts) that a non-adapting single-chain resume needs: the absolute iteration,
/// the evolved History (node-pair `HistoryData` JSON, canonical), the id→name table (for the output writer),
/// the exact MT stream position (hex), a run-identity fingerprint (refuse resume on mismatch), + the alphabet/
/// model (for a self-contained reload).  `indel` carries the `--sample-indel` run-state (I3b — the drifted
/// λ/μ/r + the 3 slides' adaptation σ/window); `sub_mix` carries the `--gamma`/`--invariable` folded
/// rate-mixture `[p_inv, gamma_alpha]` (its slides are non-adapting ⇒ no σ/window); `gtr` carries the `--gtr`
/// run-state (drifted exch/freq + the K/S block-Gibbs adaptation); `gy94` carries the `--sample-gy-omega`
/// codon `(ω, κ)` (non-adapting ⇒ just the two scalars); `cat` carries the `--sample-cat` DP run-state
/// (growable profiles + z_map + α [+ ρ]); `raser`/`mutsel` carry the `--sample-raser` `(ν,α)` /
/// `--sample-mutsel` `(fitness,κ)` (folded derived-q owners); `site_omega`/`branch_omega`/`branch_site_omega`/
/// `mutsel_sites` carry the per-column OWNER drifted state (z_map/weights/ω's/profiles, bare tuples mirroring
/// the `final_*` read-outs); `mixdom` carries the `--mixdom`/`--sample-mixdom` run-state (per-domain params +
/// ψ + K/S adaptation); `mode2` carries the `--time-tree` dated DRIFTED state (node ages + clock rates + root +
/// FBD sampled-ancestor set + the SIMPLE tree priors' sampled scalars/vectors) — a bespoke `Mode2ResumeState`,
/// NOT the whole `Mode2State` (whose Inf config fields serde_json renders as unreadable `null`); the config is
/// rebuilt by `EngineState::new` on resume (BDMM/MASCO/SEIR are refused upstream).  The OTHER sampled-param
/// extra-slots + per-op moveState codecs stay I3b-deferred.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Snapshot {
    pub(crate) iter: usize,
    pub(crate) num_iterations: usize,
    pub(crate) history: HistoryData,
    pub(crate) node_names: Vec<String>,
    pub(crate) rng_hex: String,
    pub(crate) fingerprint: String,
    pub(crate) alphabet: Vec<String>,
    pub(crate) model: String,
    /// §I3b — `--sample-indel` adaptation state (absent for a non-indel / base chain ⇒ back-compatible).
    #[serde(default)]
    pub(crate) indel: Option<IndelSnapshot>,
    /// §I3b — `--gamma`/`--invariable` folded rate-mixture state `[p_inv, gamma_alpha]` (absent otherwise).
    #[serde(default)]
    pub(crate) sub_mix: Option<[f64; 2]>,
    /// §I3b — `--gtr` run-state (drifted exch/freq + the K/S block-Gibbs adaptation); absent otherwise.
    #[serde(default)]
    pub(crate) gtr: Option<evolmoves::engine::GtrResumeState>,
    /// §I3b — `--sample-gy-omega` codon `(ω, κ)` (non-adapting ⇒ just the two scalars); absent otherwise.
    #[serde(default)]
    pub(crate) gy94: Option<(f64, f64)>,
    /// §I3b — `--sample-cat` DP run-state (growable profiles + z_map + α [+ ρ]); absent otherwise.
    #[serde(default)]
    pub(crate) cat: Option<evolmoves::engine::CatResumeState>,
    /// §I3b — `--sample-raser` drifted `(ν, α)`; absent otherwise.
    #[serde(default)]
    pub(crate) raser: Option<(f64, f64)>,
    /// §I3b — `--sample-mutsel` drifted `(fitness, κ)`; absent otherwise.
    #[serde(default)]
    pub(crate) mutsel: Option<(Vec<f64>, f64)>,
    /// §I3b — per-column OWNER drifted state (bare tuples mirroring the `final_*` read-outs); absent otherwise.
    #[serde(default)]
    pub(crate) site_omega: Option<(Vec<(String, usize)>, Vec<f64>)>,
    #[serde(default)]
    pub(crate) branch_omega: Option<Vec<f64>>,
    #[serde(default)]
    pub(crate) branch_site_omega: Option<(Vec<(String, usize)>, Vec<f64>, [f64; 2])>,
    #[serde(default)]
    pub(crate) mutsel_sites: Option<(Vec<(String, usize)>, Vec<f64>, Vec<f64>)>,
    /// §I3b — `--mixdom`/`--sample-mixdom` run-state (per-domain params + ψ + K/S adaptation); absent otherwise.
    #[serde(default)]
    pub(crate) mixdom: Option<evolmoves::engine::MixDomResumeState>,
    /// §I3b — `--time-tree` dated-tree state (ages + clock rates + root + tree-prior params + adaptation); absent otherwise.
    #[serde(default)]
    pub(crate) mode2: Option<evolmoves::engine::Mode2ResumeState>,
}

/// §I3b — the resumable `--sample-indel` run-state: the CURRENT (drifted) `[λ, μ, r]` + the per-axis slide
/// adaptation (step σ + the (proposed, accepted) window-since-last-adapt).  Restored so a checkpoint→resume
/// continues BYTE-IDENTICALLY — the drifted rates set `cur_ll`, and the full window feeds the iter-99 σ-adapt.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct IndelSnapshot {
    pub(crate) rates: [f64; 3],
    pub(crate) sigma: [f64; 3],
    pub(crate) window: [(u32, u32); 3],
}
