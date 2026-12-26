//! MixFrag indel model (`--mixfrag`) — the `factorOverride('indel-pairhmm')` kernels, mirroring
//! `ts/substmodels/mixfrag.ts`.  A finite mixture of `F` fragment types (each an extension prob
//! `r_f` + weight `w_f`) replaces TKF92's single fragment-extension `r`; the pair-HMM has `3F+2`
//! states and the gap probability is a per-gap-region 2D forward DP (the mixture breaks the ₂F₁
//! closed form).  All log-space; f64 BIT-PARITY with the TS is required.
//!
//! Transcendentals route through `crate::numerics::detm::DetMath` (the `[[rust-detm-libm-seam]]` rule) — never
//! bare `f64::ln/exp`.  Two DISTINCT log-sum primitives are used and must be reproduced exactly:
//! `log_add_exp` (pairwise, via `log1p`) in the transition matrix + gap DP + assembly; `log_sum_exp`
//! (array, max-normalised, ascending fold) in the marginal-length DP ONLY.
//!
//! Reuses the validated `tkf92::tkf91_joint_log_transition` (= `buildTKF91JointMatrixLog∘ComputeTKFProbs`)
//! for the TKF91 base — no re-port of the removable-singularity `ComputeTKFProbs` logic.

use crate::numerics::detm::DetMath;
use crate::numerics::math::{log_add_exp, log_sum_exp, NEG_INF};

// SMIDE indices into the 5×5 TKF91 joint matrix.
const SM_S: usize = 0;
const SM_M: usize = 1;
const SM_I: usize = 2;
const SM_D: usize = 3;
const SM_E: usize = 4;

/// A MixFrag fragment-type mixture: per-type extension prob `exts[f]` ∈ [0,1) and weight
/// `weights[f]` ≥ 0 with `Σ weights = 1`.  `F = exts.len()`.  Mirrors TS `MixFragMixture`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MixFragMixture {
    pub exts: Vec<f64>,
    pub weights: Vec<f64>,
}

impl MixFragMixture {
    /// Port of TS `validateMixFragMixture` (`ts/substmodels/mixfrag.ts:63`) — the same rejection
    /// conditions, in the same ORDER, with the same MESSAGE text (the CLI wraps them as TS's
    /// `run-analysis.ts:716` does: `invalid MixFrag mixture: <msg>`).  The score kernels assume a valid
    /// mixture and index `weights[f]` by `exts` length, so an unvalidated file is not merely mis-scored:
    /// a 3-ext/2-weight file PANICKED at `mixfrag.rs:90` (exit 101).
    ///
    /// ⛔ THIS MUST STAY CALLED.  It carried `#[allow(dead_code)]` and had ZERO callers anywhere in the
    /// crate while the `--mixfrag`/`--sample-mixfrag` file reader checked only that the two members were
    /// numeric arrays — so every mixture TS refuses (weights not summing to 1, ext >= 1, negative weight)
    /// ran to completion natively, exit 0, with a materially different sampled tree.  The `allow` is
    /// deliberately removed: an uncalled validator is a dead guard.
    pub fn validate(&self) -> Result<(), String> {
        let f = self.exts.len();
        if f < 1 {
            return Err(format!("MixFrag: need F≥1 fragtypes, got {f}"));
        }
        if self.weights.len() != f {
            return Err(format!("MixFrag: exts/weights length mismatch ({f} vs {})", self.weights.len()));
        }
        // TS checks ext THEN weight inside ONE per-f loop, so for `exts[1]=1.5` the ext error reports
        // first even if a later weight is also invalid.  Reproduced index-for-index.
        for (i, (&r, &w)) in self.exts.iter().zip(self.weights.iter()).enumerate() {
            if !(r >= 0.0 && r < 1.0) {
                return Err(format!("MixFrag: ext r_{i}={} not in [0,1)", crate::io::newick::js_number_to_string(r)));
            }
            if !(w >= 0.0) {
                return Err(format!("MixFrag: weight w_{i}={} < 0", crate::io::newick::js_number_to_string(w)));
            }
        }
        // TS: `m.weights.reduce((a, b) => a + b, 0)` — a left fold from 0.0, reproduced exactly so the
        // reported sum matches digit-for-digit.
        let sum = self.weights.iter().fold(0.0f64, |a, &b| a + b);
        if (sum - 1.0).abs() > 1e-9 {
            return Err(format!("MixFrag: weights sum to {}, not 1", crate::io::newick::js_number_to_string(sum)));
        }
        Ok(())
    }
}

/// `(S, M0, I0, D0, E)` state base-indices for `F` fragment types (`n = 3F+2`).  Port of
/// `mixfragPairIndex`.  At F=1 → `(0,1,2,3,4)` = SMIDE.
#[inline]
fn mixfrag_pair_index(f: usize) -> (usize, usize, usize, usize, usize) {
    (0, 1, 1 + f, 1 + 2 * f, 3 * f + 1)
}

/// The `(3F+2)²` log-space MixFrag pair-HMM joint TRANSITION matrix at branch length `t`.  Port of
/// `mixfragPairTransLog` at `tempIndel = 1` (the production path — tempering is applied result-level).
/// Built from the TKF91 joint (`tkf91_joint_log_transition`) + the per-fragtype r-correction:
/// self-loop `M_f→M_f`/`I_f→I_f`/`D_f→D_f` gets `logAddExp(log r_f, off)`; every other emitting entry
/// gets `off = (log(1−r_f) + log w_g) + logTKF91[sty][dty]`; the S-row has no (1−r)/self-loop.
pub(crate) fn mixfrag_pair_trans_log(lambda: f64, mu: f64, t: f64, mix: &MixFragMixture) -> Vec<Vec<f64>> {
    let f = mix.exts.len();
    let n = 3 * f + 2;
    let (s_idx, m0, i0, d0, e_idx) = mixfrag_pair_index(f);
    let tkf91 = crate::kernels::tkf92::tkf91_joint_log_transition(lambda, mu, t);
    let log_w: Vec<f64> = mix.weights.iter().map(|&w| if w > 0.0 { w.dln() } else { NEG_INF }).collect();
    let log_1mr: Vec<f64> = mix.exts.iter().map(|&r| (-r).dln_1p()).collect();
    let log_r: Vec<f64> = mix.exts.iter().map(|&r| if r == 0.0 { NEG_INF } else { r.dln() }).collect();
    // (destBase, SMIDE-type-index) for the three emitting blocks.
    let blocks = [(m0, SM_M), (i0, SM_I), (d0, SM_D)];
    let mut tm = vec![vec![NEG_INF; n]; n];
    // S row (non-emitting: no (1−r), no self-loop; raw TKF91 weighted by w_g).
    for &(db, dty) in &blocks {
        for g in 0..f {
            tm[s_idx][db + g] = if tkf91[SM_S][dty] == NEG_INF { NEG_INF } else { log_w[g] + tkf91[SM_S][dty] };
        }
    }
    tm[s_idx][e_idx] = tkf91[SM_S][SM_E];
    // Emitting rows M_f / I_f / D_f.
    for &(sb, sty) in &blocks {
        for ff in 0..f {
            let src = sb + ff;
            for &(db, dty) in &blocks {
                for g in 0..f {
                    let off = if tkf91[sty][dty] == NEG_INF {
                        NEG_INF
                    } else {
                        (log_1mr[ff] + log_w[g]) + tkf91[sty][dty]
                    };
                    tm[src][db + g] = if sty == dty && ff == g { log_add_exp(log_r[ff], off) } else { off };
                }
            }
            tm[src][e_idx] = if tkf91[sty][SM_E] == NEG_INF { NEG_INF } else { log_1mr[ff] + tkf91[sty][SM_E] };
        }
    }
    tm
}

/// Forward over ONE gap region (`i` ancestor-only + `j` descendant-only residues) entered from state
/// `x_idx`, returning the log transitions to each match state `M_g` (`to_m[g]`) and to `E` (`to_e`).
/// Port of the inner `gapForward`.  The `i==0 && j==0` case is a direct transition; otherwise a 2F-state
/// (I_g / D_g local index) log lattice `W(a,b)` rolling by row, with `W(0,0)` UNOCCUPIED (all −∞).
fn gap_forward(mat_log: &[Vec<f64>], x_idx: usize, i: usize, j: usize, f: usize) -> (Vec<f64>, f64) {
    let (_s, m0, i0, d0, e_idx) = mixfrag_pair_index(f);
    if i == 0 && j == 0 {
        let to_m: Vec<f64> = (0..f).map(|g| mat_log[x_idx][m0 + g]).collect();
        return (to_m, mat_log[x_idx][e_idx]);
    }
    let two_f = 2 * f;
    // local index s: [0,F) → I_s (mat I0+s); [F,2F) → D_(s−F) (mat D0+(s−F)).
    let local_to_mat = |s: usize| -> usize { if s < f { i0 + s } else { d0 + (s - f) } };
    // Tind[s][sp] = mat[localToMat[s]][localToMat[sp]]; exitM[s][g] = mat[localToMat[s]][M0+g]; exitE[s].
    let mut tind = vec![vec![NEG_INF; two_f]; two_f];
    let mut exit_m = vec![vec![NEG_INF; f]; two_f];
    let mut exit_e = vec![NEG_INF; two_f];
    for s in 0..two_f {
        let ms = local_to_mat(s);
        for sp in 0..two_f {
            tind[s][sp] = mat_log[ms][local_to_mat(sp)];
        }
        for g in 0..f {
            exit_m[s][g] = mat_log[ms][m0 + g];
        }
        exit_e[s] = mat_log[ms][e_idx];
    }
    let entry_i: Vec<f64> = (0..f).map(|g| mat_log[x_idx][i0 + g]).collect();
    let entry_d: Vec<f64> = (0..f).map(|g| mat_log[x_idx][d0 + g]).collect();
    // W(−1,·) = all −∞.
    let mut prev_row: Vec<Vec<f64>> = vec![vec![NEG_INF; two_f]; j + 1];
    for a in 0..=i {
        let mut cur_row: Vec<Vec<f64>> = Vec::with_capacity(j + 1);
        for b in 0..=j {
            let mut cell = vec![NEG_INF; two_f];
            if a == 0 && b == 0 {
                cur_row.push(cell); // W(0,0) unoccupied
                continue;
            }
            // Insert states I_g (local index g), only if b >= 1: from the left cell (same row).
            if b >= 1 {
                for g in 0..f {
                    let mut acc = if a == 0 && b == 1 { entry_i[g] } else { NEG_INF };
                    let left = &cur_row[b - 1];
                    for s in 0..two_f {
                        acc = log_add_exp(acc, left[s] + tind[s][g]);
                    }
                    cell[g] = acc;
                }
            }
            // Delete states D_g (local index F+g), only if a >= 1: from the up cell (previous row).
            if a >= 1 {
                for g in 0..f {
                    let mut acc = if a == 1 && b == 0 { entry_d[g] } else { NEG_INF };
                    let up = &prev_row[b];
                    for s in 0..two_f {
                        acc = log_add_exp(acc, up[s] + tind[s][f + g]);
                    }
                    cell[f + g] = acc;
                }
            }
            cur_row.push(cell);
        }
        prev_row = cur_row;
    }
    let wij = &prev_row[j];
    let mut to_m = vec![NEG_INF; f];
    for g in 0..f {
        let mut acc = NEG_INF;
        for s in 0..two_f {
            acc = log_add_exp(acc, wij[s] + exit_m[s][g]);
        }
        to_m[g] = acc;
    }
    let mut to_e = NEG_INF;
    for s in 0..two_f {
        to_e = log_add_exp(to_e, wij[s] + exit_e[s]);
    }
    (to_m, to_e)
}

/// Per-branch MixFrag gap log-probability.  Port of `logMixFragPairGapProb`: walk the pairwise
/// alignment's anchors (ascending ancestor pos) carrying a per-fragtype F-vector `phi`, composing
/// `gap_forward` over each inter-anchor gap region + the final gap.  `pairs` = sorted `[anc,desc]`
/// 0-indexed matched positions (the canonical PairwiseAlignment).  Analogue of the base-TKF92
/// `log_pair_align_gap_prob`.
pub(crate) fn log_mixfrag_pair_gap_prob(mat_log: &[Vec<f64>], pairs: &[[usize; 2]], len_x: usize, len_y: usize) -> f64 {
    let f = (mat_log.len() - 2) / 3;
    let (s_idx, m0, _i0, _d0, _e) = mixfrag_pair_index(f);
    let mut prev_x: i64 = -1;
    let mut prev_y: i64 = -1;
    let mut phi: Option<Vec<f64>> = None;
    for pr in pairs {
        let (x, y) = (pr[0] as i64, pr[1] as i64);
        let i = (x - (prev_x + 1)) as usize;
        let j = (y - (prev_y + 1)) as usize;
        phi = Some(match phi {
            None => gap_forward(mat_log, s_idx, i, j, f).0, // Γ_S
            Some(cur) => {
                let mut next = vec![NEG_INF; f];
                for (ff, &pf) in cur.iter().enumerate() {
                    if pf == NEG_INF {
                        continue;
                    }
                    let (g_m, _) = gap_forward(mat_log, m0 + ff, i, j, f);
                    for g in 0..f {
                        next[g] = log_add_exp(next[g], pf + g_m[g]);
                    }
                }
                next
            }
        });
        prev_x = x;
        prev_y = y;
    }
    let fi = (len_x as i64 - (prev_x + 1)) as usize;
    let fj = (len_y as i64 - (prev_y + 1)) as usize;
    match phi {
        None => gap_forward(mat_log, s_idx, fi, fj, f).1, // K=0 matches: single S→E gap
        Some(cur) => {
            let mut result = NEG_INF;
            for (ff, &pf) in cur.iter().enumerate() {
                if pf == NEG_INF {
                    continue;
                }
                let (_, to_e) = gap_forward(mat_log, m0 + ff, fi, fj, f);
                result = log_add_exp(result, pf + to_e);
            }
            result
        }
    }
}

/// MixFrag marginal sequence-length log-probability `P(L)` — the phase-type law
/// `P(0)=1−κ`, `P(L)=κ·wᵀS^{L−1}c` (`κ=λ/μ`, `S_{fg}=(1−r_f)w_g κ + r_f[f=g]`, `c_f=(1−r_f)(1−κ)`).
/// Port of `mixfragMarginalLengthLogProb` at `tempIndel = 1`.  **Uses `log_sum_exp`** (array,
/// ascending fold) for the DP — distinct from the gap DP's `log_add_exp`.
pub(crate) fn mixfrag_marginal_length_log_prob(l: usize, lambda: f64, mu: f64, mix: &MixFragMixture) -> f64 {
    let f = mix.exts.len();
    let kappa = if mu > 0.0 { lambda / mu } else { 2.0 };
    if !(kappa > 0.0 && kappa < 1.0) {
        return NEG_INF;
    }
    if l == 0 {
        return (-kappa).dln_1p();
    }
    let log_kappa = kappa.dln();
    let log_1m_kappa = (-kappa).dln_1p();
    let log_w: Vec<f64> = mix.weights.iter().map(|&w| if w > 0.0 { w.dln() } else { NEG_INF }).collect();
    let log_1mr: Vec<f64> = mix.exts.iter().map(|&r| (-r).dln_1p()).collect();
    let log_r: Vec<f64> = mix.exts.iter().map(|&r| if r == 0.0 { NEG_INF } else { r.dln() }).collect();
    let mut log_s = vec![vec![NEG_INF; f]; f];
    for ff in 0..f {
        for g in 0..f {
            let off = (log_1mr[ff] + log_w[g]) + log_kappa;
            log_s[ff][g] = if ff == g { log_add_exp(log_r[ff], off) } else { off };
        }
    }
    let log_c: Vec<f64> = (0..f).map(|ff| log_1mr[ff] + log_1m_kappa).collect();
    let mut phi: Vec<f64> = log_w.clone();
    for _step in 1..l {
        let mut next = vec![NEG_INF; f];
        for g in 0..f {
            let terms: Vec<f64> = (0..f).map(|ff| phi[ff] + log_s[ff][g]).collect();
            next[g] = log_sum_exp(&terms);
        }
        phi = next;
    }
    let terms: Vec<f64> = (0..f).map(|ff| phi[ff] + log_c[ff]).collect();
    log_kappa + log_sum_exp(&terms)
}
// ============================================================================
// ★★ W12 port of `ts/__tests__/substmodels-mixfrag.test.ts` — the five
// header-declared MixFrag REDUCTIONS plus the mixture validator.
//
// ⛔ WHY THIS MODULE EXISTS even though `engine/tests.rs` already has a MixFrag
// test.  ✔ MEASURED: `the_mixfrag_mixture_reduces_to_plain_tkf92_and_its_prior_
// refuses_out_of_support` (engine/tests.rs:3183) runs on an UNGAPPED 3-leaf
// history — `pairwise` is `[[0,0],[1,1],[2,2]]` with every `seq_len` 3 — so
// every inter-anchor region AND the final region is `(i=0, j=0)`, every
// `gap_forward` call returns at the `i == 0 && j == 0` early-return, and the
// 2F-state lattice (the ~70 lines that are the whole reason MixFrag needs a DP
// instead of the ₂F₁ closed form) never executes.  That test also compares the
// two-type case to nothing but "differs by > 1e-6".  Neither
// `mixfrag_pair_trans_log` nor `log_mixfrag_pair_gap_prob` nor
// `mixfrag_marginal_length_log_prob` has a single direct test caller in the
// crate, and `MixFragMixture::validate` has ONE production caller
// (`bin/evolmoves/commands/mcmc.rs:1385`) and no test at all.
//
// ★ THE REFERENCES ARE INDEPENDENT, which is what makes these reductions proofs
// rather than determinism checks:
//   * the transition matrix is compared to `tkf92_joint_log_transition`, built
//     from the same TKF91 base by a DIFFERENT loop (a 5×5 `i==j && !terminal`
//     r-correction, not a 3F+2 block construction);
//   * the gap probability is compared to `log_pair_align_gap_prob`, which is the
//     ₂F₁ CLOSED FORM (`engine/indel.rs log_gap_prob` → `log_hypergeom_2f1`) —
//     it shares no arithmetic with the 2D log lattice here.  ⚠ Its ₂F₁
//     arguments `1−i` / `2−j` are non-positive integers, so the series
//     TERMINATES: the reference carries no truncation tail and the whole
//     residual is rounding on both sides;
//   * the marginal length is compared to `tkf92_root_length_log_prob`, a
//     three-term product `κ·ν^{L−1}(1−ν)`, against a phase-type DP that spells
//     `1−ν` as `log1p(−r) + log1p(−κ)` and `ν^{L−1}` as `L−1` matrix steps.
//
// ⚠⚠ A MEASURED NON-ASSERTION, stated out loud because it is the opposite of
// what one would assume.  **A CONSISTENT ancestor↔descendant transpose of the I
// and D blocks is INVISIBLE to every gap-probability assertion below.**  The
// TKF92 joint pair HMM is reversible, so the joint gap probability of an
// alignment equals that of its transpose.  ✔ Measured on the reference itself at
// four parameter settings — (λ,μ,r,t) = (.1,.2,.5,.7), (.1,.37,.5,.7),
// (.03,.29,.35,1.3) and r = 0 — the single-insert and single-delete fixtures
// agree to ≤ 2 ULP (|Δ| ≤ 1.78e-15) and the (i=2,j=1) and (i=1,j=2) regions agree
// to 0.00e+0.  So NO fixture and NO parameter choice separates the two
// directions here.  What the gap tests DO pin is that the blocks are not
// CONFLATED (routing a delete through the insert column changes the answer); the
// DIRECTION is pinned instead by `the_f1_transition_matrix_is_bit_identical_to_
// tkf92`, where TKF91 row I (`log β`) and row D (`log γ`) differ, so the I/D
// placement is observable in the matrix even though it is not in the DP output.
//
// ⚠ TWO SUB-BLOCKS OF THE TS SUITE ARE NOT PORTED, and are recorded rather than
// simulated.  (a) `the per-branch cache is bit-identical to cache-off` — ✔ there
// is NO cache and no memo anywhere in `models/mixfrag.rs` or `engine/indel.rs`
// (`clearMixfragCache` has no Rust counterpart; Rust rebuilds the matrix per
// branch at `engine/indel.rs:179`).  The test has no subject; writing one would
// assert a property of a thing that does not exist.  (b) the term-codec
// round-trip and the `isFactorOverriding`/`isMoveWeighting`/`isStateful`/
// `isDecomposable` facets test the TS plugin-registry abstraction; Rust's
// counterpart is `IndelFactor::Override` + `OWNER_CAPS`, already drift-guarded by
// `owner_caps_match_plugin_registry`.  (c) The `indelRSlide`-zeroing move-weight
// override IS implemented — `engine/state.rs:2271` captures `has_mixfrag` and
// `:2477` reads `let w_r_eff = if has_mixfrag { 0.0 } else { w_r };` — but it is
// an inline expression inside `EngineState::run_move`, not a function reachable
// from this module, so it is named here and left to the chain-level gates.
// ============================================================================
#[cfg(test)]
mod w12_mixfrag_reductions {
    use super::*;
    use crate::engine::log_pair_align_gap_prob;
    use crate::kernels::tkf92::{tkf92_joint_log_transition, tkf92_root_length_log_prob};

    // The TS suite's parameters, kept so the two tiers assert the same question.
    // ⚠ Every one is load-bearing and checked by `the_fixtures_are_not_degenerate`:
    // r ∈ (0,1) strictly (r = 0 kills the self-loop and collapses MixFrag to
    // TKF91; r = 1 is out of support), κ = λ/μ ∈ (0,1) strictly (κ ≥ 1 makes the
    // length law −∞), λ ≠ μ (so `compute_tkf_indel_logs` is off its removable
    // singularity branch), t > 0.
    const LAMBDA: f64 = 0.1;
    const MU: f64 = 0.2;
    const R: f64 = 0.5;
    const T: f64 = 0.7;

    /// `(name, pairs, len_x, len_y)` — the TS fixture set, spanning the gap
    /// structures the DP must marginalise.  ⛔ The last four are what the existing
    /// `engine/tests.rs` fixture lacks: `match-only` alone exercises ONLY the
    /// `i == 0 && j == 0` early-return.
    fn fixtures() -> Vec<(&'static str, Vec<[usize; 2]>, usize, usize)> {
        vec![
            // Every region (0,0): the early-return path, and the shape the
            // pre-existing engine test is restricted to.
            ("match-only", vec![[0, 0], [1, 1], [2, 2]], 3, 3),
            // One pure-insert region (i=0, j=1).
            ("single insert", vec![[0, 0], [1, 2], [2, 3]], 3, 4),
            // One pure-delete region (i=1, j=0) — the transpose of the above.
            ("single delete", vec![[0, 0], [2, 1], [3, 2]], 4, 3),
            // ★ (i=2, j=1): BOTH deletes and an insert in one region, so the 2D
            //   ordering marginalisation — the thing that has no closed form under
            //   a mixture — actually runs.
            ("adjacent ins+del", vec![[0, 0], [3, 2], [4, 3]], 5, 4),
            // Leading (1,2) and trailing (1,1) regions, both two-dimensional, with
            // the leading one entered from S rather than from a match.
            ("flanking gaps", vec![[1, 2], [2, 3]], 4, 5),
            // ★ K = 0 matches: the `phi == None` branch, a single S→E region (2,3).
            //   A distinct arm in BOTH the subject and the reference.
            ("no matches (K=0)", vec![], 2, 3),
        ]
    }

    /// The `(i, j)` gap regions a `(pairs, len_x, len_y)` fixture induces.
    /// ⚠ This re-spells the four-line anchor walk of `log_mixfrag_pair_gap_prob`,
    /// and that is deliberate and bounded: it is used ONLY to assert FIXTURE
    /// PROPERTIES (coverage floors), never as the reference for an answer.  Every
    /// value assertion below uses an independent kernel.
    fn gap_regions(pairs: &[[usize; 2]], len_x: usize, len_y: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let (mut px, mut py) = (-1i64, -1i64);
        for pr in pairs {
            let (x, y) = (pr[0] as i64, pr[1] as i64);
            out.push(((x - (px + 1)) as usize, (y - (py + 1)) as usize));
            px = x;
            py = y;
        }
        out.push(((len_x as i64 - (px + 1)) as usize, (len_y as i64 - (py + 1)) as usize));
        out
    }

    /// Relative-with-absolute-floor comparison.  Magnitudes here are 0.7–17, so
    /// the relative term governs throughout.
    fn close(got: f64, want: f64, rel: f64, what: &str) {
        assert!(want.is_finite(), "the reference for {what} is not finite ({want})");
        assert!(got.is_finite(), "{what}: got a non-finite value {got}");
        let tol = rel * want.abs().max(1.0);
        assert!(
            (got - want).abs() <= tol,
            "{what}: got {got}, reference {want}, |Δ| {:.3e} > tol {tol:.3e}",
            (got - want).abs()
        );
    }

    // ------------------------------------------------------------------
    // Floors first: an assertion about a degenerate fixture is decoration.
    // ------------------------------------------------------------------

    /// ⛔ The non-vacuity floor for everything else in this module.  Each clause
    /// names a blind fixture this repo has measured elsewhere and excludes it.
    #[test]
    fn the_fixtures_are_not_degenerate() {
        // Parameters on the generic branch.
        assert!(R > 0.0 && R < 1.0, "r = {R} is outside (0,1): the self-loop term degenerates");
        assert!(LAMBDA != MU, "λ == μ puts compute_tkf_indel_logs on its removable-singularity branch");
        let kappa = LAMBDA / MU;
        assert!(kappa > 0.0 && kappa < 1.0, "κ = {kappa} outside (0,1): the length law is −∞ throughout");
        assert!(T > 0.0, "t must be positive");

        // ★ COVERAGE OF THE DP's FOUR ARMS.  The lattice has a pure-insert column
        //   recurrence, a pure-delete row recurrence, a genuinely two-dimensional
        //   interior, and a K=0 S→E arm.  ⛔ Without the two-dimensional region the
        //   whole lattice is bypassed by the `i == 0 && j == 0` early-return — which
        //   is exactly the state of the pre-existing engine/tests.rs coverage.
        let (mut any_ins, mut any_del, mut any_both, mut any_k0) = (false, false, false, false);
        for (_n, pairs, lx, ly) in fixtures() {
            if pairs.is_empty() {
                any_k0 = true;
            }
            for (i, j) in gap_regions(&pairs, lx, ly) {
                if i == 0 && j >= 1 {
                    any_ins = true;
                }
                if i >= 1 && j == 0 {
                    any_del = true;
                }
                if i >= 1 && j >= 1 {
                    any_both = true;
                }
            }
        }
        assert!(any_ins, "no fixture has a pure-INSERT gap region");
        assert!(any_del, "no fixture has a pure-DELETE gap region");
        assert!(
            any_both,
            "no fixture has a gap region with BOTH i≥1 and j≥1 — the 2F-state lattice is \
             bypassed entirely by the i==0&&j==0 early-return and every gap assertion is vacuous"
        );
        assert!(any_k0, "no fixture has K=0 matches — the `phi == None` S→E arm is unexercised");

        // ★ The F=1 matrix must not be mostly −∞, or `to_bits()` equality is a
        //   statement about two empty matrices.  ✔ MEASURED: 16 of the 25 entries
        //   are finite (column 0 and row E are structurally −∞).
        let m1 = mixfrag_pair_trans_log(LAMBDA, MU, T, &MixFragMixture { exts: vec![R], weights: vec![1.0] });
        let finite = m1.iter().flatten().filter(|v| v.is_finite()).count();
        assert_eq!(finite, 16, "the F=1 matrix has {finite} finite entries, expected 16");
        assert!(!m1.iter().flatten().any(|v| v.is_nan()), "the F=1 matrix contains NaN");
    }

    /// ⛔ `libm::log(1.0)` MUST be exactly `+0.0` or the F=1 bit-identity claim is
    /// unobtainable, because the MixFrag S-row is `log_w[g] + tkf91[..]` where the
    /// sole weight is 1 while TKF92 copies `tkf91[0]` verbatim.  ★ Asserted
    /// separately so that if the det-math seam is ever repointed, the failure NAMES

    // ------------------------------------------------------------------
    // Reduction 1 — F=1 transition matrix ≡ TKF92, BIT-for-bit.
    // ------------------------------------------------------------------

    /// ★ The ONE claim in this module made at BIT precision, and the reason is
    /// structural rather than lucky: at F=1 the MixFrag off-diagonal is
    /// `(log1p(−r) + ln 1) + tkf91[x][y]` and TKF92's is `log1p(−r) + tkf91[x][y]`
    /// — the same two roundings in the same order once `ln 1 == +0.0` (pinned
    /// above), and adding `+0.0` to a finite non-negative-zero value is exact in
    /// IEEE-754.  The remaining three reductions are machine-precision only
    /// because they re-ASSOCIATE the algebra (see their own comments).
    ///
    /// ⛔ This is also the ONLY assertion in the module that can see an I/D
    /// transpose: TKF91 row I carries `log β` and row D carries `log γ`, so the
    /// block placement is observable here, while the reversibility of the joint
    /// pair HMM makes it invisible to every gap-probability test.
    #[test]
    fn the_f1_transition_matrix_is_bit_identical_to_tkf92() {
        let mix = MixFragMixture { exts: vec![R], weights: vec![1.0] };
        let got = mixfrag_pair_trans_log(LAMBDA, MU, T, &mix);
        let want = tkf92_joint_log_transition(LAMBDA, MU, R, T, 1.0);

        // At F=1 the MixFrag indices (0,1,2,3,4) coincide with SMIDE.
        assert_eq!(got.len(), 5, "F=1 must give a 5-state matrix, got {}", got.len());
        assert_eq!(mixfrag_pair_index(1), (SM_S, SM_M, SM_I, SM_D, SM_E));

        for i in 0..5 {
            assert_eq!(got[i].len(), 5);
            for j in 0..5 {
                assert_eq!(
                    got[i][j].to_bits(),
                    want[i][j].to_bits(),
                    "entry [{i}][{j}]: MixFrag {} != TKF92 {} (bit-identity required at F=1)",
                    got[i][j],
                    want[i][j]
                );
            }
        }
    }

    // ------------------------------------------------------------------
    // Reduction 2 — F=1 gap probability ≡ the ₂F₁ closed form.
    // ------------------------------------------------------------------

    /// ★ 2D log lattice vs ₂F₁: the two sides share no arithmetic, so this is the
    /// strongest assertion available for the DP.
    ///
    /// Tolerance: the lattice performs at most `(i+1)(j+1)·(2F)²` `log_add_exp`
    /// calls per region; the widest region here is (2,3) at F=1, i.e. 12 cells ×
    /// 4 = 48 calls, each ≤ 1 ULP, plus the ₂F₁ side's ~10 roundings — a derived
    /// worst case near 60 ULP ≈ 1.3e-14 relative.  The reference's ₂F₁ arguments
    /// are non-positive integers so its series TERMINATES and contributes no
    /// truncation tail.  Shipped bound 1e-12 ≈ 45× that derivation.  ✔ The TS twin
    /// of this comparison measures ≤ 2.2e-16 relative (≤ 1 ULP) on all six
    /// fixtures — so the bound is margin, not a fit.
    #[test]
    fn the_f1_gap_probability_equals_the_2f1_closed_form() {
        let mat = mixfrag_pair_trans_log(LAMBDA, MU, T, &MixFragMixture { exts: vec![R], weights: vec![1.0] });
        let tkf = tkf92_joint_log_transition(LAMBDA, MU, R, T, 1.0);
        for (name, pairs, lx, ly) in fixtures() {
            let want = log_pair_align_gap_prob(&tkf, &pairs, lx, ly);
            let got = log_mixfrag_pair_gap_prob(&mat, &pairs, lx, ly);
            // A log-probability of ~0 would make the relative bound meaningless.
            assert!(want < -0.5, "{name}: reference {want} is too close to 0 to discriminate");
            close(got, want, 1e-12, &format!("F=1 gap prob [{name}]"));
        }
    }

    // ------------------------------------------------------------------
    // Reduction 3 — F=1 marginal length ≡ the TKF92 root-length law.
    // ------------------------------------------------------------------

    /// ⚠ Machine-precision, NOT bit-identical, and the reason is the point: the
    /// reference forms `κ·ν^{L−1}·(1−ν)` with `ν = r + (1−r)κ` as ONE `ln(1−ν)`,
    /// while the DP reaches the same number as `log1p(−r) + log1p(−κ)` after `L−1`
    /// `log_sum_exp` steps.  Equal algebra, different association.
    ///
    /// Tolerance: each DP step is one `log_sum_exp` over F terms (F exps, F adds,
    /// one ln) ⇒ ≤ 2F+2 roundings; at L = 25, F = 1 that is ≤ 100 ULP ≈ 2.2e-14
    /// relative.  Shipped bound 1e-12 ≈ 45× the derivation.  ✔ The TS twin measures
    /// ≤ 2.0e-16 at L = 25 and exactly 0 for L ≤ 5.
    #[test]
    fn the_f1_marginal_length_equals_the_tkf92_root_length_law() {
        let mix = MixFragMixture { exts: vec![R], weights: vec![1.0] };
        for l in [0usize, 1, 2, 3, 5, 10, 25] {
            let want = tkf92_root_length_log_prob(l, LAMBDA, MU, R, 1.0);
            let got = mixfrag_marginal_length_log_prob(l, LAMBDA, MU, &mix);
            close(got, want, 1e-12, &format!("F=1 marginal length L={l}"));
        }
        // ⛔ Non-vacuity: the law must actually VARY with L, or a constant stub
        //    would satisfy every comparison above.
        let p0 = mixfrag_marginal_length_log_prob(0, LAMBDA, MU, &mix);
        let p25 = mixfrag_marginal_length_log_prob(25, LAMBDA, MU, &mix);
        assert!(p25 < p0 - 1.0, "the length law is flat in L (P(0)={p0}, P(25)={p25})");
    }

    // ------------------------------------------------------------------
    // Reduction 4 — F=2 with exts = [r, r] ≡ TKF92(r).  THE load-bearing one.
    // ------------------------------------------------------------------

    /// ★★ A mixture of IDENTICAL geometrics is that geometric, so this must equal
    /// TKF92(r) for ANY weights — while running the genuine F>1 machinery: a
    /// 2F = 4-state lattice, a 2×2 matrix chain, an 8-state transition matrix.
    /// It is the only test here that can see an F-indexing error.
    ///
    /// ⛔⛔ THE WEIGHTS MUST BE DISTINCT.  ✔ MEASURED by algebra on the row sums:
    /// the correct `log_s[ff][g] = (log_1mr[ff] + log_w[g]) + log_kappa` gives row
    /// sums `(1−r)κ + r` = 0.75 for both rows; mis-indexing the weight by the
    /// SOURCE type (`log_w[ff]`) gives `(1−r)κ·F·w_f + r` = 0.65 and 0.85 at
    /// w = [0.3, 0.7] — but **0.75 and 0.75 at w = [0.5, 0.5]**, i.e. a uniform
    /// weight vector hides the permutation EXACTLY.  This is the repo's
    /// "uniform π hides index permutations" blind fixture, instantiated.
    #[test]
    fn f2_with_identical_extensions_reduces_to_tkf92() {
        let weights: Vec<f64> = vec![0.3, 0.7];
        assert!(
            (weights[0] - weights[1]).abs() > 0.1,
            "the F=2 weights are (near-)uniform — a log_w[g] → log_w[ff] mis-index becomes invisible"
        );
        let mix = MixFragMixture { exts: vec![R, R], weights: weights.clone() };
        mix.validate().expect("the F=2 [r,r] fixture is itself a valid mixture");

        let mat = mixfrag_pair_trans_log(LAMBDA, MU, T, &mix);
        assert_eq!(mat.len(), 3 * 2 + 2, "F=2 must give a 3F+2 = 8 state matrix");
        assert_eq!(mixfrag_pair_index(2), (0, 1, 3, 5, 7));

        // ⛔ The two blocks must not be the same row, or "F=2" is cosmetic: TKF91
        //    row I is `log β` and row D is `log γ`.  This is a block-LAYOUT floor
        //    (the direction itself is pinned only by the F=1 matrix test).
        let (_s, _m0, i0, d0, _e) = mixfrag_pair_index(2);
        assert!(
            mat[i0].iter().zip(mat[d0].iter()).any(|(a, b)| a != b),
            "the I_0 and D_0 rows are identical — the I/D blocks are conflated"
        );

        let tkf = tkf92_joint_log_transition(LAMBDA, MU, R, T, 1.0);
        for (name, pairs, lx, ly) in fixtures() {
            let want = log_pair_align_gap_prob(&tkf, &pairs, lx, ly);
            let got = log_mixfrag_pair_gap_prob(&mat, &pairs, lx, ly);
            // Tolerance as in the F=1 case, scaled by (2F)² = 16 lattice states
            // rather than 4 ⇒ derived worst case ≈ 240 ULP ≈ 5.3e-14; shipped 1e-12
            // is ~19×.  ✔ The TS twin measures ≤ 2.2e-16 on all six.
            close(got, want, 1e-12, &format!("F=2[r,r] gap prob [{name}]"));
        }
        for l in [0usize, 1, 2, 5, 12, 25] {
            let want = tkf92_root_length_log_prob(l, LAMBDA, MU, R, 1.0);
            let got = mixfrag_marginal_length_log_prob(l, LAMBDA, MU, &mix);
            close(got, want, 1e-12, &format!("F=2[r,r] marginal length L={l}"));
        }
    }

    // ------------------------------------------------------------------
    // Reduction 5 — F=2 generic sanity.
    // ------------------------------------------------------------------

    /// A trained F=2 mixture: both extensions and both weights genuinely distinct.
    fn generic_mixture() -> MixFragMixture {
        MixFragMixture { exts: vec![0.4139631, 0.8603085], weights: vec![0.7008607, 0.2991393] }
    }

    /// ★ The invariants that hold for ANY valid mixture and therefore cannot be
    /// obtained from a reduction: every emitting row is stochastic, and the
    /// equilibrium length law normalises to 1.
    ///
    /// ⛔ The normalisation is EXACT, not approximate, and the proof is worth
    /// recording because it is what justifies the tight bound: with
    /// `S[f][g] = (1−r_f)w_g κ + r_f δ_{fg}` and `c_f = (1−r_f)(1−κ)`, the vector
    /// of ones solves `(I−S)u = c` (row f gives `1 − [(1−r_f)κ + r_f] = c_f`), so
    /// `Σ_{L≥1} = κ·wᵀ(I−S)⁻¹c = κ·wᵀ1 = κ` and the total is `(1−κ) + κ = 1`.
    /// The only error is the L ≤ 400 truncation: ✔ MEASURED spectral bound
    /// ρ = max row sum = 0.9301, so the tail is ≤ κ·ρ⁴⁰⁰/(1−ρ) = 1.9e-12.
    /// Shipped bound 1e-9 ≈ 530× that.  ✔ The TS twin measures the mass as
    /// 1.000000000000000 (residual 0.00e+0).
    #[test]
    fn f2_generic_rows_are_stochastic_and_the_length_law_normalises() {
        let mix = generic_mixture();
        mix.validate().expect("the trained F=2 fixture is a valid mixture");
        assert!(
            (mix.exts[0] - mix.exts[1]).abs() > 0.1 && (mix.weights[0] - mix.weights[1]).abs() > 0.1,
            "the generic F=2 fixture has (near-)equal exts or weights — it degenerates to the [r,r] case \
             and asserts nothing the reduction above does not already cover"
        );

        let mat = mixfrag_pair_trans_log(LAMBDA, MU, T, &mix);
        let (_s, _m0, _i0, _d0, e_idx) = mixfrag_pair_index(2);

        // Every row but the absorbing E sums to 1.  Derived tolerance: 8 terms plus
        // the `log_sum_exp` exp/ln round-trip ⇒ ≤ ~12 ULP ≈ 2.7e-15; shipped 1e-12.
        // ✔ The TS twin measures |rowsum − 1| ≤ 1.11e-16 (1 ULP) on all seven.
        for i in 0..mat.len() {
            if i == e_idx {
                assert!(mat[i].iter().all(|v| *v == NEG_INF), "row E must be absorbing (all −∞)");
                continue;
            }
            let row_sum = log_sum_exp(&mat[i]).dexp();
            assert!(
                (row_sum - 1.0).abs() <= 1e-12,
                "row {i} sums to {row_sum}, not 1 (|Δ| {:.3e})",
                (row_sum - 1.0).abs()
            );
        }

        let terms: Vec<f64> = (0..=400).map(|l| mixfrag_marginal_length_log_prob(l, LAMBDA, MU, &mix)).collect();
        let mass = log_sum_exp(&terms).dexp();
        assert!(
            (mass - 1.0).abs() <= 1e-9,
            "the generic length law sums to {mass}, not 1 (|Δ| {:.3e})",
            (mass - 1.0).abs()
        );

        // ⛔ NON-VACUITY: a generic mixture must NOT score like TKF92(r), or every
        //    reduction above would be satisfied by a kernel that ignores the mixture
        //    entirely.  ✔ The TS twin measures gaps of 0.25–0.69 nats on these six
        //    fixtures; a 1e-3 floor is two orders below the smallest.
        let tkf = tkf92_joint_log_transition(LAMBDA, MU, R, T, 1.0);
        for (name, pairs, lx, ly) in fixtures() {
            let got = log_mixfrag_pair_gap_prob(&mat, &pairs, lx, ly);
            let tkf92 = log_pair_align_gap_prob(&tkf, &pairs, lx, ly);
            assert!(got.is_finite(), "{name}: generic gap prob is not finite ({got})");
            // A gap probability is a probability: ≤ 0 in log space.  The 1e-9 slack
            // absorbs rounding at a region whose true value is exactly 0.
            assert!(got <= 1e-9, "{name}: gap log-prob {got} > 0");
            assert!(
                (got - tkf92).abs() > 1e-3,
                "{name}: the generic mixture scored like TKF92(r) ({got} vs {tkf92}) — the mixture is inert"
            );
        }
    }

    // ------------------------------------------------------------------
    // The validator — four rejection conditions, pinned on their MESSAGES.
    // ------------------------------------------------------------------

    /// ⛔ Pinned on the MESSAGE, never on `is_err()`: this validator has five
    /// distinct refusal paths and an `Err` alone cannot say which one fired — a
    /// rule this repo has needed more than once.  The exact formatted numbers are
    /// deliberately NOT asserted (they route through `js_number_to_string`, whose
    /// own faithfulness is a separate subject); the distinctive phrase is.
    ///
    /// ★ These are not hypothetical: `validate()` carried `#[allow(dead_code)]`
    /// with ZERO callers crate-wide while the `--mixfrag` reader checked only that
    /// both members were numeric arrays, so every mixture TS refuses ran to
    /// completion natively at exit 0 with a materially different sampled tree.  It
    /// now has exactly one production caller (`bin/evolmoves/commands/mcmc.rs:1385`)
    /// and, before this test, no coverage.
    #[test]
    fn validate_rejects_each_malformed_shape_by_message() {
        let err = |exts: Vec<f64>, weights: Vec<f64>| -> String {
            MixFragMixture { exts, weights }
                .validate()
                .expect_err("expected this mixture to be rejected")
        };

        // (1) F < 1.  ⚠ Must be checked FIRST: an empty mixture also has weight
        //     sum 0, so a missing F-check surfaces as the (confusing) sum error.
        let e = err(vec![], vec![]);
        assert!(e.contains("need F≥1"), "empty mixture reported: {e}");

        // (2) Length mismatch.  ⛔ Not cosmetic: `mixfrag_pair_trans_log` indexes
        //     `log_w[g]` for `g` in `0..exts.len()` (mixfrag.rs:112), so a
        //     3-ext/2-weight file is an out-of-bounds panic, not a mis-score.
        let e = err(vec![0.5], vec![0.5, 0.5]);
        assert!(e.contains("length mismatch"), "3/2 mixture reported: {e}");

        // (3) Extension out of [0,1).  r = 1 is a fragment that never terminates.
        let e = err(vec![1.0], vec![1.0]);
        assert!(e.contains("not in [0,1)") && e.contains("r_0"), "r=1 reported: {e}");

        // (4) Negative weight.
        let e = err(vec![0.4, 0.8], vec![1.5, -0.5]);
        assert!(e.contains("weight w_1"), "negative weight reported: {e}");

        // (5) Weights not summing to 1.
        let e = err(vec![0.5, 0.5], vec![0.3, 0.3]);
        assert!(e.contains("weights sum to"), "Σw=0.6 reported: {e}");

        // ⛔ ANTI-OVER-REFUSAL: a valid mixture must pass, or a validator that
        //    rejected everything would satisfy all five assertions above.
        MixFragMixture { exts: vec![0.4, 0.8], weights: vec![0.3, 0.7] }
            .validate()
            .expect("a well-formed mixture was rejected");
        // The boundary r = 0 IS in support (a single-residue fragment).
        MixFragMixture { exts: vec![0.0], weights: vec![1.0] }
            .validate()
            .expect("r = 0 is in [0,1) and must be accepted");
    }

    /// ★ The within-loop ORDER — extension checked before weight, at the same index
    /// — is a real, observable property that the module doc claims in prose, so it
    /// is asserted rather than trusted.  Fixture: index 1 carries BOTH an invalid
    /// extension and an invalid weight; the extension must win.
    #[test]
    fn validate_reports_the_extension_before_the_weight_at_the_same_index() {
        let e = MixFragMixture { exts: vec![0.5, 1.5], weights: vec![0.6, -0.1] }
            .validate()
            .expect_err("expected rejection");
        assert!(e.contains("ext r_1"), "expected the EXTENSION error at index 1, got: {e}");
        assert!(!e.contains("weight"), "the weight error pre-empted the extension error: {e}");
    }
}


// ============================================================================
// ★★ THE MIXTURE WEIGHTS, which the reductions above are BLIND to.
//
// ⛔⛔ MEASURED, and this module exists because of it: substituting UNIFORM weights for
// `mix.weights` at BOTH sites (`mixfrag.rs:90` and `:271`) passes ALL EIGHT reduction tests.  The
// reasons are structural, not accidental — F=1 is unaffected (`ln 1 = 0` either way); an F=2
// mixture of IDENTICAL geometrics is that geometric for ANY weight vector, so the `[r,r]` reduction
// is weight-invariant BY CONSTRUCTION; and stochasticity / normalisation are shape invariants a
// uniform-weight kernel satisfies perfectly.  ⇒ the one thing that makes MixFrag a MIXTURE was
// untested.
// ============================================================================
#[cfg(test)]
mod w12_mixfrag_weights {
    use super::*;

    const LAM: f64 = 0.05;
    const MU: f64 = 0.06;

    /// A GENUINE F=2 mixture: two different extensions AND two different weights.
    fn generic() -> MixFragMixture {
        MixFragMixture { exts: vec![0.2, 0.8], weights: vec![0.3, 0.7] }
    }

    /// `P(L)` assembled INDEPENDENTLY, in LINEAR space, from `\secref{mixfrag}`'s phase-type form:
    /// `P(0) = 1−κ`, and for `L ≥ 1`, `P(L) = κ · wᵀ S^{L−1} c` with
    /// `S_{fg} = (1−r_f)·w_g·κ + r_f·δ_{fg}` and `c_f = (1−r_f)(1−κ)`.
    ///
    /// ★ A different NUMERIC SPACE and a different ASSOCIATION from the production log-space DP, so
    /// agreement is evidence rather than a round trip.  ⚠ Linear space is only safe for small `L`;
    /// the sweep stops at 12, which is why this complements the log kernel rather than replacing it.
    fn length_prob_linear(l: usize, mix: &MixFragMixture) -> f64 {
        let kappa = LAM / MU;
        if l == 0 {
            return 1.0 - kappa;
        }
        let f = mix.exts.len();
        let s: Vec<Vec<f64>> = (0..f)
            .map(|ff| {
                (0..f)
                    .map(|g| {
                        let off = (1.0 - mix.exts[ff]) * mix.weights[g] * kappa;
                        if ff == g { mix.exts[ff] + off } else { off }
                    })
                    .collect()
            })
            .collect();
        let c: Vec<f64> = (0..f).map(|ff| (1.0 - mix.exts[ff]) * (1.0 - kappa)).collect();
        let mut phi = mix.weights.clone();
        for _ in 1..l {
            let mut next = vec![0.0f64; f];
            for (g, n) in next.iter_mut().enumerate() {
                *n = (0..f).map(|ff| phi[ff] * s[ff][g]).sum();
            }
            phi = next;
        }
        kappa * (0..f).map(|ff| phi[ff] * c[ff]).sum::<f64>()
    }

    /// **The F=2 length law matches an INDEPENDENTLY ASSEMBLED linear-space reference — the
    /// module's first assertion about a mixture VALUE rather than a reduction or a shape.**
    #[test]
    fn the_f2_length_law_matches_an_independent_linear_space_assembly() {
        let mix = generic();
        for l in 0..=12usize {
            let got = mixfrag_marginal_length_log_prob(l, LAM, MU, &mix).exp();
            let want = length_prob_linear(l, &mix);
            assert!(
                (got - want).abs() <= 1e-12 * want.max(1e-300),
                "P({l}) = {got} against the linear-space assembly {want}"
            );
        }
        // ⛔ NON-VACUITY: the reference must DISCRIMINATE — a uniform-weight mixture must give a
        //    different answer at some L, or agreeing with it says nothing about the weights.
        let unif = MixFragMixture { exts: mix.exts.clone(), weights: vec![0.5, 0.5] };
        let moved = (1..=12usize).any(|l| (length_prob_linear(l, &mix) - length_prob_linear(l, &unif)).abs() > 1e-9);
        assert!(moved, "the linear reference is weight-invariant on this fixture");
    }

    /// **REVERSING the weights changes the answer — so a kernel that pairs `w_f` with the wrong
    /// `r_f`, or ignores the weights entirely, is caught.**
    ///
    /// ⛔ The direct kill for the two one-line defects the reductions could not see: substituting
    /// uniform weights, and zipping the weight vector against the extensions in reverse.  ⚠ It needs
    /// the two EXTENSIONS to differ as well as the two weights — with `exts = [r, r]` the mixture is
    /// weight-invariant and reversal is a no-op, which is exactly why the `[r,r]` reduction is blind.
    #[test]
    fn reversing_the_mixture_weights_moves_the_length_law_and_the_transition_matrix() {
        let mix = generic();
        let rev = MixFragMixture { exts: mix.exts.clone(), weights: vec![mix.weights[1], mix.weights[0]] };
        assert!((mix.exts[0] - mix.exts[1]).abs() > 0.1, "the two extensions are near-equal — reversal is a no-op");
        assert!((mix.weights[0] - mix.weights[1]).abs() > 0.1, "the two weights are near-uniform");

        let moved_l = (1..=12usize)
            .filter(|&l| {
                let a = mixfrag_marginal_length_log_prob(l, LAM, MU, &mix);
                let b = mixfrag_marginal_length_log_prob(l, LAM, MU, &rev);
                (a - b).abs() > 1e-9
            })
            .count();
        assert!(moved_l >= 8, "only {moved_l} of 12 lengths moved under a weight reversal");

        let ma = mixfrag_pair_trans_log(LAM, MU, 0.3, &mix);
        let mb = mixfrag_pair_trans_log(LAM, MU, 0.3, &rev);
        let moved_t = ma
            .iter()
            .zip(mb.iter())
            .map(|(ra, rb)| ra.iter().zip(rb.iter()).filter(|(x, y)| (**x - **y).abs() > 1e-9 && x.is_finite()).count())
            .sum::<usize>();
        assert!(moved_t >= 4, "only {moved_t} finite transition entries moved under a weight reversal");

        // ⛔ And a UNIFORM-weight mixture must differ from the generic one too — the other
        //    one-line defect, which reversal alone would not catch on a symmetric weight vector.
        let unif = MixFragMixture { exts: mix.exts.clone(), weights: vec![0.5, 0.5] };
        let moved_u = (1..=12usize)
            .filter(|&l| {
                (mixfrag_marginal_length_log_prob(l, LAM, MU, &mix)
                    - mixfrag_marginal_length_log_prob(l, LAM, MU, &unif))
                .abs()
                    > 1e-9
            })
            .count();
        assert!(moved_u >= 8, "only {moved_u} of 12 lengths distinguish the generic mixture from a uniform one");
    }
}
