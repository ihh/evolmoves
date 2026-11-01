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
#[derive(Clone, Debug, serde::Deserialize)]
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
    pub(crate) fn validate(&self) -> Result<(), String> {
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
