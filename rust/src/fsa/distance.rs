//! Distance estimation from an MSA.
//!
//! Mirrors `ts/fsa/distance.ts`.  For every (i, j) pair, walks the MSA
//! columns to tabulate deterministic counts N[5×5] and W[A×A], then runs
//! NR on log(τ) (analytic derivatives) to get τ_ij.  No FB needed — counts
//! come directly from the alignment.

use crate::numerics::math::Real;
use crate::fsa::{S, M, I, D, E};
use crate::fsa::newton::newton_on_log_tau;
use rustc_hash::FxHashMap;

#[derive(Clone, Debug)]
pub struct DistanceMatrix {
    /// d[i][j] = ML τ between sequence i and sequence j; diagonal 0; symmetric.
    pub d: Vec<Vec<Real>>,
    /// Mirror of `d` (kept for parity with the TS API).
    pub q_star: Vec<Vec<Real>>,
}

/// Compute distances from MSA-implied alignments.
///
/// `col_assignments[i][k]` is the column index for residue k (0-indexed) of
/// sequence i; columns 0..n_cols−1.
/// TS `DEFAULT_MIN_ALIGNED_SITES` / `DEFAULT_FALLBACK_DISTANCE` (`ts/fsa/distance.ts`): a pair with
/// fewer than 3 matched (both-residue) columns has too little substitution signal, so its ML τ is
/// replaced by the far-apart fallback 10.0.  The joint warm-start wasm path passes `min_aligned_sites=0`
/// (fallback disabled — the fallback is applied TS-side in `fsa-wasm.ts`), whereas the model-finder guide
/// uses these defaults.
pub const DEFAULT_MIN_ALIGNED_SITES: usize = 3;
pub const DEFAULT_FALLBACK_DISTANCE: Real = 10.0;

pub fn distances_from_msa(
    sequences: &[Vec<u32>],
    col_assignments: &[Vec<u32>],
    n_cols: u32,
    lambda: Real, mu: Real, r: Real,
    qsub_rows: &[Vec<Real>],
    pi: &[Real],
    tau_init: Real,
    n_newton_iters: usize,
    use_indels: bool,
    min_aligned_sites: usize,
    fallback_distance: Real,
) -> DistanceMatrix {
    let n = sequences.len();
    let a_size = pi.len();
    let mut d = vec![vec![0.0; n]; n];
    let mut q_star = vec![vec![0.0; n]; n];

    // Per-sequence column-to-residue lookup.
    let mut col_to_res: Vec<FxHashMap<u32, usize>> = Vec::with_capacity(n);
    for si in 0..n {
        let mut m = FxHashMap::default();
        for (k, &col) in col_assignments[si].iter().enumerate() {
            m.insert(col, k);
        }
        col_to_res.push(m);
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let (n_counts, w_counts, matched) = pair_counts_from_msa(
                &sequences[i], &sequences[j],
                &col_to_res[i], &col_to_res[j],
                n_cols, a_size,
            );
            // Sparse-overlap fallback (TS `distancesFromMSA`): below `min_aligned_sites` matched columns,
            // the ML estimate is untrusted → `fallback_distance`.  `min_aligned_sites == 0` disables it.
            let tau = if min_aligned_sites > 0 && matched < min_aligned_sites {
                fallback_distance
            } else {
                newton_on_log_tau(
                    lambda, mu, r, tau_init, qsub_rows, &n_counts, &w_counts, n_newton_iters, use_indels,
                ).tau
            };
            d[i][j] = tau;
            d[j][i] = tau;
            q_star[i][j] = tau;
            q_star[j][i] = tau;
        }
    }
    DistanceMatrix { d, q_star }
}

fn pair_counts_from_msa(
    x_seq: &[u32], y_seq: &[u32],
    x_col_to_res: &FxHashMap<u32, usize>,
    y_col_to_res: &FxHashMap<u32, usize>,
    n_cols: u32, a_size: usize,
) -> ([[Real; 5]; 5], Vec<Vec<Real>>, usize) {
    let mut n = [[0.0; 5]; 5];
    let mut w = vec![vec![0.0_f64; a_size]; a_size];
    let mut matched = 0usize;
    let mut prev = S;
    for c in 0..n_cols {
        let ki = x_col_to_res.get(&c).copied();
        let kj = y_col_to_res.get(&c).copied();
        let cur = match (ki, kj) {
            (Some(ki), Some(kj)) => {
                w[x_seq[ki] as usize][y_seq[kj] as usize] += 1.0;
                matched += 1;
                M
            }
            (Some(_), None) => D,
            (None, Some(_)) => I,
            (None, None)    => continue,
        };
        n[prev][cur] += 1.0;
        prev = cur;
    }
    n[prev][E] += 1.0;
    (n, w, matched)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Identical 2-seq MSA: distance finite, symmetric, zero diagonal.
    /// Exact value is left to parity tests vs the TS fixture.
    #[test]
    fn identical_seqs_finite_symmetric() {
        let seqs = vec![vec![0u32, 1, 0, 1], vec![0u32, 1, 0, 1]];
        let col = vec![vec![0u32, 1, 2, 3], vec![0u32, 1, 2, 3]];
        let q_rows = vec![vec![-1.0, 1.0], vec![1.0, -1.0]];
        let pi = vec![0.5, 0.5];
        let res = distances_from_msa(&seqs, &col, 4, 0.03, 0.032, 0.65, &q_rows, &pi, 1.0, 5, true, 0, 0.0);
        assert!(res.d[0][1] > 0.0);
        assert!(res.d[0][1].is_finite());
        assert!(res.d[0][1] <= crate::fsa::newton::TAU_MAX);
        // symmetric, zero diagonal
        assert_eq!(res.d[0][1], res.d[1][0]);
        assert_eq!(res.d[0][0], 0.0);
        assert_eq!(res.d[1][1], 0.0);
    }
}
