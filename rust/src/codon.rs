//! Codon-model support (§18.1) — port of `ts/substmodels/codon.ts` + the GY94 rate matrix of
//! `ts/substmodels/goldman-yang.ts` (`buildGY94RateMatrix`).
//!
//! The 61 sense codons of the standard genetic code (KGH07 / `ECMrest.dat` order — LOAD-BEARING,
//! matches the empirical-model keying + the `codonFreqs` the caller passes), the standard genetic
//! code (NCBI table 1, TCAG³ grid), the codon-pair connectivity (single-nucleotide neighbour /
//! transition / synonymy) precomputed once, and the Goldman-Yang (1994) reversible codon generator
//! `Q_ij = π_j·(ts?κ:1)·(syn?1:ω)` (unit-rate-normalised).  Every numeric formula + summation order
//! is byte-identical to the TS so the codon likelihood + ω/κ moves are bit-identical to `runMCMC`.

use std::sync::OnceLock;

/// The 61 sense codons of the standard genetic code, in the KGH07 (`ECMrest.dat`) ordering — verbatim
/// from `ts/substmodels/codon.ts` `STANDARD_CODON_ORDER`.  The three stops (TAA, TAG, TGA) are excluded.
/// ORDER IS LOAD-BEARING: DO NOT re-sort.
pub const STANDARD_CODON_ORDER: [&str; 61] = [
    "TTT", "TTC", "TTA", "TTG", "TCT", "TCC", "TCA", "TCG", "TAT", "TAC",
    "TGT", "TGC", "TGG", "CTT", "CTC", "CTA", "CTG", "CCT", "CCC", "CCA",
    "CCG", "CAT", "CAC", "CAA", "CAG", "CGT", "CGC", "CGA", "CGG", "ATT",
    "ATC", "ATA", "ATG", "ACT", "ACC", "ACA", "ACG", "AAT", "AAC", "AAA",
    "AAG", "AGT", "AGC", "AGA", "AGG", "GTT", "GTC", "GTA", "GTG", "GCT",
    "GCC", "GCA", "GCG", "GAT", "GAC", "GAA", "GAG", "GGT", "GGC", "GGA",
    "GGG",
];

/// Number of sense codons (61 for the standard code).
pub const N_SENSE_CODONS: usize = 61;

/// The standard genetic-code amino-acids in TCAG³ order (NCBI translation table 1) — the "AAs" field,
/// verbatim from `ts/substmodels/codon.ts`.  `'*'` marks a stop codon.  Index = the TCAG³ enumeration
/// (`b1×b2×b3`, bases `T,C,A,G`), matching the TS `code[b1+b2+b3] = aas[k++]` construction.
const AAS_TCAG: &[u8; 64] = b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";

/// The amino-acid (single-letter, `'*'`=stop) that a 3-nucleotide DNA codon translates to, via the
/// NCBI table-1 TCAG³ grid — byte-identical to TS `STANDARD_GENETIC_CODE[codon]`.  `codon` must be
/// uppercase DNA (T, not U); returns `None` on any non-ACGT base.
fn amino_acid_of(codon: &[u8; 3]) -> Option<u8> {
    // base index in TCAG order.
    let bi = |c: u8| -> Option<usize> {
        match c {
            b'T' => Some(0),
            b'C' => Some(1),
            b'A' => Some(2),
            b'G' => Some(3),
            _ => None,
        }
    };
    let (i1, i2, i3) = (bi(codon[0])?, bi(codon[1])?, bi(codon[2])?);
    let k = i1 * 16 + i2 * 4 + i3; // b1×b2×b3, TCAG³ enumeration (== TS's k++ order)
    Some(AAS_TCAG[k])
}

/// Per-ordered-pair Goldman-Yang connectivity (port of TS `CodonPairInfo`).
#[derive(Clone, Copy)]
pub struct CodonPairInfo {
    pub connected: bool,  // differ at exactly one nucleotide position
    pub transition: bool, // the single differing change is a transition (purine↔purine / pyrimidine↔pyrimidine)
    pub synonymous: bool, // the two codons translate to the same amino acid
}

/// A purine↔purine (A,G) or pyrimidine↔pyrimidine (C,T) change is a transition (port of TS `isTransition`).
fn is_transition(a: u8, b: u8) -> bool {
    let purine = |n: u8| n == b'A' || n == b'G';
    let pyrimidine = |n: u8| n == b'C' || n == b'T';
    (purine(a) && purine(b)) || (pyrimidine(a) && pyrimidine(b))
}

/// `CODON_CONNECTIVITY[i*61+j]` for the 61 sense codons in `STANDARD_CODON_ORDER` — built once from the
/// genetic code (port of the TS module-load IIFE).  Depends only on the code, so it is shared by every
/// `Q` rebuild.  The `i`-outer/`j`-inner build order matches TS (the table is symmetric in structure but
/// we mirror the exact construction).
pub fn codon_connectivity() -> &'static [CodonPairInfo] {
    static TABLE: OnceLock<Vec<CodonPairInfo>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let n = N_SENSE_CODONS;
        let codons: Vec<[u8; 3]> = STANDARD_CODON_ORDER
            .iter()
            .map(|c| {
                let b = c.as_bytes();
                [b[0], b[1], b[2]]
            })
            .collect();
        let aa: Vec<u8> = codons.iter().map(|c| amino_acid_of(c).expect("sense codon")).collect();
        let mut table = vec![
            CodonPairInfo { connected: false, transition: false, synonymous: false };
            n * n
        ];
        for i in 0..n {
            let ci = &codons[i];
            for j in 0..n {
                if i == j {
                    continue;
                }
                let cj = &codons[j];
                let mut diff_count = 0;
                let (mut diff_a, mut diff_b) = (0u8, 0u8);
                for p in 0..3 {
                    if ci[p] != cj[p] {
                        diff_count += 1;
                        diff_a = ci[p];
                        diff_b = cj[p];
                    }
                }
                if diff_count == 1 {
                    table[i * n + j] = CodonPairInfo {
                        connected: true,
                        transition: is_transition(diff_a, diff_b),
                        synonymous: aa[i] == aa[j],
                    };
                }
            }
        }
        table
    })
}

/// Build the Goldman-Yang (1994) codon rate matrix from `omega` (dN/dS), `kappa` (ts/tv), and codon
/// equilibrium frequencies `codon_freqs` (length 61, `STANDARD_CODON_ORDER` order; need NOT be
/// normalised).  Byte-identical port of `ts/substmodels/goldman-yang.ts:buildGY94RateMatrix`:
///
///   `Q_ij = π_j·(transition ? κ : 1)·(synonymous ? 1 : ω)` for single-nt neighbours, 0 otherwise;
///   when `normalize`, off-diagonals ÷ `μ̄ = Σ_{i≠j} π_i·Q_ij` (accumulated i-outer/j-inner); diagonal
///   = −Σ_{j} row (ascending j, matching TS `setNegativeDiagonal`).
///
/// Returns `(q, pi)`: `q` row-major `61×61` (with negative diagonals), `pi` the length-61 normalised
/// frequencies (the reversible eqm).  `Err` on a bad length / non-positive freq sum / negative ω,κ
/// (mirrors the TS throws — the caller turns these into a rejected move / config error).
pub fn build_gy94_rate_matrix(
    omega: f64,
    kappa: f64,
    codon_freqs: &[f64],
    normalize: bool,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = N_SENSE_CODONS;
    if codon_freqs.len() != n {
        return Err(format!(
            "build_gy94_rate_matrix: expected {} codon frequencies, got {}.",
            n,
            codon_freqs.len()
        ));
    }
    // `!(omega >= 0)` so NaN also rejects (matches TS).
    if !(omega >= 0.0) || !(kappa >= 0.0) {
        return Err(format!(
            "build_gy94_rate_matrix: omega and kappa must be >= 0 (got omega={omega}, kappa={kappa})."
        ));
    }
    let freq_sum: f64 = codon_freqs.iter().sum();
    if !(freq_sum > 0.0) {
        return Err("build_gy94_rate_matrix: codon frequencies sum to a non-positive value.".into());
    }
    let pi: Vec<f64> = codon_freqs.iter().map(|&f| f / freq_sum).collect();

    let conn = codon_connectivity();
    let mut q = vec![0.0f64; n * n];

    // First pass: set the un-normalised off-diagonals + accumulate the equilibrium mean rate
    // μ̄ = Σ_{i≠j,connected} π_i·(π_j·s) in i-outer/j-inner order (bit-identical to TS).
    let mut mean_rate = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let info = conn[i * n + j];
            if !info.connected {
                continue;
            }
            let s = (if info.transition { kappa } else { 1.0 }) * (if info.synonymous { 1.0 } else { omega });
            let rate = pi[j] * s;
            q[i * n + j] = rate;
            mean_rate += pi[i] * rate; // π_i·Q_ij equilibrium flux
        }
    }
    // Second pass: re-set the off-diagonals normalised (÷ μ̄) — SAME iteration order, `s` recomputed
    // exactly as TS (not `rate*inv`), so the float value matches TS's `pi[j]*s*inv`.
    if normalize && mean_rate > 0.0 {
        let inv = 1.0 / mean_rate;
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let info = conn[i * n + j];
                if !info.connected {
                    continue;
                }
                let s = (if info.transition { kappa } else { 1.0 }) * (if info.synonymous { 1.0 } else { omega });
                q[i * n + j] = pi[j] * s * inv;
            }
        }
    }
    // setNegativeDiagonal: Q[i][i] = −Σ_{j≠i} Q[i][j] (ascending j — the diagonal is 0 here, so the
    // TS row-reduce `+0` at j=i is a no-op).  Matches block_gibbs::build_gtr_q + TS DenseRateMatrix.
    for i in 0..n {
        let mut diag = 0.0f64;
        for j in 0..n {
            if j != i {
                diag -= q[i * n + j];
            }
        }
        q[i * n + i] = diag;
    }
    Ok((q, pi))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn genetic_code_spot_checks() {
        // TCAG³ grid: ATG=Met(M), TGG=Trp(W), TTT=Phe(F), GGG=Gly(G); stops excluded from the order.
        assert_eq!(amino_acid_of(b"ATG"), Some(b'M'));
        assert_eq!(amino_acid_of(b"TGG"), Some(b'W'));
        assert_eq!(amino_acid_of(b"TTT"), Some(b'F'));
        assert_eq!(amino_acid_of(b"GGG"), Some(b'G'));
        assert_eq!(amino_acid_of(b"TAA"), Some(b'*'));
        // no stop codon appears in the 61-sense order.
        for c in STANDARD_CODON_ORDER {
            let b = c.as_bytes();
            assert_ne!(amino_acid_of(&[b[0], b[1], b[2]]), Some(b'*'), "{c} is a stop");
        }
        assert_eq!(STANDARD_CODON_ORDER.len(), N_SENSE_CODONS);
    }

    #[test]
    fn connectivity_examples() {
        let conn = codon_connectivity();
        let idx = |c: &str| STANDARD_CODON_ORDER.iter().position(|&x| x == c).unwrap();
        // TTT(F) vs TTC(F): differ at pos 2 (T→C), a transition (pyrimidine↔pyrimidine), synonymous.
        let a = conn[idx("TTT") * N_SENSE_CODONS + idx("TTC")];
        assert!(a.connected && a.transition && a.synonymous);
        // TTT(F) vs TTA(L): differ at pos 2 (T→A), a transversion, NON-synonymous.
        let b = conn[idx("TTT") * N_SENSE_CODONS + idx("TTA")];
        assert!(b.connected && !b.transition && !b.synonymous);
        // TTT vs GGG differ at 3 positions ⇒ not connected.
        let c = conn[idx("TTT") * N_SENSE_CODONS + idx("GGG")];
        assert!(!c.connected);
    }

    #[test]
    fn gy94_reversible_and_unit_rate() {
        let freqs = vec![1.0 / 61.0; 61];
        let (q, pi) = build_gy94_rate_matrix(0.4, 2.0, &freqs, true).unwrap();
        let n = N_SENSE_CODONS;
        // reversibility π_i Q_ij = π_j Q_ji.
        let mut max_asym = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                max_asym = max_asym.max((pi[i] * q[i * n + j] - pi[j] * q[j * n + i]).abs());
            }
        }
        assert!(max_asym < 1e-15, "reversibility asym {max_asym}");
        // unit expected rate −Σ_i π_i Q_ii = 1.
        let expected: f64 = (0..n).map(|i| -pi[i] * q[i * n + i]).sum();
        assert!((expected - 1.0).abs() < 1e-12, "unit rate {expected}");
        // rows sum to ~0.
        for i in 0..n {
            let rs: f64 = (0..n).map(|j| q[i * n + j]).sum();
            assert!(rs.abs() < 1e-12, "row {i} sum {rs}");
        }
    }
}
