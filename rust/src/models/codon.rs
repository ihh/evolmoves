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
use crate::numerics::detm::DetMath;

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

/// Per-ordered-pair Goldman-Yang connectivity (port of TS `CodonPairInfo`).  `target_nuc_idx` is the
/// φ-index (ACGT order, A=0) of the CHANGED target nucleotide `b` in codon `j` — used by MutSel
/// (`Q_ij ∝ φ_b`), not by GY94 (`Q_ij ∝ π_j`); `-1` when `!connected`.  Additive to the GY94 fields
/// (GY94's build ignores it), so the single shared `codon_connectivity()` table serves both models.
#[derive(Clone, Copy)]
pub struct CodonPairInfo {
    pub connected: bool,  // differ at exactly one nucleotide position
    pub transition: bool, // the single differing change is a transition (purine↔purine / pyrimidine↔pyrimidine)
    pub synonymous: bool, // the two codons translate to the same amino acid
    pub target_nuc_idx: i8, // φ-index (ACGT) of the changed nt in j (MutSel); -1 when !connected
}

/// A purine↔purine (A,G) or pyrimidine↔pyrimidine (C,T) change is a transition (port of TS `isTransition`).
fn is_transition(a: u8, b: u8) -> bool {
    let purine = |n: u8| n == b'A' || n == b'G';
    let pyrimidine = |n: u8| n == b'C' || n == b'T';
    (purine(a) && purine(b)) || (pyrimidine(a) && pyrimidine(b))
}

/// Nucleotide → φ-index in ACGT order (A=0, C=1, G=2, T=3), matching TS `mutsel.ts NUC_INDEX`; `-1`
/// on any non-ACGT base.  (Distinct from the TCAG grid `amino_acid_of` uses for the genetic code.)
fn nuc_index_acgt(b: u8) -> i8 {
    match b {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' => 3,
        _ => -1,
    }
}

/// The 20 standard amino acids in single-letter alphabetical order (TS `mutsel.ts AA_ORDER`) — the
/// index order of the `mutsel.fitness` slot.
pub const AA_ORDER: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

/// Amino-acid letter → its index into [`AA_ORDER`]; `None` if not one of the 20.
fn aa_order_index(aa: u8) -> Option<usize> {
    AA_ORDER.iter().position(|&x| x == aa)
}

/// Codon `i` (in [`STANDARD_CODON_ORDER`]) → the index into [`AA_ORDER`] of the amino acid it
/// translates to (TS `mutsel.ts CODON_AA_INDEX`).  Built once; synonymous codons share an index.
pub fn codon_aa_index() -> &'static [usize; N_SENSE_CODONS] {
    static TABLE: OnceLock<[usize; N_SENSE_CODONS]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0usize; N_SENSE_CODONS];
        for (i, c) in STANDARD_CODON_ORDER.iter().enumerate() {
            let b = c.as_bytes();
            let aa = amino_acid_of(&[b[0], b[1], b[2]]).expect("sense codon");
            t[i] = aa_order_index(aa).expect("sense-codon AA is one of the 20");
        }
        t
    })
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
            CodonPairInfo { connected: false, transition: false, synonymous: false, target_nuc_idx: -1 };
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
                        target_nuc_idx: nuc_index_acgt(diff_b),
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

// ===========================================================================
// MutSel (mutation-selection) codon model — Halpern-Bruno (1998) / Yang-Nielsen
// (2008) FMutSel.  Port of `ts/substmodels/mutsel.ts`.  Q_ij = φ_b·(ts?κ:1)·S(F_j−F_i)
// for single-nt neighbours, reversible w.r.t. π_i ∝ (∏ φ)·e^{F_i} (61 sense codons).
// The AA-level (20 fitnesses) is the synonymous-constant special case of the codon-level.
// ===========================================================================

/// The Halpern-Bruno mutation-selection fixation term `S(d)=d/(1−e^{−d})` with the removable
/// singularity `S(0)=1`, the Taylor branch `1+d/2` for `|d|<1e-8`, and the det-math `expm1` form
/// otherwise (`−expm1(−d)=1−e^{−d}`) — byte-identical to TS `fixationTerm` (same libm expm1 on WASM).
pub fn fixation_term(d: f64) -> f64 {
    if d == 0.0 {
        return 1.0;
    }
    if d.abs() < 1e-8 {
        return 1.0 + d / 2.0;
    }
    d / (-(-d).dexp_m1())
}

/// Broadcast a length-20 AA fitness vector to the length-61 per-codon fitness (each codon inherits
/// its amino acid's fitness) — TS `codonFitnessFromAA`.  The AA level == codon level with synonymous
/// codons sharing a fitness (the load-bearing reduction).
pub fn codon_fitness_from_aa(aa_fitness: &[f64]) -> Vec<f64> {
    assert_eq!(aa_fitness.len(), AA_ORDER.len(), "codon_fitness_from_aa: expected 20 AA fitnesses");
    let idx = codon_aa_index();
    (0..N_SENSE_CODONS).map(|i| aa_fitness[idx[i]]).collect()
}

/// Nucleotide mutation frequencies φ (length 4, ACGT) from a 61-codon equilibrium by marginalising
/// each codon position, weighted by the codon equilibrium — TS `nucFreqsFromCodonEqm`.
pub fn nuc_freqs_from_codon_eqm(codon_eqm: &[f64]) -> Result<Vec<f64>, String> {
    if codon_eqm.len() != N_SENSE_CODONS {
        return Err(format!("nuc_freqs_from_codon_eqm: expected {} codon freqs, got {}", N_SENSE_CODONS, codon_eqm.len()));
    }
    let mut counts = [0.0f64; 4];
    let mut tot = 0.0f64;
    for (i, c) in STANDARD_CODON_ORDER.iter().enumerate() {
        let b = c.as_bytes();
        for &nt in &b[0..3] {
            counts[nuc_index_acgt(nt) as usize] += codon_eqm[i];
            tot += codon_eqm[i];
        }
    }
    if !(tot > 0.0) {
        return Err("nuc_freqs_from_codon_eqm: codon equilibrium sums to a non-positive value".into());
    }
    Ok(counts.iter().map(|&x| x / tot).collect())
}

/// Build the 61-codon reversible MutSel `Q` + stationary `π` from a per-CODON scaled-fitness vector
/// (length 61, `STANDARD_CODON_ORDER` order), κ (ts/tv), and nucleotide mutation freqs `nuc_freqs`
/// (length 4, ACGT; need NOT be normalised).  Byte-identical port of TS `buildMutSelRateMatrixCodon`:
/// the same pi-loop → mean-rate loop → normalise loop → ascending negative-diagonal float order.
pub fn build_mutsel_rate_matrix_codon(
    codon_fitness: &[f64],
    kappa: f64,
    nuc_freqs: &[f64],
    normalize: bool,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = N_SENSE_CODONS;
    if codon_fitness.len() != n {
        return Err(format!("build_mutsel_rate_matrix_codon: expected {} codon fitnesses, got {}", n, codon_fitness.len()));
    }
    if nuc_freqs.len() != 4 {
        return Err(format!("build_mutsel_rate_matrix_codon: expected 4 nucleotide frequencies (ACGT), got {}", nuc_freqs.len()));
    }
    if !(kappa >= 0.0) {
        return Err(format!("build_mutsel_rate_matrix_codon: kappa must be >= 0 (got {kappa})"));
    }
    let nuc_sum: f64 = nuc_freqs.iter().sum();
    if !(nuc_sum > 0.0) {
        return Err("build_mutsel_rate_matrix_codon: nucleotide frequencies sum to a non-positive value".into());
    }
    let phi: Vec<f64> = nuc_freqs.iter().map(|&f| f / nuc_sum).collect();
    let f = codon_fitness;

    // Mutation-selection stationary π_i ∝ (∏_p φ_{i,p})·e^{F_i} (i ascending, matching TS).
    let mut pi_un = vec![0.0f64; n];
    let mut pi_z = 0.0f64;
    for (i, c) in STANDARD_CODON_ORDER.iter().enumerate() {
        let b = c.as_bytes();
        let pi_mut = phi[nuc_index_acgt(b[0]) as usize] * phi[nuc_index_acgt(b[1]) as usize] * phi[nuc_index_acgt(b[2]) as usize];
        let p = pi_mut * f[i].dexp();
        pi_un[i] = p;
        pi_z += p;
    }
    let pi: Vec<f64> = pi_un.iter().map(|&p| p / pi_z).collect();

    let conn = codon_connectivity();
    let mut q = vec![0.0f64; n * n];

    // First pass: un-normalised off-diagonals + equilibrium mean rate (i-outer/j-inner, matching TS).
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
            let mu = phi[info.target_nuc_idx as usize] * (if info.transition { kappa } else { 1.0 });
            let rate = mu * fixation_term(f[j] - f[i]);
            q[i * n + j] = rate;
            mean_rate += pi[i] * rate;
        }
    }
    // Second pass: normalised off-diagonals, `mu*fix*inv` recomputed exactly as TS (not `rate*inv`).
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
                let mu = phi[info.target_nuc_idx as usize] * (if info.transition { kappa } else { 1.0 });
                q[i * n + j] = mu * fixation_term(f[j] - f[i]) * inv;
            }
        }
    }
    // setNegativeDiagonal (ascending j).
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

/// Build the 61-codon MutSel `Q` + `π` from a length-20 AMINO-ACID fitness vector (AA_ORDER order) —
/// the synonymous-neutral (swMutSel / FMutSel0) parameterisation.  `≡ build_mutsel_rate_matrix_codon
/// (codon_fitness_from_aa(aa_fitness), …)` (byte-identical; the AA level is the special case).
pub fn build_mutsel_rate_matrix(
    aa_fitness: &[f64],
    kappa: f64,
    nuc_freqs: &[f64],
    normalize: bool,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if aa_fitness.len() != AA_ORDER.len() {
        return Err(format!("build_mutsel_rate_matrix: expected {} amino-acid fitnesses, got {}", AA_ORDER.len(), aa_fitness.len()));
    }
    build_mutsel_rate_matrix_codon(&codon_fitness_from_aa(aa_fitness), kappa, nuc_freqs, normalize)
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

    // ========================================================================
    // ★★ W12 port of the GY94 MATRIX blocks of `ts/__tests__/goldman-yang.test.ts`.
    //
    // ✔ MEASURED before writing: `gy94_reversible_and_unit_rate` above already covers three of the
    // eight matrix blocks (reversibility, unit rate, rows-sum-zero). The five below are the ones with
    // NO Rust counterpart — and four of them are the only assertions anywhere that `omega` and `kappa`
    // reach the matrix at all. A generator that ignored both parameters passes every pre-existing test
    // in this file.
    // ========================================================================

    /// **TS blocks: "is a 61-state matrix" + "multi-nucleotide changes are instantaneously forbidden".**
    ///
    /// ⛔ The second is the structural heart of a codon model — it is what makes GY94 a *codon* process
    /// rather than a 61-state soup. Asserted over ALL 3721 entries rather than the three spot-checks
    /// `connectivity_examples` makes, because that test checks the connectivity TABLE while this checks
    /// that the MATRIX BUILDER consults it.
    #[test]
    fn gy94_is_61_states_and_forbids_multi_nucleotide_changes() {
        let n = N_SENSE_CODONS;
        assert_eq!(n, 61);
        let freqs: Vec<f64> = (0..n).map(|i| 0.5 + (i % 7) as f64).collect(); // non-uniform π
        let (q, _pi) = build_gy94_rate_matrix(0.4, 3.0, &freqs, true).unwrap();
        assert_eq!(q.len(), n * n);

        let conn = codon_connectivity();
        let (mut forbidden, mut allowed_nonzero) = (0usize, 0usize);
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let c = conn[i * n + j];
                if c.connected {
                    if q[i * n + j] > 0.0 {
                        allowed_nonzero += 1;
                    }
                } else {
                    forbidden += 1;
                    assert_eq!(
                        q[i * n + j], 0.0,
                        "a multi-nucleotide change {}→{} has instantaneous rate {}",
                        STANDARD_CODON_ORDER[i], STANDARD_CODON_ORDER[j], q[i * n + j]
                    );
                }
            }
        }
        // ⛔ NON-VACUITY both ways: an all-zero matrix satisfies the loop above, and a fully connected
        //    one would make it assert nothing.
        assert!(forbidden > 3000, "only {forbidden} forbidden pairs — the loop barely asserts anything");
        assert!(allowed_nonzero > 400, "only {allowed_nonzero} positive allowed rates — matrix is empty");
    }

    /// **TS block: "κ scales transitions but not transversions".**
    ///
    /// Measured as a RATIO between two builds, so it holds regardless of normalisation: doubling κ must
    /// scale every transition rate by exactly 2 relative to its transversion siblings.
    #[test]
    fn gy94_kappa_scales_transitions_only() {
        let n = N_SENSE_CODONS;
        let freqs = vec![1.0f64 / 61.0; n];
        // normalize=false so the comparison is of raw rates, not of rates divided by a κ-dependent μ̄.
        let (q1, _) = build_gy94_rate_matrix(0.4, 1.0, &freqs, false).unwrap();
        let (q2, _) = build_gy94_rate_matrix(0.4, 2.0, &freqs, false).unwrap();
        let conn = codon_connectivity();
        let (mut ts, mut tv) = (0usize, 0usize);
        for i in 0..n {
            for j in 0..n {
                let c = conn[i * n + j];
                if i == j || !c.connected {
                    continue;
                }
                let (a, b) = (q1[i * n + j], q2[i * n + j]);
                if c.transition {
                    ts += 1;
                    assert!((b - 2.0 * a).abs() < 1e-15, "transition {i}->{j}: {b} != 2*{a}");
                } else {
                    tv += 1;
                    assert_eq!(a.to_bits(), b.to_bits(), "transversion {i}->{j} moved with kappa");
                }
            }
        }
        assert!(ts > 50 && tv > 50, "degenerate split ts={ts} tv={tv} — one branch asserts nothing");
    }

    /// **TS block: "ω scales non-synonymous but not synonymous changes".**
    ///
    /// ⛔ This is the parameter the whole model exists to estimate (dN/dS); nothing else here would
    /// notice if it were dropped on the floor or applied to the wrong half of the pairs.
    #[test]
    fn gy94_omega_scales_non_synonymous_only() {
        let n = N_SENSE_CODONS;
        let freqs = vec![1.0f64 / 61.0; n];
        let (q1, _) = build_gy94_rate_matrix(0.5, 2.0, &freqs, false).unwrap();
        let (q2, _) = build_gy94_rate_matrix(1.5, 2.0, &freqs, false).unwrap();
        let conn = codon_connectivity();
        let (mut syn, mut non) = (0usize, 0usize);
        for i in 0..n {
            for j in 0..n {
                let c = conn[i * n + j];
                if i == j || !c.connected {
                    continue;
                }
                let (a, b) = (q1[i * n + j], q2[i * n + j]);
                if c.synonymous {
                    syn += 1;
                    assert_eq!(a.to_bits(), b.to_bits(), "synonymous {i}->{j} moved with omega");
                } else {
                    non += 1;
                    assert!((b - 3.0 * a).abs() < 1e-15, "non-synonymous {i}->{j}: {b} != 3*{a}");
                }
            }
        }
        assert!(syn > 50 && non > 50, "degenerate split syn={syn} non={non}");
    }

    /// **TS block: "ω=1, κ=1, uniform π, normalize=false ⇒ every single-change rate is 1/61".**
    ///
    /// ★ The closed-form anchor of the whole family: with every multiplier at 1 the rate reduces to π_j
    /// alone, so one number pins the π factor, the κ factor and the ω factor simultaneously.
    #[test]
    fn gy94_all_multipliers_at_one_gives_the_bare_equilibrium_rate() {
        let n = N_SENSE_CODONS;
        let freqs = vec![1.0f64 / 61.0; n];
        let (q, pi) = build_gy94_rate_matrix(1.0, 1.0, &freqs, false).unwrap();
        let conn = codon_connectivity();
        let mut checked = 0usize;
        for i in 0..n {
            for j in 0..n {
                if i != j && conn[i * n + j].connected {
                    checked += 1;
                    assert!(
                        (q[i * n + j] - 1.0 / 61.0).abs() < 1e-16,
                        "rate {i}->{j} = {} , want 1/61",
                        q[i * n + j]
                    );
                }
            }
        }
        assert!(checked > 400, "only {checked} connected pairs checked");
        assert!(pi.iter().all(|&p| (p - 1.0 / 61.0).abs() < 1e-16), "pi is not uniform");
    }

    /// **TS block: "rejects wrong-length frequencies and negative parameters".**
    ///
    /// ⚠ Pinned on the MESSAGE, not just on `is_err()` — an exit/`Err` alone cannot say WHICH guard
    /// fired, and three different guards live in this function. The NaN cases are the ones worth having:
    /// the predicate is written `!(omega >= 0.0)` precisely so NaN rejects, and the obvious-looking
    /// `omega < 0.0` would silently accept it.
    #[test]
    fn gy94_refuses_bad_frequencies_and_parameters() {
        let ok = vec![1.0f64 / 61.0; N_SENSE_CODONS];
        let e = |r: Result<(Vec<f64>, Vec<f64>), String>| r.unwrap_err();

        assert!(e(build_gy94_rate_matrix(1.0, 1.0, &[0.5; 60], true)).contains("expected 61"));
        assert!(e(build_gy94_rate_matrix(1.0, 1.0, &[0.5; 62], true)).contains("expected 61"));
        for bad in [-0.5f64, f64::NAN] {
            assert!(
                e(build_gy94_rate_matrix(bad, 1.0, &ok, true)).contains("omega and kappa must be >= 0"),
                "omega={bad} was not refused by the parameter guard"
            );
            assert!(
                e(build_gy94_rate_matrix(1.0, bad, &ok, true)).contains("omega and kappa must be >= 0"),
                "kappa={bad} was not refused by the parameter guard"
            );
        }
        assert!(e(build_gy94_rate_matrix(1.0, 1.0, &[0.0; 61], true)).contains("non-positive value"));

        // ⛔ NON-VACUITY: the valid call must SUCCEED, or every assertion above is satisfied by a
        //    function that refuses everything.
        assert!(build_gy94_rate_matrix(0.4, 2.0, &ok, true).is_ok());
    }

    // ========================================================================
    // ★★ W12 port of the uncovered blocks of `ts/__tests__/mutsel.test.ts`.
    //
    // ✔ MEASURED: the five pre-existing `mutsel_*` tests here cover the fixation-term branches at two
    // points, the AA/codon broadcast equality, flat fitness at `normalize=false` only, the nucleotide
    // frequency helper, and AA-level reversibility. Ten TS blocks have no counterpart, including every
    // one of the NORMALISED flat-fitness comparisons and the whole codon-level half.
    // ========================================================================

    /// **TS blocks: `S` is continuous through 0, and its SIGN behaviour.**
    ///
    /// ⛔ `S(d) = d/(1−e^{−d})` has a removable singularity at 0 that the implementation handles with a
    /// Taylor branch. ✔ The existing test checks `S(0) == 1` and one Taylor point; what is NOT checked
    /// is that the two arms AGREE across the switchover — a branch threshold in the wrong place gives a
    /// discontinuous fixation probability, which is a silently wrong selection coefficient rather than
    /// a crash.
    #[test]
    fn the_fixation_term_is_continuous_through_zero_and_has_the_right_sign_behaviour() {
        // Straddle the Taylor/exact switchover densely from both sides.
        let mut prev: Option<(f64, f64)> = None;
        for i in 0..=400 {
            let d = -2.0 + 0.01 * i as f64;
            let s = fixation_term(d);
            assert!(s.is_finite() && s > 0.0, "S({d}) = {s} is not a positive finite rate multiplier");
            if let Some((pd, ps)) = prev {
                // Monotone increasing in d, and continuous: no jump larger than the step can justify.
                assert!(s >= ps - 1e-12, "S is not monotone: S({pd})={ps} > S({d})={s}");
                assert!((s - ps).abs() < 0.05, "S jumps from {ps} to {s} between d={pd} and d={d}");
            }
            prev = Some((d, s));
        }
        // The exact form, away from the singularity.
        for &d in &[-3.0f64, -0.5, 0.5, 3.0, 10.0] {
            let want = d / (1.0 - (-d).exp());
            assert!((fixation_term(d) - want).abs() < 1e-12, "S({d}) != d/(1−e^{{−d}})");
        }
        // **TS block: beneficial d>0 ⇒ S>1; deleterious d<0 ⇒ 0<S<1.**
        // ⛔ This is the model's whole MEANING — a sign error here inverts selection.
        for &d in &[0.1f64, 1.0, 5.0] {
            assert!(fixation_term(d) > 1.0, "a BENEFICIAL change d={d} does not enhance (S={})", fixation_term(d));
        }
        for &d in &[-0.1f64, -1.0, -5.0] {
            let s = fixation_term(d);
            assert!(s > 0.0 && s < 1.0, "a DELETERIOUS change d={d} does not suppress (S={s})");
        }
        assert!((fixation_term(0.0) - 1.0).abs() < 1e-15, "a synonymous change is not neutral");
    }

    /// **TS blocks: the MutSel generator's structure — 61 states, multi-nt forbidden, unit rate.**
    ///
    /// ⚠ Asserted for the MUTSEL builder specifically. The GY94 equivalents are pinned above, but these
    /// are two different functions: MutSel multiplies a mutation rate by a FIXATION term where GY94
    /// multiplies by ω, and only the connectivity table is shared.
    #[test]
    fn the_mutsel_generator_is_61_states_unit_rate_and_forbids_multi_nucleotide_changes() {
        let n = N_SENSE_CODONS;
        let fitness: Vec<f64> = (0..20).map(|i| 0.3 * ((i % 5) as f64) - 0.4).collect();
        let nuc = vec![0.2f64, 0.3, 0.25, 0.25];
        let (q, pi) = build_mutsel_rate_matrix(&fitness, 2.5, &nuc, true).unwrap();
        assert_eq!(q.len(), n * n);
        assert_eq!(pi.len(), n);

        let conn = codon_connectivity();
        let (mut forbidden, mut allowed_nonzero) = (0usize, 0usize);
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                if conn[i * n + j].connected {
                    if q[i * n + j] > 0.0 {
                        allowed_nonzero += 1;
                    }
                } else {
                    forbidden += 1;
                    assert_eq!(q[i * n + j], 0.0, "multi-nt {i}->{j} has rate {}", q[i * n + j]);
                }
            }
        }
        assert!(forbidden > 3000 && allowed_nonzero > 400, "degenerate: {forbidden} / {allowed_nonzero}");

        // Unit expected rate.
        let mean: f64 = (0..n).map(|i| -pi[i] * q[i * n + i]).sum();
        assert!((mean - 1.0).abs() < 1e-12, "mean rate {mean}");
        // …and WITHOUT normalisation it must NOT be 1, or the flag does nothing.
        let (q_raw, pi_raw) = build_mutsel_rate_matrix(&fitness, 2.5, &nuc, false).unwrap();
        let mean_raw: f64 = (0..n).map(|i| -pi_raw[i] * q_raw[i * n + i]).sum();
        assert!((mean_raw - 1.0).abs() > 1e-6, "the un-normalised mean rate is already 1 ({mean_raw})");
    }

    /// **TS blocks: flat fitness ⇒ the pure nucleotide-mutation process, NORMALISED.**
    ///
    /// ⛔ The existing `mutsel_flat_fitness_is_pure_mutation` checks `normalize=false` only, and
    /// compares a single π entry. ✔ The NORMALISED case is the one every run uses, and it is where a
    /// wrong normaliser hides: the un-normalised comparison is insensitive to it by construction.
    /// Compared here against an INDEPENDENT reference over all 3721 entries and all 61 frequencies.
    #[test]
    fn flat_fitness_reproduces_the_pure_mutation_process_after_normalisation() {
        let n = N_SENSE_CODONS;
        let conn = codon_connectivity();
        for (kappa, nuc) in
            [(2.0f64, vec![0.25f64; 4]), (3.3, vec![0.32, 0.18, 0.22, 0.28])]
        {
            let (q, pi) = build_mutsel_rate_matrix(&vec![0.0f64; 20], kappa, &nuc, true).unwrap();

            // INDEPENDENT reference: π^mut over sense codons, then Q_ij = φ_b·(ts?κ:1), unit-rate scaled.
            let codons = STANDARD_CODON_ORDER;
            // ⛔ **ACGT order, NOT the TCAG codon-order convention** — `nuc_freqs` is indexed
            //    `A,C,G,T` (the builder's own error text says "4 nucleotide frequencies (ACGT)"),
            //    while `STANDARD_CODON_ORDER` enumerates codons in TCAG order. ✔ I wrote TCAG here
            //    first: the uniform-frequency case PASSED (every index gives 0.25) and only the
            //    non-uniform one failed, by 0.231. A uniform fixture cannot see an index permutation —
            //    the same blindness class as the nice-π one this repo already records.
            let idx = |c: u8| match c {
                b'A' => 0usize,
                b'C' => 1,
                b'G' => 2,
                b'T' => 3,
                _ => unreachable!(),
            };
            let pimut: Vec<f64> = codons
                .iter()
                .map(|c| c.as_bytes().iter().map(|&b| nuc[idx(b)]).product::<f64>())
                .collect();
            let z: f64 = pimut.iter().sum();
            let want_pi: Vec<f64> = pimut.iter().map(|v| v / z).collect();

            let mut want = vec![0.0f64; n * n];
            for i in 0..n {
                for j in 0..n {
                    if i == j || !conn[i * n + j].connected {
                        continue;
                    }
                    // The single differing position's TARGET base.
                    let (a, b) = (codons[i].as_bytes(), codons[j].as_bytes());
                    let p = (0..3).find(|&p| a[p] != b[p]).expect("connected ⇒ one differing position");
                    want[i * n + j] = nuc[idx(b[p])] * if conn[i * n + j].transition { kappa } else { 1.0 };
                }
            }
            let raw_mean: f64 = (0..n)
                .map(|i| want_pi[i] * (0..n).filter(|&j| j != i).map(|j| want[i * n + j]).sum::<f64>())
                .sum();
            let c = 1.0 / raw_mean;
            for i in 0..n {
                let mut row = 0.0f64;
                for j in 0..n {
                    if i != j {
                        want[i * n + j] *= c;
                        row += want[i * n + j];
                    }
                }
                want[i * n + i] = -row;
            }

            let worst_q = (0..n * n).map(|k| (q[k] - want[k]).abs()).fold(0.0f64, f64::max);
            let worst_pi = (0..n).map(|k| (pi[k] - want_pi[k]).abs()).fold(0.0f64, f64::max);
            assert!(worst_q < 1e-13, "κ={kappa}: normalised flat-fitness Q differs by {worst_q}");
            assert!(worst_pi < 1e-15, "κ={kappa}: flat-fitness π is not π^mut (worst {worst_pi})");
        }

        // **TS block: a non-flat fitness vector genuinely DIFFERS from the neutral process.**
        let flat = build_mutsel_rate_matrix(&vec![0.0f64; 20], 2.0, &vec![0.25f64; 4], true).unwrap();
        let mut sel = vec![0.0f64; 20];
        sel[3] = 1.5;
        sel[7] = -1.2;
        let selected = build_mutsel_rate_matrix(&sel, 2.0, &vec![0.25f64; 4], true).unwrap();
        let moved = (0..n * n).map(|k| (flat.0[k] - selected.0[k]).abs()).fold(0.0f64, f64::max);
        assert!(moved > 1e-3, "a non-flat fitness vector did not change the generator (worst Δ {moved})");
    }

    /// **TS blocks: the codon-LEVEL half — reversibility with SYNONYMOUS-DIFFERING fitness, and that
    /// synonymous codons CAN then differ.**
    ///
    /// ⛔ The existing reversibility test is AA-level only, where synonymous codons share a fitness by
    /// construction. Codon-level fitness is the case the reversibility proof has to survive, and it is
    /// also the only case where the model expresses CODON USAGE bias — the feature the codon mode
    /// exists for.
    #[test]
    fn codon_level_fitness_stays_reversible_and_lets_synonymous_codons_differ() {
        let n = N_SENSE_CODONS;
        let nuc = vec![0.22f64, 0.28, 0.26, 0.24];
        // A fitness that DIFFERS between synonymous codons.
        let aa_of = codon_aa_index();
        let fit: Vec<f64> = (0..n).map(|i| 0.2 * (aa_of[i] as f64 % 4.0) + 0.37 * ((i % 3) as f64)).collect();
        let (q, pi) = build_mutsel_rate_matrix_codon(&fit, 2.1, &nuc, true).unwrap();

        let mut worst = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    worst = worst.max((pi[i] * q[i * n + j] - pi[j] * q[j * n + i]).abs());
                }
            }
        }
        assert!(worst < 1e-15, "codon-level reversibility fails by {worst}");
        assert!((pi.iter().sum::<f64>() - 1.0).abs() < 1e-12, "π does not sum to 1");

        // ⛔ NON-VACUITY: the fitness must genuinely differ WITHIN at least one amino acid, or this is
        //    the AA-level case wearing a different name.
        let mut synonymous_differ = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                if aa_of[i] == aa_of[j] && (fit[i] - fit[j]).abs() > 1e-9 {
                    synonymous_differ += 1;
                }
            }
        }
        assert!(synonymous_differ > 10, "only {synonymous_differ} synonymous pairs differ in fitness");

        // ⛔⛔ **THE DISCRIMINATING CHECK, and my first version did not have it.** I asserted that the
        //    equilibrium differs between synonymous codons — ✔ MEASURED INSUFFICIENT: collapsing every
        //    synonymous fitness to its amino acid's first value leaves that assertion GREEN, because
        //    synonymous codons already differ in π through π^mut (their nucleotide composition). The
        //    property that actually requires codon-level fitness is that the generator DIFFERS from the
        //    one the collapsed (AA-level) fitness would produce.
        let collapsed: Vec<f64> = {
            let mut firsts: [Option<f64>; 20] = [None; 20];
            for i in 0..n {
                if firsts[aa_of[i]].is_none() {
                    firsts[aa_of[i]] = Some(fit[i]);
                }
            }
            (0..n).map(|i| firsts[aa_of[i]].unwrap()).collect()
        };
        let (q_flat, pi_flat) = build_mutsel_rate_matrix_codon(&collapsed, 2.1, &nuc, true).unwrap();
        let moved_q = (0..n * n).map(|k| (q[k] - q_flat[k]).abs()).fold(0.0f64, f64::max);
        let moved_pi = (0..n).map(|k| (pi[k] - pi_flat[k]).abs()).fold(0.0f64, f64::max);
        assert!(
            moved_q > 1e-3,
            "collapsing synonymous fitnesses to their amino acid's value left the generator unchanged \
             (worst Δ {moved_q}) — codon-level fitness is not reaching the rates, so the codon mode \
             cannot express codon-usage selection"
        );
        assert!(moved_pi > 1e-6, "the equilibrium did not move either (worst Δ {moved_pi})");

        // …and the equilibrium DOES differ between synonymous codons (necessary, though not by itself
        // sufficient — see above).
        let biased = (0..n)
            .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
            .any(|(i, j)| aa_of[i] == aa_of[j] && (pi[i] - pi[j]).abs() > 1e-6);
        assert!(biased, "no two synonymous codons have different equilibrium frequencies");

        // The AA-level builder CANNOT express that: broadcasting an AA fitness makes synonymous codons
        // differ only through π^mut, never through selection.
        let aa_fit: Vec<f64> = (0..20).map(|i| 0.2 * (i as f64 % 4.0)).collect();
        let bcast = codon_fitness_from_aa(&aa_fit);
        for i in 0..n {
            assert!((bcast[i] - aa_fit[aa_of[i]]).abs() < 1e-15, "the AA broadcast is wrong at codon {i}");
        }

        // **TS block: rejects a wrong-length codon fitness vector.**
        assert!(build_mutsel_rate_matrix_codon(&vec![0.0f64; 60], 2.0, &nuc, true).is_err());
        assert!(build_mutsel_rate_matrix_codon(&vec![0.0f64; 62], 2.0, &nuc, true).is_err());
        assert!(build_mutsel_rate_matrix(&vec![0.0f64; 19], 2.0, &nuc, true).is_err());
        assert!(build_mutsel_rate_matrix(&fit[..20].to_vec(), -1.0, &nuc, true).is_err(), "negative κ accepted");
        // ⛔ NON-VACUITY: the valid calls must succeed.
        assert!(build_mutsel_rate_matrix_codon(&fit, 2.0, &nuc, true).is_ok());
    }

    #[test]
    fn mutsel_fixation_term_branches() {
        assert_eq!(fixation_term(0.0), 1.0);              // exact 1 at d=0
        assert_eq!(fixation_term(1e-12), 1.0 + 1e-12 / 2.0); // Taylor branch
        // S(d)/S(−d) == e^d (the Halpern-Bruno identity).
        let d = 0.7;
        assert!((fixation_term(d) / fixation_term(-d) - d.exp()).abs() < 1e-12);
    }

    #[test]
    fn mutsel_aa_equals_codon_broadcast() {
        // buildMutSelRateMatrix(aa) ≡ build...Codon(codonFitnessFromAA(aa)) BYTE-for-byte.
        let aa: Vec<f64> = (0..20).map(|k| ((k as f64) * 0.13).sin() * 1.5).collect();
        let nuc = vec![0.3, 0.2, 0.25, 0.25];
        let (qa, pia) = build_mutsel_rate_matrix(&aa, 2.5, &nuc, true).unwrap();
        let (qc, pic) = build_mutsel_rate_matrix_codon(&codon_fitness_from_aa(&aa), 2.5, &nuc, true).unwrap();
        assert_eq!(qa, qc, "aa vs codon-broadcast Q must be byte-identical");
        assert_eq!(pia, pic, "aa vs codon-broadcast π must be byte-identical");
    }

    #[test]
    fn mutsel_flat_fitness_is_pure_mutation() {
        // Flat fitness ⇒ every S=1 ⇒ Q_ij = φ_b·(ts?κ:1) (un-normalised); π = π^mut ∝ ∏φ.
        let flat = vec![0.0f64; 20];
        let nuc = vec![0.3, 0.2, 0.25, 0.25];
        let (q, pi) = build_mutsel_rate_matrix(&flat, 3.0, &nuc, false).unwrap();
        let n = N_SENSE_CODONS;
        let phi = [0.3, 0.2, 0.25, 0.25];
        let conn = codon_connectivity();
        let mut max_dev = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                if i == j { continue; }
                let info = conn[i * n + j];
                let expect = if info.connected { phi[info.target_nuc_idx as usize] * (if info.transition { 3.0 } else { 1.0 }) } else { 0.0 };
                max_dev = max_dev.max((q[i * n + j] - expect).abs());
            }
        }
        assert!(max_dev < 1e-15, "flat-fitness Q not the pure mutation matrix: dev {max_dev}");
        // π^mut ∝ ∏φ.
        let c0 = STANDARD_CODON_ORDER[0].as_bytes();
        let pimut0 = phi[nuc_index_acgt(c0[0]) as usize] * phi[nuc_index_acgt(c0[1]) as usize] * phi[nuc_index_acgt(c0[2]) as usize];
        let mut z = 0.0f64;
        for c in STANDARD_CODON_ORDER.iter() { let b = c.as_bytes(); z += phi[nuc_index_acgt(b[0]) as usize] * phi[nuc_index_acgt(b[1]) as usize] * phi[nuc_index_acgt(b[2]) as usize]; }
        assert!((pi[0] - pimut0 / z).abs() < 1e-15, "π != π^mut");
    }

    #[test]
    fn mutsel_nuc_freqs_from_codon_eqm() {
        // Latent for the P3 native CLI (the engine currently receives φ via the wire).  All mass on one
        // codon ⇒ φ = that codon's nucleotide composition; a general eqm ⇒ non-negative, sums to 1.
        let n = N_SENSE_CODONS;
        let mut eqm = vec![0.0f64; n];
        eqm[0] = 1.0; // all mass on STANDARD_CODON_ORDER[0]
        let phi = nuc_freqs_from_codon_eqm(&eqm).unwrap();
        let b = STANDARD_CODON_ORDER[0].as_bytes();
        let mut expect = [0.0f64; 4];
        for &nt in &b[0..3] { expect[nuc_index_acgt(nt) as usize] += 1.0 / 3.0; }
        for k in 0..4 { assert!((phi[k] - expect[k]).abs() < 1e-15, "single-codon φ[{k}] {} != {}", phi[k], expect[k]); }
        // general eqm: non-negative + sums to 1.
        let gen: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64 * 0.11).sin().abs()).collect();
        let phig = nuc_freqs_from_codon_eqm(&gen).unwrap();
        let s: f64 = phig.iter().sum();
        assert!((s - 1.0).abs() < 1e-12, "φ sums to {s}");
        assert!(phig.iter().all(|&x| x >= 0.0));
        assert!(nuc_freqs_from_codon_eqm(&[0.0; 61]).is_err()); // non-positive total rejects
    }

    #[test]
    fn mutsel_reversible() {
        // π_i Q_ij = π_j Q_ji to 1e-15 for a general fitness vector (the load-bearing reversibility).
        let aa: Vec<f64> = (0..20).map(|k| ((k as f64) * 0.37).cos() * 2.0).collect();
        let nuc = vec![0.27, 0.23, 0.24, 0.26];
        let (q, pi) = build_mutsel_rate_matrix(&aa, 2.2, &nuc, true).unwrap();
        let n = N_SENSE_CODONS;
        let mut max_asym = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                if i == j { continue; }
                max_asym = max_asym.max((pi[i] * q[i * n + j] - pi[j] * q[j * n + i]).abs());
            }
        }
        assert!(max_asym < 1e-15, "MutSel reversibility asym {max_asym}");
        for i in 0..n {
            let rs: f64 = (0..n).map(|j| q[i * n + j]).sum();
            assert!(rs.abs() < 1e-12, "row {i} sum {rs}");
        }
    }
}
/// ★★ **W5-5 — `_stat_goldman_yang_omega_db.test.ts`: does the ω-slide sample its own posterior?**
///
/// The subject is `omegaSlide`, a MULTIPLICATIVE log-space random walk on the Goldman-Yang M0
/// dN/dS ratio.  ⛔ The DB risk is the Jacobian: a multiplicative proposal needs `log(ω′/ω)` in the
/// Hastings ratio, and omitting it leaves a chain that still moves, still accepts, still produces a
/// plausible ω — drawn from `p(ω)/ω` instead of `p(ω)`.  The likelihood itself is pinned elsewhere
/// (`models/codon.rs`); this is purely about the MOVE.
///
/// ⚠⚠ **A DELIBERATE DEPARTURE FROM THE REFERENCE'S METHOD, and the port is the STRONGER one.**  The
/// TS suite drives the chain against a LINEAR INTERPOLANT of its own 50-point grid, so the reference
/// IS the MCMC target and the comparison is exact at any resolution — an elegant trick, but it tests
/// the move against a SURROGATE likelihood and says nothing about the real one.  Rust has no seam for
/// substituting the target, so this cell instead compares the REAL chain against a 1500-point Riemann
/// mesh of the REAL posterior, and ASSERTS the truncation is negligible rather than cancelling it.
/// ⇒ what is tested is the move composed with the production likelihood.
///
/// ★ The grid is `log_sub_history(h, Q(ω,κ=2)) + logGamma(ω; 2, 2)` — a quantity sharing no code with
/// the MCMC accept path beyond the likelihood both must call.

#[cfg(test)]
mod omega_recovery_tests {
    use crate::engine::{run_mcmc_native, History, HistoryData, MoveChainOut, NativeRunConfig, ObsTable, PairwiseData};
        use super::build_gy94_rate_matrix;
    use crate::engine::Gy94ModelWire;
        use crate::engine::likelihood_log_sub_history_for_tests as log_sub_history;

    const KAPPA: f64 = 2.0;
    const PRIOR_SHAPE: f64 = 2.0;
    const PRIOR_RATE: f64 = 2.0;
    const LO: f64 = 1e-3;
    const HI: f64 = 8.0;
    const GRID_N: usize = 2000;

    /// 4 taxa × 6 codons, built directly (a codon fixture with real synonymous/non-synonymous contrast).
    fn fixture() -> HistoryData {
        let m: Vec<[usize; 2]> = (0..6).map(|i| [i, i]).collect();
        // Codon indices into STANDARD_CODON_ORDER; chosen to mix synonymous and non-synonymous differences.
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.25), (1, 4, 0.31), (2, 5, 0.19), (3, 5, 0.42), (4, 6, 0.22), (5, 6, 0.35)],
            seq_len: (0..7).map(|k| (k, 6)).collect(),
            seqs: vec![
                (0, vec![0, 5, 12, 20, 33, 47]),
                (1, vec![1, 5, 13, 20, 34, 47]),
                (2, vec![0, 6, 12, 21, 33, 48]),
                (3, vec![2, 5, 14, 20, 35, 46]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: m.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: m.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: m.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: m.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: m.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: m },
            ],
        }
    }

    fn codon_freqs() -> Vec<f64> {
        vec![1.0 / 61.0; 61]
    }

    /// `log Γ(ω; shape, rate)` — written out so the reference shares nothing with the engine's prior.
    fn log_gamma_density(x: f64, shape: f64, rate: f64) -> f64 {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        shape * rate.ln() - ln_gamma(shape) + (shape - 1.0) * x.ln() - rate * x
    }

    /// Lanczos `ln Γ`.  ⚠ Independent of `numerics::gamma` on purpose: a reference that called the
    /// engine's own special function could not catch a defect in it.
    fn ln_gamma(x: f64) -> f64 {
        const G: [f64; 9] = [
            0.999_999_999_999_809_93, 676.520_368_121_885_1, -1259.139_216_722_402_8,
            771.323_428_777_653_1, -176.615_029_162_140_6, 12.507_343_278_686_905,
            -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6, 1.505_632_735_149_311_6e-7,
        ];
        if x < 0.5 {
            return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
        }
        let x = x - 1.0;
        let mut a = G[0];
        let t = x + 7.5;
        for (i, &g) in G.iter().enumerate().skip(1) {
            a += g / (x + i as f64);
        }
        0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
    }

    /// The unnormalised log posterior of ω on the fixture.
    fn log_post(h: &History, omega: f64) -> f64 {
        let (q, pi) = build_gy94_rate_matrix(omega, KAPPA, &codon_freqs(), true).expect("GY94");
        let table = ObsTable::default();
        log_sub_history(h, &q, &pi, &table)
            + log_gamma_density(omega, PRIOR_SHAPE, PRIOR_RATE)
    }

    struct Ref {
        mean: f64,
        sd: f64,
        q25: f64,
        q50: f64,
        q75: f64,
        tail_frac: f64,
    }

    /// A midpoint-rule Riemann summary of the grid posterior, plus the mass in the top 1 % of the range
    /// — the truncation diagnostic.
    fn grid_reference(h: &History) -> Ref {
        let dx = (HI - LO) / GRID_N as f64;
        let xs: Vec<f64> = (0..GRID_N).map(|i| LO + (i as f64 + 0.5) * dx).collect();
        let lp: Vec<f64> = xs.iter().map(|&x| log_post(h, x)).collect();
        let mx = lp.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = lp.iter().map(|l| (l - mx).exp()).collect();
        let z: f64 = w.iter().sum();
        let p: Vec<f64> = w.iter().map(|x| x / z).collect();

        let mean: f64 = xs.iter().zip(&p).map(|(x, q)| x * q).sum();
        let var: f64 = xs.iter().zip(&p).map(|(x, q)| (x - mean) * (x - mean) * q).sum();
        // ⛔⛔ **THE QUANTILE IS INTERPOLATED, and that is not a refinement — it is a BIAS FIX.**
        //     Returning the first grid point whose CDF clears the target quantises the answer to the
        //     cell width.  ✔ MEASURED: at `GRID_N = 250` over [0.001, 8] that step is 0.032, which on
        //     this posterior is **0.18·sd**, and it showed up as the chain's median sitting
        //     0.07-0.14·sd BELOW the grid's on all FIVE probe seeds — a systematic offset I first
        //     read as a chain defect.  A 1500-point grid gives q50 = 0.222 against the chain's 0.220,
        //     confirming the grid was the biased party.  Linear interpolation of the CDF across the
        //     cell removes it without paying for 6x the eigendecompositions.
        let quant = |target: f64| -> f64 {
            let mut acc = 0.0f64;
            for (k, q) in p.iter().enumerate() {
                let prev = acc;
                acc += q;
                if acc >= target {
                    if k == 0 || *q <= 0.0 {
                        return xs[k];
                    }
                    let frac = (target - prev) / q;
                    return xs[k - 1] + frac * (xs[k] - xs[k - 1]);
                }
            }
            *xs.last().unwrap()
        };
        let cut = GRID_N - GRID_N / 100;
        Ref { mean, sd: var.sqrt(), q25: quant(0.25), q50: quant(0.5), q75: quant(0.75),
              tail_frac: p[cut..].iter().sum() }
    }

    fn run_chain(n: usize, seed: u32, thinning: usize) -> MoveChainOut {
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = seed;
        c.n = n;
        c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5;
        c.reattach_attach_beta = 0.1;
        c.record_trace = true;
        c.thinning = thinning;
        // ⛔ ONLY the ω slide is live.  Any other mover would change the history and so change the very
        //    posterior the grid is a reference for — the grid is conditional on THIS fixture.
        c.gy94 = Some(Gy94ModelWire {
            omega: 1.0, kappa: KAPPA, codon_freqs: codon_freqs(), normalize: true,
                // ⚠ σ = 1.2, not the production 0.3, and deliberately: σ is a MIXING knob, so detailed
            // balance must hold at ANY width, and a wider proposal both decorrelates faster (the
            // binding constraint on this cell's cost) and makes a MISSING Jacobian louder, since the
            // omitted `log(ω′/ω)` grows with the jump.  ✔ MEASURED: at σ = 0.3 and 8 000 samples the
            // gate was FLAKY — 1 of 5 probe seeds breached the mean tolerance at 0.164·sd — purely
            // from autocorrelation; at σ = 1.2 the worst deviation over the same five seeds is
            // 0.052·sd.
            w_omega: 1.0, w_kappa: 0.0, sample_kappa: false, sigma: 1.2,
            omega_shape: PRIOR_SHAPE, omega_rate: PRIOR_RATE, kappa_shape: 1.0, kappa_rate: 1.0,
        });
        let (q, pi) = build_gy94_rate_matrix(1.0, KAPPA, &codon_freqs(), true).expect("GY94");
        run_mcmc_native(&fixture(), &q, &pi, c)
    }

    fn quantile(sorted: &[f64], t: f64) -> f64 {
        sorted[((t * sorted.len() as f64) as usize).min(sorted.len() - 1)]
    }

    /// ★★ The chain's ω marginal must reproduce the grid posterior on mean, sd and the three quartiles.
    #[test]
    fn the_omega_slide_samples_its_own_posterior() {
        let h = History::from_data(&fixture());
        let r = grid_reference(&h);

        // ⛔ THE TRUNCATION DIAGNOSTIC, asserted not assumed.  The reference's interpolant trick cancels
        //    the tail by construction; this cell instead compares against the REAL posterior, so the
        //    grid must actually cover it.  If the top 1 % of the range carried real mass the chain could
        //    sit where the reference cannot see it and the comparison would be meaningless.
        assert!(
            r.tail_frac < 1e-6,
            "the grid's top 1% carries {:.3e} of the mass — [{LO}, {HI}] does not cover the posterior",
            r.tail_frac
        );
        // ...and the posterior must be non-degenerate, or every tolerance below (a fraction of sd) is
        // vacuous.
        assert!(r.sd > 0.02, "the reference posterior is a spike (sd {:.4})", r.sd);

        let out = run_chain(16_000, 20261203, 2);
        let i = out.scalar_param_names.iter().position(|n| n == "codon.omega")
            .expect("no codon.omega in the scalar-param schema");
        let mut v: Vec<f64> = out.sampled_scalar_params.iter().map(|row| row[i]).collect();
        assert!(v.len() >= 6_000, "only {} samples", v.len());

        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        assert!(accepted > 100, "only {accepted} accepts — the slide barely moved");
        let distinct = { let mut b: Vec<u64> = v.iter().map(|x| x.to_bits()).collect(); b.sort_unstable(); b.dedup(); b.len() };
        assert!(distinct > v.len() / 10, "only {distinct} distinct ω in {} samples", v.len());

        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let sd = (v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / v.len() as f64).sqrt();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());

        // Tolerances as a FRACTION OF THE REFERENCE SD, following the reference: an absolute bound would
        // be arbitrary and would not scale with how peaked the posterior happens to be.
        let checks: [(&str, f64, f64, f64); 5] = [
            ("mean", mean, r.mean, 0.15),
            ("sd", sd, r.sd, 0.20),
            ("q25", quantile(&v, 0.25), r.q25, 0.20),
            ("q50", quantile(&v, 0.50), r.q50, 0.20),
            ("q75", quantile(&v, 0.75), r.q75, 0.20),
        ];
        for (label, got, want, tol) in checks {
            assert!(
                (got - want).abs() < tol * r.sd,
                "{label}: chain {got:.4}, grid {want:.4} (Δ {:.4} vs {tol}·sd = {:.4}) — the ω-slide is \
                 not sampling its own posterior",
                (got - want).abs(), tol * r.sd
            );
        }
        println!(
            "ω: chain mean {mean:.4} sd {sd:.4} | grid mean {:.4} sd {:.4} q25/50/75 {:.3}/{:.3}/{:.3} | \
             tail {:.2e} | n={} accepts {accepted}",
            r.mean, r.sd, r.q25, r.q50, r.q75, r.tail_frac, v.len()
        );
    }

}
