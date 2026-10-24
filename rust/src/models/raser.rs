//! RASER-global-ν (covarion / SSRV) compound-generator kernels — the numeric core of the
//! `--sample-raser` substitution factorOverride, mirroring `ts/substmodels/raser.ts`.
//!
//! A hidden rate class switches ALONG branches at rate ν, tensored with the substitution CTMC, so
//! the compound (rate-class × residue) generator over `m·A` states is
//!
//!   Q = Q_switch ⊗ I_A + I_m ⊗ diag(r_1·Q_base, …, r_m·Q_base),
//!
//! `Q_switch = ν(F−I)` with `F[k][l]=w_l`, `r_k` the m Γ-discretised rate multipliers (mean 1). The
//! whole Q is DENSE (the switch couples classes — NOT block-diagonal, so the +Γ block fast path does
//! not apply) and reversible w.r.t. `π(k,x)=w_k·π_base(x)`. The tree likelihood is the ordinary
//! per-column Felsenstein over the m·A compound state, with a leaf residue x BROADCAST to the m copies
//! `{k·A+x}` (the `observedSym=sym%A` mapping). No transcendentals here — the Γ rates come from the
//! shared `crate::numerics::gamma::yang_gamma_rates` (det-math routed), and the exp is the crate's reversible
//! eigensolve at dim m·A. See doc/plans/rust-port-raser-port-spec.md.

/// Build the dense `m·A × m·A` RASER compound generator + its stationary, from a base A×A generator.
/// Port of `ts/substmodels/raser.ts buildRaserCompoundQ` (+ `DenseRateMatrix.setNegativeDiagonal`).
/// `base_q` is row-major A²; `base_pi` length A; `rates` length m (Yang-Γ, mean 1); `switch_weights`
/// length m (uniform 1/m). Returns `(compound_q [m·A² row-major], compound_pi [m·A])`.
///
/// Reversible w.r.t. `compound_pi` (asserted in the tests — a non-reversible Q would be silently
/// force-symmetrised by the release-mode ReversibleExp). At m=1 with switch_weights=[1] the compound
/// is byte-identical to `base_q` (the off-diagonals are `1.0·base_q` = IEEE-identity, the diagonal is
/// recomputed in the SAME ascending-column order `crate::kernels::block_gibbs::build_gtr_q` uses).
pub fn build_raser_compound_q(
    base_q: &[f64],
    base_pi: &[f64],
    rates: &[f64],
    nu: f64,
    switch_weights: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let a = base_pi.len();
    let m = rates.len();
    let ma = m * a;
    let mut q = vec![0.0f64; ma * ma];
    // Within-class substitution: (k·A+x)→(k·A+y) = r_k · base_q[x][y], x≠y (skip zero rate — matches TS).
    for k in 0..m {
        let r = rates[k];
        for x in 0..a {
            for y in 0..a {
                if x == y {
                    continue;
                }
                let rate = r * base_q[x * a + y];
                if rate != 0.0 {
                    q[(k * a + x) * ma + (k * a + y)] = rate;
                }
            }
        }
    }
    // Switch (residue-preserving): (k·A+x)→(l·A+x) = ν·w_l, k≠l (skip zero).
    for k in 0..m {
        for l in 0..m {
            if k == l {
                continue;
            }
            let s = nu * switch_weights[l];
            if s != 0.0 {
                for x in 0..a {
                    q[(k * a + x) * ma + (l * a + x)] = s;
                }
            }
        }
    }
    // setNegativeDiagonal: Q[i][i] = −Σ_{j≠i} Q[i][j] (j ascending — same as build_gtr_q / TS DenseRateMatrix).
    for i in 0..ma {
        let mut diag = 0.0f64;
        for j in 0..ma {
            if j != i {
                diag -= q[i * ma + j];
            }
        }
        q[i * ma + i] = diag;
    }
    // Compound stationary: π(k,x) = w_k · π_base(x).
    let mut pi = vec![0.0f64; ma];
    for k in 0..m {
        for x in 0..a {
            pi[k * a + x] = switch_weights[k] * base_pi[x];
        }
    }
    (q, pi)
}

/// The leaf-broadcast m·A ObsTable CSR (offsets, flat): observed base residue x ∈ 0..A lights the m
/// compound states `{x, A+x, …, (m-1)A+x}` in ASCENDING k order.  Equals `invertObservedSym(sym%A, m·A)`
/// = TS `obsExpansionTableCSR(compoundQ)`.  `offsets` has A+1 entries; `flat` has A·m.
pub fn raser_obs_expansion_csr(m: usize, a: usize) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = vec![0u32; a + 1];
    let mut flat = Vec::with_capacity(a * m);
    for x in 0..a {
        for k in 0..m {
            flat.push((k * a + x) as u32);
        }
        offsets[x + 1] = flat.len() as u32;
    }
    (offsets, flat)
}

#[cfg(test)]
mod raser_tests {
    use super::*;

    // A small reversible DNA GTR base (unit-rate normalised) for the kernel tests.
    fn base_dna() -> (Vec<f64>, Vec<f64>) {
        let exch = [1.0, 2.5, 0.8, 0.9, 3.1, 1.2]; // AC AG AT CG CT GT
        let freq = [0.3, 0.2, 0.25, 0.25];
        (crate::kernels::block_gibbs::build_gtr_q(&exch, &freq, true), freq.to_vec())
    }

    #[test]
    fn m1_reproduces_base_byte_for_byte() {
        // §A0 Inc-3 must-fix #4: build_raser_compound_q(base, [1.0], ν, [1.0]) must reproduce base_q
        // BYTE-for-byte (m=1 anchor), else the m=1 reduction is only machine-precision (a canary).
        let (base_q, base_pi) = base_dna();
        let (cq, cpi) = build_raser_compound_q(&base_q, &base_pi, &[1.0], 1.7, &[1.0]);
        assert_eq!(cq, base_q, "m=1 compound Q must be byte-identical to base_q");
        assert_eq!(cpi, base_pi, "m=1 compound π must be byte-identical to base π");
    }

    #[test]
    fn compound_is_reversible() {
        // π_i Q_ij = π_j Q_ji to 1e-12 over the FULL m·A alphabet (ReversibleExp force-symmetrises in
        // release, so a non-reversible compound would be silently mis-scored — assert it here).
        let (base_q, base_pi) = base_dna();
        let m = 4usize;
        let rates = crate::numerics::gamma::yang_gamma_rates(m, 0.7);
        let sw = vec![1.0 / m as f64; m];
        let (q, pi) = build_raser_compound_q(&base_q, &base_pi, &rates, 1.3, &sw);
        let ma = m * base_pi.len();
        assert_eq!(q.len(), ma * ma);
        assert_eq!(pi.len(), ma);
        let mut max_dev = 0.0f64;
        for i in 0..ma {
            for j in 0..ma {
                let dev = (pi[i] * q[i * ma + j] - pi[j] * q[j * ma + i]).abs();
                if dev > max_dev {
                    max_dev = dev;
                }
            }
        }
        assert!(max_dev < 1e-12, "compound Q not reversible: maxDev={max_dev:e}");
        // rows sum to 0 (generator).
        for i in 0..ma {
            let s: f64 = (0..ma).map(|j| q[i * ma + j]).sum();
            assert!(s.abs() < 1e-10, "row {i} sums to {s:e}, not 0");
        }
    }

    #[test]
    fn obs_csr_is_leaf_broadcast() {
        let (offsets, flat) = raser_obs_expansion_csr(3, 4); // m=3, A=4
        assert_eq!(offsets, vec![0, 3, 6, 9, 12]);
        // observed x=1 lights {1, 5, 9} = {x, A+x, 2A+x}.
        assert_eq!(&flat[3..6], &[1, 5, 9]);
        assert_eq!(&flat[0..3], &[0, 4, 8]); // x=0
    }
}
