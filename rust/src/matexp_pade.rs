//! Shared scaling-and-squaring Padé-13 matrix exponential (Higham 2005, Algorithm 10.20).
//!
//! This is the EXACT Rust twin of `ts/timetree/expm.ts` — the SAME algorithm with the SAME f64
//! operation order, so `exp(M)` is BIT-IDENTICAL across TS ⇄ Rust ⇄ wasm by construction (pure
//! `+,-,*,/` plus a hand-rolled LU solve; NO transcendentals inside the expm ⇒ no libm/detmath
//! seam needed for the interior).  It replaces mathjs `math.expm` for the MASCO structured-coalescent
//! density: mathjs's expm and nalgebra's expm are DIFFERENT algorithms (Padé-order selection /
//! inverse / squaring) agreeing only to ~1e-15, which fails the Rust-port Phase-1 exact-0.00e+0
//! mandate.  Ian-approved re-baseline (2026-09-28): "re-baseline TS to the analogous rust version
//! of expm" — so TS now calls this same algorithm.
//!
//! BIT-IDENTITY INVARIANTS (must match `ts/timetree/expm.ts` exactly):
//!  - 1-norm = max ABSOLUTE COLUMN sum; inner accumulation i ascending.
//!  - scaling exponent s via a DOUBLING loop (pow = 2^s exact; no ceil(log2)).
//!  - fixed Padé-13 (no adaptive [3,5,7,9,13] order selection).
//!  - LU partial pivoting: FIRST (lowest-index) row wins on |pivot| ties (strict `>`).
//!  - matmul C[i][j] = Σ_k A[i][k]·B[k][j], k ascending; forward/back-subst j ascending.
//!
//! Also unblocks a future re-baseline of `seir-phydyn.ts` (the other mathjs-expm site).

const THETA13: f64 = 5.371920351148152;
// Padé-13 coefficients b0..b13.
const B: [f64; 14] = [
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
];

pub type Mat = Vec<Vec<f64>>;

pub fn transpose_dense(m: &Mat) -> Mat {
    let n = m.len();
    let mut out = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j] = m[j][i];
        }
    }
    out
}

pub fn scale_mat(m: &Mat, s: f64) -> Mat {
    let n = m.len();
    let mut out = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j] = m[i][j] * s;
        }
    }
    out
}

pub fn mat_vec(m: &Mat, v: &[f64]) -> Vec<f64> {
    let n = m.len();
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0f64;
        for j in 0..n {
            acc += m[i][j] * v[j];
        }
        out[i] = acc;
    }
    out
}

fn mat_mul(a: &Mat, b: &Mat) -> Mat {
    let n = a.len();
    let mut out = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0f64;
            for k in 0..n {
                acc += a[i][k] * b[k][j];
            }
            out[i][j] = acc;
        }
    }
    out
}

fn identity(n: usize) -> Mat {
    let mut out = vec![vec![0.0f64; n]; n];
    for (i, row) in out.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    out
}

/// Σ coeff·mat into a fresh matrix (term order = slice order — matches TS `lincomb`).
fn lincomb(terms: &[(f64, &Mat)], n: usize) -> Mat {
    let mut out = vec![vec![0.0f64; n]; n];
    for &(c, m) in terms {
        for i in 0..n {
            for j in 0..n {
                out[i][j] += c * m[i][j];
            }
        }
    }
    out
}

/// Solve Qm·X = P (both n×n) for X, via Gaussian elimination with partial pivoting.
fn lu_solve(qm: &Mat, p: &Mat) -> Mat {
    let n = qm.len();
    let mut a: Mat = qm.clone(); // LU work matrix
    let mut perm: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut best = k;
        let mut bestval = a[k][k].abs();
        for r in (k + 1)..n {
            let v = a[r][k].abs();
            if v > bestval {
                // strict > ⇒ FIRST max
                bestval = v;
                best = r;
            }
        }
        if best != k {
            a.swap(best, k);
            perm.swap(best, k);
        }
        for r in (k + 1)..n {
            let factor = a[r][k] / a[k][k];
            a[r][k] = factor;
            for c in (k + 1)..n {
                a[r][c] -= factor * a[k][c];
            }
        }
    }
    // Solve for each RHS column of P (apply the same row permutation).
    let mut x = vec![vec![0.0f64; n]; n];
    for col in 0..n {
        let mut b = vec![0.0f64; n];
        for i in 0..n {
            b[i] = p[perm[i]][col];
        }
        for i in 0..n {
            let mut s = b[i];
            for j in 0..i {
                s -= a[i][j] * b[j];
            }
            b[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = b[i];
            for j in (i + 1)..n {
                s -= a[i][j] * b[j];
            }
            b[i] = s / a[i][i];
        }
        for i in 0..n {
            x[i][col] = b[i];
        }
    }
    x
}

/// exp(M) for an n×n dense matrix via scaling-and-squaring Padé-13.
pub fn expm_pade13(m: &Mat) -> Mat {
    let n = m.len();
    if n == 0 {
        return vec![];
    }
    // NB: no n==1 `f64::exp` fast path.  A raw libm exp would be a cross-tier bit-identity SEAM (Rust
    // f64::exp vs V8's Math.exp need not agree to the ULP), violating the "expm interior is pure +,-,*,/"
    // invariant.  The general Padé path handles 1×1 fine and is bit-identical across tiers by construction
    // — and for the MASCO K=1 case (a=0) it returns EXACTLY [[1.0]] (b0/b0), so the anchor is unaffected.
    // 1-norm = max absolute COLUMN sum.
    let mut norm1 = 0.0f64;
    for j in 0..n {
        let mut cs = 0.0f64;
        for row in m.iter() {
            cs += row[j].abs();
        }
        if cs > norm1 {
            norm1 = cs;
        }
    }
    // scaling exponent via doubling (pow = 2^s exact).
    let mut s = 0usize;
    let mut pow = 1.0f64;
    if norm1 > THETA13 {
        while pow * THETA13 < norm1 {
            pow *= 2.0;
            s += 1;
        }
    }
    let a: Mat = if pow == 1.0 {
        m.clone()
    } else {
        scale_mat(m, 1.0 / pow)
    };
    let a2 = mat_mul(&a, &a);
    let a4 = mat_mul(&a2, &a2);
    let a6 = mat_mul(&a2, &a4);
    let id = identity(n);
    // inner = A6·(b13·A6 + b11·A4 + b9·A2) + b7·A6 + b5·A4 + b3·A2 + b1·I
    let inner_hi = lincomb(&[(B[13], &a6), (B[11], &a4), (B[9], &a2)], n);
    let a6_inner_hi = mat_mul(&a6, &inner_hi);
    let inner = lincomb(
        &[
            (1.0, &a6_inner_hi),
            (B[7], &a6),
            (B[5], &a4),
            (B[3], &a2),
            (B[1], &id),
        ],
        n,
    );
    let u = mat_mul(&a, &inner);
    // V = A6·(b12·A6 + b10·A4 + b8·A2) + b6·A6 + b4·A4 + b2·A2 + b0·I
    let v_hi = lincomb(&[(B[12], &a6), (B[10], &a4), (B[8], &a2)], n);
    let a6_v_hi = mat_mul(&a6, &v_hi);
    let v = lincomb(
        &[
            (1.0, &a6_v_hi),
            (B[6], &a6),
            (B[4], &a4),
            (B[2], &a2),
            (B[0], &id),
        ],
        n,
    );
    let p_mat = lincomb(&[(1.0, &v), (1.0, &u)], n); // V + U
    let q_mat = lincomb(&[(1.0, &v), (-1.0, &u)], n); // V − U
    let mut x = lu_solve(&q_mat, &p_mat);
    for _ in 0..s {
        x = mat_mul(&x, &x);
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expm_identity_is_e_on_diagonal() {
        let m = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let e = expm_pade13(&m);
        let ee = std::f64::consts::E;
        assert!((e[0][0] - ee).abs() < 1e-12);
        assert!((e[1][1] - ee).abs() < 1e-12);
        assert!(e[0][1].abs() < 1e-12);
        assert!(e[1][0].abs() < 1e-12);
    }

    #[test]
    fn expm_zero_is_identity_1x1() {
        let m = vec![vec![0.0]];
        let e = expm_pade13(&m);
        assert_eq!(e[0][0], 1.0);
    }

    #[test]
    fn expm_generator_columns_conserve_mass() {
        // A rate-generator transposed (columns sum to 0) exponentiates to a matrix whose columns sum to 1.
        // Each ROW of g must sum to 0 (valid generator) so gᵀ's COLUMNS sum to 0.
        let g = vec![
            vec![-0.5, 0.3, 0.2],
            vec![0.1, -0.8, 0.7],
            vec![0.4, 0.5, -0.9],
        ];
        let gt = transpose_dense(&g); // column-stochastic generator
        let e = expm_pade13(&scale_mat(&gt, 1.7));
        for j in 0..3 {
            let mut cs = 0.0;
            for i in 0..3 {
                cs += e[i][j];
            }
            assert!((cs - 1.0).abs() < 1e-9, "col {j} sum {cs}");
        }
    }
}
