//! I5 (native-CLI) — empirical protein rate matrices (port of `ts/io/paml-matrix.ts` +
//! `ts/io/protein-matrices.ts`).  Builds a reversible amino-acid generator `(q_row_major, pi)` in PAML
//! amino-acid order `ARNDCQEGHILKMFPSTWYV` from a symmetric exchangeability matrix `S` + equilibrium
//! `pi`, matching TS `buildBuiltInMatrix(name)` → `denseRateMatrixFromJSON` → `getMatrix()`/`getEqmProbs()`
//! BYTE-FOR-BYTE (the N8 gate).
//!
//! N8a scope = the `parse_paml`/`build_q` core + LG (Le-Gascuel 2008), the most-used protein model (its
//! data is stored as arrays).  N8b (the PAML-string models — Dayhoff/JTT/WAG/mtREV/HIVb) copies those
//! `.dat` strings + routes them through `parse_paml`; the core is identical.

/// PAML amino-acid order.
pub const PAML_ORDER: [char; 20] = [
    'A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V',
];

/// Parse a PAML `.dat`-format protein matrix (port of `parsePAML`): the strict lower triangle of the
/// symmetric exchangeability matrix `S` (190 values, rows 1..19 lengths 1..19) then the 20 equilibrium
/// frequencies `pi`.  Trailing amino-acid label lines + `//` comments are stripped.
pub fn parse_paml(text: &str) -> Result<(Vec<Vec<f64>>, Vec<f64>), String> {
    // Strip `//`-comments + trailing 20-token amino-acid-label lines (as TS does).
    let mut toks: Vec<f64> = Vec::new();
    for line in text.lines() {
        let no_comment = match line.find("//") {
            Some(i) => &line[..i],
            None => line,
        };
        let line_toks: Vec<&str> = no_comment.split_whitespace().collect();
        if line_toks.is_empty() {
            continue;
        }
        // Drop a trailing amino-acid-label line (20 tokens, each a 1/3-letter AA code).
        let is_aa_labels = line_toks.len() == 20
            && line_toks.iter().all(|t| {
                let b = t.as_bytes();
                (b.len() == 1 && b[0].is_ascii_uppercase())
                    || (b.len() == 3 && b[0].is_ascii_uppercase() && b[1].is_ascii_uppercase() && b[2].is_ascii_lowercase())
                    || (b.len() == 2 && b[0].is_ascii_uppercase() && b[1].is_ascii_uppercase())
            });
        if is_aa_labels {
            continue;
        }
        for t in line_toks {
            match t.parse::<f64>() {
                Ok(v) => toks.push(v),
                Err(_) => return Err(format!("parse_paml: non-numeric token '{t}'")),
            }
        }
    }
    if toks.len() < 210 {
        return Err(format!("parse_paml: expected ≥210 numbers (190 S + 20 π), got {}", toks.len()));
    }
    let s = lower_tri_to_symmetric(&toks[..190])?;
    let pi = toks[190..210].to_vec();
    Ok((s, pi))
}

/// Expand a strict-lower-triangular flat vector (rows 1..19, lengths 1..19 = 190 values) into a symmetric
/// 20×20 matrix with zero diagonal (port of `lowerTriToSymmetric`/the `parsePAML` fill).
pub fn lower_tri_to_symmetric(lower: &[f64]) -> Result<Vec<Vec<f64>>, String> {
    let mut s = vec![vec![0.0f64; 20]; 20];
    let mut k = 0usize;
    for row in 1..20 {
        for col in 0..row {
            let v = lower[k];
            k += 1;
            s[row][col] = v;
            s[col][row] = v;
        }
    }
    if k != lower.len() {
        return Err(format!("lower_tri_to_symmetric: expected 190 values, got {}", lower.len()));
    }
    Ok(s)
}

/// Build `Q = S·diag(π)` with row-sums forced to zero, then mean-rate normalise so `Σ π_i·(−Q_ii) = 1`
/// (port of `buildQ` — the EXACT op order for byte-identity).  Returns the flat row-major 20×20 Q.
pub fn build_q(s: &[Vec<f64>], pi: &[f64]) -> Vec<f64> {
    let mut q = vec![vec![0.0f64; 20]; 20];
    for i in 0..20 {
        let mut row_sum = 0.0;
        for j in 0..20 {
            if i == j {
                continue;
            }
            let v = s[i][j] * pi[j];
            q[i][j] = v;
            row_sum += v;
        }
        q[i][i] = -row_sum;
    }
    let mut mean_rate = 0.0;
    for i in 0..20 {
        mean_rate += pi[i] * (-q[i][i]);
    }
    // (buildQ throws on a non-positive mean rate; for valid matrices it's always > 0.)
    for row in q.iter_mut() {
        for v in row.iter_mut() {
            *v /= mean_rate;
        }
    }
    // ★ Match TS `getMatrix()` byte-for-byte: TS stores only the (divided) off-diagonal in the model JSON
    // and `denseRateMatrixFromJSON` RECONSTRUCTS the diagonal as `−Σ_{j≠i} Q[i][j]` from those divided
    // entries — divide-THEN-sum.  `buildQ` itself computes `Q[i][i] = −rowSum` then divides (sum-then-
    // divide), which is ~1 ULP different; since the TS CLI feeds the engine the RECONSTRUCTED matrix, we
    // reproduce the reconstruction here (overwrite each diagonal from the divided off-diagonal row).
    for i in 0..20 {
        let mut s = 0.0;
        for j in 0..20 {
            if i != j {
                s += q[i][j];
            }
        }
        q[i][i] = -s;
    }
    // Flatten row-major (PAML order) — matches `denseRateMatrixFromJSON.getMatrix()`.
    let mut flat = Vec::with_capacity(400);
    for row in &q {
        flat.extend_from_slice(row);
    }
    flat
}

/// Build one of the built-in empirical protein matrices → `(q_row_major [400], pi [20])` in PAML order.
/// N8a supports `"lg"`; the PAML-string models are N8b (return an error naming them until ported).
pub fn built_in_matrix(name: &str) -> Result<(Vec<f64>, Vec<f64>), String> {
    match name.to_ascii_lowercase().as_str() {
        "lg" => {
            let s = lower_tri_to_symmetric(&LG_S_LOWER)?;
            Ok((build_q(&s, &LG_PI), LG_PI.to_vec()))
        }
        "dayhoff" | "jtt" | "wag" | "mtrev" | "hivb" => Err(format!(
            "built_in_matrix: '{name}' is N8b (PAML-string models) — not yet ported; LG is available"
        )),
        _ => Err(format!("built_in_matrix: unknown model '{name}'")),
    }
}

// LG (Le & Gascuel 2008; PAML dat/lg.dat) — the strict lower triangle (190) + π (20), in PAML order,
// copied verbatim from ts/io/protein-matrices.ts (byte-for-byte gated against TS `buildBuiltInMatrix('lg')`).
#[rustfmt::skip]
const LG_S_LOWER: [f64; 190] = [
    0.425093,
    0.276818, 0.751878,
    0.395144, 0.123954, 5.076149,
    2.489084, 0.534551, 0.528768, 0.062556,
    0.969894, 2.807908, 1.695752, 0.523386, 0.084808,
    1.038545, 0.363970, 0.541712, 5.243870, 0.003499, 4.128591,
    2.066040, 0.390192, 1.437645, 0.844926, 0.569265, 0.267959, 0.348847,
    0.358858, 2.426601, 4.509238, 0.927114, 0.640543, 4.813505, 0.423881, 0.311484,
    0.149830, 0.126991, 0.191503, 0.010690, 0.320627, 0.072854, 0.044265, 0.008705, 0.108882,
    0.395337, 0.301848, 0.068427, 0.015076, 0.594007, 0.582457, 0.069673, 0.044261, 0.366317, 4.145067,
    0.536518, 6.326067, 2.145078, 0.282959, 0.013266, 3.234294, 1.807177, 0.296636, 0.697264, 0.159069, 0.137500,
    1.124035, 0.484133, 0.371004, 0.025548, 0.893680, 1.672569, 0.173735, 0.139538, 0.442472, 4.273607, 6.312358, 0.656604,
    0.253701, 0.052722, 0.089525, 0.017416, 1.105251, 0.035855, 0.018811, 0.089586, 0.682139, 1.112727, 2.592692, 0.023918, 1.798853,
    1.177651, 0.332533, 0.161787, 0.394456, 0.075382, 0.624294, 0.419409, 0.196961, 0.508851, 0.078281, 0.249060, 0.390322, 0.099849, 0.094464,
    4.727182, 0.858151, 4.008358, 1.240275, 2.784478, 1.223828, 0.611973, 1.739990, 0.990012, 0.064105, 0.182287, 0.748683, 0.346960, 0.361819, 1.338132,
    2.139501, 0.578987, 2.000679, 0.425860, 1.143480, 1.080136, 0.604545, 0.129836, 0.584262, 1.033739, 0.302936, 1.136863, 2.020366, 0.165001, 0.571468, 6.472279,
    0.180717, 0.593607, 0.045376, 0.029890, 0.670128, 0.236199, 0.077852, 0.268491, 0.597054, 0.111660, 0.619632, 0.049906, 0.696175, 2.457121, 0.095131, 0.248862, 0.140825,
    0.218959, 0.314440, 0.612025, 0.135107, 1.165532, 0.257336, 0.120037, 0.054679, 5.306834, 0.232523, 0.299648, 0.131932, 0.481306, 7.803902, 0.089613, 0.400547, 0.245841, 3.151815,
    2.547870, 0.170887, 0.083688, 0.037967, 1.959291, 0.210332, 0.245034, 0.076701, 0.119013, 10.649107, 1.702745, 0.185202, 1.898718, 0.654683, 0.296501, 0.098369, 2.188158, 0.189510, 0.249313,
];

#[rustfmt::skip]
const LG_PI: [f64; 20] = [
    0.079066, 0.055941, 0.041977, 0.053052, 0.012937,
    0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
    0.099081, 0.064600, 0.022951, 0.042302, 0.044040,
    0.061197, 0.053287, 0.012066, 0.034155, 0.069147,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lg_builds_and_normalises() {
        let (q, pi) = built_in_matrix("lg").unwrap();
        assert_eq!(q.len(), 400);
        assert_eq!(pi.len(), 20);
        // Rows sum to 0.
        for i in 0..20 {
            let s: f64 = (0..20).map(|j| q[i * 20 + j]).sum();
            assert!(s.abs() < 1e-12, "row {i} sum {s}");
        }
        // Mean rate = Σ π_i·(−Q_ii) = 1.
        let mean: f64 = (0..20).map(|i| pi[i] * (-q[i * 20 + i])).sum();
        assert!((mean - 1.0).abs() < 1e-12, "mean rate {mean}");
        // π sums to ~1.
        let ps: f64 = pi.iter().sum();
        assert!((ps - 1.0).abs() < 1e-6, "pi sum {ps}");
    }
}
