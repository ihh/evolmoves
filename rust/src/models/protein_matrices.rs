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
        "dayhoff" => {
            let (s, pi) = parse_paml(DAYHOFF_PAML)?;
            Ok((build_q(&s, &pi), pi))
        }
        "jtt" => {
            let (s, pi) = parse_paml(JTT_PAML)?;
            Ok((build_q(&s, &pi), pi))
        }
        "wag" => {
            let (s, pi) = parse_paml(WAG_PAML)?;
            Ok((build_q(&s, &pi), pi))
        }
        "mtrev" | "hivb" => Err(format!(
            "built_in_matrix: '{name}' is N8c (out of the Dayhoff/JTT/WAG/LG named scope) — not yet ported"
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

// N8b — the PAML-string models (Dayhoff/JTT/WAG), copied VERBATIM from ts/io/protein-matrices.ts as raw
// strings (no number-by-number transcription) + routed through `parse_paml` (same core as LG).  Each is
// the strict lower triangle (190) then π (20), in PAML order.  Byte-for-byte gated against TS.

const DAYHOFF_PAML: &str = r#"
 27
 98  32
120   0 905
 36  23   0   0
 89 246 103 134   0
198   1 148 1153  0 716
240   9 139 125  11  28  81
 23 240 535  86  28 606  43  10
 65  64  77  24  44  18  61   0   7
 41  15  34   0   0  73  11   7  44 257
 26 464 318  71   0 153  83  27  26  46  18
 72  90   1   0   0 114  30  17   0 336 527 243
 18  14  14   0   0   0   0  15  48 196 157   0  92
250 103  42  13  19 153  51  34  94  12  32  33  17  11
409 154 495  95 161  56  79 234  35  24  17  96  62  46 245
371  26 229  66  16  53  34  30  22 192  33 136 104  13  78 550
  0 201  23   0   0   0   0   0  27   0  46   0   0  76   0  75   0
 24   8  95   0  96   0  22   0 127  37  28  13   0 698   0  34  42  61
208  24  15  18  49  35  37  54  44 889 175  10 258  12  48  30 157   0  28

0.087127 0.040904 0.040432 0.046872 0.033474 0.038255 0.049530
0.088612 0.033618 0.036886 0.085357 0.080482 0.014753 0.039772
0.050680 0.069577 0.058542 0.010494 0.029916 0.064718
"#;

const JTT_PAML: &str = r#"
 58
 54  45
 81  16 528
 56 113  34  10
 57 310  86  49   9
105  29  58 767   5 323
179 137  81 130  59  26 119
 27 328 391 112  69 597  26  23
 36  22  47  11  17   9  12   6  16
 30  38  12   7  23  72   9   6  56 229
 35 646 263  26   7 292 181  27  45  21  14
 54  44  30  15  31  43  18  14  33 479 388  65
 15   5  10   4  78   4   5   5  40  89 248   4  43
194  74  15  15  14 164  18  24 115  10 102  21  16  17
378 101 503  59 223  53  30 201  73  40  59  47  29  92 285
475  64 232  38  42  51  32  33  46 245  25 103 226  12 118 477
  9 126   8   4 115  18  10  55   8   9  52  10  24  53   6  35  12
 11  20  70  46 209  24   7   8 573  32  24   8  18 536  10  63  21  71
298  17  16  31  62  20  45  47  11 961 180  14 323  62  23  38 112  25  16

0.076748 0.051691 0.042645 0.051544 0.019803 0.040752 0.061830
0.073152 0.022944 0.053761 0.091904 0.058676 0.023826 0.040126
0.050901 0.068765 0.058565 0.014261 0.032102 0.066005
"#;

const WAG_PAML: &str = r#"
0.551571
0.509848  0.635346
0.738998  0.147304  5.429420
1.027040  0.528191  0.265256  0.0302949
0.908598  3.035500  1.543640  0.616783  0.0988179
1.582850  0.439157  0.947198  6.174160  0.021352  5.469470
1.416720  0.584665  1.125560  0.865584  0.306674  0.330052  0.567717
0.316954  2.137150  3.956290  0.930676  0.248972  4.294110  0.570025  0.249410
0.193335  0.186979  0.554236  0.039437  0.170135  0.113917  0.127395  0.0304501 0.138190
0.397915  0.497671  0.131528  0.0848047 0.384287  0.869489  0.154263  0.0613037 0.499462  3.170970
0.906265  5.351420  3.012010  0.479855  0.0740339 3.894900  2.584430  0.373558  0.890432  0.323832  0.257555
0.893496  0.683162  0.198221  0.103754  0.390482  1.545260  0.315124  0.174100  0.404141  4.257460  4.854020  0.934276
0.210494  0.102711  0.0961621 0.0467304 0.398020  0.0999208 0.0811339 0.049931  0.679371  1.059470  2.115170  0.088836  1.190630
1.438550  0.679489  0.195081  0.423984  0.109404  0.933372  0.682355  0.243570  0.696198  0.0999288 0.415844  0.556896  0.171329  0.161444
3.370790  1.224190  3.974230  1.071760  1.407660  1.028870  0.704939  1.341820  0.740169  0.319440  0.344739  0.967130  0.493905  0.545931  1.613280
2.121110  0.554413  2.030060  0.374866  0.512984  0.857928  0.822765  0.225833  0.473307  1.458160  0.326622  1.386980  1.516120  0.171903  0.795384  4.378020
0.113133  1.163920  0.0719167 0.129767  0.717070  0.215737  0.156557  0.336983  0.262569  0.212483  0.665309  0.137505  0.515706  1.529640  0.139405  0.523742  0.110864
0.240735  0.381533  1.086000  0.325711  0.543833  0.227710  0.196303  0.103604  3.873440  0.420170  0.398618  0.133264  0.428437  6.454280  0.216046  0.786993  0.291148  2.485390
2.006010  0.251849  0.196246  0.152335  1.002140  0.301281  0.588731  0.187247  0.118358  7.821300  1.800340  0.305434  2.058450  0.649892  0.314887  0.232739  1.388230  0.365369  0.314730

0.0866279 0.043972  0.0390894 0.0570451 0.0193078 0.0367281 0.0580589 0.0832518 0.0244313 0.048466  0.086209  0.0620286 0.0195027 0.0384319 0.0457631 0.0695179 0.0610127 0.0143859 0.0352742 0.0708956
"#;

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

// ============================================================================
// ★★ W12 port of `ts/__tests__/lg-matrix-integrity.test.ts`.
//
// ⛔ **A corrupted LG08 would silently bias EVERY protein analysis** — LG is the protein auto-pick
// default — and the TS suite exists because a corrupted copy of these numbers WAS found on another
// machine. ✔ MEASURED: the only Rust check was `lg_builds_and_normalises`, which asserts rows-sum-zero,
// unit mean rate and π summing to 1. **Every one of those is satisfied by a WRONG matrix**, as long as
// it is a valid reversible generator — i.e. the property a corruption preserves. There was no check
// against the authoritative source at all.
//
// The frozen ground truth below is PAML `dat/lg.dat` (190 lower-triangular exchangeabilities + 20
// equilibrium frequencies, amino-acid order ARNDCQEGHILKMFPSTWYV), transcribed from the TS suite's own
// frozen copy, which records verification against
// `https://raw.githubusercontent.com/abacus-gene/paml/master/dat/lg.dat` (maxAbsΔ = 0 on all 210).
//
// ⛔ **DO NOT EDIT THESE TO "FIX" A FAILURE.** A failure means the PROJECT copy drifted, not this one.
//
// ★ This is STRICTLY STRONGER than the TypeScript it replaces: TS compares the BUILT matrix to a
// rebuilt reference (machine precision), while Rust stores `LG_S_LOWER`/`LG_PI` as constants, so the
// transcription itself is compared BITWISE. A one-ULP typo in the table is invisible to the TS form and
// caught here.
// ============================================================================
#[cfg(test)]
mod lg_integrity_tests {
    use super::*;

    const LGDAT_EXCH_LOWER: [f64; 190] = [
        0.425093, 0.276818, 0.751878, 0.395144, 0.123954, 5.076149, 2.489084, 0.534551,
        0.528768, 0.062556, 0.969894, 2.807908, 1.695752, 0.523386, 0.084808, 1.038545,
        0.36397, 0.541712, 5.24387, 0.003499, 4.128591, 2.06604, 0.390192, 1.437645,
        0.844926, 0.569265, 0.267959, 0.348847, 0.358858, 2.426601, 4.509238, 0.927114,
        0.640543, 4.813505, 0.423881, 0.311484, 0.14983, 0.126991, 0.191503, 0.01069,
        0.320627, 0.072854, 0.044265, 0.008705, 0.108882, 0.395337, 0.301848, 0.068427,
        0.015076, 0.594007, 0.582457, 0.069673, 0.044261, 0.366317, 4.145067, 0.536518,
        6.326067, 2.145078, 0.282959, 0.013266, 3.234294, 1.807177, 0.296636, 0.697264,
        0.159069, 0.1375, 1.124035, 0.484133, 0.371004, 0.025548, 0.89368, 1.672569,
        0.173735, 0.139538, 0.442472, 4.273607, 6.312358, 0.656604, 0.253701, 0.052722,
        0.089525, 0.017416, 1.105251, 0.035855, 0.018811, 0.089586, 0.682139, 1.112727,
        2.592692, 0.023918, 1.798853, 1.177651, 0.332533, 0.161787, 0.394456, 0.075382,
        0.624294, 0.419409, 0.196961, 0.508851, 0.078281, 0.24906, 0.390322, 0.099849,
        0.094464, 4.727182, 0.858151, 4.008358, 1.240275, 2.784478, 1.223828, 0.611973,
        1.73999, 0.990012, 0.064105, 0.182287, 0.748683, 0.34696, 0.361819, 1.338132,
        2.139501, 0.578987, 2.000679, 0.42586, 1.14348, 1.080136, 0.604545, 0.129836,
        0.584262, 1.033739, 0.302936, 1.136863, 2.020366, 0.165001, 0.571468, 6.472279,
        0.180717, 0.593607, 0.045376, 0.02989, 0.670128, 0.236199, 0.077852, 0.268491,
        0.597054, 0.11166, 0.619632, 0.049906, 0.696175, 2.457121, 0.095131, 0.248862,
        0.140825, 0.218959, 0.31444, 0.612025, 0.135107, 1.165532, 0.257336, 0.120037,
        0.054679, 5.306834, 0.232523, 0.299648, 0.131932, 0.481306, 7.803902, 0.089613,
        0.400547, 0.245841, 3.151815, 2.54787, 0.170887, 0.083688, 0.037967, 1.959291,
        0.210332, 0.245034, 0.076701, 0.119013, 10.649107, 1.702745, 0.185202, 1.898718,
        0.654683, 0.296501, 0.098369, 2.188158, 0.18951, 0.249313,
    ];
    const LGDAT_PI: [f64; 20] = [
        0.079066, 0.055941, 0.041977, 0.053052, 0.012937, 0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
        0.099081, 0.0646, 0.022951, 0.042302, 0.04404, 0.061197, 0.053287, 0.012066, 0.034155, 0.069147,
    ];

    /// **TS blocks 1-2: the project's LG constants ARE the authoritative PAML values.**
    #[test]
    fn the_lg_constants_are_bitwise_the_authoritative_paml_values() {
        assert_eq!(LG_S_LOWER.len(), 190);
        assert_eq!(LG_PI.len(), 20);
        for (k, (&got, &want)) in LG_S_LOWER.iter().zip(LGDAT_EXCH_LOWER.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "LG exchangeability #{k} is {got}, PAML lg.dat says {want} — the PROJECT copy drifted"
            );
        }
        for (k, (&got, &want)) in LG_PI.iter().zip(LGDAT_PI.iter()).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "LG frequency #{k} is {got}, lg.dat says {want}");
        }
        // ⛔ NON-VACUITY: the frozen table must not be all-zero or truncated, or the loops above pass
        //    against an empty project table too.
        assert!(LGDAT_EXCH_LOWER.iter().all(|v| *v > 0.0), "a frozen exchangeability is non-positive");
        assert!((LGDAT_PI.iter().sum::<f64>() - 1.0).abs() < 1e-6, "the frozen frequencies do not sum to 1");
        assert!(LGDAT_EXCH_LOWER.iter().cloned().fold(0.0f64, f64::max) > 10.0, "frozen table looks truncated");
    }

    /// **TS block 2 (the generator half): the BUILT `Q` matches `c·S_ij·π_j` from the authoritative
    /// values, recomputed here independently of `build_q`.**
    ///
    /// ⚠ Not redundant with the bitwise check above: that pins the INPUTS, this pins that `build_q`
    /// assembles them the way the spec says — `Q_ij = S_ij·π_j`, unit-rate-normalised. A builder that
    /// transposed to `S_ij·π_i` would keep every input byte-perfect and produce a different, still
    /// row-sum-zero, still unit-rate matrix.
    #[test]
    fn the_built_lg_generator_is_s_times_pi_normalised_to_unit_rate() {
        let (q, pi) = built_in_matrix("lg").unwrap();

        // Independent reference: expand the lower triangle, Q_ij = S_ij·π_j, scale to unit mean rate.
        let mut sym = vec![vec![0.0f64; 20]; 20];
        let mut k = 0usize;
        for r in 1..20 {
            for c in 0..r {
                sym[r][c] = LGDAT_EXCH_LOWER[k];
                sym[c][r] = LGDAT_EXCH_LOWER[k];
                k += 1;
            }
        }
        assert_eq!(k, 190, "the lower triangle did not consume all 190 values");
        let mut want = vec![0.0f64; 400];
        for i in 0..20 {
            for j in 0..20 {
                if i != j {
                    want[i * 20 + j] = sym[i][j] * LGDAT_PI[j];
                }
            }
        }
        let mean: f64 = (0..20).map(|i| LGDAT_PI[i] * (0..20).filter(|&j| j != i).map(|j| want[i * 20 + j]).sum::<f64>()).sum();
        let c = 1.0 / mean;
        for i in 0..20 {
            let mut row = 0.0f64;
            for j in 0..20 {
                if i != j {
                    want[i * 20 + j] *= c;
                    row += want[i * 20 + j];
                }
            }
            want[i * 20 + i] = -row;
        }

        let mut worst = 0.0f64;
        for idx in 0..400 {
            worst = worst.max((q[idx] - want[idx]).abs());
        }
        assert!(worst < 1e-14, "built LG Q differs from the authoritative S·π by {worst}");
        for (i, (&g, &w)) in pi.iter().zip(LGDAT_PI.iter()).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "returned pi[{i}] is not the authoritative value");
        }

        // ⛔ The TRANSPOSE discriminator, stated as a check rather than a hope: `S_ij·π_i` is a DIFFERENT
        //    matrix, so `worst` above is measuring something. (It is also still reversible and
        //    row-sum-zero, which is exactly why the pre-existing structural test could not see it.)
        let mut transposed_worst = 0.0f64;
        for i in 0..20 {
            for j in 0..20 {
                if i != j {
                    transposed_worst = transposed_worst.max((sym[i][j] * LGDAT_PI[i] - sym[i][j] * LGDAT_PI[j]).abs());
                }
            }
        }
        assert!(transposed_worst > 1e-3, "S·π_i and S·π_j are indistinguishable on this table");
    }
}
