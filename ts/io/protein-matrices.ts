/**
 * Built-in empirical protein substitution matrices.
 *
 * Each entry's numerical values are imported verbatim from a public
 * primary source.  Citations:
 *
 *   - **Dayhoff (PAM)** —  Dayhoff M.O., Schwartz R.M., Orcutt B.C.
 *     (1978) "A model of evolutionary change in proteins."  In:
 *     Atlas of Protein Sequence and Structure, vol. 5, suppl. 3.
 *     Numerical S + π values shipped verbatim from PAML's
 *     `dat/dayhoff.dat` (Z. Yang, prepared March 1995).
 *   - **JTT** — Jones D.T., Taylor W.R., Thornton J.M. (1992)
 *     "The rapid generation of mutation data matrices from protein
 *     sequences."  Comput. Appl. Biosci. 8(3):275-282.
 *     Verbatim from PAML `dat/jones.dat`.
 *   - **WAG** — Whelan S., Goldman N. (2001) "A general empirical
 *     model of protein evolution derived from multiple protein
 *     families using a maximum-likelihood approach."
 *     Mol. Biol. Evol. 18(5):691-699.
 *     Verbatim from PAML `dat/wag.dat`.
 *   - **mtREV24** — Adachi J., Hasegawa M. (1996) "Model of amino acid
 *     substitution in proteins encoded by mitochondrial DNA."
 *     J. Mol. Evol. 42(4):459-468.
 *     Verbatim from PAML `dat/mtREV24.dat`.
 *   - **HIVb / HIVw** — Nickle D.C., Heath L., Jensen M.A., Gilbert
 *     P.B., Mullins J.I., Kosakovsky Pond S.L. (2007) "HIV-specific
 *     probabilistic models of protein evolution."  PLoS ONE 2(6):e503.
 *     Exchangeability matrix taken verbatim from HyPhy's
 *     `HIVbetween.ibf` / `HIVwithin.ibf` template-batch files (the
 *     reference implementation by Kosakovsky Pond et al., one of the
 *     paper's authors).
 *
 *     Equilibrium-frequency note: Nickle et al. recommend using
 *     empirically-derived (`+F`) frequencies for both HIVb and HIVw.
 *     This module ships uniform π = 1/20 as a placeholder; callers
 *     should swap in dataset frequencies before production use (see
 *     `applyEmpiricalFrequencies` below).
 *
 *     ALL matrix values are reproduced here for the same reason every
 *     downstream tool reproduces them — namely, they're standard
 *     empirical phylogenetic parameters that bioinformatics tools have
 *     bundled since the 1990s.  We do not modify them.
 */

import { PAML_ORDER, parsePAML, pamlToJSON, PamlMatrixJSON } from './paml-matrix';

// ============================================================================
// Dayhoff PAM (PAML dat/dayhoff.dat)
// ============================================================================

const DAYHOFF_PAML = `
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
`;

// ============================================================================
// JTT (PAML dat/jones.dat)
// ============================================================================

const JTT_PAML = `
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
`;

// ============================================================================
// WAG (PAML dat/wag.dat)
// ============================================================================

const WAG_PAML = `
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
`;

// ============================================================================
// mtREV24 (PAML dat/mtREV24.dat)
// ============================================================================

const MTREV_PAML = `
  23.18
  26.95  13.24
  17.67   1.90 794.38
  59.93 103.33  58.94   1.90
   1.90 220.99 173.56  55.28  75.24
   9.77   1.90  63.05 583.55   1.90 313.56
 120.71  23.03  53.30  56.77  30.71   6.75  28.28
  13.90 165.23 496.13 113.99 141.49 582.40  49.12   1.90
  96.49   1.90  27.10   4.34  62.73   8.34   3.31   5.98  12.26
  25.46  15.58  15.16   1.90  25.65  39.70   1.90   2.41  11.49 329.09
   8.36 141.40 608.70   2.31   1.90 465.58 313.86  22.73 127.67  19.57  14.88
 141.88   1.90  65.41   1.90   6.18  47.37   1.90   1.90  11.97 517.98 537.53  91.37
   6.37   4.69  15.20   4.98  70.80  19.11   2.67   1.90  48.16  84.67 216.06   6.44  90.82
  54.31  23.64  73.31  13.43  31.26 137.29  12.83   1.90  60.97  20.63  40.10  50.10  18.84  17.31
 387.86   6.04 494.39  69.02 277.05  54.11  54.71 125.93  77.46  47.70  73.61 105.79 111.16  64.29 169.90
 480.72   2.08 238.46  28.01 179.97  94.93  14.82  11.17  44.78 368.43 126.40 136.33 528.17  33.85 128.22 597.21
   1.90  21.95  10.68  19.86  33.60   1.90   1.90  10.92   7.08   1.90  32.44  24.00  21.71   7.84   4.21  38.58   9.99
   6.48   1.90 191.36  21.21 254.77  38.82  13.12   3.21 670.14  25.01  44.15  51.17  39.96 465.58  16.21  64.92  38.73  26.25
 195.06   7.64   1.90   1.90   1.90  19.00  21.14   2.53   1.90 1222.94  91.67   1.90 387.54   6.35   8.23   1.90 204.54   5.37   1.90

0.072 0.019 0.039 0.019 0.006 0.025 0.024 0.056 0.028 0.088 0.169
0.023 0.054 0.061 0.054 0.072 0.086 0.029 0.033 0.043
`;

// ============================================================================
// HIVb (Nickle et al. 2007; HyPhy HIVbetween.ibf)
// ============================================================================
//
// HyPhy stores the matrix in HIV-paper-order (ARNDCQEGHILKMFPSTWYV)
// — same as PAML.  We use the upper-triangular values copied from
// the symmetric matrix and rearrange into PAML's strict lower triangle.
//
// Note: equilibrium frequencies are typically estimated empirically
// from each dataset (the "+F" convention).  We ship π = 1/20 as a
// placeholder; production users should swap in dataset frequencies via
// `applyEmpiricalFrequencies` (or specify them at config-load time).

const HIVB_S: number[][] = (() => {
    // Symmetric S, indexed [i][j] in PAML order.  Filled from HyPhy's
    // _numericRateMatrix (Nickle et al. 2007, Table 1).
    const M = Array.from({ length: 20 }, () => new Array(20).fill(0));
    const pairs: [number, number, number][] = [
        [0, 1, 0.123758], [0, 2, 1.45504], [0, 3, 1.48135], [0, 4, 0.0141269],
        [0, 5, 2.13536], [0, 6, 0.0847613], [0, 7, 0.005], [0, 8, 0.005],
        [0, 9, 0.215256], [0, 10, 0.0186643], [0, 11, 0.005], [0, 12, 2.12217],
        [0, 13, 0.0551128], [0, 14, 0.307507], [0, 15, 2.46633], [0, 16, 15.9183],
        [0, 17, 7.61428], [0, 18, 0.005], [0, 19, 0.005],
        [1, 2, 0.005], [1, 3, 0.005], [1, 4, 9.29815], [1, 5, 0.897871],
        [1, 6, 0.240073], [1, 7, 0.005], [1, 8, 0.005], [1, 9, 0.129777],
        [1, 10, 0.005], [1, 11, 0.0860642], [1, 12, 0.005], [1, 13, 0.005],
        [1, 14, 0.351721], [1, 15, 4.69314], [1, 16, 0.739969], [1, 17, 0.420027],
        [1, 18, 2.63277], [1, 19, 7.57932],
        [2, 3, 10.5872], [2, 4, 0.005], [2, 5, 2.83806], [2, 6, 1.9169],
        [2, 7, 0.0176792], [2, 8, 0.005], [2, 9, 0.00876048], [2, 10, 0.005],
        [2, 11, 17.6612], [2, 12, 0.0342658], [2, 13, 0.005], [2, 14, 0.005],
        [2, 15, 0.52823], [2, 16, 0.274724], [2, 17, 1.04793], [2, 18, 0.005],
        [2, 19, 0.674653],
        [3, 4, 0.005], [3, 5, 3.92775], [3, 6, 0.11974], [3, 7, 0.00609079],
        [3, 8, 4.61482], [3, 9, 0.005], [3, 10, 0.175789], [3, 11, 0.0792633],
        [3, 12, 0.0120226], [3, 13, 2.5602], [3, 14, 0.0749218], [3, 15, 0.005],
        [3, 16, 0.289774], [3, 17, 1.02847], [3, 18, 0.005], [3, 19, 0.0792633],
        [4, 5, 0.291561], [4, 6, 0.145558], [4, 7, 3.39836], [4, 8, 0.0342658],
        [4, 9, 8.52484], [4, 10, 0.188025], [4, 11, 0.005], [4, 12, 0.005],
        [4, 13, 0.005], [4, 14, 0.005], [4, 15, 0.956472], [4, 16, 0.0141269],
        [4, 17, 0.723274], [4, 18, 0.829343], [4, 19, 15.34],
        [5, 6, 0.005], [5, 7, 0.005], [5, 8, 0.521705], [5, 9, 0.005],
        [5, 10, 0.005], [5, 11, 0.323401], [5, 12, 0.005], [5, 13, 0.0619137],
        [5, 14, 3.65345], [5, 15, 4.38041], [5, 16, 0.369615], [5, 17, 0.953155],
        [5, 18, 1.21674], [5, 19, 0.005],
        [6, 7, 0.103111], [6, 8, 0.005], [6, 9, 1.74171], [6, 10, 0.005],
        [6, 11, 7.64585], [6, 12, 2.45318], [6, 13, 7.05545], [6, 14, 9.04044],
        [6, 15, 0.382747], [6, 16, 0.711594], [6, 17, 0.005], [6, 18, 0.0695179],
        [6, 19, 18.6943],
        [7, 8, 0.322319], [7, 9, 5.95879], [7, 10, 11.2065], [7, 11, 0.680565],
        [7, 12, 0.0410593], [7, 13, 0.005], [7, 14, 0.677289], [7, 15, 1.21803],
        [7, 16, 8.61217], [7, 17, 17.7389], [7, 18, 0.005], [7, 19, 0.148168],
        [8, 9, 0.0814995], [8, 10, 1.28246], [8, 11, 7.90443], [8, 12, 0.0313862],
        [8, 13, 6.54737], [8, 14, 20.45], [8, 15, 0.504111], [8, 16, 4.67142],
        [8, 17, 0.265829], [8, 18, 0.005], [8, 19, 0.005],
        [9, 10, 5.31961], [9, 11, 0.005], [9, 12, 2.07757], [9, 13, 1.49456],
        [9, 14, 0.701427], [9, 15, 0.927656], [9, 16, 0.0437673], [9, 17, 1.41036],
        [9, 18, 0.748843], [9, 19, 0.111986],
        [10, 11, 0.005], [10, 12, 0.005], [10, 13, 0.303676], [10, 14, 2.51394],
        [10, 15, 0.005], [10, 16, 4.94026], [10, 17, 6.8532], [10, 18, 0.089078],
        [10, 19, 0.005],
        [11, 12, 0.00739578], [11, 13, 0.672052], [11, 14, 0.295543],
        [11, 15, 13.1447], [11, 16, 6.88667], [11, 17, 0.026656], [11, 18, 0.005],
        [11, 19, 1.76417],
        [12, 13, 4.47211], [12, 14, 1.28355], [12, 15, 5.37762], [12, 16, 2.01417],
        [12, 17, 0.005], [12, 18, 0.0444506], [12, 19, 0.0304381],
        [13, 14, 3.4215], [13, 15, 0.116311], [13, 16, 0.243589],
        [13, 17, 0.0209153], [13, 18, 0.026656], [13, 19, 0.113033],
        [14, 15, 3.4791], [14, 16, 2.86868], [14, 17, 0.0812454],
        [14, 18, 0.991338], [14, 19, 0.00991826],
        [15, 16, 8.93107], [15, 17, 0.0749218], [15, 18, 0.0248728],
        [15, 19, 0.648024],
        [16, 17, 0.709226], [16, 18, 0.005], [16, 19, 0.105652],
        [17, 18, 0.005], [17, 19, 0.0410593],
        [18, 19, 1.28022],
    ];
    for (const [i, j, v] of pairs) { M[i][j] = v; M[j][i] = v; }
    return M;
})();

const UNIFORM_PI = new Array(20).fill(1 / 20);

// ============================================================================
// Public API
// ============================================================================

export type BuiltInProteinMatrix =
    | 'dayhoff' | 'jtt' | 'wag' | 'mtrev' | 'hivb';

/** Build the canonical JSON shape for one of the built-in matrices. */
export function buildBuiltInMatrix(name: BuiltInProteinMatrix): PamlMatrixJSON {
    switch (name) {
        case 'dayhoff': {
            const { S, pi } = parsePAML(DAYHOFF_PAML);
            return pamlToJSON(S, pi);
        }
        case 'jtt': {
            const { S, pi } = parsePAML(JTT_PAML);
            return pamlToJSON(S, pi);
        }
        case 'wag': {
            const { S, pi } = parsePAML(WAG_PAML);
            return pamlToJSON(S, pi);
        }
        case 'mtrev': {
            const { S, pi } = parsePAML(MTREV_PAML);
            return pamlToJSON(S, pi);
        }
        case 'hivb': {
            return pamlToJSON(HIVB_S, UNIFORM_PI);
        }
    }
}

/**
 * Replace the equilibrium frequencies in `json` with empirical
 * frequencies derived from a dataset.  Rebuilds Q = S · diag(π_emp).
 * Use this for `+F` empirical-frequency variants (WAG+F, LG+F, JTT+F,
 * Dayhoff+F, mtREV+F, HIVb+F, HIVw+F).
 *
 * `empiricalFreqs` must be a 20-element vector summing to 1 (in PAML
 * amino-acid order `ARNDCQEGHILKMFPSTWYV`).
 */
export function applyEmpiricalFrequencies(json: PamlMatrixJSON, empiricalFreqs: number[]): PamlMatrixJSON {
    if (empiricalFreqs.length !== 20) {
        throw new Error(`applyEmpiricalFrequencies: expected 20 freqs, got ${empiricalFreqs.length}`);
    }
    const sum = empiricalFreqs.reduce((a, b) => a + b, 0);
    if (Math.abs(sum - 1) > 1e-6) {
        throw new Error(`applyEmpiricalFrequencies: freqs do not sum to 1 (got ${sum})`);
    }
    // Reconstruct S from the current json (off-diagonal Q / π_old gives S)
    // — but a cleaner path is to recompute via parsePAML on the source dat
    // file.  Since the JSON is already the post-Q form, we derive S as
    // S_ij = Q_ij / π_old[j] (symmetric by construction).
    const lower = json.alphabet;
    const piOld: number[] = Array.from({ length: 20 }, (_, i) => json.rootprob[lower[i]]);
    const S: number[][] = Array.from({ length: 20 }, () => new Array(20).fill(0));
    for (let i = 0; i < 20; i++) {
        for (let j = 0; j < 20; j++) {
            if (i === j) continue;
            S[i][j] = json.subrate[lower[i]][lower[j]] / piOld[j];
        }
    }
    return pamlToJSON(S, empiricalFreqs, {
        wildcard: json.wildcard,
        insrate: json.insrate, delrate: json.delrate,
        insextprob: json.insextprob, delextprob: json.delextprob,
    });
}
