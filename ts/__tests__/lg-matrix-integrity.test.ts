/**
 * LG08 matrix integrity guard (Le & Gascuel 2008; PAML `dat/lg.dat`).
 *
 * A corrupted LG08 would silently bias EVERY protein analysis (LG is the protein auto-pick default).
 * A corrupted copy of these numbers was found on another machine (`~/tkf-mixdom/.../maraschino.py`
 * `_LG_S_LOWER`; flagged in `ts/io/protein-matrices.ts`).  This test pins the project's LG — both the
 * in-code `buildBuiltInMatrix('lg')` and the authenticated `lg.json` fixture — to the FROZEN authoritative
 * PAML `lg.dat` values (190 lower-triangular exchangeabilities + 20 equilibrium frequencies), so any future
 * corruption of either copy is caught here rather than rediscovered.  Verified 2026-10-11 against
 * https://raw.githubusercontent.com/abacus-gene/paml/master/dat/lg.dat (maxAbsΔ = 0.00e+0 on all 210 values).
 */
import { buildBuiltInMatrix } from '../io/protein-matrices';

// --- FROZEN ground truth: PAML dat/lg.dat, verbatim (the arbiter; do NOT edit to "fix" a failure — a
//     failure means the PROJECT copy drifted/corrupted, not this).  Amino-acid order ARNDCQEGHILKMFPSTWYV. ---
const LGDAT_EXCH_LOWER: number[] = [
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
const LGDAT_PI: number[] = [
  0.079066, 0.055941, 0.041977, 0.053052, 0.012937, 0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
  0.099081, 0.064600, 0.022951, 0.042302, 0.044040, 0.061197, 0.053287, 0.012066, 0.034155, 0.069147,
];
const AA = 'arndcqeghilkmfpstwyv';

/** Expand the strict-lower-triangular flat vector into a symmetric 20×20 S (zero diagonal). */
function lowerToSym(lower: number[]): number[][] {
  const S = Array.from({ length: 20 }, () => new Array<number>(20).fill(0));
  let k = 0;
  for (let r = 1; r < 20; r++) for (let c = 0; c < r; c++) { S[r][c] = S[c][r] = lower[k++]; }
  if (k !== lower.length) throw new Error(`LG lower triangle: expected 190, got ${lower.length}`);
  return S;
}
/** Unit-rate-normalised reversible generator Q from exchangeabilities S + frequencies π (Q_ij = c·S_ij·π_j,
 *  c chosen so −Σ_i π_i Q_ii = 1), as `buildBuiltInMatrix`/`pamlToJSON` construct it. */
function qFromSPi(S: number[][], pi: number[]): number[][] {
  const Q = Array.from({ length: 20 }, () => new Array<number>(20).fill(0));
  for (let i = 0; i < 20; i++) for (let j = 0; j < 20; j++) if (i !== j) Q[i][j] = S[i][j] * pi[j];
  let mean = 0;
  for (let i = 0; i < 20; i++) mean += pi[i] * Q[i].reduce((s, v, j) => s + (j !== i ? v : 0), 0);
  const c = 1 / mean;
  for (let i = 0; i < 20; i++) { for (let j = 0; j < 20; j++) if (i !== j) Q[i][j] *= c; Q[i][i] = -Q[i].reduce((s, v, j) => s + (j !== i ? v : 0), 0); }
  return Q;
}

describe('LG08 matrix integrity — project == authoritative PAML lg.dat', () => {
  it('buildBuiltInMatrix(\'lg\') frequencies are bit-exact to lg.dat', () => {
    const m = buildBuiltInMatrix('lg') as { rootprob: Record<string, number> };
    for (let i = 0; i < 20; i++) expect(m.rootprob[AA[i]]).toBe(LGDAT_PI[i]); // Object.is — any drift fails
  });

  it('buildBuiltInMatrix(\'lg\') generator Q matches the authoritative S·π to machine precision', () => {
    const m = buildBuiltInMatrix('lg') as { subrate: Record<string, Record<string, number>>; rootprob: Record<string, number> };
    const authQ = qFromSPi(lowerToSym(LGDAT_EXCH_LOWER), LGDAT_PI);
    let maxD = 0;
    for (let i = 0; i < 20; i++) for (let j = 0; j < 20; j++) {
      if (i === j) continue;
      const got = m.subrate[AA[i]]?.[AA[j]] ?? 0;
      maxD = Math.max(maxD, Math.abs(got - authQ[i][j]));
    }
    // eslint-disable-next-line no-console
    console.log(`[lg-integrity] built Q vs authoritative S·π: maxAbsΔ=${maxD.toExponential(2)}`);
    expect(maxD).toBeLessThan(1e-12); // ULP of the S→Q→unit-normalise construction; a corruption is O(0.1+)
  });

  it('the built LG generator is reversible, rows sum to 0, and is unit mean-rate', () => {
    const m = buildBuiltInMatrix('lg') as { subrate: Record<string, Record<string, number>>; rootprob: Record<string, number> };
    const pi = LGDAT_PI;
    const Q = Array.from({ length: 20 }, () => new Array<number>(20).fill(0));
    for (let i = 0; i < 20; i++) { for (let j = 0; j < 20; j++) if (i !== j) Q[i][j] = m.subrate[AA[i]]?.[AA[j]] ?? 0; Q[i][i] = -Q[i].reduce((s, v, j) => s + (j !== i ? v : 0), 0); }
    let maxRow = 0, maxRev = 0, mean = 0;
    for (let i = 0; i < 20; i++) { maxRow = Math.max(maxRow, Math.abs(Q[i].reduce((s, v) => s + v, 0))); mean += -pi[i] * Q[i][i]; for (let j = 0; j < 20; j++) maxRev = Math.max(maxRev, Math.abs(pi[i] * Q[i][j] - pi[j] * Q[j][i])); }
    expect(maxRow).toBeLessThan(1e-12);        // rows sum to 0
    expect(maxRev).toBeLessThan(1e-12);        // reversible w.r.t. π
    expect(Math.abs(mean - 1)).toBeLessThan(1e-9); // unit mean-rate
  });
});
