// Shared scaling-and-squaring Padé-13 matrix exponential (Higham 2005, Algorithm 10.20), authored ONCE
// and transcribed byte-for-byte into the Rust engine (rust/src/numerics/matexp_pade.rs `expm_pade13`).  It replaces
// mathjs `math.expm` for the MASCO structured-coalescent density (ts/phylogeo/mascot.ts): mathjs's expm and
// any Rust/nalgebra expm are DIFFERENT algorithms (different Padé-order selection / inverse / squaring), so
// they agree only to ~1e-15 — which fails the Rust-port Phase-1 exact-0.00e+0 mandate.  A single shared
// implementation with an identical f64 operation ORDER is bit-identical across TS ⇄ Rust ⇄ wasm by
// construction (pure +,−,*,/ + a hand-rolled LU solve; NO transcendentals inside the expm ⇒ no libm/detmath
// seam needed).  Ian-approved re-baseline (2026-09-28): "re-baseline TS to the analogous rust version of expm".
//
// BIT-IDENTITY INVARIANTS (must match the Rust port exactly):
//  - 1-norm = max ABSOLUTE COLUMN sum (not row); inner accumulation i ascending.
//  - scaling exponent s via a DOUBLING loop (pow = 2^s exact; no ceil(log2)).
//  - fixed Padé-13 (no adaptive [3,5,7,9,13] order selection).
//  - LU partial pivoting: FIRST (lowest-index) row wins on |pivot| ties (strict `>`).
//  - matmul C[i][j] = Σ_k A[i][k]·B[k][j], k ascending; forward/back-subst j ascending.

const THETA13 = 5.371920351148152;
// Padé-13 coefficients b0..b13.
const B = [
  64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0,
  129060195264000.0, 10559470521600.0, 670442572800.0, 33522128640.0,
  1323241920.0, 40840800.0, 960960.0, 16380.0, 182.0, 1.0,
];

export function transposeDense(m: number[][]): number[][] {
  const n = m.length;
  const out: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[i][j] = m[j][i];
  return out;
}

export function scaleMat(m: number[][], s: number): number[][] {
  const n = m.length;
  const out: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[i][j] = m[i][j] * s;
  return out;
}

export function matVec(m: number[][], v: number[]): number[] {
  const n = m.length;
  const out = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) { let acc = 0; for (let j = 0; j < n; j++) acc += m[i][j] * v[j]; out[i] = acc; }
  return out;
}

function matMul(a: number[][], b: number[][]): number[][] {
  const n = a.length;
  const out: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { let acc = 0; for (let k = 0; k < n; k++) acc += a[i][k] * b[k][j]; out[i][j] = acc; }
  return out;
}

function identity(n: number): number[][] {
  const out: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) out[i][i] = 1.0;
  return out;
}

// linear-combination Σ coeff[t]·mats[t] into a fresh matrix (term order = array order).
function lincomb(terms: [number, number[][]][], n: number): number[][] {
  const out: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (const [c, m] of terms) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[i][j] += c * m[i][j];
  return out;
}

/** Solve Qm·X = P (both n×n) for X, via Gaussian elimination with partial pivoting.  Destroys copies. */
function luSolve(qm: number[][], p: number[][]): number[][] {
  const n = qm.length;
  const a = qm.map(r => r.slice()); // LU work matrix
  const perm = Array.from({ length: n }, (_, i) => i);
  for (let k = 0; k < n; k++) {
    let best = k, bestval = Math.abs(a[k][k]);
    for (let r = k + 1; r < n; r++) { const v = Math.abs(a[r][k]); if (v > bestval) { bestval = v; best = r; } } // strict > ⇒ FIRST max
    if (best !== k) { const tr = a[best]; a[best] = a[k]; a[k] = tr; const tp = perm[best]; perm[best] = perm[k]; perm[k] = tp; }
    for (let r = k + 1; r < n; r++) {
      const factor = a[r][k] / a[k][k]; a[r][k] = factor;
      for (let c = k + 1; c < n; c++) a[r][c] -= factor * a[k][c];
    }
  }
  // Solve for each RHS column of P (apply the same row permutation).
  const x: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let col = 0; col < n; col++) {
    const b = new Array<number>(n);
    for (let i = 0; i < n; i++) b[i] = p[perm[i]][col];
    for (let i = 0; i < n; i++) { let s = b[i]; for (let j = 0; j < i; j++) s -= a[i][j] * b[j]; b[i] = s; } // forward (unit-lower L)
    for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let j = i + 1; j < n; j++) s -= a[i][j] * b[j]; b[i] = s / a[i][i]; } // back
    for (let i = 0; i < n; i++) x[i][col] = b[i];
  }
  return x;
}

/** exp(M) for an n×n dense matrix via scaling-and-squaring Padé-13. */
export function expmPade13(m: number[][]): number[][] {
  const n = m.length;
  if (n === 0) return [];
  // NB: no n===1 `Math.exp` fast path.  A raw libm exp would be a cross-tier bit-identity SEAM (V8's libm
  // vs Rust f64::exp need not agree to the ULP), violating the "expm interior is pure +,−,*,/" invariant.
  // The general Padé path handles 1×1 fine and is bit-identical across tiers by construction — and for the
  // MASCO K=1 case (a=0) it returns EXACTLY [[1.0]] (b0/b0), so the anchor is unaffected.
  // 1-norm = max absolute COLUMN sum.
  let norm1 = 0;
  for (let j = 0; j < n; j++) { let cs = 0; for (let i = 0; i < n; i++) cs += Math.abs(m[i][j]); if (cs > norm1) norm1 = cs; }
  // scaling exponent via doubling (pow = 2^s exact).
  let s = 0, pow = 1.0;
  if (norm1 > THETA13) { while (pow * THETA13 < norm1) { pow *= 2.0; s += 1; } }
  const a = pow === 1.0 ? m.map(r => r.slice()) : scaleMat(m, 1.0 / pow);
  const a2 = matMul(a, a), a4 = matMul(a2, a2), a6 = matMul(a2, a4), id = identity(n);
  // inner = A6·(b13·A6 + b11·A4 + b9·A2) + b7·A6 + b5·A4 + b3·A2 + b1·I
  const innerHi = lincomb([[B[13], a6], [B[11], a4], [B[9], a2]], n);
  const inner = lincomb([[1, matMul(a6, innerHi)], [B[7], a6], [B[5], a4], [B[3], a2], [B[1], id]], n);
  const u = matMul(a, inner);
  // V = A6·(b12·A6 + b10·A4 + b8·A2) + b6·A6 + b4·A4 + b2·A2 + b0·I
  const vHi = lincomb([[B[12], a6], [B[10], a4], [B[8], a2]], n);
  const v = lincomb([[1, matMul(a6, vHi)], [B[6], a6], [B[4], a4], [B[2], a2], [B[0], id]], n);
  const pMat = lincomb([[1, v], [1, u]], n);   // V + U
  const qMat = lincomb([[1, v], [-1, u]], n);  // V − U
  let x = luSolve(qMat, pMat);
  for (let i = 0; i < s; i++) x = matMul(x, x);
  return x;
}
