/**
 * Dynfield archetype Holmes-Rubin closed-form sufficient statistics (`\secref{tkfdp-dynfield}`,
 * Increment A — the secret-destination-augmentation E-step behind the DB-exact tempered block move).
 *
 * Direct TS port of `~/tkf-dp/src/tkfdp/coupling/dynfield/hr.py` (verified against a direct
 * spectral / Gillespie evaluation of the full compound CTMC in
 * `~/tkf-dp/tests/dynfield/test_hr_stats_closed_form.py`).  For each observed cherry (θ_X ~ ρ at the
 * root, residues (X_n) at one leaf, (Y_n) at the other, branch length t) it returns the per-archetype
 * expected sufficient statistics:
 *
 *   V[k,a]     : expected # residue-segment STARTS in archetype k, residue a.
 *   U[k,i,j]   : expected # i→j residue substitutions in archetype k.
 *   W[k,a]     : expected dwell time in archetype k, residue a.
 *   N_theta    : expected total # field jumps (drives the ρ_chain conjugate-Gamma).
 *
 * The state-ENTRY counts `N^(k)_a = V'[k,a] = V[k,a] + Σ_i U[k,i,a]` are the multinomial vote in the
 * secret-destination augmentation (`~/tkf-dp` appendix §base-measure-conj): every proposal casts one
 * categorical vote ⇒ `π^(k) ~ Dir(α_prior·π̄ + N^(k))` is the EXACT conjugate full conditional (the
 * dynfield π^(k) is a PURE stationary — no root dual-role ⇒ NO uniformization dwell-penalty term).
 *
 * The residue at each field jump is resampled from `piArch` of the new archetype; marginalising the
 * intermediate residues collapses by stationarity `Σ_x' π^k(x') P^k(x'→Y; τ) = π^k(Y)`.  Landmine #6
 * (`U^last`): the LAST segment is a time-reversed bridge — `U^last_ij = π^k[i]·S[i,j]·W_j`, an i↔j
 * swap, NOT `Q·W` (reversibility-forced).
 */
import { Real , Util } from '../mathutil';

// ── Field-side (F81-on-DP) closed forms ────────────────────────────────────────────────────────

/** Bridged HR for the field chain given endpoints (θ_X, θ_Y) and branch length t.
 *  Returns `[P_XY, E_T (L,), E_N_theta]`.  Mirrors `hr.py:field_expected_dwell_jumps`. */
export function fieldExpectedDwellJumps(rho: Real[], rhoChain: Real, thetaX: number, thetaY: number, t: Real): { PXY: Real; ET: Real[]; EN: Real } {
  const L = rho.length;
  const gT = Util.exp(-rhoChain * t);
  const deltaXY = thetaX === thetaY ? 1 : 0;
  const PXY = gT * deltaXY + (1 - gT) * rho[thetaY];
  const I1 = rhoChain > 0 ? (1 - gT) / rhoChain : t;
  const ET = new Array<Real>(L).fill(0);
  for (let i = 0; i < L; i++) {
    const diY = (i === thetaY ? 1 : 0) - rho[thetaY];
    const dXi = (thetaX === i ? 1 : 0) - rho[i];
    const num = rho[i] * rho[thetaY] * t + (rho[i] * diY + rho[thetaY] * dXi) * I1 + dXi * diY * t * gT;
    ET[i] = num / Math.max(PXY, 1e-300);
  }
  const a = thetaX, b = thetaY;
  let sigma = 0; for (const r of rho) sigma += r * r;
  const rhoA = rho[a], rhoB = rho[b];
  const Sum1 = rhoChain * t * rhoB * (1 - sigma);
  const Sum23 = rhoChain * I1 * rhoB * (2 * sigma - rhoA - rhoB);
  const Sum4 = -rhoChain * gT * t * (deltaXY * rhoA - rhoA * rhoB - rhoB * rhoB + rhoB * sigma);
  const EN = (Sum1 + Sum23 + Sum4) / Math.max(PXY, 1e-300);
  return { PXY, ET, EN };
}

/** Bridge-conditional E[# arrivals at each field state θ_int | (θ_X, θ_Y), t] (L,).
 *  Mirrors `hr.py:field_expected_arrivals`. */
export function fieldExpectedArrivals(rho: Real[], rhoChain: Real, thetaX: number, thetaY: number, t: Real): Real[] {
  const L = rho.length;
  const gT = Util.exp(-rhoChain * t);
  const I1 = rhoChain > 0 ? (1 - gT) / rhoChain : t;
  const deltaXY = thetaX === thetaY ? 1 : 0;
  const PXY = gT * deltaXY + (1 - gT) * rho[thetaY];
  const rhoB = rho[thetaY];
  const out = new Array<Real>(L).fill(0);
  for (let i = 0; i < L; i++) {
    const rhoI = rho[i];
    const dai = (thetaX === i ? 1 : 0) - rhoI;
    const dib = (i === thetaY ? 1 : 0) - rhoB;
    const integrand = (1 - rhoI) * rhoB * t + (1 - rhoI) * dib * I1 - dai * rhoB * I1 - dai * dib * t * gT;
    out[i] = rhoChain * rhoI * integrand / Math.max(PXY, 1e-300);
  }
  return out;
}

// ── GTR (per-archetype residue chain) eigendecomp + HR primitives ──────────────────────────────

export interface GtrEig { xi: Real[]; U: Real[][]; Dhalf: Real[]; }

/** Spectral decomposition of `Q^k[i][j] = S[i][j]·π^k[j]` (i≠j), symmetrised.  Mirrors
 *  `hr.py:gtr_eigendecomp` — real symmetric eigendecomposition of `D^½ Q D^-½`. */
export function gtrEigendecomp(piK: Real[], S: Real[][]): GtrEig {
  const A = piK.length;
  const Q: Real[][] = Array.from({ length: A }, () => new Array<Real>(A).fill(0));
  for (let i = 0; i < A; i++) { let rs = 0; for (let j = 0; j < A; j++) if (i !== j) { Q[i][j] = S[i][j] * piK[j]; rs += Q[i][j]; } Q[i][i] = -rs; }
  const Dhalf = piK.map((p) => Math.sqrt(Math.max(p, 1e-300)));
  const Qsym: Real[][] = Array.from({ length: A }, (_u, i) => Array.from({ length: A }, (_v, j) => Dhalf[i] * Q[i][j] / Dhalf[j]));
  for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) { const m = 0.5 * (Qsym[i][j] + Qsym[j][i]); Qsym[i][j] = m; Qsym[j][i] = m; }
  const { values, vectors } = jacobiEigSym(Qsym);
  return { xi: values, U: vectors, Dhalf };
}

/** `P[i][j](t) = expm(Q^k t)[i][j]` from the eigendecomp.  Mirrors `hr.py:gtr_transition_prob`. */
export function gtrTransitionProb(eig: GtrEig, t: Real): Real[][] {
  const { xi, U, Dhalf } = eig;
  const A = xi.length;
  const ex = xi.map((x) => Util.exp(x * t));
  const P: Real[][] = Array.from({ length: A }, () => new Array<Real>(A).fill(0));
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) { let s = 0; for (let al = 0; al < A; al++) s += U[i][al] * U[j][al] * ex[al]; P[i][j] = (Dhalf[j] / Dhalf[i]) * s; }
  return P;
}

/** Standard GTR bridged HR: `[P_XY, W (A,), U (A×A)]` on a branch of length t with observed
 *  endpoints (X, Y).  Mirrors `hr.py:gtr_bridge_hr`. */
export function gtrBridgeHr(piK: Real[], S: Real[][], X: number, Y: number, t: Real, eig?: GtrEig): { PXY: Real; W: Real[]; U: Real[][] } {
  const e = eig ?? gtrEigendecomp(piK, S);
  const { xi, U: Uv, Dhalf } = e;
  const A = piK.length;
  const P = gtrTransitionProb(e, t);
  const PXY = P[X][Y];
  const exT = xi.map((x) => Util.exp(x * t));
  const J: Real[][] = Array.from({ length: A }, () => new Array<Real>(A).fill(0));
  for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) { const d = xi[a] - xi[b]; J[a][b] = Math.abs(d) < 1e-12 ? t * exT[a] : (exT[a] - exT[b]) / d; }
  const factorYX = Dhalf[Y] / Dhalf[X];
  const W = new Array<Real>(A).fill(0);
  for (let i = 0; i < A; i++) { let s = 0; for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) s += Uv[X][a] * Uv[i][a] * Uv[i][b] * Uv[Y][b] * J[a][b]; W[i] = factorYX * s / Math.max(PXY, 1e-300); }
  const Uij: Real[][] = Array.from({ length: A }, () => new Array<Real>(A).fill(0));
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) {
    if (i === j) continue;
    let s = 0; for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) s += Uv[X][a] * Uv[i][a] * Uv[j][b] * Uv[Y][b] * J[a][b];
    Uij[i][j] = S[i][j] * Dhalf[i] * Dhalf[j] * factorYX * s / Math.max(PXY, 1e-300);
  }
  return { PXY, W, U: Uij };
}

/** Free-end HR from `X` over duration `tau` averaged over the case-1 truncated-exp τ₁ density on
 *  [0,t] with rate `delta`.  Returns `{ W, U }`.  Mirrors `hr.py:gtr_free_end_hr_avg_case1`. */
export function gtrFreeEndHrAvgCase1(piK: Real[], S: Real[][], X: number, t: Real, delta: Real, eig?: GtrEig): { W: Real[]; U: Real[][] } {
  const e = eig ?? gtrEigendecomp(piK, S);
  const { xi, U: Uv, Dhalf } = e;
  const A = piK.length;
  const Z = Math.abs(delta) < 1e-12 ? t : (Util.exp(delta * t) - 1) / delta;
  const Eh = new Array<Real>(A).fill(0);
  for (let a = 0; a < A; a++) {
    const xa = xi[a];
    if (Math.abs(xa) < 1e-12) {
      Eh[a] = Math.abs(delta) < 1e-12 ? t / 2 : (t * Util.exp(delta * t) / (Util.exp(delta * t) - 1) - 1 / delta);
    } else {
      const xpd = xa + delta;
      if (Math.abs(xpd) < 1e-12) Eh[a] = (t + (Util.exp(-xa * t) - 1) / xa) / (Z * xa);
      else Eh[a] = ((Util.exp(xpd * t) - 1) / xpd - Z) / (Z * xa);
    }
  }
  const factor = 1 / Dhalf[X];
  const W = new Array<Real>(A).fill(0);
  for (let i = 0; i < A; i++) { let s = 0; for (let a = 0; a < A; a++) s += Uv[X][a] * Uv[i][a] * Eh[a]; W[i] = factor * Dhalf[i] * s; }
  const U: Real[][] = Array.from({ length: A }, () => new Array<Real>(A).fill(0));
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) U[i][j] = S[i][j] * piK[j] * W[i];
  return { W, U };
}

/** Target-state distribution `E[P^k(X→a; τ)]` averaged over the case-1 truncated-exp density
 *  (τ' = t−τ₁).  Returns `P_avg (A,)`, `Σ_a = 1`.  Mirrors `hr.py:gtr_transition_avg_case1`. */
export function gtrTransitionAvgCase1(piK: Real[], S: Real[][], X: number, t: Real, delta: Real, eig?: GtrEig): Real[] {
  const e = eig ?? gtrEigendecomp(piK, S);
  const { xi, U: Uv, Dhalf } = e;
  const A = piK.length;
  const Z1 = Math.abs(delta) < 1e-12 ? t : (Util.exp(delta * t) - 1) / delta;
  const pref = Util.exp(delta * t) / Math.max(Z1, 1e-300);
  const Eexp = new Array<Real>(A).fill(0);
  for (let al = 0; al < A; al++) { const d = xi[al] - delta; Eexp[al] = Math.abs(d) < 1e-12 ? pref * t : pref * (Util.exp(d * t) - 1) / d; }
  const Pavg = new Array<Real>(A).fill(0);
  for (let a = 0; a < A; a++) { let s = 0; for (let al = 0; al < A; al++) s += Uv[X][al] * Uv[a][al] * Eexp[al]; Pavg[a] = (Dhalf[a] / Dhalf[X]) * s; }
  return Pavg;
}

// ── Cluster-level accumulator (composes the primitives per cherry) ─────────────────────────────

export interface ClusterHrStats {
  Pobs: Real;
  V: Real[][];        // (K_a, A)
  U: Real[][][];      // (K_a, A, A)
  W: Real[][];        // (K_a, A)
  Ntheta: Real;
}

/**
 * Cluster-level Holmes-Rubin sufficient statistics for the archetype dynfield model on ONE cherry
 * (root field θ_X ~ ρ, residues X_obs at one leaf, Y_obs at the other, single branch length t).
 * Composes the case-decomposition primitives.  Direct port of `hr.py:hr_cluster_stats`.
 *
 * `classes[n]` is column n's site-class; `archAssign[c][θ]` maps (class, field) → archetype index;
 * `piArch[k]` are the K_a archetype simplices.  Returned V/U/W/N_theta are JOINT (× P_obs); the
 * augmented block draw normalises by the pooled P_obs.
 */
export function hrClusterStats(
  rho: Real[], rhoChain: Real, piArch: Real[][], archAssign: number[][], classes: number[],
  Xobs: number[], Yobs: number[], t: Real, S: Real[][],
): ClusterHrStats {
  const L = rho.length;
  const Ka = piArch.length, A = piArch[0].length, N = classes.length;
  const eigs = piArch.map((pk) => gtrEigendecomp(pk, S));
  const betaT = rho.map((r) => Util.exp(-rhoChain * (1 - r) * t));
  const gT = Util.exp(-rhoChain * t);

  const V = zeros2(Ka, A), W = zeros2(Ka, A);
  const U: Real[][][] = Array.from({ length: Ka }, () => zeros2(A, A));
  let Ntheta = 0, Pobs = 0;

  const Pfield: Real[][] = Array.from({ length: L }, (_u, i) => Array.from({ length: L }, (_v, j) => gT * (i === j ? 1 : 0) + (1 - gT) * rho[j]));

  for (let thetaX = 0; thetaX < L; thetaX++) {
    for (let thetaY = 0; thetaY < L; thetaY++) {
      const PXY = Pfield[thetaX][thetaY];
      const Pno = thetaX === thetaY ? betaT[thetaX] : 0;
      const Pjump = Math.max(0, PXY - Pno);

      // M=0 (no field jump) contribution (θ_X = θ_Y only).
      if (thetaX === thetaY && Pno > 0) {
        let Lres0 = 1;
        const perSite: { k: number; W: Real[]; U: Real[][] }[] = [];
        for (let n = 0; n < N; n++) {
          const kn = archAssign[classes[n]][thetaX];
          const { PXY: Pres, W: Wi, U: Uij } = gtrBridgeHr(piArch[kn], S, Xobs[n], Yobs[n], t, eigs[kn]);
          Lres0 *= Math.max(Pres, 1e-300);
          perSite.push({ k: kn, W: Wi, U: Uij });
        }
        const w0 = rho[thetaX] * Pno * Lres0;
        Pobs += w0;
        for (let n = 0; n < N; n++) {
          const { k, W: Wi, U: Uij } = perSite[n];
          V[k][Xobs[n]] += w0;
          for (let a = 0; a < A; a++) W[k][a] += w0 * Wi[a];
          for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) U[k][i][j] += w0 * Uij[i][j];
        }
      }

      if (Pjump <= 0) continue;

      // M≥1 contribution.
      let LresJ = 1;
      for (let n = 0; n < N; n++) { const kY = archAssign[classes[n]][thetaY]; LresJ *= piArch[kY][Yobs[n]]; }
      const wJ = rho[thetaX] * Pjump * LresJ;
      Pobs += wJ;

      const { ET: ETall, EN: ENall } = fieldExpectedDwellJumps(rho, rhoChain, thetaX, thetaY, t);
      const ETprod = ETall.map((v) => v * PXY);
      if (thetaX === thetaY) ETprod[thetaX] -= Pno * t;
      const ETjump = ETprod.map((v) => v / Math.max(Pjump, 1e-300));
      const ENjump = (ENall * PXY) / Math.max(Pjump, 1e-300);
      const arrAll = fieldExpectedArrivals(rho, rhoChain, thetaX, thetaY, t);
      const arrJump = arrAll.map((v) => v * PXY / Math.max(Pjump, 1e-300));
      Ntheta += wJ * ENjump;

      let deltaFirst = -((rhoChain * (1 - rho[thetaX])) - (rhoChain * (1 - rho[thetaY])));
      const deltaLast = -deltaFirst;
      let Etau1: Real;
      if (Math.abs(deltaFirst) < 1e-12) Etau1 = t / 2;
      else { const ex = Util.exp(deltaFirst * t); Etau1 = t * ex / (ex - 1) - 1 / deltaFirst; }
      const EtauMtoT = t - Etau1;

      for (let n = 0; n < N; n++) {
        const kX = archAssign[classes[n]][thetaX];
        V[kX][Xobs[n]] += wJ;
        const piKx = piArch[kX];
        const kY = archAssign[classes[n]][thetaY];
        const piKY = piArch[kY];

        const { W: Wfirst, U: Ufirst } = gtrFreeEndHrAvgCase1(piKx, S, Xobs[n], t, deltaFirst, eigs[kX]);
        for (let a = 0; a < A; a++) W[kX][a] += wJ * Wfirst[a];
        for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) U[kX][i][j] += wJ * Ufirst[i][j];

        const { W: Wlast } = gtrFreeEndHrAvgCase1(piKY, S, Yobs[n], t, deltaLast, eigs[kY]);
        for (let a = 0; a < A; a++) W[kY][a] += wJ * Wlast[a];
        // U^last: reversibility-forced i↔j swap — U^last_ij = π^kY[i]·S[i,j]·W_j (NOT Q·W).
        for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) U[kY][i][j] += wJ * piKY[i] * S[i][j] * Wlast[j];

        for (let thetaInt = 0; thetaInt < L; thetaInt++) {
          const k = archAssign[classes[n]][thetaInt];
          const piK = piArch[k];
          const firstTime = thetaInt === thetaX ? Etau1 : 0;
          const lastTime = thetaInt === thetaY ? EtauMtoT : 0;
          const middleTime = ETjump[thetaInt] - firstTime - lastTime;
          if (middleTime <= 0) continue;
          for (let a = 0; a < A; a++) W[k][a] += wJ * middleTime * piK[a];
          for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) U[k][i][j] += wJ * middleTime * S[i][j] * piK[i] * piK[j];
        }

        // V for post-jump segment starts: (a) last jump (dest θ_Y, reversibility-biased), (b) non-last.
        const deltaLastV = (rhoChain * (1 - rho[thetaY])) - (rhoChain * (1 - rho[thetaX]));
        const Pavg = gtrTransitionAvgCase1(piKY, S, Yobs[n], t, deltaLastV, eigs[kY]);
        for (let a = 0; a < A; a++) V[kY][a] += wJ * Pavg[a];
        for (let thetaInt = 0; thetaInt < L; thetaInt++) {
          const k = archAssign[classes[n]][thetaInt];
          const piK = piArch[k];
          const Enl = arrJump[thetaInt] - (thetaInt === thetaY ? 1 : 0);
          if (Enl <= 0) continue;
          for (let a = 0; a < A; a++) V[k][a] += wJ * Enl * piK[a];
        }
      }
      void deltaFirst;
    }
  }
  return { Pobs, V, U, W, Ntheta };
}

/** State-ENTRY counts `N^(k)_a = V[k][a] + Σ_i U[k][i][a]` (`V'` of `update_pi_archetype_gtr`) —
 *  the multinomial vote of the secret-destination augmentation.  Input V/U are the JOINT stats;
 *  the caller normalises by the pooled P_obs. */
export function stateEntryCounts(stats: ClusterHrStats): Real[][] {
  const Ka = stats.V.length, A = stats.V[0].length;
  const N: Real[][] = zeros2(Ka, A);
  for (let k = 0; k < Ka; k++) for (let a = 0; a < A; a++) {
    let colIn = 0; for (let i = 0; i < A; i++) colIn += stats.U[k][i][a];
    N[k][a] = stats.V[k][a] + colIn;
  }
  return N;
}

// ── helpers ────────────────────────────────────────────────────────────────────────────────────

function zeros2(m: number, n: number): Real[][] { return Array.from({ length: m }, () => new Array<Real>(n).fill(0)); }

/** Jacobi eigenvalue algorithm for a small real SYMMETRIC matrix (returns ascending-order-free
 *  eigenvalues + orthonormal column eigenvectors `U[i][k]`).  Adequate for the small A (≤ ~20)
 *  archetype dimension; a self-contained replacement for numpy's `eigh` (no mathjs dependency,
 *  deterministic). */
export function jacobiEigSym(Ain: Real[][]): { values: Real[]; vectors: Real[][] } {
  const n = Ain.length;
  const a: Real[][] = Ain.map((r) => r.slice());
  const V: Real[][] = Array.from({ length: n }, (_u, i) => Array.from({ length: n }, (_v, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-300) continue;
      const app = a[p][p], aqq = a[q][q], apq = a[p][q];
      const phi = 0.5 * Util.atan2(2 * apq, aqq - app);
      const c = Util.cos(phi), s = Util.sin(phi);
      for (let k = 0; k < n; k++) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = V[k][p], vkq = V[k][q];
        V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
      }
    }
  }
  const values = new Array<Real>(n); for (let i = 0; i < n; i++) values[i] = a[i][i];
  return { values, vectors: V };
}
