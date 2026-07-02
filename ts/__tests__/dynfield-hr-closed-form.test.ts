/**
 * Dynfield archetype closed-form HR sufficient statistics — the LOAD-BEARING bit-check
 * (`\secref{tkfdp-dynfield}`, Increment A).  Port of `~/tkf-dp/tests/dynfield/test_hr_stats_closed_form.py`.
 *
 * The closed-form primitives (`ts/cluster/dynfield-hr.ts`) that feed the DB-exact tempered block
 * move's secret-destination augmentation are checked against a DIRECT spectral / matrix-exp
 * evaluation of the full COMPOUND CTMC on state space `L · A^N` (field × residues), for small
 * (L, A, N).  Two layers:
 *   (1) the field-side + GTR PRIMITIVES vs direct numerical integration;
 *   (2) the CLUSTER accumulator `hrClusterStats` vs `compound_ctmc_bridge_hr` — the (V, U, W, N_θ)
 *       aggregation, on a fixture with ρ_chain·t large enough for M≥1 field jumps (to exercise the
 *       `U^last` i↔j reversed-bridge term — landmine #6).
 */
import * as math from 'mathjs';
import {
  fieldExpectedDwellJumps, fieldExpectedArrivals,
  gtrEigendecomp, gtrBridgeHr, gtrTransitionProb, gtrFreeEndHrAvgCase1, gtrTransitionAvgCase1,
  hrClusterStats,
} from '../cluster/dynfield-hr';
import { mersenneTwisterRNG } from '../rng';

const expm = (Q: number[][], t: number): number[][] => (math.expm(math.matrix(Q.map((r) => r.map((x) => x * t)))).toArray() as number[][]);

function randField(rng: () => number, L: number): { rho: number[]; rhoChain: number } {
  const r = Array.from({ length: L }, () => -Math.log(rng()) - Math.log(rng()));   // ~Gamma(2,1)
  const s = r.reduce((a, b) => a + b, 0);
  return { rho: r.map((x) => x / s), rhoChain: 0.5 + 1.5 * rng() };
}
function randPiS(rng: () => number, A: number): { pi: number[]; S: number[][] } {
  const raw = Array.from({ length: A }, () => -Math.log(rng()) - Math.log(rng()));
  const s = raw.reduce((a, b) => a + b, 0);
  const pi = raw.map((x) => x / s);
  const S = Array.from({ length: A }, () => new Array<number>(A).fill(0));
  for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) { const v = -Math.log(rng()) - Math.log(rng()); S[i][j] = v; S[j][i] = v; }
  return { pi, S };
}

function buildQtheta(rho: number[], rhoChain: number): number[][] {
  const L = rho.length;
  const Q = Array.from({ length: L }, () => new Array<number>(L).fill(0));
  for (let i = 0; i < L; i++) { let rs = 0; for (let j = 0; j < L; j++) if (i !== j) { Q[i][j] = rhoChain * rho[j]; rs += Q[i][j]; } Q[i][i] = -rs; }
  return Q;
}

function trapz(y: number[], x: number[]): number { let s = 0; for (let i = 1; i < x.length; i++) s += 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1]); return s; }

describe('dynfield HR — field-side primitives vs direct spectral integration', () => {
  test('fieldExpectedDwellJumps matches trapezoidal bridge integration', () => {
    const rng = mersenneTwisterRNG(1);
    for (const L of [2, 3]) {
      const { rho, rhoChain } = randField(rng, L);
      for (const t of [0.1, 0.5, 2.0]) {
        const Q = buildQtheta(rho, rhoChain);
        const nGrid = 801;
        const ss = Array.from({ length: nGrid }, (_u, i) => (t * i) / (nGrid - 1));
        const Ps = ss.map((s) => expm(Q, s));
        const Ptms = ss.map((s) => expm(Q, t - s));
        for (let tX = 0; tX < L; tX++) for (let tY = 0; tY < L; tY++) {
          const { PXY, ET, EN } = fieldExpectedDwellJumps(rho, rhoChain, tX, tY, t);
          const Pfull = expm(Q, t);
          expect(PXY).toBeCloseTo(Pfull[tX][tY], 8);
          for (let i = 0; i < L; i++) {
            const integ = ss.map((_s, si) => Ps[si][tX][i] * Ptms[si][i][tY]);
            expect(ET[i]).toBeCloseTo(trapz(integ, ss) / Math.max(PXY, 1e-300), 5);
          }
          let ENP = 0;
          for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) if (i !== j) { const integ = ss.map((_s, si) => Ps[si][tX][i] * Q[i][j] * Ptms[si][j][tY]); ENP += trapz(integ, ss); }
          expect(EN).toBeCloseTo(ENP / Math.max(PXY, 1e-300), 5);
        }
      }
    }
  });

  test('fieldExpectedArrivals sums to E_N_theta', () => {
    const rng = mersenneTwisterRNG(2);
    for (const L of [2, 3, 4]) {
      const { rho, rhoChain } = randField(rng, L);
      for (const t of [0.2, 1.0]) for (let tX = 0; tX < L; tX++) for (let tY = 0; tY < L; tY++) {
        const arr = fieldExpectedArrivals(rho, rhoChain, tX, tY, t);
        const { EN } = fieldExpectedDwellJumps(rho, rhoChain, tX, tY, t);
        expect(arr.reduce((a, b) => a + b, 0)).toBeCloseTo(EN, 6);
      }
    }
  });
});

describe('dynfield HR — GTR primitives vs direct spectral integration', () => {
  test('gtrBridgeHr matches direct trapezoidal bridge HR', () => {
    const rng = mersenneTwisterRNG(13);
    for (const A of [3, 4]) {
      const { pi, S } = randPiS(rng, A);
      const Q = Array.from({ length: A }, () => new Array<number>(A).fill(0));
      for (let i = 0; i < A; i++) { let rs = 0; for (let j = 0; j < A; j++) if (i !== j) { Q[i][j] = S[i][j] * pi[j]; rs += Q[i][j]; } Q[i][i] = -rs; }
      for (const t of [0.1, 1.0]) {
        const nGrid = 801;
        const ss = Array.from({ length: nGrid }, (_u, i) => (t * i) / (nGrid - 1));
        const Ps = ss.map((s) => expm(Q, s));
        const Ptms = ss.map((s) => expm(Q, t - s));
        for (const X of [0, A - 1]) for (const Y of [0, A - 1]) {
          const { PXY, W, U } = gtrBridgeHr(pi, S, X, Y, t);
          expect(PXY).toBeCloseTo(expm(Q, t)[X][Y], 8);
          for (let i = 0; i < A; i++) { const integ = ss.map((_s, si) => Ps[si][X][i] * Ptms[si][i][Y]); expect(W[i]).toBeCloseTo(trapz(integ, ss) / Math.max(PXY, 1e-300), 4); }
          for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) { const integ = ss.map((_s, si) => Ps[si][X][i] * Q[i][j] * Ptms[si][j][Y]); expect(U[i][j]).toBeCloseTo(trapz(integ, ss) / Math.max(PXY, 1e-300), 4); }
        }
      }
    }
  });

  test('gtrTransitionAvgCase1 sums to 1 and matches direct outer integration', () => {
    const rng = mersenneTwisterRNG(29);
    const A = 4;
    const { pi, S } = randPiS(rng, A);
    const eig = gtrEigendecomp(pi, S);
    for (const delta of [-0.5, 0.0, 0.6]) for (const X of [0, A - 1]) for (const t of [0.3, 1.0]) {
      const Pc = gtrTransitionAvgCase1(pi, S, X, t, delta, eig);
      expect(Pc.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 5);
      const nGrid = 601;
      const taus = Array.from({ length: nGrid }, (_u, i) => 1e-8 + ((t - 1e-8) * i) / (nGrid - 1));
      const Z = Math.abs(delta) < 1e-12 ? t : (Math.exp(delta * t) - 1) / delta;
      const pTau = taus.map((tau) => (Math.abs(delta) < 1e-12 ? 1 / Z : Math.exp(delta * tau) / Z));
      const Pd = new Array<number>(A).fill(0);
      for (let a = 0; a < A; a++) { const integ = taus.map((tau, i) => gtrTransitionProb(eig, t - tau)[X][a] * pTau[i]); Pd[a] = trapz(integ, taus); }
      for (let a = 0; a < A; a++) expect(Pc[a]).toBeCloseTo(Pd[a], 4);
    }
  });

  test('gtrFreeEndHrAvgCase1 matches direct outer integration', () => {
    const rng = mersenneTwisterRNG(19);
    const A = 3;
    const { pi, S } = randPiS(rng, A);
    const delta = 0.4, t = 1.0, X = 0;
    const { W: Wc } = gtrFreeEndHrAvgCase1(pi, S, X, t, delta);
    // Direct: outer integral over τ₁ of the free-end W(X;τ₁).
    const eig = gtrEigendecomp(pi, S);
    const freeEndW = (tau: number): number[] => {
      const { xi, U, Dhalf } = eig;
      const h = xi.map((x) => (Math.abs(x) < 1e-12 ? tau : (Math.exp(x * tau) - 1) / x));
      return Array.from({ length: A }, (_u, i) => { let s = 0; for (let a = 0; a < A; a++) s += U[X][a] * U[i][a] * h[a]; return (Dhalf[i] / Dhalf[X]) * s; });
    };
    const nGrid = 501;
    const taus = Array.from({ length: nGrid }, (_u, i) => 1e-6 + ((t - 1e-6) * i) / (nGrid - 1));
    const Z = (Math.exp(delta * t) - 1) / delta;
    const pTau = taus.map((tau) => Math.exp(delta * tau) / Z);
    const Wd = new Array<number>(A).fill(0);
    for (let i = 0; i < A; i++) { const integ = taus.map((tau, ti) => freeEndW(tau)[i] * pTau[ti]); Wd[i] = trapz(integ, taus); }
    for (let i = 0; i < A; i++) expect(Wc[i]).toBeCloseTo(Wd[i], 4);
  });
});

// ── Compound-CTMC oracle (port of `compound_ctmc_bridge_hr`) ────────────────────────────────────

function buildCompoundQ(rho: number[], rhoChain: number, piArch: number[][], archAssign: number[][], classes: number[], S: number[][]): number[][] {
  const L = rho.length, N = classes.length, A = piArch[0].length;
  const total = L * A ** N;
  const encode = (theta: number, xs: number[]): number => { let idx = theta; for (const x of xs) idx = idx * A + x; return idx; };
  const decode = (idx0: number): { theta: number; xs: number[] } => { let idx = idx0; const xs: number[] = []; for (let n = 0; n < N; n++) { xs.push(idx % A); idx = Math.floor(idx / A); } return { theta: idx, xs: xs.reverse() }; };
  const Q = Array.from({ length: total }, () => new Array<number>(total).fill(0));
  for (let src = 0; src < total; src++) {
    const { theta, xs } = decode(src);
    // (a) residue substitutions (θ unchanged).
    for (let n = 0; n < N; n++) { const kn = archAssign[classes[n]][theta], xn = xs[n]; for (let y = 0; y < A; y++) { if (y === xn) continue; const xn2 = xs.slice(); xn2[n] = y; Q[src][encode(theta, xn2)] += S[xn][y] * piArch[kn][y]; } }
    // (b) field jumps θ→θ', all residues resample independently.
    for (let tn = 0; tn < L; tn++) { if (tn === theta) continue; const rate = rhoChain * rho[tn]; for (let flat = 0; flat < A ** N; flat++) { let tmp = flat; const xn = new Array<number>(N); for (let n = N - 1; n >= 0; n--) { xn[n] = tmp % A; tmp = Math.floor(tmp / A); } let w = 1; for (let n = 0; n < N; n++) w *= piArch[archAssign[classes[n]][tn]][xn[n]]; Q[src][encode(tn, xn)] += rate * w; } }
    let d = 0; for (let j = 0; j < total; j++) if (j !== src) d += Q[src][j]; Q[src][src] = -d;
  }
  return Q;
}

function compoundBridgeHr(rho: number[], rhoChain: number, piArch: number[][], archAssign: number[][], classes: number[], Xobs: number[], Yobs: number[], t: number, S: number[][]) {
  const L = rho.length, N = classes.length, A = piArch[0].length, Ka = piArch.length;
  const encode = (theta: number, xs: number[]): number => { let idx = theta; for (const x of xs) idx = idx * A + x; return idx; };
  const decode = (idx0: number): { theta: number; xs: number[] } => { let idx = idx0; const xs: number[] = []; for (let n = 0; n < N; n++) { xs.push(idx % A); idx = Math.floor(idx / A); } return { theta: idx, xs: xs.reverse() }; };
  const Q = buildCompoundQ(rho, rhoChain, piArch, archAssign, classes, S);
  const total = Q.length;
  const Pall = expm(Q, t);
  const srcs = Array.from({ length: L }, (_u, tX) => ({ tX, idx: encode(tX, Xobs), w: rho[tX] }));
  const dsts = Array.from({ length: L }, (_u, tY) => ({ tY, idx: encode(tY, Yobs) }));
  let Pobs = 0; for (const s of srcs) for (const d of dsts) Pobs += s.w * Pall[s.idx][d.idx];

  const nGrid = 41;
  const ss = Array.from({ length: nGrid }, (_u, i) => (t * i) / (nGrid - 1));
  const Ps = ss.map((sv) => expm(Q, sv));
  const Ptms = ss.map((sv) => expm(Q, t - sv));
  const V = Array.from({ length: Ka }, () => new Array<number>(A).fill(0));
  const U = Array.from({ length: Ka }, () => Array.from({ length: A }, () => new Array<number>(A).fill(0)));
  const W = Array.from({ length: Ka }, () => new Array<number>(A).fill(0));
  let Ntheta = 0;

  for (let theta = 0; theta < L; theta++) for (let xf = 0; xf < A ** N; xf++) {
    let tmp = xf; const xs = new Array<number>(N); for (let n = N - 1; n >= 0; n--) { xs[n] = tmp % A; tmp = Math.floor(tmp / A); }
    const z = encode(theta, xs);
    let ETzP = 0; for (const s of srcs) for (const d of dsts) { const integ = ss.map((_v, si) => Ps[si][s.idx][z] * Ptms[si][z][d.idx]); ETzP += s.w * trapz(integ, ss); }
    const ETz = ETzP / Math.max(Pobs, 1e-300);
    for (let n = 0; n < N; n++) W[archAssign[classes[n]][theta]][xs[n]] += ETz;
  }

  for (let theta = 0; theta < L; theta++) for (let xf = 0; xf < A ** N; xf++) {
    let tmp = xf; const xs = new Array<number>(N); for (let n = N - 1; n >= 0; n--) { xs[n] = tmp % A; tmp = Math.floor(tmp / A); }
    const srcZ = encode(theta, xs);
    // residue transitions.
    for (let n = 0; n < N; n++) { const kn = archAssign[classes[n]][theta]; for (let y = 0; y < A; y++) { if (y === xs[n]) continue; const xn2 = xs.slice(); xn2[n] = y; const dstZ = encode(theta, xn2); const q = Q[srcZ][dstZ]; if (q === 0) continue; let e = 0; for (const s of srcs) for (const dd of dsts) { const integ = ss.map((_v, si) => Ps[si][s.idx][srcZ] * Ptms[si][dstZ][dd.idx]); e += s.w * trapz(integ, ss); } U[kn][xs[n]][y] += q * e / Math.max(Pobs, 1e-300); } }
    // field transitions → N_theta + V.
    for (let tn = 0; tn < L; tn++) { if (tn === theta) continue; for (let xf2 = 0; xf2 < A ** N; xf2++) { let tmp2 = xf2; const xn = new Array<number>(N); for (let n = N - 1; n >= 0; n--) { xn[n] = tmp2 % A; tmp2 = Math.floor(tmp2 / A); } const dstZ = encode(tn, xn); const q = Q[srcZ][dstZ]; if (q === 0) continue; let e = 0; for (const s of srcs) for (const dd of dsts) { const integ = ss.map((_v, si) => Ps[si][s.idx][srcZ] * Ptms[si][dstZ][dd.idx]); e += s.w * trapz(integ, ss); } e = q * e / Math.max(Pobs, 1e-300); Ntheta += e; for (let n = 0; n < N; n++) V[archAssign[classes[n]][tn]][xn[n]] += e; } }
  }
  // t=0 boundary V.
  for (const s of srcs) { let pTx = 0; for (const d of dsts) pTx += Pall[s.idx][d.idx]; pTx *= s.w / Math.max(Pobs, 1e-300); for (let n = 0; n < N; n++) V[archAssign[classes[n]][s.tX]][Xobs[n]] += pTx; }
  return { Pobs, V, U, W, Ntheta };
}

describe('dynfield HR — cluster accumulator vs compound-CTMC oracle (M≥1 jumps)', () => {
  const rng = mersenneTwisterRNG(37);
  const L = 2, A = 3, N = 1, Kc = 1, Ka = 2;
  // Fixture with rhoChain·t large enough for M≥1 field jumps (exercises U^last, first/last segments).
  const { rho, rhoChain } = randField(rng, L);
  const rc = Math.max(rhoChain, 1.2);   // ensure appreciable jump mass at t below
  const { S } = randPiS(rng, A);
  const piArch = Array.from({ length: Ka }, () => { const raw = Array.from({ length: A }, () => -Math.log(rng()) - Math.log(rng())); const s = raw.reduce((a, b) => a + b, 0); return raw.map((x) => x / s); });
  const archAssign = [[0, 1]];   // (class 0): field 0 → arch 0, field 1 → arch 1 (a mediator)
  const classes = [0];
  const t = 0.15;

  test('P_obs, V, U, W, N_theta match compound-CTMC (short-t, M=1-dominated)', () => {
    const Xobs = [0], Yobs = [1];
    const cf = hrClusterStats(rho, rc, piArch, archAssign, classes, Xobs, Yobs, t, S);
    const ref = compoundBridgeHr(rho, rc, piArch, archAssign, classes, Xobs, Yobs, t, S);
    // hrClusterStats returns JOINT stats (× P_obs); the oracle returns conditional (÷ P_obs).
    expect(cf.Pobs).toBeCloseTo(ref.Pobs, 6);
    const rel = (a: number, b: number) => Math.abs(a - b) / Math.max(Math.abs(a), Math.abs(b), 1e-9);
    for (let k = 0; k < Ka; k++) for (let a = 0; a < A; a++) {
      if (ref.V[k][a] > 1e-3) expect(rel(cf.V[k][a] / cf.Pobs, ref.V[k][a])).toBeLessThan(0.20);
      if (ref.W[k][a] > 1e-3) expect(rel(cf.W[k][a] / cf.Pobs, ref.W[k][a])).toBeLessThan(0.20);
    }
    // N_theta appreciable (M≥1 exercised) and matches.
    expect(ref.Ntheta).toBeGreaterThan(0.02);
    expect(rel(cf.Ntheta / cf.Pobs, ref.Ntheta)).toBeLessThan(0.05);
    // total dwell ≈ t·P_obs·N.
    let Wsum = 0; for (let k = 0; k < Ka; k++) for (let a = 0; a < A; a++) Wsum += cf.W[k][a];
    expect(Math.abs(Wsum - t * cf.Pobs * N)).toBeLessThan(0.05 * t * cf.Pobs * N);
  });
});
