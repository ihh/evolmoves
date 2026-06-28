/**
 * ISOLATED detailed-balance test for the DP-6b tempered-transition bookkeeping
 * (annealedRepairBookkeeping's up-pass / apex-fresh-draw / down-pass), stripped of ALL
 * TKF-DP machinery (no alignment, no Felsenstein, no column switch).
 *
 * Target on a tiny discrete state x∈{0..S-1}:  p0(x) ∝ prior(x)·exp(coupling(x))   (foot, T=1).
 * Ladder:  f_β(x) ∝ prior(x)·exp(β·coupling(x)),  β_0=1 (foot) … β_n=0 (apex; f_0=prior).
 * Per-rung kernel T_β: a Metropolis step (propose uniform x', accept wrt f_β) — reversible wrt
 * f_β AND state-carrying (so the apex "discard up-terminal + fresh prior draw" is exercised,
 * exactly as the real column-switch apex discards x_n and draws fresh).
 *
 * The move mirrors annealedRepairBookkeeping: up-pass heat foot→0 (read-then-kernel), apex
 * FRESH prior draw (discarding the up-terminal), down-pass cool 0→foot, accept on logR.  Because
 * prior cancels (apex-draw proposal ratio vs target-prior ratio), the net accept is logR for
 * n>0.  This is the exact bookkeeping under test.  Run a long chain (move is ergodic via the
 * apex prior draw) and compare empirical vs exact p0 → TV.  DB-correct ⇒ TV→0 ∝ 1/√N.
 *
 * Variants (env VARIANT): down-pass order×β and whether the separate `correction` is added.
 *   up-A   = read-then-kernel, kernel at β_k                (the shipped up-pass)
 *   downKR = kernel-then-read, kernel at β_{n-k+1}          (original shipped down)
 *   downRK = read-then-kernel, kernel at β_{n-k}            ("fix 2" down)
 *   downKRnum = kernel-then-read, kernel at β_{n-k}         (Neal: kernel at the hotter, read after)
 *   +dbl   = ALSO add correction=(coupling(x')-coupling(x)) (the double-count)
 *
 * Usage: VARIANT=downKR N=2 ITERS=4000000 npx tsx ts/experiments/diag-tempered-transition-db.ts
 */
import { seededRNG } from '../rng';

const S = 4;
const prior = [1.0, 2.0, 1.0, 3.0];
const coupling = [0.0, 1.5, -0.5, 2.0];
const Zprior = prior.reduce((a, b) => a + b, 0);
const fbetaUn = (x: number, b: number) => prior[x] * Math.exp(b * coupling[x]);
function exactP0(): number[] {
  const w = Array.from({ length: S }, (_, x) => fbetaUn(x, 1));
  const z = w.reduce((a, b) => a + b, 0);
  return w.map((v) => v / z);
}
function betaLadder(n: number): number[] {
  if (n <= 0) return [1];
  return Array.from({ length: n + 1 }, (_, i) => 1 - i / n);   // β_0=1 (foot) … β_n=0 (apex)
}
function drawPrior(rng: () => number): number {
  let u = rng() * Zprior;
  for (let x = 0; x < S; x++) { u -= prior[x]; if (u <= 0) return x; }
  return S - 1;
}
/** One Metropolis step leaving f_β invariant (propose uniform, accept ratio). */
function metropolis(x: number, b: number, rng: () => number): number {
  const xp = Math.floor(rng() * S);
  return Math.log(rng()) < Math.log(fbetaUn(xp, b)) - Math.log(fbetaUn(x, b)) ? xp : x;
}

function main() {
  const variant = process.env.VARIANT ?? 'downRK';
  const n = parseInt(process.env.N ?? '2', 10);
  const iters = parseInt(process.env.ITERS ?? '4000000', 10);
  const dbl = variant.includes('+dbl');
  const downKind = variant.replace('+dbl', '');
  const beta = betaLadder(n);
  const rng = seededRNG(12345);
  const counts = new Array<number>(S).fill(0);
  let x = drawPrior(rng);

  for (let it = 0; it < iters; it++) {
    let logR = 0;
    // UP-PASS (read-then-kernel, kernel at β_k) — the shipped up-pass.
    let u = x;
    for (let k = 1; k <= n; k++) {
      logR += (beta[k] - beta[k - 1]) * coupling[u];
      u = metropolis(u, beta[k], rng);            // u_k (u_n discarded)
    }
    // APEX: fresh prior draw (discards the up-terminal), mirroring the column-switch apex.
    let y = drawPrior(rng);
    // DOWN-PASS variants.
    for (let kk = 1; kk <= n; kk++) {
      if (downKind === 'downKR') {                // kernel-then-read, kernel at β_{n-kk+1}
        y = metropolis(y, beta[n - kk + 1], rng);
        logR += (beta[n - kk] - beta[n - kk + 1]) * coupling[y];
      } else if (downKind === 'downRK') {         // read-then-kernel, kernel at β_{n-kk}
        logR += (beta[n - kk] - beta[n - kk + 1]) * coupling[y];
        y = metropolis(y, beta[n - kk], rng);
      } else if (downKind === 'downKRnum') {       // kernel-then-read, kernel at β_{n-kk} (cooler)
        y = metropolis(y, beta[n - kk], rng);
        logR += (beta[n - kk] - beta[n - kk + 1]) * coupling[y];
      } else throw new Error('bad variant ' + variant);
    }
    // accept: logR (+ optional double-count). prior cancels (apex-draw vs target-prior).
    let logAccept = logR;
    if (dbl) logAccept += (coupling[y] - coupling[x]);   // the double-counted closed-form correction
    if (Math.log(rng()) < logAccept) x = y;
    counts[x]++;
  }

  const emp = counts.map((c) => c / iters);
  const ex = exactP0();
  const tv = 0.5 * emp.reduce((s, e, i) => s + Math.abs(e - ex[i]), 0);
  // crude per-state z (binomial SE)
  const maxz = Math.max(...emp.map((e, i) => Math.abs(e - ex[i]) / Math.sqrt(ex[i] * (1 - ex[i]) / iters)));
  process.stdout.write(`VARIANT=${variant} n=${n} iters=${iters}\n`);
  process.stdout.write(`  exact p0 = [${ex.map((v) => v.toFixed(4)).join(', ')}]\n`);
  process.stdout.write(`  emp      = [${emp.map((v) => v.toFixed(4)).join(', ')}]\n`);
  process.stdout.write(`  TV=${tv.toFixed(5)}  maxZ=${maxz.toFixed(2)}  ${tv < 0.002 ? 'CLEAN' : 'BIASED'}\n`);
}
main();
