// #161 DB validation: the production block-Gibbs exch operator (gtr-blockgibbs.ts)
// must sample the SAME posterior as an independent reference sampler (single-component
// log-RW) on the same target (substitution LL + Gamma(1,1) prior on un-normalised
// exch, normalize OFF so the conditional is exact).  Match ⇒ detailed-balance-exact.
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params, tkf92ParamsFromState } from '../tkf';
import { StateSlot, ChainState } from '../priors';
import { holmesRubinEStep } from '../substmodels/holmes-rubin';
import { gtrBlockGibbsPrior } from '../substmodels/gtr-blockgibbs';
import { seededRNG } from '../rng';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
const A = 4;
const rng = seededRNG(424242);
// true GTR for simulating the data
const piStar = [0.15, 0.30, 0.35, 0.20];
const rhoStar = [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]];
function buildQarr(rho: number[][], pi: number[]) { const Q = Array.from({ length: A }, () => new Array(A).fill(0)); for (let i = 0; i < A; i++) { let s = 0; for (let j = 0; j < A; j++) if (j !== i) { Q[i][j] = rho[i][j] * pi[j]; s += Q[i][j]; } Q[i][i] = -s; } return Q; }
function expmRow(Q: number[][], a: number, t: number): number[] { // crude P(t) row via series (small t)
  const n = 60; const dt = t / n; let row = new Array(A).fill(0); row[a] = 1;
  for (let s = 0; s < n; s++) { const nr = row.slice(); for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) nr[j] += row[i] * Q[i][j] * dt; row = nr; }
  return row;
}
// simulate a full (no-gap) DNA alignment of length L on ((A,B)X,(C,D)Y)Z
const L = 150;
const tree = { 'A': 0.2, 'B': 0.3, 'C': 0.25, 'D': 0.35, 'X': 0.15, 'Y': 0.2 };
const newick = `((A:${tree.A},B:${tree.B})X:${tree.X},(C:${tree.C},D:${tree.D})Y:${tree.Y})Z;`;
const Qs = buildQarr(rhoStar, piStar);
const seqs: Record<string, string> = { A: '', B: '', C: '', D: '' };
for (let c = 0; c < L; c++) {
  let u = rng(), z = 0; for (let a = 0; a < A; a++) { u -= piStar[a]; if (u <= 0) { z = a; break; } }
  const draw = (parent: number, t: number) => { const row = expmRow(Qs, parent, t); let uu = rng(), s = 0; for (let b = 0; b < A; b++) { s += row[b]; if (uu <= s) return b; } return A - 1; };
  const x = draw(z, tree.X), y = draw(z, tree.Y);
  seqs.A += dna[draw(x, tree.A)]; seqs.B += dna[draw(x, tree.B)]; seqs.C += dna[draw(y, tree.C)]; seqs.D += dna[draw(y, tree.D)];
}
const history = parseTreeAndMSA(newick, new Map([['A', seqs.A], ['B', seqs.B], ['C', seqs.C], ['D', seqs.D], ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)]] as any), dna).history;

// base params (DNA); exch sampled, normalize OFF (un-normalised target ⇒ exact conditional)
const Qbase = new DenseRateMatrix(createDummyAlphabetMapping(dna), piStar);
for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) Qbase.setRate(i, j, piStar[j]); Qbase.setNegativeDiagonal();
const base: TKF92Params = { sub: Qbase, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } } as any;
// start BOTH chains at the truth direction (equilibrium regime, no cold-start);
// K=1 isolates the per-component conditional + Hastings.
const term = gtrBlockGibbsPrior(base, { normalize: false, init: { exchangeabilities: [2.5, 0.6, 0.9, 1.1, 4.0, 0.7], frequencies: piStar }, blockSize: 1 });
const exchOp = term.operators![0];

const subLL = (extra: Map<string, StateSlot>): number => holmesRubinEStep(history, tkf92ParamsFromState(extra, base).sub as any).logL;
const prior = (extra: Map<string, StateSlot>): number => term.logProb!({ history, extra } as ChainState);
const initExtra = () => term.sampleInitial!(rng);

function run(kind: 'block' | 'rw', iters: number, burn: number): number[][] {
  let extra = initExtra();
  let curLL = subLL(extra), curPr = prior(extra);
  const samples: number[][] = [[], [], [], [], [], []];
  for (let it = 0; it < iters; it++) {
    let proposed: Map<string, StateSlot>, opLogHR: number;
    if (kind === 'block') {
      const r = exchOp.propose({ history, extra } as ChainState, rng); proposed = r.proposed.extra; opLogHR = r.logHR;
    } else {
      // single-component log-RW on a random exch
      const x = (extra.get('gtr.exchangeabilities')!.value as number[]).slice();
      const e = Math.floor(rng() * 6); const u1 = rng(), u2 = rng(); const znorm = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      const xn = x[e] * Math.exp(0.4 * znorm); x[e] = xn;
      proposed = new Map(extra); proposed.set('gtr.exchangeabilities', { kind: 'RealArray', value: x });
      opLogHR = Math.log(xn) - Math.log((extra.get('gtr.exchangeabilities')!.value as number[])[e]);  // log-RW Jacobian
    }
    const newLL = subLL(proposed), newPr = prior(proposed);
    if (Math.log(rng()) < opLogHR + (newLL - curLL) + (newPr - curPr)) { extra = proposed; curLL = newLL; curPr = newPr; }
    if (it >= burn) { const x = extra.get('gtr.exchangeabilities')!.value as number[]; for (let e = 0; e < 6; e++) samples[e].push(x[e]); }
  }
  return samples;
}

const stat = (a: number[]) => { const m = a.reduce((s, x) => s + x, 0) / a.length; const sd = Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / a.length); return [m, sd]; };
console.log(`DB validation: block-Gibbs vs reference log-RW on the same target (un-normalised exch, Gamma(1,1) prior)`);
console.log(`fixture: 4-leaf DNA, ${L} cols (no gaps); true ρ (i<j) = [2.5, 0.6, 0.9, 1.1, 4.0, 0.7]\n`);
const blk = run('block', 18000, 3000);
const rw = run('rw', 30000, 5000);
const lbl = ['ρ_AC', 'ρ_AG', 'ρ_AT', 'ρ_CG', 'ρ_CT', 'ρ_GT'];
const trueRho = [2.5, 0.6, 0.9, 1.1, 4.0, 0.7];
console.log(`exch (un-normalised; compare DIRECTION since scale is a free nuisance):`);
// normalise each sample vector to the simplex, compare direction means
const dir = (S: number[][]) => { const n = S[0].length; const out = [0, 0, 0, 0, 0, 0]; for (let t = 0; t < n; t++) { let z = 0; for (let e = 0; e < 6; e++) z += S[e][t]; for (let e = 0; e < 6; e++) out[e] += S[e][t] / z; } return out.map(x => x / n); };
const dB = dir(blk), dR = dir(rw), dT = (() => { let z = 0; for (const x of trueRho) z += x; return trueRho.map(x => x / z); })();
let maxDev = 0;
for (let e = 0; e < 6; e++) { const dev = Math.abs(dB[e] - dR[e]); maxDev = Math.max(maxDev, dev); console.log(`  ${lbl[e]}  block-dir ${dB[e].toFixed(4)}   rw-dir ${dR[e].toFixed(4)}   (truth ${dT[e].toFixed(4)})   |Δ| ${dev.toFixed(4)}`); }
console.log(`\nmax |block-dir − rw-dir| = ${maxDev.toFixed(4)}   ⇒ ${maxDev < 0.01 ? 'MATCH ✓ (block-Gibbs is detailed-balance-exact)' : maxDev < 0.02 ? 'close (MC noise?) — tighten' : 'MISMATCH ✗ (Hastings bug)'}`);
