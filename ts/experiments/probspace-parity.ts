/** Parity + perf: probspace SMIDE Forward vs log-space SmideForwardMatrix, DNA + protein, varying L. */
import { SmideForwardMatrix } from '../smide';
import { smideProbspaceLogForward } from '../smide-probspace';
import { TKF92JointPairHMM } from '../tkf';
import { FullEnvelope } from '../envelope';
import { denseRateMatrixFromJSON, DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import * as fs from 'fs';

function randProfile(L: number, A: number, seed: number): number[][] {
  let s = seed >>> 0; const rnd = () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; };
  const out: number[][] = [];
  for (let i = 0; i < L; i++) { const r = Array.from({ length: A }, () => rnd() + 0.01); const z = r.reduce((a, b) => a + b, 0); out.push(r.map(v => Math.log(v / z))); }
  return out;
}
function dnaParams() { const dna = ['A','C','G','T']; const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  const ex = [[0,1,0.3,0.4],[1,0,0.5,0.2],[0.3,0.5,0,0.9],[0.4,0.2,0.9,0]];
  for (let i=0;i<4;i++) for (let j=0;j<4;j++) if(i!==j) m.setRate(i,j,ex[i][j]*0.25); m.setNegativeDiagonal();
  return { sub: m, indel: { lambda: 0.06, mu: 0.065, r: 0.4 } } as any; }
const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json','utf8'));
const protParams = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.02, mu: 0.021, r: 0.5 } } as any;

for (const [name, params, A] of [['DNA', dnaParams(), 4], ['protein', protParams, 20]] as const) {
  console.log(`\n## ${name} (A=${A})`);
  const hmm = new TKF92JointPairHMM(params, 0.3);
  for (const L of [40, 80, 159, 300]) {
    const x = randProfile(L, A, 1), y = randProfile(L, A, 2);
    const env = FullEnvelope(L, L, hmm.getLogTransitionMatrix().length);
    const logRef = new SmideForwardMatrix(hmm, x, y, env).getLogForward();
    const logProb = smideProbspaceLogForward(hmm, x, y, env);
    const err = Math.abs(logRef - logProb);
    // perf
    const nrep = L <= 80 ? 40 : 12;
    let t0 = performance.now(); for (let r=0;r<nrep;r++) new SmideForwardMatrix(hmm, x, y, env).getLogForward(); const tLog = (performance.now()-t0)/nrep;
    t0 = performance.now(); for (let r=0;r<nrep;r++) smideProbspaceLogForward(hmm, x, y, env); const tProb = (performance.now()-t0)/nrep;
    console.log(`  L=${String(L).padStart(3)}  |Δlog|=${err.toExponential(2)}  log-space=${tLog.toFixed(2)}ms  probspace=${tProb.toFixed(2)}ms  speedup=${(tLog/tProb).toFixed(1)}x`);
  }
}
