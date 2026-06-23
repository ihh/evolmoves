// #171 protein-scale parity + speedup for the WASM Holmes-Rubin E-step.
// Loads a real BAliBASE family (A=20, partial-order), checks TS≡WASM parity on
// the full statistics, and times t_E(TS) vs t_E(WASM) — the speedup that the
// block-Gibbs move inherits (the E-step is its dominant per-move cost).
//
// Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/diag-hr-wasm-protein.ts [family=BB11002]
import * as fs from 'fs';
import { initialAlignmentPipeline } from '../fsa/pipeline';
import { isValidHistory, History } from '../history';
import { denseRateMatrixFromJSON } from '../submat';
import { mersenneTwisterRNG } from '../rng';
import { Real } from '../mathutil';
import { holmesRubinEStep } from '../substmodels/holmes-rubin';
import { holmesRubinEStepAuto, holmesRubinWasmAvailable, setForceTsFallbackHR } from '../wasm/holmes-rubin-wasm';

const FAMILY = process.argv[2] ?? 'BB11002';
const BALIDIR = '/home/yam/bio-datasets/data/balibase/bali3/in';
const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const alph: string = lg.alphabet;
const code = new Map<string, number>(); alph.split('').forEach((c, i) => code.set(c, i));
const sub = denseRateMatrixFromJSON(lg);
const Qsub: Real[][] = sub.getMatrix().toArray() as Real[][];
const piArr: Real[] = sub.getEqmProbs();

const encode = (seq: string): number[] | null => { const out: number[] = []; for (const ch of seq.toLowerCase()) { if (ch === '-' || ch === '.') continue; const c = code.get(ch); if (c === undefined) continue; out.push(c); } return out.length ? out : null; };
function parseFasta(txt: string): Map<string, string> { const m = new Map<string, string>(); let nm = '', buf: string[] = []; const flush = () => { if (nm) m.set(nm, buf.join('')); }; for (const l of txt.split('\n')) { if (l.startsWith('>')) { flush(); nm = l.slice(1).trim().split(/\s+/)[0]; buf = []; } else buf.push(l.trim()); } flush(); return m; }

(async () => {
  const raw = parseFasta(fs.readFileSync(`${BALIDIR}/${FAMILY}`, 'utf8'));
  const sequences: number[][] = [], names: string[] = [];
  for (const [nm, s] of raw) { const e = encode(s); if (e) { sequences.push(e); names.push(nm); } }
  const res = initialAlignmentPipeline({ sequences, names, params: { lambda: 0.02, mu: 0.022, r: 0.6, Qsub, pi: piArr }, rng: mersenneTwisterRNG(7), gapFactor: 0.5, pairStrategy: 'full', aligner: 'viterbi-sl' });
  const history: History = res.history;
  if (!isValidHistory(history, { logger: () => {} })) throw new Error(`${FAMILY}: invalid history`);

  console.log(`# ${FAMILY}: ${sequences.length} AA seqs, A=${alph.length}, WASM available=${holmesRubinWasmAvailable()}`);

  // parity (force TS for the reference, then the Auto/WASM path)
  setForceTsFallbackHR(true);
  const ts = holmesRubinEStepAuto(history, sub);      // == holmesRubinEStep (forced TS)
  setForceTsFallbackHR(false);
  const wa = holmesRubinEStepAuto(history, sub);      // WASM if available
  const tsRef = holmesRubinEStep(history, sub);
  const maxRel = (a: number[], b: number[]) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]) / (1 + Math.abs(b[i]))); return m; };
  console.log(`# parity (WASM vs TS): |ΔlogL|=${Math.abs(wa.logL - tsRef.logL).toExponential(2)}  relTi=${maxRel(wa.Ti, tsRef.Ti).toExponential(2)}  relRootOcc=${maxRel(wa.rootOcc, tsRef.rootOcc).toExponential(2)}  relNij=${maxRel(wa.Nij.flat(), tsRef.Nij.flat()).toExponential(2)}`);
  console.log(`# (sanity: forced-TS path == TS ref: ${ts.logL === tsRef.logL ? 'exact' : 'DIFF ' + Math.abs(ts.logL - tsRef.logL)})`);

  // timing
  const time = (fn: () => void, n: number) => { for (let k = 0; k < 3; k++) fn(); const t0 = performance.now(); for (let k = 0; k < n; k++) fn(); return (performance.now() - t0) / n; };
  setForceTsFallbackHR(true);
  const tTs = time(() => { holmesRubinEStepAuto(history, sub); }, 40);
  setForceTsFallbackHR(false);
  const tWa = time(() => { holmesRubinEStepAuto(history, sub); }, 40);
  console.log(`# t_E(TS) = ${tTs.toFixed(1)} ms   t_E(WASM) = ${tWa.toFixed(1)} ms   speedup ${(tTs / tWa).toFixed(2)}×`);
})();
