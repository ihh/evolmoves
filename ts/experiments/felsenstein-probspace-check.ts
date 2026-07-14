/**
 * Perf comparison: log-space Felsenstein `ColumnLogProb` vs the rescaled probability-space
 * `columnLogProbProbspace`, at protein scale (8 taxa × ~100-200 columns).  Confirms parity (max |Δ|)
 * and reports the ms/call speedup — the probspace pruning removes the per-node, per-symbol
 * `logSumExp` over the substitution block (the transcendental cost of the log-space combine).
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/felsenstein-probspace-check.ts
 */
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { columnLogProbProbspace } from '../felsenstein-probspace';
import { denseRateMatrixFromJSON } from '../submat';
import { BranchLengthMap, makeBranchKey, Node, Tree } from '../tree';
import { NodeSymMap } from '../sequence';
import { MSAColumn } from '../msa';
import { readFileSync } from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';
import { seededRNG } from '../rng';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// 8-taxon balanced tree: (((1,2)9,(3,4)10)13,((5,6)11,(7,8)12)14)15.
const edges: Array<[Node, Node, number]> = [
  [9, 1, 0.1], [9, 2, 0.12], [10, 3, 0.08], [10, 4, 0.14],
  [11, 5, 0.2], [11, 6, 0.05], [12, 7, 0.11], [12, 8, 0.17],
  [13, 9, 0.3], [13, 10, 0.22], [14, 11, 0.25], [14, 12, 0.19],
  [15, 13, 0.4], [15, 14, 0.35],
];
const tree: Tree = new Set();
const bl: BranchLengthMap = new Map();
for (const [p, c, l] of edges) { const k = makeBranchKey(p, c); tree.add(k); bl.set(k, l); }
const root: Node = 15;
const leaves: Node[] = [1, 2, 3, 4, 5, 6, 7, 8];
const internalPlusRoot: Node[] = [9, 10, 11, 12, 13, 14, 15];

const lgJson = JSON.parse(readFileSync(path.join(__dirname, '..', '__tests__', '__data__', 'lg.json'), 'utf8'));
const Q = denseRateMatrixFromJSON(lgJson);
const A = Q.getSize();
const params = precomputeFelsensteinParams(Q, bl, tree, root);

const rng = seededRNG(12345);
const NCOLS = 160;

// Build NCOLS full columns with random amino-acid leaf residues.
const columns: MSAColumn[] = [];
const residueSets: NodeSymMap[] = [];
for (let c = 0; c < NCOLS; c++) {
  const col: MSAColumn = new Map();
  for (const l of leaves) col.set(l, c);
  for (const n of internalPlusRoot) col.set(n, c);
  const res: NodeSymMap = new Map();
  for (const l of leaves) res.set(l, Math.floor(rng() * A));
  columns.push(col);
  residueSets.push(res);
}

// Correctness first: max |Δ|.
let maxDelta = 0;
for (let c = 0; c < NCOLS; c++) {
  const lr = ColumnLogProb(residueSets[c], columns[c], tree, params, root);
  const lp = columnLogProbProbspace(residueSets[c], columns[c], tree, params, root);
  maxDelta = Math.max(maxDelta, Math.abs(lr - lp));
}
console.log(`protein 8 taxa × ${NCOLS} cols, alphabet ${A}: max|Δ| = ${maxDelta.toExponential(3)}`);

function timeIt(fn: () => void, iters: number): number {
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < iters; i++) fn();
  const t1 = process.hrtime.bigint();
  return Number(t1 - t0) / 1e6 / iters;   // ms per call
}

const runLog = () => { let s = 0; for (let c = 0; c < NCOLS; c++) s += ColumnLogProb(residueSets[c], columns[c], tree, params, root); return s; };
const runPs = () => { let s = 0; for (let c = 0; c < NCOLS; c++) s += columnLogProbProbspace(residueSets[c], columns[c], tree, params, root); return s; };

// Warm up (JIT).
for (let w = 0; w < 20; w++) { runLog(); runPs(); }

const ITERS = 200;
const msLog = timeIt(runLog, ITERS);
const msPs = timeIt(runPs, ITERS);

console.log(`log-space   ColumnLogProb        : ${msLog.toFixed(3)} ms / ${NCOLS}-col MSA  (${(msLog / NCOLS * 1000).toFixed(2)} µs/col)`);
console.log(`probspace   columnLogProbProbspace: ${msPs.toFixed(3)} ms / ${NCOLS}-col MSA  (${(msPs / NCOLS * 1000).toFixed(2)} µs/col)`);
console.log(`speedup: ${(msLog / msPs).toFixed(2)}×`);
