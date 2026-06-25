/**
 * DP-5 diagnostic — measure ONE cap-2 reassign Gibbs sweep at protein-C10 scale
 * (the scale the DP-3/DP-4 gates never exercised; they ran DNA k=4, C=2).
 *
 * The sweep evaluates pPmarg for every candidate same-presence column pair, each a
 * sum over C×C class-pairs of a joint (2k)²-state paired Felsenstein.  The Qpair
 * generator + its branch exponentials depend ONLY on (n1,n2,H) — NOT the columns —
 * yet `pairColumnLogProb` rebuilds+re-exponentiates them per column-pair.  This
 * probe times the sweep so the redundancy (and any fix) is quantified, not guessed.
 *
 * Run: npx tsx ts/experiments/diag-tkfdp-reassign-perf.ts
 */
import * as fs from 'fs';
import { blockyRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { parseStockholm, suppressDegree2Nodes } from '../history';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { getDefaultPottsModel } from '../io/potts-model';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { ColumnNodes } from '../msa';
import { seededRNG } from '../rng';
import { ChainState } from '../priors';

const modelPath = 'ts/__tests__/__data__/lg-c10.json';
const json = JSON.parse(fs.readFileSync(modelPath, 'utf-8'));
const sub = blockyRateMatrixFromJSON(json);
const params: TKF92Params = { sub, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
const alphabet: string[] = (json.alphabet as string).split('');

const stk = fs.readFileSync('ts/__tests__/__data__/test.stk', 'utf-8');
let { history } = parseStockholm(stk, alphabet, '-');
history = suppressDegree2Nodes(history);

const C = sub.getNumClasses();
const k = sub.getRepresentativeDense().getSize();
const ctx = buildClusterContext(history);
const M = ctx.msa.length;
// presence-class histogram (pairs only form within identical presence)
const presHist = new Map<string, number>();
for (const col of ctx.msa) {
  const key = Array.from(ColumnNodes(col)).sort((a, b) => a - b).join(',');
  presHist.set(key, (presHist.get(key) ?? 0) + 1);
}
let candPairs = 0;
for (const n of presHist.values()) candPairs += (n * (n - 1)) / 2;

console.error(`fixture: M=${M} columns, C=${C} classes, k=${k} (pair space ${k * k} states)`);
console.error(`presence classes: ${[...presHist.entries()].map(([p, n]) => `{${p}}×${n}`).join(', ')}`);
console.error(`same-presence candidate pairs: ${candPairs}; class-pairs per pair: ${C * C}`);
console.error(`=> up to ${candPairs * C * C} pPmarg cache-miss evals in the first full sweep`);

const initH = getDefaultPottsModel().H;
const term = columnCRPCap2Prior(params, { reassignSubsample: 1.0, initH, alphaZ: 1 });
const extra = term.sampleInitial(seededRNG(1));
const state: ChainState = { history, extra };
const reassign = term.operators.find((o) => o.name === 'cluster.reassignColumns')!;

const t0 = Date.now();
const { logHR } = reassign.propose(state, seededRNG(2));
const dt = Date.now() - t0;
console.error(`\nFIRST reassign sweep (subsample 1.0): ${dt} ms, logHR=${logHR}`);

// second sweep (warm pSCache + pairCache) — what steady-state mixing pays
const t1 = Date.now();
reassign.propose(state, seededRNG(3));
const dt1 = Date.now() - t1;
console.error(`SECOND reassign sweep (warm caches): ${dt1} ms`);
console.error(`---STAT-RESULT--- ${JSON.stringify({ M, C, k, candPairs, firstMs: dt, secondMs: dt1 })}`);
