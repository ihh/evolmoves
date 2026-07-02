/**
 * Dynfield COLUMN-CHANGING repair — EXACT-ORACLE detailed-balance check (single chain).
 *
 * The latent-field analogue of `stat-tkfdp-column-changing-exact.ts`.  It runs a chain with the
 * dynfield term + the alignment moves (which trigger `dynfieldRepairBookkeeping`), with the FIELD
 * PARAMETERS FIXED (weights 0) so the joint state (alignment ⊕ n-ary partition ⊕ per-column
 * site-class) is DISCRETE and revisitable.  For each visited state it records the visit count + the
 * EXACT unnormalised log-target from the runner's OWN composition (`makeTargetLogLikelihood` bound
 * to the state's extra + `sumTermLogProbs`), then compares the empirical frequency to the exact
 * normalised π̂ (softmax of logπ over well-visited states).
 *
 * The fixture uses a non-trivial field (`rhoChain` > 0, field-varying π), so the latent-field
 * SINGLETON is covarion-like and ≠ base TKF92: a repair that restored only the COUPLING (omitting
 * the singleton-difference `fSub_LF − base`) — or a site-class proposal ratio missing the destroyed
 * term — would show a LARGE TV here, while the correct repair gives TV ≈ the n=0 sampling floor.
 *
 * Env: STAT_SEED, STAT_NUM_ITER (default 120000), STAT_BURN_IN (5000), STAT_MIN_VISITS (200),
 *      STAT_OUT.
 */
import * as fs from 'fs';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, History } from '../history';
import { runMCMC, buildTargetConfig, MoveType } from '../mcmc-runner';
import { makeTargetLogLikelihood } from '../mcmc';
import { StateSlot, sumTermLogProbs, ChainState } from '../priors';
import { columnDynfieldPrior } from '../cluster/column-dynfield';
import { DynfieldParams } from '../cluster/dynfield-moves';
import { parseBranch } from '../tree';

const A = 2;
const bin: Alphabet = ['0', '1'];
function reversibleBin(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]);
  Q.setNegativeDiagonal();
  return Q;
}
const base: TKF92Params = { sub: reversibleBin([0.55, 0.45], 1.3), indel: { lambda: 0.10, mu: 0.13, r: 0.4 } };

const KC = 2, L = 2;
function dynfieldParams(): DynfieldParams {
  // Field-varying π per (class, field) ⇒ a non-degenerate field ⇒ covarion-like singleton ≠ base.
  const piField: number[][][] = [
    [[0.8, 0.2], [0.3, 0.7]],   // class 0: field 0 vs field 1 differ strongly
    [[0.5, 0.5], [0.6, 0.4]],   // class 1
  ];
  const S = [[0, 1.2], [1.2, 0]];
  return { rho: [0.6, 0.4], piField, S, piClass: [0.6, 0.4], eta: 1, rhoChain: 0.9 };
}

/** Joint-state key: alignment (pairwise + lengths) ⊕ n-ary partition blocks ⊕ per-column site-class. */
function stateKey(h: History, extra: Map<string, StateSlot>): string {
  const tb = [...h.tree].sort();
  const pw: string[] = [];
  for (const bk of tb) {
    const [a, b] = parseBranch(bk);
    const p = h.pairwise.get(a, b);
    if (!p) continue;
    pw.push(`${bk}:${p.getPairs().map(pp => `${pp[0]}-${pp[1]}`).join(';')}`);
  }
  const lens = [...h.seqLen.entries()].sort((x, y) => x[0] - y[0]).map(([n, l]) => `${n}=${l}`).join(',');
  const part = extra.get('column.partition')?.value as Map<string, string> | undefined;
  const blocks = new Set<string>();
  if (part) for (const [hh, cid] of part) if (cid !== hh) blocks.add(cid);
  const sc = extra.get('column.siteClass')?.value as Map<string, string> | undefined;
  const scStr = sc ? [...sc.entries()].sort().map(([k, v]) => `${k}=${v}`).join(';') : '';
  return 'PW=' + pw.join('|') + '||L=' + lens + '||C=' + [...blocks].sort().join(',') + '||SC=' + scStr;
}

async function main() {
  const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '120000', 10);
  const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '5000', 10);
  const SEED = parseInt(process.env.STAT_SEED ?? '20260630', 10);
  const MIN_VISITS = parseInt(process.env.STAT_MIN_VISITS ?? '200', 10);
  const OUT = process.env.STAT_OUT;

  const newick = '((A:0.30,B:0.30)P:0.20,C:0.30)R;';
  const h0 = parseTreeAndMSA(newick, new Map([
    ['A', '0101'], ['B', '01--'], ['C', '01--'], ['P', '****'], ['R', '****'],
  ]), bin).history;
  // Field params FIXED (weights 0) ⇒ discrete revisitable state; partition + site-class sampled.
  const term = columnDynfieldPrior(base, dynfieldParams(), {
    alphaZ: 0.6, reassignSubsample: 1.0, reassignWeight: 1, siteClassSubsample: 1.0, siteClassWeight: 1,
    piClassWeight: 0, piFieldWeight: 0, piArchWeight: 0, rhoWeight: 0, rhoChainWeight: 0,
    rhoChainGibbsWeight: 0, archReassignWeight: 0, rhoArchWeight: 0, alphaZWeight: 0,
  });
  const { terms, targetConfig } = buildTargetConfig([term], undefined);
  const scoreLogPi = async (h: History, extra: Map<string, StateSlot>): Promise<number> => {
    const tc = targetConfig ? { ...targetConfig, boundExtra: extra } : undefined;
    const ll = await makeTargetLogLikelihood(base, tc)(h);
    const pr = sumTermLogProbs(terms, { history: h, extra } as ChainState);
    return ll + pr;
  };

  const visits = new Map<string, number>();
  const snap = new Map<string, { h: History; extra: Map<string, StateSlot> }>();
  let samples = 0, acceptedAlign = 0;
  const onSampleState = (h: History, extra: Map<string, StateSlot>, iter: number, mt: MoveType, acc: boolean) => {
    if (acc && (mt === 'alignSubtree' || mt === 'alignBranch' || mt === 'alignNode')) acceptedAlign++;
    if (iter < BURN_IN) return;
    const key = stateKey(h, extra);
    visits.set(key, (visits.get(key) ?? 0) + 1);
    samples++;
    if (!snap.has(key)) snap.set(key, { h, extra: new Map(extra) });
  };

  process.stderr.write(`[dynfield-exact seed=${SEED}] ${NUM_ITER} iter, burnIn=${BURN_IN}\n`);
  const startMs = Date.now();
  await runMCMC(h0, {
    seed: SEED, params: base, numIterations: NUM_ITER,
    moveWeights: { alignSubtree: 1, alignBranch: 1, alignNode: 1 } as never,
    bandWidth: Infinity, subtreeExpansionProb: 0.5,
    strictMoves: true, priorTerms: [term],
    onSampleState, skipSampledHistoriesStorage: true,
  });
  const totalMs = Date.now() - startMs;

  // exact logπ per visited state, then TV(empirical, exact) over well-visited states.
  const logPi = new Map<string, number>();
  for (const [key, s] of snap) logPi.set(key, await scoreLogPi(s.h, s.extra));
  const reliable = [...visits.entries()].filter(([, n]) => n >= MIN_VISITS).map(([k]) => k);
  const mx = Math.max(...reliable.map(k => logPi.get(k)!));
  let Z = 0; for (const k of reliable) Z += Math.exp(logPi.get(k)! - mx);
  const relSamples = reliable.reduce((s, k) => s + visits.get(k)!, 0);
  let tv = 0;
  for (const k of reliable) {
    const pExact = Math.exp(logPi.get(k)! - mx) / Z;
    const pEmp = visits.get(k)! / relSamples;
    tv += Math.abs(pExact - pEmp);
  }
  tv *= 0.5;

  process.stderr.write(`[dynfield-exact seed=${SEED}] done ${totalMs}ms, ${samples} samples, |states|=${visits.size}, reliable=${reliable.length}, accept(align) ${(acceptedAlign * 100 / NUM_ITER).toFixed(1)}%\n`);
  const out = JSON.stringify({ seed: SEED, numIter: NUM_ITER, samples, states: visits.size, reliable: reliable.length, relSamples, acceptAlignPct: acceptedAlign * 100 / NUM_ITER, tv, totalMs });
  if (OUT) fs.writeFileSync(OUT, out);
  else process.stdout.write('---STAT-RESULT--- ' + out + '\n');
}
main().catch((e) => { console.error(e); process.exit(1); });
