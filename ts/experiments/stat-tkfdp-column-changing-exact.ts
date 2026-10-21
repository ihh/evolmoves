/**
 * DP-6a column-changing repair — EXACT-ORACLE detailed-balance check (single chain).
 *
 * The companion visit-RATIO gate (`stat-tkfdp-column-changing-db.ts`) references one
 * empirical state against ANOTHER empirical state, so BOTH counts are noisy and it needs
 * a per-state autocorrelation time (tau) to size the CI — and the 3-probe workflow
 * (2026-06-27) showed that tau is UNDER-estimated 1.4-7x on the sticky alignment-mode
 * indicators, manufacturing borderline "violations" that average to ~0 across seeds.
 *
 * This driver removes BOTH weaknesses.  It emits, per VISITED joint state (alignment ⊕
 * cap-2 partition), the visit count AND the EXACT unnormalised log-target
 *
 *     logπ(h, C) = makeTargetLogLikelihood(params, bound to C)(h)   [logIndel + ℓ(h,C)]
 *                + sumTermLogProbs(terms, {h, C})                    [CRP + Potts/α_z prior]
 *
 * computed by the runner's OWN target composition — i.e. the very target the kernel's
 * acceptance ratios are derived from (so this is precisely the DB question "does the move
 * sample the π the scorer defines?", not a re-derivation that could disagree).  logπ is a
 * DETERMINISTIC function of the key here (tree + branch lengths are fixed; only align +
 * partition move), so independent chains assign the SAME logπ to the same key and the
 * across-chain merge is exact.
 *
 * The ACROSS-CHAIN analyzer (`analyze-tkfdp-exact.ts`) then compares each state's
 * empirical frequency to the EXACT normalised π̂ (zero-noise reference) and sizes the MC
 * error from the spread across INDEPENDENT chains (tau-free: each chain is one i.i.d.
 * realisation of the whole empirical distribution).  That is the gold-standard the
 * workflow flagged as the only way to CLOSE (not merely infer) the <0.05-nat residual.
 *
 * Env knobs: STAT_SEED, STAT_NUM_ITER (default 120000), STAT_BURN_IN (5000),
 *            STAT_POTTS=zero (H≡0 diagnostic), STAT_OUT (output JSON path; else stdout).
 */
import { releaseHost } from '../webgpu/host';
import * as fs from 'fs';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, History } from '../history';
import { runMCMC, buildTargetConfig, MoveType } from '../mcmc-runner';
import { makeTargetLogLikelihood } from '../mcmc';
import { StateSlot, sumTermLogProbs, ChainState } from '../priors';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { parseBranch } from '../tree';
import { watchParent } from './parent-watchdog';

watchParent();

const bin: Alphabet = ['0', '1'];
function reversibleBin(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]);
  Q.setNegativeDiagonal();
  return Q;
}
// Identical fixture + model to the visit-ratio gate so the two tests probe the same target.
const Q0 = reversibleBin([0.7, 0.3], 1.2);
const Q1 = reversibleBin([0.3, 0.7], 2.5);
const blocky = new BlockyRateMatrix([Q0, Q1], [0.5, 0.5]);
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.10, mu: 0.13, r: 0.4 } };

/** Joint-state key: history (pairwise alignments + seq lengths) ⊕ the partition's pair set. */
function stateKey(h: History, extra: Map<string, StateSlot>): string {
  const tb = [...h.tree].sort();
  const pw: string[] = [];
  for (const bk of tb) {
    const [a, b] = parseBranch(bk);
    const p = h.pairwise.get(a, b);
    if (!p) continue;
    pw.push(`${bk}:${p.getPairs().map(pp => `${pp[0]}-${pp[1]}`).join(';')}`);
  }
  const lens = [...h.seqLen.entries()].sort((a, b) => a[0] - b[0]).map(([n, l]) => `${n}=${l}`).join(',');
  const part = extra.get('column.partition')?.value as Map<string, string> | undefined;
  const pairs = new Set<string>();
  if (part) for (const [hh, cid] of part) if (cid !== hh) pairs.add(cid);
  return 'PW=' + pw.join('|') + '||L=' + lens + '||C=' + [...pairs].sort().join(',');
}

async function main() {
  const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '120000', 10);
  const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '5000', 10);
  const SEED = parseInt(process.env.STAT_SEED ?? '20260625', 10);
  const OUT = process.env.STAT_OUT;

  const newick = '((A:0.30,B:0.30)P:0.20,C:0.30)R;';
  const h0 = parseTreeAndMSA(newick, new Map([
    ['A', '0101'], ['B', '01--'], ['C', '01--'], ['P', '****'], ['R', '****'],
  ]), bin).history;
  const initH = (process.env.STAT_POTTS === 'zero')
    ? [[0, 0], [0, 0]]
    : [[0.9, -0.6], [-0.6, 0.9]];
  const term = columnCRPCap2Prior(base, {
    initH, alphaZ: 0.6, reassignSubsample: 1.0, reassignWeight: 1, pottsSlideWeight: 0, alphaZWeight: 0,
    ...(process.env.STAT_PAIR_CACHE !== undefined ? { pairCacheMaxEntries: parseInt(process.env.STAT_PAIR_CACHE, 10) } : {}),
    // DP-6b: anneal the column-changing repair through n Neal tempered-transition rungs (0 ⇒ DP-6a).
    ...(process.env.STAT_ANNEAL_RUNGS !== undefined ? { annealRungs: parseInt(process.env.STAT_ANNEAL_RUNGS, 10) } : {}),
  });
  const { terms, targetConfig } = buildTargetConfig([term], undefined);
  const scoreLogPi = async (h: History, extra: Map<string, StateSlot>): Promise<number> => {
    const tc = targetConfig ? { ...targetConfig, boundExtra: extra } : undefined;
    const ll = await makeTargetLogLikelihood(base, tc)(h);
    const pr = sumTermLogProbs(terms, { history: h, extra } as ChainState);
    return ll + pr;
  };

  process.stderr.write(`[exact seed=${SEED}] ${NUM_ITER} iter, burnIn=${BURN_IN}, potts=${process.env.STAT_POTTS ?? 'on'}\n`);
  const visits = new Map<string, number>();
  const snap = new Map<string, { h: History; extra: Map<string, StateSlot> }>();
  let samples = 0;
  let accepted = 0;
  const startMs = Date.now();

  const onSampleState = (h: History, extra: Map<string, StateSlot>, iter: number, mt: MoveType, acc: boolean) => {
    if (acc && (mt === 'alignSubtree' || mt === 'alignBranch' || mt === 'alignNode')) accepted++;
    if (iter < BURN_IN) return;
    const key = stateKey(h, extra);
    visits.set(key, (visits.get(key) ?? 0) + 1);
    samples++;
    if (!snap.has(key)) snap.set(key, { h, extra: new Map(extra) });
  };

  await runMCMC(h0, {
    seed: SEED, params: base, numIterations: NUM_ITER,
    moveWeights: { alignSubtree: 1, alignBranch: 1, alignNode: 1 } as never,
    bandWidth: Infinity, subtreeExpansionProb: 0.5,
    strictMoves: true, priorTerms: [term],
    onSampleState, skipSampledHistoriesStorage: true,
  });
  const totalMs = Date.now() - startMs;

  // logπ per distinct visited state (deterministic given the key + fixed tree/branches).
  const logPi: Record<string, number> = {};
  const visitsObj: Record<string, number> = {};
  for (const [key, s] of snap) logPi[key] = await scoreLogPi(s.h, s.extra);
  for (const [key, n] of visits) visitsObj[key] = n;

  process.stderr.write(`[exact seed=${SEED}] done ${totalMs}ms, ${samples} samples, |states|=${visits.size}, accept(align) ${(accepted * 100 / NUM_ITER).toFixed(1)}%\n`);

  const out = JSON.stringify({
    seed: SEED, numIter: NUM_ITER, burnIn: BURN_IN, potts: process.env.STAT_POTTS ?? 'on',
    samples, accepted, totalMs, visits: visitsObj, logPi,
  });
  if (OUT) fs.writeFileSync(OUT, out);
  else process.stdout.write('---CHAIN-RESULT--- ' + out + '\n');
}
main().catch((e) => { console.error(e); process.exitCode = 1; }).finally(releaseHost);
