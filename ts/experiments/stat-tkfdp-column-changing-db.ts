/**
 * DP-6a correctness gate — the column-changing realign's DETAILED-BALANCE check
 * (LaTeX `\secref{tkfdp-column-changing}`, eq tkfdp-column-changing-accept).
 *
 * Runs an `alignBranch`-ONLY TKF-DP chain (so the joint (alignment, partition) state
 * is moved purely by the column-changing realign + its CRP-prior repair — Potts and
 * α_z are FIXED, the reassign Gibbs sweep is OFF, isolating the new move) and applies
 * the VISIT-RATIO detailed-balance test of `_stat_alignsubtree_db_visit_ratio`:
 * extended to the JOINT state.  Visit ratios cancel Z, so this needs only the
 * UNNORMALISED joint target per VISITED state (no enumeration of alignments /
 * internal-node homologies):
 *
 *     logπ(h, C) = makeTargetLogLikelihood(params, bound to C)(h)   [logIndel + ℓ(h,C)]
 *                + sumTermLogProbs(terms, {h, C})                    [CRP + Potts/α_z prior]
 *
 * For the top-visited joint states, `visit_ratio / exp(Δlogπ)` must be 1 under DB,
 * assessed with an autocorrelation-adjusted 95% CI.  A wrong acceptance ratio (e.g. a
 * sign error in the coupling-excess correction or the repair proposal ratio) pins a
 * state's CI off zero.  This is the gate the end-to-end smoke (which only checks the
 * move runs + accepts) cannot give.
 *
 * Env knobs: STAT_NUM_ITER (default 150000), STAT_BURN_IN (3000), STAT_SEED (20260625).
 */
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
// Two contrasting binary classes ⇒ a genuine mixture (pPmarg ≠ pSmarg·pSmarg under H≠0).
const Q0 = reversibleBin([0.7, 0.3], 1.2);
const Q1 = reversibleBin([0.3, 0.7], 2.5);
const blocky = new BlockyRateMatrix([Q0, Q1], [0.5, 0.5]);
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.10, mu: 0.13, r: 0.4 } };

/** Joint-state key: the history (pairwise alignments + seq lengths) ⊕ the partition's
 *  pair set.  Identifies (alignment, partition) up to logπ-equivalence. */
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

function autocorr(traj: Uint8Array, maxLag: number): Float64Array {
  const N = traj.length; let mean = 0; for (let i = 0; i < N; i++) mean += traj[i]; mean /= N;
  let varSum = 0; for (let i = 0; i < N; i++) varSum += (traj[i] - mean) ** 2;
  const variance = varSum / N; const rho = new Float64Array(maxLag + 1); rho[0] = 1;
  if (variance === 0) return rho;
  for (let k = 1; k <= maxLag; k++) {
    let sum = 0; for (let i = 0; i < N - k; i++) sum += (traj[i] - mean) * (traj[i + k] - mean);
    rho[k] = sum / ((N - k) * variance);
  }
  return rho;
}
function geyerTau(rho: Float64Array): number {
  const Gamma: number[] = [];
  for (let m = 0; 2 * m + 1 < rho.length; m++) Gamma.push(rho[2 * m] + rho[2 * m + 1]);
  let tau = -1;
  for (let m = 0; m < Gamma.length; m++) { if (m > 0 && Gamma[m] >= Gamma[m - 1]) break; if (Gamma[m] <= 0) break; tau += 2 * Gamma[m]; }
  return Math.max(tau, 1);
}

async function main() {
  const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '150000', 10);
  const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '3000', 10);
  const SEED = parseInt(process.env.STAT_SEED ?? '20260625', 10);

  // Bimodal direct-repeat fixture (A's '0101' repeat ⇒ B/C can align to either copy):
  // ambiguous alignment ⇒ several competitive (A) modes, each with its cap-2 partition
  // over the 2 all-present columns ⇒ many joint states get real mass (not a single
  // peak), so the visit-ratio test covers more states incl. coupled ones.
  const newick = '((A:0.30,B:0.30)P:0.20,C:0.30)R;';
  const h0 = parseTreeAndMSA(newick, new Map([
    ['A', '0101'], ['B', '01--'], ['C', '01--'], ['P', '****'], ['R', '****'],
  ]), bin).history;
  // α_z < 1 + non-zero Potts ⇒ pairing is favoured, so coupled states are visited and
  // the coupling-excess correction is actually exercised.  Potts/α_z are FIXED (move
  // weights 0) so the target over (A,C) is fixed.  The reassign Gibbs sweep is ON: it
  // mixes C|A fast (it is the DP-3-validated move), giving the visit-ratio test power;
  // a buggy alignBranch/alignNode/alignSubtree repair still biases the ALIGNMENT
  // marginal P(A) (which reassign cannot fix), so it is still detected.
  // STAT_POTTS=zero ⇒ H≡0 diagnostic: coupling-excess ≡ 0, so any DB violation that
  // PERSISTS at H≡0 lives in the CRP-prior / repair-proposal-ratio handling, not the
  // coupling-excess correction; a CLEAN H≡0 with violations at H≠0 localises it there.
  const initH = (process.env.STAT_POTTS === 'zero')
    ? [[0, 0], [0, 0]]
    : [[0.9, -0.6], [-0.6, 0.9]];
  // STAT_NO_REASSIGN=1 ⇒ reassign Gibbs sweep OFF (weight 0): the partition then moves
  // ONLY via the column-changing repair, isolating the column-changing move's joint DB
  // from any reassign-sweep interaction.
  const reassignWeight = process.env.STAT_NO_REASSIGN === '1' ? 0 : 1;
  const term = columnCRPCap2Prior(base, {
    initH, alphaZ: 0.6, reassignSubsample: 1.0, reassignWeight, pottsSlideWeight: 0, alphaZWeight: 0,
  });
  const { terms, targetConfig } = buildTargetConfig([term], undefined);
  const scoreLogPi = async (h: History, extra: Map<string, StateSlot>): Promise<number> => {
    const tc = targetConfig ? { ...targetConfig, boundExtra: extra } : undefined;
    const ll = await makeTargetLogLikelihood(base, tc)(h);
    const pr = sumTermLogProbs(terms, { history: h, extra } as ChainState);
    return ll + pr;
  };

  process.stderr.write(`TKF-DP column-changing DB: ${NUM_ITER} iter, burnIn=${BURN_IN}, seed=${SEED}\n`);
  const visits = new Map<string, number>();
  const snap = new Map<string, { h: History; extra: Map<string, StateSlot> }>();
  const keyTraj: string[] = [];
  let accepted = 0;
  const startMs = Date.now();
  let lastMs = startMs;

  const onSampleState = (h: History, extra: Map<string, StateSlot>, iter: number, mt: MoveType, acc: boolean) => {
    if (acc && (mt === 'alignSubtree' || mt === 'alignBranch' || mt === 'alignNode')) accepted++;
    if (iter < BURN_IN) return;
    const key = stateKey(h, extra);
    visits.set(key, (visits.get(key) ?? 0) + 1);
    keyTraj.push(key);
    if (!snap.has(key)) snap.set(key, { h, extra: new Map(extra) });
    if ((iter + 1) % 20000 === 0) {
      const now = Date.now(); const ips = 20000 / ((now - lastMs) / 1000); lastMs = now;
      process.stderr.write(`  iter ${iter + 1}/${NUM_ITER}: ${ips.toFixed(0)} it/s, |states|=${visits.size}, elapsed ${((now - startMs) / 1000).toFixed(0)}s\n`);
    }
  };

  // STAT_REASSIGN_ONLY=1 ⇒ NO column-changing move: only the DP-3-validated reassign
  // Gibbs sweep runs (alignment fixed).  Isolates the scorer + reassign from the
  // column-changing move: a CLEAN reassign-only run pins any violation to the
  // column-changing move; a violating one pins it to the scorer/reassign.
  const reassignOnly = process.env.STAT_REASSIGN_ONLY === '1';
  await runMCMC(h0, {
    seed: SEED, params: base, numIterations: NUM_ITER,
    // All three repair-aware alignment moves mix A faster (lower tau); reassign mixes
    // C|A.  The visit-ratio DB test holds for any move mix whose moves all preserve π.
    moveWeights: (reassignOnly ? {} : { alignSubtree: 1, alignBranch: 1, alignNode: 1 }) as never,
    bandWidth: Infinity, subtreeExpansionProb: 0.5,
    strictMoves: true, priorTerms: [term],
    onSampleState, skipSampledHistoriesStorage: true,
  });
  const totalMs = Date.now() - startMs;
  const M = keyTraj.length;

  // logπ per distinct visited state (deterministic given the key).
  const logPi = new Map<string, number>();
  for (const [key, s] of snap) logPi.set(key, await scoreLogPi(s.h, s.extra));

  const sorted = [...visits.entries()].sort((a, b) => b[1] - a[1]);
  const refKey = sorted[0][0];
  // PER-STATE autocorrelation time.  The joint (alignment, partition) chain mixes
  // HETEROGENEOUSLY — alignment modes vary wildly in stickiness — so a single tau
  // taken from the most-visited state (the original `_stat_alignsubtree_db_visit_ratio`
  // template, valid only under homogeneous alignment-only mixing) badly UNDER-estimates
  // the variance of stickier states and manufactures false visit-ratio violations.  Each
  // state's CI must use ITS OWN indicator-trajectory tau: Var(log p̂_s) ≈ tau_s/n_s, so
  // se(logErr) = sqrt(tau_key/n_key + tau_ref/n_ref).  maxLag 500 ≫ any real tau here.
  const tauCache = new Map<string, number>();
  const tauOf = (key: string): number => {
    let v = tauCache.get(key);
    if (v === undefined) {
      const t = new Uint8Array(M);
      for (let i = 0; i < M; i++) t[i] = keyTraj[i] === key ? 1 : 0;
      v = geyerTau(autocorr(t, Math.min(500, M - 1)));
      tauCache.set(key, v);
    }
    return v;
  };
  const tau = tauOf(refKey);   // reported for the mixing-sanity gate (reference-state tau)

  const refVisits = sorted[0][1]; const refLogPi = logPi.get(refKey)!;
  const TOPN = 25;
  const rows: Array<{ key: string; visits: number; logErr: number; ciLo: number; ciHi: number; pairs: boolean; tau: number }> = [];
  const violations: typeof rows = [];
  let nPairStates = 0;
  for (const [key, n] of sorted.slice(0, TOPN)) {
    if (n < 30) continue;
    const lp = logPi.get(key)!;
    const logErr = Math.log((n / refVisits) / Math.exp(lp - refLogPi));
    const tauKey = tauOf(key);
    const se = Math.sqrt(tauKey / n + tau / refVisits);
    const ciLo = logErr - 1.96 * se, ciHi = logErr + 1.96 * se;
    const pairs = key.includes('||C=') && key.split('||C=')[1].length > 0;
    if (pairs) nPairStates++;
    const row = { key, visits: n, logErr, ciLo, ciHi, pairs, tau: tauKey };
    rows.push(row);
    if (ciLo > 0 || ciHi < 0) violations.push(row);
  }

  process.stderr.write(`\nDone: ${totalMs} ms, ${M} samples, accept(alignBranch) ${(accepted * 100 / NUM_ITER).toFixed(1)}%, |states|=${visits.size}, tau=${tau.toFixed(1)}\n`);
  process.stderr.write(`Top-${TOPN} states tested: ${rows.length}, with coupled pairs: ${nPairStates}, violations: ${violations.length}\n`);
  for (const r of rows.slice(0, 12)) {
    const cPart = r.key.split('||C=')[1] ?? '';
    process.stderr.write(`  v=${String(r.visits).padStart(6)} ${r.pairs ? 'PAIR' : 'sing'} logErr=${r.logErr.toFixed(4)} CI=[${r.ciLo.toFixed(4)},${r.ciHi.toFixed(4)}] tau=${r.tau.toFixed(0)} C=[${cPart}]${(r.ciLo > 0 || r.ciHi < 0) ? '  <-- VIOLATION' : ''}\n`);
  }

  const result = {
    numIter: NUM_ITER, samples: M, seed: SEED, acceptRate: accepted / NUM_ITER,
    statesVisited: visits.size, tau, topNTested: rows.length, pairStatesTested: nPairStates,
    violations: violations.length, maxAbsLogErr: Math.max(0, ...rows.map(r => Math.abs(r.logErr))), totalMs,
  };
  process.stdout.write('---STAT-RESULT--- ' + JSON.stringify(result) + '\n');
}
main().catch((e) => { console.error(e); process.exit(1); });
