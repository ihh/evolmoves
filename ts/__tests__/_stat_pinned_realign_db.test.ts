/**
 * DP-6 "real S-1" pinned-pair realign — DETAILED-BALANCE gate (Increment 4).
 *
 * Runs an S-1 chain (TKF-DP term, `pinnedRealign:true`, ONLY `alignBranch` live so the cap-2
 * partition is held fixed) and checks, per VISITED span-alignment, that the empirical visit
 * ratios match the exact target ratios — the visit-ratio DB test (`_stat_alignsubtree_db_visit_ratio`
 * pattern), which checks the TARGET law (not just reversibility) and cancels Z.
 *
 * Why the reference is exact + trusted: S-1 holds the partition fixed and never moves the coupled
 * PINS, so their coupling factor `pPmarg(pins)` and the Potts prior are CONSTANT across every state the
 * chain reaches and cancel in ratios.  The CRP partition prior `crpCap2LogDensity(M)` does NOT cancel,
 * though: it depends on the column count M, and a span realign changes M (a slid/extra indel adds a
 * singleton column).  So the exact span target is `π*(h) ∝ plain-TKF92(h) + crpCap2LogDensity(M)` —
 * scored with the trusted `makeTKFLogLikelihood` plus the closed-form CRP density.  (Referencing
 * plain-TKF92 ALONE spuriously flagged the different-M states; the CRP-over-columns tilt is intended
 * joint-model behaviour, confirmed 2026-06-27.)  A pass therefore PROVES S-1 reproduces this span
 * posterior; any bug in the new pieces (the −log(nSpans) env-Hastings, the relabel-not-reseat repair,
 * the decoupled-factor strip) would bias the ratios and a top-state CI would exclude 0.
 *
 * Fixture: 3 gap-free identical-length leaves ⇒ every column is a MATCH on every branch.  Pin the
 * first and last columns as the coupled pair; the two uncoupled match columns between them are the
 * realignable span (genuine indel-driven alignment freedom — they can shift register / take an
 * insert-delete).  Long-running ⇒ `_stat_` (excluded from the fast suite).
 */
import { runMCMC, MCMCConfig } from '../mcmc-runner';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { parseTreeAndMSA, History, BuildMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { MoveType } from '../mcmc-runner';
import { makeTKFLogLikelihood } from '../mcmc';
import { parseBranch } from '../tree';
import { buildClusterContext, pairClusterId } from '../cluster/cluster-likelihood';
import { crpCap2LogDensity } from '../cluster/cap2-crp';
import { seededRNG } from '../rng';

const bin: Alphabet = ['0', '1'];
function reversibleBin(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]); Q.setNegativeDiagonal();
  return Q;
}
// Two site classes (cluster substitution requires a BlockyRateMatrix base).
const blocky = new BlockyRateMatrix([reversibleBin([0.55, 0.45], 1.3), reversibleBin([0.4, 0.6], 2.1)], [0.5, 0.5]);
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.35, mu: 0.40, r: 0.5 } };
const initH = [[0.5, -0.7], [-0.7, 0.5]];

// Genuine span freedom via a SLIDING single indel in a homopolymer run: leaf A carries '111'
// (three identical '1's) while B,C carry '11' (two), so exactly ONE of A's '1's is an insert — and
// WHICH one is ambiguous (the '1's are indistinguishable).  Crucially the competing alignments all
// have the SAME indel structure (one 1-long gap) and the SAME matches ('1'~'1'), so they are
// genuinely EQUIPROBABLE (3 register positions for the slid gap) rather than fragment-structure
// variants that TKF92's `r` would discriminate (the reason a 2-insert homopolymer stayed peaked).
// Each equiprobable state takes ~1/3 of the mass ⇒ thousands of visits ⇒ solid autocorr-adjusted
// CIs; lower-probability length variants add a spread of target ratios for the test to check.  The
// flanking match '0's (first & last columns) are the coupled PINS; the '1' region between them is
// the realignable singleton span.
const seqs = new Map<string, string>([
  ['A', '011110'], ['B', '011--0'], ['C', '011--0'],
  ['P', '******'], ['R', '******'],
]);
const newick = '((A:0.5,B:0.5)P:0.3,C:0.5)R;';
const history = parseTreeAndMSA(newick, seqs as never, bin).history;

/** History identity = the per-branch pairwise alignments + per-node lengths (the alignment state). */
function historyKey(h: History): string {
  const pw: string[] = [];
  for (const bk of [...h.tree].sort()) {
    const [a, b] = parseBranch(bk);
    const p = h.pairwise.get(a, b);
    if (p) pw.push(`${bk}:${p.getPairs().map(pp => `${pp[0]}-${pp[1]}`).join(';')}`);
  }
  const lens = [...h.seqLen.entries()].sort((x, y) => x[0] - y[0]).map(([n, l]) => `${n}=${l}`).join(',');
  return 'PW=' + pw.join('|') + '||L=' + lens;
}
function autocorr(traj: Uint8Array, maxLag: number): Float64Array {
  const N = traj.length; let mean = 0; for (let i = 0; i < N; i++) mean += traj[i]; mean /= N;
  let v = 0; for (let i = 0; i < N; i++) v += (traj[i] - mean) ** 2; v /= N;
  const rho = new Float64Array(maxLag + 1); rho[0] = 1; if (v === 0) return rho;
  for (let k = 1; k <= maxLag; k++) { let s = 0; for (let i = 0; i < N - k; i++) s += (traj[i] - mean) * (traj[i + k] - mean); rho[k] = s / ((N - k) * v); }
  return rho;
}
function geyerTau(rho: Float64Array): number {
  const G: number[] = []; for (let m = 0; 2 * m + 1 < rho.length; m++) G.push(rho[2 * m] + rho[2 * m + 1]);
  let tau = -1; for (let m = 0; m < G.length; m++) { if (m > 0 && G[m] >= G[m - 1]) break; if (G[m] <= 0) break; tau += 2 * G[m]; }
  return Math.max(tau, 1);
}

describe('pinned-pair realign detailed balance (visit-ratio vs exact target)', () => {
  it('S-1 visit ratios match the plain-TKF92 span posterior within autocorr-adjusted CI', async () => {
    const N = parseInt(process.env.STAT_N ?? '120000', 10);
    const BURN = parseInt(process.env.STAT_BURN ?? '4000', 10);

    // Pin cols 0 & 3 as the coupled pair (the span is the uncoupled matches 1 & 2 between them).
    const ctx = buildClusterContext(history);
    const k0 = ctx.colHash.get(ctx.msa[0])!, k3 = ctx.colHash.get(ctx.msa[ctx.msa.length - 1])!;
    const term = columnCRPCap2Prior(base, {
      initH, alphaZ: 1.4, pinnedRealign: true,
      reassignWeight: 0, pottsSlideWeight: 0, alphaZWeight: 0,   // hold the partition fixed: only alignBranch
    });
    const extra = term.sampleInitial(seededRNG(1), { history, extra: new Map() });
    const cid = pairClusterId(k0, k3);
    extra.set('column.partition', { kind: 'StringMap', value: new Map([[k0, cid], [k3, cid]]) });

    // Exact ratio target = plain-TKF92 + CRP partition prior.  The coupling factor pPmarg(pins) and the
    // Potts prior ARE constant on the reachable set (the pins never move, H is fixed), so they cancel in
    // ratios — but the CRP density crpCap2LogDensity(M) does NOT: it varies with the column count M, and
    // a span realign changes M (a slid/extra indel adds a singleton column).  Omitting it (referencing
    // plain-TKF92 alone) spuriously flags the different-M states as DB violations; including it makes the
    // chain's true (CRP-over-columns-tilted) span posterior the reference.  ALPHAZ = the term's alphaZ.
    const ALPHAZ = 1.4;
    const targetLogLik = await makeTKFLogLikelihood(base);
    const crpRef = (h: History): number => { const M = buildClusterContext(h).msa.length; return crpCap2LogDensity({ S: M - 2, P: 1, M, K: M - 1 }, ALPHAZ); };
    const visits = new Map<string, number>();
    const logPi = new Map<string, number>();
    const traj: string[] = [];
    let accepted = 0;
    const scorePending: Array<Promise<void>> = [];

    const onSample = (h: History, iter: number, _mt: MoveType, acc: boolean) => {
      if (acc) accepted++;
      if (iter < BURN) return;
      const key = historyKey(h);
      visits.set(key, (visits.get(key) ?? 0) + 1);
      traj.push(key);
      if (!logPi.has(key)) { const c = crpRef(h); logPi.set(key, NaN); scorePending.push(targetLogLik(h).then((lp: number) => { logPi.set(key, lp + c); })); }
    };

    const config: MCMCConfig = {
      seed: 4242, params: base, numIterations: N, subtreeExpansionProb: 0.5,
      bandWidth: Infinity, strictMoves: true, priorTerms: [term],
      resumeExtra: extra, moveWeights: { alignNode: 1 } as MCMCConfig['moveWeights'],
      onSample, skipSampledHistoriesStorage: true,
    };
    await runMCMC(history, config);
    await Promise.all(scorePending);

    const sorted = [...visits.entries()].sort((a, b) => b[1] - a[1]);
    const distinct = sorted.length;
    // eslint-disable-next-line no-console
    console.log(`pinned-realign DB DIAG: N=${N} accept=${(accepted * 100 / N).toFixed(2)}% distinct=${distinct} top3=${sorted.slice(0, 3).map(s => s[1]).join(',')}`);
    // Must actually EXPLORE (the span has genuine alignment freedom) — else the test is vacuous.
    expect(distinct).toBeGreaterThan(1);
    expect(accepted).toBeGreaterThan(0);

    const refKey = sorted[0][0], refN = sorted[0][1], refLp = logPi.get(refKey)!;
    const refTraj = new Uint8Array(traj.length);
    for (let i = 0; i < traj.length; i++) refTraj[i] = traj[i] === refKey ? 1 : 0;
    const tau = geyerTau(autocorr(refTraj, Math.min(1000, traj.length >> 2)));

    const rows: Array<{ key: string; n: number; logErr: number; ciLo: number; ciHi: number }> = [];
    const violations: typeof rows = [];
    for (const [key, n] of sorted.slice(0, 15)) {
      if (n < 50 || key === refKey) continue;
      const lp = logPi.get(key)!;
      const logErr = Math.log(n / refN) - (lp - refLp);   // log(visitRatio / targetRatio)
      const se = Math.sqrt(tau * (1 / n + 1 / refN));
      const ciLo = logErr - 1.96 * se, ciHi = logErr + 1.96 * se;
      const row = { key, n, logErr, ciLo, ciHi };
      rows.push(row);
      if (ciLo > 0 || ciHi < 0) violations.push(row);
    }
    // eslint-disable-next-line no-console
    console.log(`pinned-realign DB: N=${N} accept=${(accepted * 100 / N).toFixed(1)}% distinct=${distinct} tau=${tau.toFixed(1)} checked=${rows.length}`);
    for (const r of rows.slice(0, 8)) {
      // eslint-disable-next-line no-console
      console.log(`  n=${String(r.n).padStart(6)} logErr=${r.logErr.toFixed(3)} CI=[${r.ciLo.toFixed(3)},${r.ciHi.toFixed(3)}]${(r.ciLo > 0 || r.ciHi < 0) ? '  <-- VIOLATION' : ''}`);
    }
    expect(violations).toEqual([]);
  }, 600000);
});
