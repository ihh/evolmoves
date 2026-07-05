/**
 * Detailed-balance gate for LOCAL-envelope AlignSubtree (the off-by-default `--local-envelope`
 * path: `\localalignmentenvelope`, MPS-fixed outside a banded box flanked by forced match
 * anchors at c1,c2).  Plugs the standing coverage gap behind the `local-envelope-alignsubtree-
 * db-broken` investigation: that path was only ever exercised by uncommitted diagnostic
 * scripts.
 *
 * WHY FLUX-DB (not visit-ratio): the local-envelope chain mixes slowly (the box's m-axis
 * POSITION is direction-variant — `\alignedpos` of c1,c2 differs between the forward h_m frame
 * and the reverse history_0 frame — so the membership guard of `\secref{forward}` rejects the
 * asymmetric reverse paths; that is what makes the move DB-correct, at a mixing cost, tau≈30+).
 * Stationary visit-ratio CIs are then unreliable (geyerTau underestimates the true
 * autocorrelation → false "violations").  Flux-DB checks N(i→j)≈N(j→i) over ACCEPTED
 * transitions — reversibility of the kernel, insensitive to dwell time — so it cleanly
 * separates a real direction-dependent envelope asymmetry (would break the flux balance) from
 * mere slow mixing (would not).  A FULL-envelope control on the identical fixture/chain bounds
 * the finite-sample floor.
 *
 * Method mirrors `_stat_db_finiteK_permove`'s `assertFluxDB`: bin the top-N most-dwelt states,
 * require max |log N(i→j)/N(j→i)| < threshold over every pair with >= minCount accepted
 * transitions each way.  At DB the accepted flux balances regardless of which π the chain
 * converges to.
 *
 * Env overrides: LOCAL_DB_SEED, LOCAL_DB_ITERS.
 */
import { runMCMC, MCMCConfig, MoveType } from '../mcmc-runner';
import { parseTreeAndMSA, History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { parseBranch } from '../tree';
import { uniformAdmissibleProposeEnvCoords, uniformAdmissibleLogEnvCoordsProposalProb } from '../envelope';

const bin: Alphabet = ['0', '1'];
function reversibleBin(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]); Q.setNegativeDiagonal();
  return Q;
}
// Plain binary TKF92.  Length-4 fixture: A full, B=C gapped at col 2.  Small alignment
// state space (so flux concentrates into reliably-counted top-state pairs within a
// stat-suite iteration budget — the length-6 fixture has ~3500 local states and spreads
// flux too thin) while still having >= 2 admissible columns (cols 0,1,3, where A,B,P are all
// present) so uniformAdmissible yields a genuine local box, and a realignable insertion
// (A's col-2 residue) so the move actually mixes.
const params: TKF92Params = { sub: reversibleBin([0.55, 0.45], 1.3), indel: { lambda: 0.35, mu: 0.40, r: 0.5 } };
const seqs = new Map<string, string>([
  ['A', '0110'], ['B', '01-0'], ['C', '01-0'], ['P', '****'], ['R', '****'],
]);
const newick = '((A:0.5,B:0.5)P:0.3,C:0.5)R;';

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

function assertFluxDB(label: string, timeInState: Map<string, number>, accepted: Map<string, number>,
                      acceptedTotal: number, opts: { minCount?: number; threshold?: number; topN?: number } = {}): void {
  const minCount = opts.minCount ?? 25;
  const threshold = opts.threshold ?? 0.5;
  const topN = opts.topN ?? 14;
  const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, topN);
  const topKeys = top.map(([k]) => k);
  const dbRatios: Array<{ nij: number; nji: number; ratio: number }> = [];
  for (let i = 0; i < topKeys.length; i++) for (let j = i + 1; j < topKeys.length; j++) {
    const nij = accepted.get(`${topKeys[i]}→${topKeys[j]}`) ?? 0;
    const nji = accepted.get(`${topKeys[j]}→${topKeys[i]}`) ?? 0;
    if (nij >= minCount && nji >= minCount) dbRatios.push({ nij, nji, ratio: nij / Math.max(nji, 1) });
  }
  const maxDev = dbRatios.reduce((m, x) => Math.max(m, Math.abs(Math.log(x.ratio))), 0);
  // eslint-disable-next-line no-console
  console.log(`  ${label}: accepted=${acceptedTotal}, distinct=${timeInState.size}, reliable DB pairs=${dbRatios.length}, max|log ratio|=${maxDev.toFixed(3)} (thr ${threshold})`);
  expect(acceptedTotal).toBeGreaterThan(100);
  expect(dbRatios.length).toBeGreaterThan(0);   // the move must actually MIX between local boxes
  expect(maxDev).toBeLessThan(threshold);
}

async function runFluxDB(label: string, local: boolean, N: number, BURN: number): Promise<void> {
  const history = parseTreeAndMSA(newick, seqs, bin).history;
  const timeInState = new Map<string, number>();
  const accepted = new Map<string, number>();
  let acceptedTotal = 0;
  let prevKey: string | null = null;
  const config: MCMCConfig = {
    seed: Number(process.env.LOCAL_DB_SEED) || 4242, params,
    numIterations: N, subtreeExpansionProb: 0.5, bandWidth: Infinity,
    strictMoves: true, priorTerms: [],
    moveWeights: { alignSubtree: 1 } as MCMCConfig['moveWeights'],
    skipSampledHistoriesStorage: true,
    onSample: (h: History, iter: number, _mt: MoveType) => {
      if (iter < BURN) return;
      const key = historyKey(h);
      timeInState.set(key, (timeInState.get(key) ?? 0) + 1);
      if (prevKey !== null && prevKey !== key) {
        accepted.set(`${prevKey}→${key}`, (accepted.get(`${prevKey}→${key}`) ?? 0) + 1);
        acceptedTotal++;
      }
      prevKey = key;
    },
    ...(local ? { proposeEnvCoords: uniformAdmissibleProposeEnvCoords, logEnvCoordsProposalProb: uniformAdmissibleLogEnvCoordsProposalProb } : {}),
  };
  await runMCMC(history, config);
  assertFluxDB(label, timeInState, accepted, acceptedTotal);
}

describe('LOCAL-envelope AlignSubtree detailed balance (flux-DB)', () => {
  const N = Number(process.env.LOCAL_DB_ITERS) || 400000;
  const BURN = 4000;
  it('FULL-envelope control flux balances (finite-sample floor)', async () => {
    await runFluxDB('FULL control', false, N, BURN);
  }, 1800000);
  it('LOCAL-envelope (uniformAdmissible) flux balances — DB via the membership guard', async () => {
    await runFluxDB('LOCAL envelope', true, N, BURN);
  }, 1800000);
});
