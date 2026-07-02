/**
 * Dynfield archetype π^(k) block move — augmented-Dirichlet DETAILED-BALANCE gate (heavy; `_stat_`).
 *
 * The DB-exact tempered block HR-Gibbs on the archetype simplices (`PiArchBlockGibbsOperator`,
 * `\secref{tkfdp-dynfield}` Increment A) must leave the TRUE `π^(k) | data` posterior invariant.  On
 * a 2-column coupled cherry the exact target is
 *
 *     log π(piArch_k) = dynfieldHistoryBlockLogLikMM(block | piArch) + logDir(piArch_k | α_prior)
 *
 * (the compound scorer is EXACT on a depth-1 cherry, so this is the true posterior).  We run the
 * block MH chain with the runner's exact accept rule and compare the sampled `piArch[0]` marginal to
 * an INDEPENDENT importance-sampling posterior (proposal `Dir(α_prior)`, weight `exp(ll)`); TV < 0.035.
 *
 * WHY IMPORTANCE SAMPLING, NOT A GRID: `π^(k)` is a CONTINUOUS 2-simplex parameter.  A grid marginal
 * (a triangular lattice projected onto p0-bins) does not match a Monte-Carlo histogram's uniform
 * measure — the two estimators disagree by a fixed discretisation floor (~0.07 TV) even when the
 * posterior MEANS agree to 3 dp.  An IS reference is the SAME estimator type (a weighted histogram),
 * so the residual TV is pure MC noise and vanishes with N — the honest DB comparison.
 *
 * OFF-F81 REQUIRED (landmine #3): with a non-uniform exchangeability matrix S the augmented draw
 * (state-entry counts N^(k), which include the U-transition column-sums) genuinely differs from the
 * naive MAP / F81 form.  An F81 (uniform-S) fixture could not distinguish a correct sampler from a
 * biased one.  The chain uses `piArchWeight` only (all other field moves off, archAssign identity).
 */
import { columnDynfieldPrior } from '../cluster/column-dynfield';
import { DynfieldParams, readDynfieldParams } from '../cluster/dynfield-moves';
import { buildClusterContext, blockClusterId } from '../cluster/cluster-likelihood';
import { dynfieldHistoryBlockLogLikMM } from '../cluster/dynfield-emission';
import { logDirichletDensity, sampleDirichlet } from '../substmodels/gtr';
import { parseTreeAndMSA } from '../history';
import { GetTreeNodes } from '../tree';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { ChainState, StateSlot, Operator } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const A = 3;
const ALPH: Alphabet = '012'.split('') as Alphabet;
const ALPHA_PRIOR = 2;
// OFF-F81 exchangeabilities (non-uniform ⇒ the augmented state-entry counts genuinely matter).
const S: number[][] = [[0, 2.4, 0.6], [2.4, 0, 1.5], [0.6, 1.5, 0]];
const RHOCHAIN = 1.4;

function sub3(): DenseRateMatrix {
  const pi = new Array(A).fill(1 / A);
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPH), pi);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) Q.setRate(i, j, pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}
const base: TKF92Params = { sub: sub3(), indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };

const NEWICK = '(X:0.35,Y:0.45)R;';
const rows = new Map(Object.entries({ X: '01', Y: '12', R: '**' }));
const { history } = parseTreeAndMSA(NEWICK, rows as never, ALPH);

function params(): DynfieldParams {
  return { rho: [1], piField: [[[1 / 3, 1 / 3, 1 / 3]]], S, piClass: [1], eta: 1, rhoChain: RHOCHAIN };
}

describe('dynfield piArch block move — augmented-Dirichlet DB (off-F81)', () => {
  test('the tempered block MH chain reproduces the exact piArch[0] posterior (TV < 0.035 vs IS)', () => {
    const term = columnDynfieldPrior(base, params(), {
      reassignWeight: 0, siteClassWeight: 0, piClassWeight: 0, alphaZWeight: 0,
      piArchWeight: 1, rhoWeight: 0, rhoChainGibbsWeight: 0, rhoChainWeight: 0,
      archReassignWeight: 0, rhoArchWeight: 0,
      // Tempering concentration S=8 mixes the block well on this 3-simplex (~87% accept, ~0.002 TV
      // vs the IS reference — the DB-exactness signal; S≫20 over-concentrates ⇒ slow diffusion).
      piArchBlockSize: 3, piArchConc: 8,
      fieldPriors: { piArchConc: ALPHA_PRIOR }, alphaPrior: ALPHA_PRIOR,
    });
    const ctx = buildClusterContext(history);
    const hashes = ctx.msa.map((c) => ctx.colHash.get(c)!);
    const seed = term.sampleInitial!(mersenneTwisterRNG(1), { history, extra: new Map<string, StateSlot>() });
    const cid = blockClusterId(hashes);
    seed.set('column.partition', { kind: 'StringMap', value: new Map(hashes.map((h) => [h, cid])) });

    const op = term.operators!.find((o) => o.name === 'dynfield.piArchBlockGibbs')! as Operator;
    const root = Array.from(GetTreeNodes(history.tree)).slice(-1)[0];
    const cols = ctx.msa;
    const llOf = (piArch: number[]): number => dynfieldHistoryBlockLogLikMM(history, root, cols, [0, 0], [1], [[piArch]], S, 1, RHOCHAIN);
    const target = (extra: Map<string, StateSlot>): number => {
      const pa = readDynfieldParams(extra)!.piField[0][0];   // identity: piField[0][0] = piArch[0]
      return llOf(pa) + logDirichletDensity(pa, [ALPHA_PRIOR, ALPHA_PRIOR, ALPHA_PRIOR]);
    };

    const NBIN = 20;
    // Chain (block MH, runner's exact accept rule).
    const rng = mersenneTwisterRNG(20260702);
    let state: ChainState = { history, extra: new Map(seed) };
    let cur = target(state.extra);
    const chainHist = new Array<number>(NBIN).fill(0);
    let kept = 0;
    const N = 100000, BURN = 10000;
    for (let it = 0; it < N; it++) {
      const { proposed, logHR } = op.propose(state, rng);
      const nt = target(proposed.extra);
      if (Math.log(rng()) < logHR + (nt - cur)) { state = proposed; cur = nt; }
      if (it >= BURN) { const p0 = readDynfieldParams(state.extra)!.piField[0][0][0]; chainHist[Math.min(NBIN - 1, Math.floor(p0 * NBIN))]++; kept++; }
    }
    for (let b = 0; b < NBIN; b++) chainHist[b] /= kept;

    // Importance-sampling reference (same weighted-histogram estimator).
    const isRng = mersenneTwisterRNG(777);
    const isHist = new Array<number>(NBIN).fill(0);
    const NIS = 120000;
    let wtot = 0;
    for (let s = 0; s < NIS; s++) { const pa = sampleDirichlet([ALPHA_PRIOR, ALPHA_PRIOR, ALPHA_PRIOR], isRng); const w = Math.exp(llOf(pa)); isHist[Math.min(NBIN - 1, Math.floor(pa[0] * NBIN))] += w; wtot += w; }
    for (let b = 0; b < NBIN; b++) isHist[b] /= wtot;

    let tv = 0; for (let b = 0; b < NBIN; b++) tv += Math.abs(chainHist[b] - isHist[b]); tv *= 0.5;
    // eslint-disable-next-line no-console
    console.log(`dynfield piArch DB: TV(p0, chain vs IS)=${tv.toFixed(4)} (chain N=${kept}, IS N=${NIS})`);
    // Expected ~0.003–0.008 (the IS-vs-IS noise floor is ~0.0025); 0.035 is the design gate with margin.
    expect(tv).toBeLessThan(0.035);
  }, 900000);
});
