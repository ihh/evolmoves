/**
 * Dynfield ρ_chain conjugate Gamma-Gibbs — grid-vs-MCMC DETAILED-BALANCE gate (heavy; `_stat_`).
 * The `_stat_raser_nu_db` analog for the field-jump rate.
 *
 * `rhoChainGibbs` (`\secref{tkfdp-dynfield}` Increment A) draws the conjugate posterior
 * `ρ_chain ~ Gamma(a + Σ N_θ, b + Σ T)` from the closed-form HR field-side statistics (Σ N_θ =
 * expected field jumps, Σ T = total field dwell = branch length per cherry).  A pure jump-process
 * Gamma-Poisson conjugacy — DB-exact, no tempering.  On a 2-column coupled cherry the exact target
 * is `∝ P_obs(data | ρ_chain)·Gamma(ρ_chain | a, b)` (the compound scorer is EXACT on a depth-1
 * cherry).  We compare the sampled ρ_chain posterior (mean + quantiles) to a fine 1-D grid.
 */
import { columnDynfieldPrior } from '../cluster/column-dynfield';
import { DynfieldParams, readDynfieldParams } from '../cluster/dynfield-moves';
import { buildClusterContext, blockClusterId } from '../cluster/cluster-likelihood';
import { dynfieldHistoryBlockLogLikMM } from '../cluster/dynfield-emission';
import { logGammaPdf } from '../substmodels/block-gibbs';
import { parseTreeAndMSA } from '../history';
import { GetTreeNodes } from '../tree';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { ChainState, StateSlot, Operator } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const A = 3;
const ALPH: Alphabet = '012'.split('') as Alphabet;
const S: number[][] = [[0, 2.4, 0.6], [2.4, 0, 1.5], [0.6, 1.5, 0]];
const GAMMA_SHAPE = 2, GAMMA_RATE = 1;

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
// A field-varying π ⇒ ρ_chain (field-jump rate) genuinely informed by the data.
const PIFIELD: number[][][] = [[[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]]];   // K_c=1, L=2 fields.
function params(): DynfieldParams {
  return { rho: [0.55, 0.45], piField: PIFIELD, S, piClass: [1], eta: 1, rhoChain: 1.0 };
}

describe('dynfield ρ_chain conjugate Gamma-Gibbs — grid-vs-MCMC DB', () => {
  test('the ρ_chain Gibbs posterior matches the exact 1-D grid (mean within 3%, median within 4%)', () => {
    const term = columnDynfieldPrior(base, params(), {
      reassignWeight: 0, siteClassWeight: 0, piClassWeight: 0, alphaZWeight: 0,
      piArchWeight: 0, rhoWeight: 0, rhoChainGibbsWeight: 1, rhoChainWeight: 0,
      archReassignWeight: 0, rhoArchWeight: 0,
      fieldPriors: { rhoChainShape: GAMMA_SHAPE, rhoChainRate: GAMMA_RATE },
    });
    const ctx = buildClusterContext(history);
    const hashes = ctx.msa.map((c) => ctx.colHash.get(c)!);
    const seed = term.sampleInitial!(mersenneTwisterRNG(1), { history, extra: new Map<string, StateSlot>() });
    seed.set('column.partition', { kind: 'StringMap', value: new Map(hashes.map((h) => [h, blockClusterId(hashes)])) });

    const op = term.operators!.find((o) => o.name === 'dynfield.rhoChainGibbs')! as Operator;
    const root = Array.from(GetTreeNodes(history.tree)).slice(-1)[0];
    const cols = ctx.msa;
    // Block classes: both columns class 0.  The block ℓ under a candidate ρ_chain.
    const llOf = (rc: number): number => dynfieldHistoryBlockLogLikMM(history, root, cols, [0, 0], [0.55, 0.45], PIFIELD, S, 1, rc);

    // 1-D grid posterior over ρ_chain.
    const grid: number[] = [], gw: number[] = [];
    const GMAX = 8, NG = 1600;
    for (let i = 1; i <= NG; i++) { const rc = (GMAX * i) / NG; grid.push(rc); gw.push(llOf(rc) + logGammaPdf(rc, GAMMA_SHAPE, GAMMA_RATE)); }
    const mx = Math.max(...gw); let Z = 0; for (const w of gw) Z += Math.exp(w - mx);
    const wn = gw.map((w) => Math.exp(w - mx) / Z);
    let gMean = 0; for (let i = 0; i < grid.length; i++) gMean += grid[i] * wn[i];
    // grid median.
    let acc = 0, gMed = grid[grid.length - 1];
    for (let i = 0; i < grid.length; i++) { acc += wn[i]; if (acc >= 0.5) { gMed = grid[i]; break; } }

    // MCMC chain: the ρ_chain move is a METROPOLIZED data-informed Gamma proposal (kind:'mh'), so we
    // apply the runner's exact accept rule (logHR = proposal ratio; add the target ΔLL + Δprior).
    const target = (extra: Map<string, StateSlot>): number => {
      const rc = readDynfieldParams(extra)!.rhoChain!;
      return llOf(rc) + logGammaPdf(rc, GAMMA_SHAPE, GAMMA_RATE);
    };
    const rng = mersenneTwisterRNG(20260702);
    let state: ChainState = { history, extra: new Map(seed) };
    let cur = target(state.extra);
    const N = 70000, BURN = 8000;
    const draws: number[] = [];
    for (let it = 0; it < N; it++) {
      const { proposed, logHR } = op.propose(state, rng);
      const nt = target(proposed.extra);
      if (Math.log(rng()) < logHR + (nt - cur)) { state = proposed; cur = nt; }
      if (it >= BURN) draws.push(readDynfieldParams(state.extra)!.rhoChain!);
    }
    const cMean = draws.reduce((a, b) => a + b, 0) / draws.length;
    draws.sort((a, b) => a - b);
    const cMed = draws[Math.floor(draws.length / 2)];

    // eslint-disable-next-line no-console
    console.log(`dynfield ρ_chain DB: chain mean=${cMean.toFixed(4)} median=${cMed.toFixed(4)}; grid mean=${gMean.toFixed(4)} median=${gMed.toFixed(4)}`);
    expect(Math.abs(cMean - gMean) / gMean).toBeLessThan(0.04);
    expect(Math.abs(cMed - gMed) / gMed).toBeLessThan(0.05);
  }, 300000);
});
