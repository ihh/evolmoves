/**
 * #146: makeSubstitutionSwapTarget — a substitution-only pluggable final target
 * that rescores columns under a DIFFERENT substitution model than the chain's
 * (cheap) proposal model.  Validates that:
 *   - its substitution log-L equals the full swap-model substitution component;
 *   - Σ_columns columnLogProb == the wholesale substitutionLogL (memo path agrees);
 *   - as a finalTarget on the proposal params, logL = (proposal indel) + (swap sub),
 *     i.e. the chain targets the swap model's posterior with matched indel params.
 */
import { makeSubstitutionSwapTarget } from '../substitution-swap-target';
import { makeTargetLogLikelihood, makeTKFLogLikelihoodComponents } from '../mcmc';
import { SimulateHistory } from '../simulator';
import { parseNewick } from '../tree';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { mersenneTwisterRNG } from '../rng';
import { TKF92Params } from '../tkf';
import { History, BuildMSA } from '../history';

function jc69(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T'])); // uniform π
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.25);
  m.setNegativeDiagonal();
  return m;
}
// A reversible DNA model with non-uniform π (Q_ij = π_j ⇒ detailed balance), so
// its substitution likelihood differs measurably from JC69.
function gtrish(): DenseRateMatrix {
  const pi = [0.4, 0.3, 0.2, 0.1];
  const m = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, pi[j]);
  m.setNegativeDiagonal();
  return m;
}

function history(sub: DenseRateMatrix): History {
  const { tree, branchLengths, nodeNames } = parseNewick('((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2)R:0;');
  const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
  nodeNames.forEach((nm, i) => { nameToNode.set(nm, i); nodeToName.set(i, nm); });
  const params: TKF92Params = { sub, indel: { lambda: 0.03, mu: 0.035, r: 0.4 } };
  return SimulateHistory(mersenneTwisterRNG(42), tree, branchLengths, nameToNode.get('R')!, { nameToNode, nodeToName }, params, 200);
}

describe('#146 substitution-swap final target', () => {
  const A: TKF92Params = { sub: jc69(), indel: { lambda: 0.03, mu: 0.035, r: 0.4 } };  // cheap PROPOSAL model
  const Bsub = gtrish();
  const Bparams: TKF92Params = { sub: Bsub, indel: A.indel };                           // SWAP (target) model
  const h = history(A.sub as DenseRateMatrix);

  it('substitutionLogL equals the full swap-model substitution component', async () => {
    const t = makeSubstitutionSwapTarget(Bsub, 'gtrish');
    const swapSub = await t.substitutionLogL!(h, A, new Map());
    const fullBsub = makeTKFLogLikelihoodComponents(Bparams)(h).logSub;
    expect(swapSub).toBeCloseTo(fullBsub, 9);
    // sanity: it really is different from the proposal model's substitution
    const propSub = makeTKFLogLikelihoodComponents(A)(h).logSub;
    expect(Math.abs(swapSub - propSub)).toBeGreaterThan(1e-6);
  });

  it('Σ columnLogProb == substitutionLogL (memo path agrees with wholesale)', async () => {
    const t = makeSubstitutionSwapTarget(Bsub, 'gtrish');
    const wholesale = await t.substitutionLogL!(h, A, new Map());
    let perCol = 0;
    for (const col of BuildMSA(h)) perCol += t.columnLogProb!(h, A, col);
    expect(perCol).toBeCloseTo(wholesale, 9);
  });

  it('as a finalTarget on the proposal params, logL = proposal indel + swap substitution', async () => {
    const t = makeSubstitutionSwapTarget(Bsub, 'gtrish');
    const ll = await makeTargetLogLikelihood(A, { finalTarget: t })(h);
    const expectIndel = makeTKFLogLikelihoodComponents(A)(h).logIndel;    // base TKF indel under proposal A
    const expectSub = makeTKFLogLikelihoodComponents(Bparams)(h).logSub;  // substitution under swap model B
    expect(ll).toBeCloseTo(expectIndel + expectSub, 8);
  });
});
