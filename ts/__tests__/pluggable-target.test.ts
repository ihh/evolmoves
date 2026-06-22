/**
 * #145B Stage 3: the pluggable final-target path through makeTargetLogLikelihood.
 *
 * Uses targets whose factors return KNOWN CONSTANTS so the log-target
 * composition is checkable bit-exactly, independent of the WASM/TS Felsenstein
 * path: at T=1 a constant override contributes exactly its constant.
 *   - sub+indel constant target  ⇒ logL == subConst + indelConst (base fully replaced)
 *   - substitutionOnly target    ⇒ indel term untouched (a sub-only delta is the
 *                                   whole logL delta), and equals base indel + sub.
 */
import { makeTargetLogLikelihood, makeTKFLogLikelihoodComponents, PluggableFinalTarget } from '../mcmc';
import { SimulateHistory } from '../simulator';
import { parseNewick } from '../tree';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { mersenneTwisterRNG } from '../rng';
import { TKF92Params } from '../tkf';
import { History } from '../history';

function dnaParams(): TKF92Params {
    const alphabet = ['A', 'C', 'G', 'T'];
    const rate = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) rate.setRate(i, j, 0.25);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.03, mu: 0.035, r: 0.4 } };
}

function smallHistory(params: TKF92Params): History {
    const { tree, branchLengths, nodeNames } = parseNewick('((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2)R:0;');
    const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
    nodeNames.forEach((nm, i) => { nameToNode.set(nm, i); nodeToName.set(i, nm); });
    return SimulateHistory(mersenneTwisterRNG(42), tree, branchLengths, nameToNode.get('R')!, { nameToNode, nodeToName }, params, 200);
}

describe('#145B pluggable final-target', () => {
    it('substitution+indel target with constant factors fully replaces base (T=1, bit-exact)', async () => {
        const params = dnaParams();
        const h = smallHistory(params);
        const target: PluggableFinalTarget = {
            name: 'const-both', substitutionOnly: false, perColumnCacheable: false,
            substitutionLogL: async () => -100, indelLogL: async () => -50,
        };
        const ll = await makeTargetLogLikelihood(params, { finalTarget: target })(h);
        expect(ll).toBe(-150); // -50 (indel) + -100 (sub); no base contribution at T=1
    });

    it('substitutionOnly target leaves the indel term intact', async () => {
        const params = dnaParams();
        const h = smallHistory(params);
        const mk = (k: number): PluggableFinalTarget => ({
            name: 'subonly', substitutionOnly: true, perColumnCacheable: false,
            substitutionLogL: async () => k,
        });
        const a = await makeTargetLogLikelihood(params, { finalTarget: mk(-7) })(h);
        const b = await makeTargetLogLikelihood(params, { finalTarget: mk(-8) })(h);
        expect(a - b).toBeCloseTo(1, 10); // indel identical ⇒ delta is the sub-constant delta (T_sub=1)
        const baseIndel = makeTKFLogLikelihoodComponents(params)(h).logIndel;
        expect(a).toBeCloseTo(baseIndel - 7, 8); // = (default indel) + sub-constant
    });

    it('substitutionOnly=false without indelLogL is rejected at construction', () => {
        const params = dnaParams();
        const bad: PluggableFinalTarget = {
            name: 'bad', substitutionOnly: false, perColumnCacheable: false, substitutionLogL: async () => 0,
        };
        expect(() => makeTargetLogLikelihood(params, { finalTarget: bad })).toThrow(/indelLogL/);
    });

    it('no finalTarget ⇒ base TKF92 (finite logL)', async () => {
        const params = dnaParams();
        const h = smallHistory(params);
        expect(Number.isFinite(await makeTargetLogLikelihood(params)(h))).toBe(true);
    });
});
