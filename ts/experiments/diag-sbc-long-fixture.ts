/**
 * Probe the long-fixture parameter regime: simulate a handful of
 * histories from the prior, evaluate makeTKFLogLikelihood on each,
 * and bisect on the rate parameters to find where the
 * logHypergeom2F1 error trips.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick, GetTreeNodes, degree } from '../tree';
import { SimulateHistory } from '../simulator';
import { BuildMSA } from '../history';
import { makeTKFLogLikelihood } from '../mcmc';
import { seededRNG } from '../rng';

const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
const mapping = createDummyAlphabetMapping(alphabet);

function makeParams(lambda: number, mu: number, r: number): TKF92Params {
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.1);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

const { tree, branchLengths, nodeNames } = parseNewick(
    '((a:1.0,b:0.8)e:0.6,(c:1.2,d:0.9)f:0.5)g;',
);
const nameToNode = new Map<string, number>();
const nodeToName = new Map<number, string>();
nodeNames.forEach((name, idx) => {
    nameToNode.set(name, idx);
    nodeToName.set(idx, name);
});
const rootNode = nameToNode.get('g')!;

const configs: Array<[number, number, number]> = [
    [0.05, 0.07, 0.3],
    [0.1, 0.12, 0.3],
    [0.15, 0.18, 0.4],
    [0.2, 0.25, 0.4],
    [0.3, 0.4, 0.5],
];

for (const [lambda, mu, r] of configs) {
    const params = makeParams(lambda, mu, r);
    const logL = makeTKFLogLikelihood(params);
    let nOK = 0, nErr = 0;
    const lengths: number[] = [];
    const msaCols: number[] = [];
    for (let i = 0; i < 30; i++) {
        const rng = seededRNG(20260530 * 1000 + i);
        try {
            const history = SimulateHistory(rng, tree, branchLengths, rootNode, { nameToNode, nodeToName }, params);
            const ll = logL(history);
            nOK++;
            let internal = 0;
            for (const n of GetTreeNodes(history.tree)) {
                if (degree(n, history.tree) === 1) continue;
                internal += history.seqLen.get(n) ?? 0;
            }
            lengths.push(internal);
            msaCols.push(BuildMSA(history).length);
        } catch (e) {
            nErr++;
        }
    }
    const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / Math.max(1, xs.length);
    const max = (xs: number[]) => xs.length ? Math.max(...xs) : 0;
    console.log(
        `λ=${lambda} μ=${mu} r=${r}:  ${nOK}/30 OK, ${nErr} errors.  ` +
        `intLen mean=${mean(lengths).toFixed(1)} max=${max(lengths)}.  ` +
        `msaCols mean=${mean(msaCols).toFixed(1)} max=${max(msaCols)}.`,
    );
}
