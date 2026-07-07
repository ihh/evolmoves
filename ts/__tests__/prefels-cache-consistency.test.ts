/**
 * Correctness regression for the prefels (precomputeFelsensteinParams) cache
 * in `makeTKFLogLikelihood`.
 *
 * INVARIANT (the spec these tests encode): the target log-likelihood is a pure
 * function of (node-labelled topology, branch lengths, leaf characters,
 * params).  In particular it must NOT depend on the cache state or on what
 * other histories were evaluated earlier through the same likelihood closure.
 *
 * The bug (diagnosed 2026-06-12): the prefels cache key
 * `treeHash(canonicalizeTree(tree, root, names))` is permutation-invariant and
 * topology-faithful, but it omits the traversal ROOT — while the cached value
 * (`postorderNodes` / `parentToChildrenMap`) is root-ORIENTED.  `rootNode` was
 * chosen as `nodes[nodes.length-1]` (the last node in `GetTreeNodes` Set order),
 * which differs between two `History` objects of the *same* tree.  So a second
 * eval of the same tree with a different unstable root collides on the key and
 * receives a prefels oriented for the wrong root → its column DP (rooted
 * differently) reads a mis-oriented Felsenstein scaffold → wrong likelihood.
 *
 * Two observable consequences are tested:
 *   (1) cache-consistency: shared-closure lik(h) == fresh-closure lik(h).
 *   (2) Gibbs identity: single-branch full-envelope AlignSubtree ⇒ logHR ≈ 0
 *       (alignBranch is a Gibbs move; the corrupted target ratio breaks it).
 *
 * Both are exercised for the single-rate LG model AND a +Γ4 rate mixture
 * (evaluated on observed-alphabet data — the simulation uses base params so the
 * leaves carry observed residues, the way real data does).
 */
import * as fs from 'fs';
import * as path from 'path';
import { AlignSubtree, makeTKFLogLikelihood } from '../mcmc';
import { TKF92Params, TKF92IndelParams, tkf92ParamsFromState } from '../tkf';
import { denseRateMatrixFromJSON } from '../submat';
import { parseNewick, parseBranch, GetTreeNodes, degree, Node } from '../tree';
import { SimulateHistory } from '../simulator';
import { seededRNG, mersenneTwisterRNG, forkRng } from '../rng';
import { StateSlot } from '../priors';
import { History } from '../history';

const lgJson = JSON.parse(fs.readFileSync(path.join(__dirname, '__data__', 'lg.json'), 'utf8'));
const indel: TKF92IndelParams = { lambda: 0.9, mu: 1.0, r: 0.5 };
const baseParams: TKF92Params = { sub: denseRateMatrixFromJSON(lgJson), indel };
const gammaParams: TKF92Params = tkf92ParamsFromState(
    new Map<string, StateSlot>([
        ['rates.gammaAlpha', { kind: 'RealArray', value: [1.0] }],
        ['rates.gammaK', { kind: 'RealArray', value: [4] }],
    ]), baseParams);

// 4-leaf fixture; simulate with BASE params so leaves carry observed residues.
function buildFixture(): { h0: History; internalNodes: Node[] } {
    const { tree, branchLengths, nodeNames } = parseNewick('((a:0.5,b:0.4)e:0.3,(c:0.45,d:0.35)f:0.3)g;');
    const nameToNode = new Map<string, number>();
    const nodeToName = new Map<number, string>();
    nodeNames.forEach((name, idx) => { nameToNode.set(name, idx); nodeToName.set(idx, name); });
    const rootNode = nameToNode.get('g')!;
    for (let seed = 1; seed < 200; seed++) {
        const h = SimulateHistory(seededRNG(seed), tree, branchLengths, rootNode, { nameToNode, nodeToName }, baseParams);
        const internalSum = [...GetTreeNodes(h.tree)].filter(n => degree(n, h.tree) !== 1)
            .reduce((s, n) => s + h.seqLen.get(n)!, 0);
        if (internalSum >= 25) {
            const internalNodes = [...GetTreeNodes(h.tree)].filter(n => degree(n, h.tree) !== 1);
            return { h0: h, internalNodes };
        }
    }
    throw new Error('buildFixture: no seed produced a non-trivial internal alignment');
}

const { h0 } = buildFixture();
const branches = [...h0.tree];

// Generate a sequence of same-tree histories by single-branch full-envelope
// realignment (alignment-only ⇒ identical topology + branch lengths, but a
// freshly-built History object whose GetTreeNodes order — and thus the unstable
// rootNode — differs from h0).  These are exactly the histories that collide on
// the cache key.
async function realignSequence(params: TKF92Params): Promise<History[]> {
    const seq: History[] = [h0];
    for (let t = 0; t < 8; t++) {
        const [a, b] = parseBranch(branches[t % branches.length]);
        const [hPrime, logHR] = await AlignSubtree(
            forkRng(mersenneTwisterRNG(1000 + t)), new Set([a, b]), a, [b], h0, Infinity, params);
        if (Number.isFinite(logHR)) seq.push(hPrime);
    }
    return seq;
}

describe.each([
    ['single-rate LG', baseParams],
    ['+Γ4 (α=1)', gammaParams],
] as const)('prefels-cache consistency — %s', (_label, params) => {
    it('shared-closure lik(h) == fresh-closure lik(h) for every same-tree history', async () => {
        const histories = await realignSequence(params);
        // Oracle: a brand-new closure per history, single eval — its cache holds
        // only that history's own (correct) prefels, so it cannot be corrupted.
        const oracle: number[] = [];
        for (const h of histories) oracle.push(await makeTKFLogLikelihood(params)(h));

        // Under test: ONE shared closure, evaluate the whole sequence in order.
        // The cache accumulates entries across the same-tree histories.
        const sharedLik = makeTKFLogLikelihood(params);
        const shared: number[] = [];
        for (const h of histories) shared.push(await sharedLik(h));

        for (let i = 0; i < histories.length; i++) {
            expect(Number.isFinite(oracle[i])).toBe(true);
            // Tight: same tier (WASM f64), the only difference is the cache.
            expect(Math.abs(shared[i] - oracle[i])).toBeLessThan(1e-6);
        }
    }, 120000);

    it('single-branch full-envelope AlignSubtree is Gibbs (logHR ≈ 0)', async () => {
        let maxAbs = 0;
        let count = 0;
        for (let t = 0; t < branches.length; t++) {
            const [a, b] = parseBranch(branches[t]);
            const [, logHR] = await AlignSubtree(
                forkRng(mersenneTwisterRNG(7000 + t)), new Set([a, b]), a, [b], h0, Infinity, params);
            if (!Number.isFinite(logHR)) continue;
            maxAbs = Math.max(maxAbs, Math.abs(logHR));
            count++;
        }
        expect(count).toBeGreaterThan(2);
        // Gibbs: the full M-H acceptance ratio must telescope to 0.
        expect(maxAbs).toBeLessThan(1e-6);
    }, 120000);
});
