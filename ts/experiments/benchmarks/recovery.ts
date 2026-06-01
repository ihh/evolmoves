/**
 * Tier 2.1 — synthetic recovery harness (truth-init flavour).
 *
 * Per replicate:
 *   1. Generate a random rooted bifurcating tree on `nLeaves` leaves.
 *   2. Draw branch lengths uniformly from the simplex with total
 *      `treeHeight` (sum-preserving, matching the manifold PGA/PG
 *      explore — see `experiments/sbc.ts`).
 *   3. Build TKF92 params (DNA alphabet only for now).
 *   4. `SimulateHistory(rng, ...)` to produce the truth history.
 *   5. Run MCMC starting from the truth history.
 *   6. Compute recovery metrics on post-burn-in thinned samples:
 *        - `pTruthTopology`: fraction of samples whose unrooted topology
 *           matches truth (RF distance = 0).
 *        - `pBranchLenCI`: fraction of truth branches whose length
 *           falls inside the chain's 95% credible interval.
 *        - `pAlignColumn`: fraction of truth MSA columns whose leaf
 *           bit-vector occurs in any post-burn-in MSA's column set
 *           (set-membership soft SP score).
 *
 * This is a "truth-init" harness: it tests stationarity (does the chain
 * stay near the truth?), not initial-condition recovery (could the chain
 * find the truth from a sensible NJ init?).  See §3.1 of
 * `doc/plans/experimental-plan.md`.
 */

import { Integer, Real, sampleUniformSimplex, logSumExp } from '../../mathutil';
import { Node, Tree, BranchKey, BranchLengthMap, makeBranchKey, treeToNewick } from '../../tree';
import { NodeNameMap, MSA, MSAColumn } from '../../msa';
import { History, BuildMSA } from '../../history';
import { TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { Alphabet, createDummyAlphabetMapping } from '../../sequence';
import { MCMCConfig, MCMCMoveWeights, runMCMC } from '../../mcmc-runner';
import { SimulateHistory } from '../../simulator';
import { robinsonFouldsDistance } from '../../diagnostics';
import { makeTKFLogLikelihood } from '../../mcmc';
import { seededRNG } from '../../rng';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

/** TKF92 params builder.  DNA only for now; off-diagonal substitution
 *  rate at 0.1 (matching the SBC tests' submatrix). */
export function buildDnaTkfParams(lambda: Real, mu: Real, r: Real): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda, mu, r } };
}

/**
 * Generate a random rooted bifurcating tree on `nLeaves` leaves with
 * Yule-style coalescent topology (uniform over labelled topologies).
 *
 * Leaves are numbered 0..nLeaves-1; internal nodes are nLeaves..2*nLeaves-2.
 * The root is `2 * nLeaves - 2`.  Node names: leaves get "L0", "L1", ...;
 * internals get "I0", "I1", ..., "I_{root-nLeaves}".
 */
export function randomBifurcatingTree(
    rng: () => Real, nLeaves: Integer,
): { tree: Tree; nodeName: NodeNameMap; rootNode: Node } {
    if (nLeaves < 2) throw new Error(`nLeaves must be >= 2; got ${nLeaves}`);
    const tree: Tree = new Set();
    const active: Node[] = [];
    for (let i = 0; i < nLeaves; i++) active.push(i);
    let nextInternal = nLeaves;
    while (active.length > 1) {
        const i = Math.floor(rng() * active.length);
        const ni = active[i];
        active.splice(i, 1);
        const j = Math.floor(rng() * active.length);
        const nj = active[j];
        active.splice(j, 1);
        const parent = nextInternal++;
        tree.add(makeBranchKey(ni, parent));
        tree.add(makeBranchKey(nj, parent));
        active.push(parent);
    }
    const rootNode = active[0];
    const nameToNode = new Map<string, number>();
    const nodeToName = new Map<number, string>();
    for (let i = 0; i < nLeaves; i++) {
        const name = `L${i}`;
        nameToNode.set(name, i);
        nodeToName.set(i, name);
    }
    for (let i = nLeaves; i < nextInternal; i++) {
        const name = `I${i - nLeaves}`;
        nameToNode.set(name, i);
        nodeToName.set(i, name);
    }
    return { tree, nodeName: { nameToNode, nodeToName }, rootNode };
}

export interface RecoveryConfig {
    name: string;
    description?: string;
    R: Integer;
    nLeaves: Integer;
    treeHeight: Real;
    lambda: Real;
    mu: Real;
    r: Real;
    numIterations: Integer;
    burnIn: Integer;
    thinning: Integer;
    moveWeights: MCMCMoveWeights;
    subtreeExpansionProb: Real;
    bandWidth: Integer;
    logScaleBound: Real;
    seedBase: Integer;
}

export interface RecoveryReplicate {
    replicate: Integer;
    truthNewick: string;
    truthLogLikelihood: Real;
    truthMeanSeqLen: Real;
    nPostBurnInSamples: Integer;
    pTruthTopology: Real;
    pBranchLenCI: Real;
    pAlignColumn: Real;
    elapsedMs: Real;
}

export interface RecoveryResult {
    config: RecoveryConfig;
    replicates: RecoveryReplicate[];
    elapsedMs: Real;
}

function leafBitvecKey(col: MSAColumn, leafSet: Set<Node>): string {
    const bits: string[] = [];
    for (const leaf of [...leafSet].sort((a, b) => a - b)) {
        bits.push(col.has(leaf) ? '1' : '0');
    }
    return bits.join('');
}

function quantile(sorted: Real[], q: Real): Real {
    if (sorted.length === 0) return NaN;
    const idx = q * (sorted.length - 1);
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    if (lo === hi) return sorted[lo];
    const frac = idx - lo;
    return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

export function runRecovery(config: RecoveryConfig): RecoveryResult {
    const replicates: RecoveryReplicate[] = [];
    const t0 = Date.now();
    const params = buildDnaTkfParams(config.lambda, config.mu, config.r);
    const logL = makeTKFLogLikelihood(params);

    for (let r = 0; r < config.R; r++) {
        const repT0 = Date.now();
        const truthSeed = config.seedBase + 2 * r;
        const mcmcSeed = config.seedBase + 2 * r + 1;
        const truthRng = seededRNG(truthSeed);

        const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, config.nLeaves);
        const branchKeys = Array.from(tree);
        const blDraw = sampleUniformSimplex(truthRng, branchKeys.length, config.treeHeight);
        const branchLength: BranchLengthMap = new Map();
        for (let i = 0; i < branchKeys.length; i++) branchLength.set(branchKeys[i], blDraw[i]);

        const truthHistory = SimulateHistory(
            truthRng, tree, branchLength, rootNode, nodeName, params,
        );

        // treeToNewick takes a `string[]` of node names indexed by node id,
        // not the Map<Node, string> in NodeNameMap.
        const nodeNameArr: string[] = [];
        for (const [n, name] of nodeName.nodeToName) nodeNameArr[n] = name;
        const truthNewick = treeToNewick(tree, branchLength, nodeNameArr, rootNode);
        const truthLL = logL(truthHistory);
        const seqLens = Array.from(truthHistory.seqLen.entries())
            .filter(([n]) => {
                // leaves only
                let degree = 0;
                for (const bk of tree) if (bk.startsWith(`${n},`) || bk.endsWith(`,${n}`)) degree++;
                return degree === 1;
            })
            .map(([, len]) => len);
        const meanSeqLen = seqLens.length > 0
            ? seqLens.reduce((s, v) => s + v, 0) / seqLens.length : 0;

        // Run chain starting from truth.
        const mcmcConfig: MCMCConfig = {
            seed: mcmcSeed,
            numIterations: config.numIterations,
            params,
            moveWeights: config.moveWeights,
            subtreeExpansionProb: config.subtreeExpansionProb,
            bandWidth: config.bandWidth,
            thinning: config.thinning,
            logScaleBound: config.logScaleBound,
            burnIn: config.burnIn,
        };
        const mcmcResult = runMCMC(truthHistory, mcmcConfig);
        const samples = mcmcResult.trace.sampledHistories;
        const nSamples = samples.length;

        // ---- Metric (a): fraction of samples matching truth topology. ----
        let matchTopo = 0;
        for (const h of samples) {
            const d = robinsonFouldsDistance(
                tree, rootNode, nodeName.nodeToName,
                h.tree, rootNode, h.nodeName.nodeToName,
            );
            if (d === 0) matchTopo++;
        }
        const pTruthTopology = nSamples > 0 ? matchTopo / nSamples : NaN;

        // ---- Metric (b): per-branch 95% CI coverage of truth bl. ----
        // Only meaningful on samples whose topology matches truth (so
        // branch keys are comparable).  Lookup by branch key string;
        // branches that never appear in a same-topo sample contribute
        // 0/0 to coverage (skipped).
        const truthBranches = [...tree];
        const branchSamples = new Map<BranchKey, Real[]>();
        for (const bk of truthBranches) branchSamples.set(bk, []);
        for (const h of samples) {
            const d = robinsonFouldsDistance(
                tree, rootNode, nodeName.nodeToName,
                h.tree, rootNode, h.nodeName.nodeToName,
            );
            if (d !== 0) continue;
            for (const bk of truthBranches) {
                const ell = h.branchLength.get(bk);
                if (ell !== undefined) branchSamples.get(bk)!.push(ell);
            }
        }
        let covered = 0;
        let countedBranches = 0;
        for (const [bk, arr] of branchSamples) {
            if (arr.length < 10) continue;  // not enough samples for a CI
            const truthBl = branchLength.get(bk)!;
            const sorted = [...arr].sort((a, b) => a - b);
            const lo = quantile(sorted, 0.025);
            const hi = quantile(sorted, 0.975);
            countedBranches++;
            if (truthBl >= lo && truthBl <= hi) covered++;
        }
        const pBranchLenCI = countedBranches > 0 ? covered / countedBranches : NaN;

        // ---- Metric (c): fraction of truth columns present in any sample. ----
        // "Column" = bitvector over the leaf set (1 = leaf present in column).
        // For each truth column, check whether at least one sample contains
        // a column with the same bitvector.
        const leafSet = new Set<Node>();
        for (let i = 0; i < config.nLeaves; i++) leafSet.add(i);
        const truthMSA = BuildMSA(truthHistory);
        const sampleColKeys = new Set<string>();
        for (const h of samples) {
            const msa = BuildMSA(h);
            for (const col of msa) sampleColKeys.add(leafBitvecKey(col, leafSet));
        }
        let colHits = 0;
        for (const col of truthMSA) {
            const key = leafBitvecKey(col, leafSet);
            if (sampleColKeys.has(key)) colHits++;
        }
        const pAlignColumn = truthMSA.length > 0 ? colHits / truthMSA.length : NaN;

        replicates.push({
            replicate: r,
            truthNewick,
            truthLogLikelihood: truthLL,
            truthMeanSeqLen: meanSeqLen,
            nPostBurnInSamples: nSamples,
            pTruthTopology,
            pBranchLenCI,
            pAlignColumn,
            elapsedMs: Date.now() - repT0,
        });
        // Silence unused-import warning for logSumExp until additional
        // metrics need it.
        void logSumExp;
    }

    return { config, replicates, elapsedMs: Date.now() - t0 };
}
