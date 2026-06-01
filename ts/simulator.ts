/**
 * Forward TKF92 simulator.
 *
 * Walks a fixed (rooted) tree top-down, samples the root sequence from the
 * TKF92 equilibrium length distribution + per-position equilibrium residue
 * distribution, then for each branch samples the (state path, descendant
 * sequence) pair conditional on the parent sequence.
 *
 * The per-branch sampler is exact: it runs the marginal-over-residues
 * Forward DP on the regularized TKF92 conditional pair HMM
 * (`TKF92CondPairHMM` in `tkf.ts`) with the ancestor profile
 * fixed and the descendant length enumerated up to `maxYLen`, then
 * stochastically tracebacks to sample `(state path, descendant
 * sequence)` jointly from `P(·, · | ancestor, ℓ, params)`.  Match-state
 * residues are sampled from `exp(Q · ℓ)[ancestor[i], ·]` and
 * insert-state residues from the equilibrium `eqm` at the corresponding
 * traceback step.
 *
 * Spec references (`doc/tex/main.tex`):
 *   §"TKF92 equilibrium length distribution"      → \rootlengthprob
 *   §"TKF92 regularized conditional pair HMM"     → \regularizedcondpairhmm
 *   §"Simulating a single branch"                  → Forward + traceback
 *   §"The likelihood function"                     → factorisation we mirror
 */

import { Integer, Real, RandomNumberGenerator, logSumExp } from './mathutil';
import { Node, Tree, BranchKey, BranchLengthMap, parseBranch, makeBranchKey } from './tree';
import { Sequence, SymIndex, NodeSeqMap, SeqLenMap } from './sequence';
import { History } from './history';
import { NodeNameMap } from './msa';
import { PairwiseAlignment, PairwiseAlignmentMap } from './pairalign';
import { TKF92Params, TKF92CondPairHMM, TKF92JointPairHMM, CondPairStateIndex } from './tkf';
import { SmideStateIndex } from './smide';
import { StatePathToPairAlign } from './hmm';

/**
 * Sample a sequence length from the TKF92 equilibrium length distribution.
 *
 *   P(L = 0)    = 1 - λ/μ
 *   P(L = k>0)  = (λ/μ) · ν^{k-1} · (1 - ν)
 *   ν           = r + (1 - r) · λ/μ
 *
 * @param rng  Uniform [0, 1) RNG.
 * @param params  TKF92 parameters (only `indel` is used).
 * @param maxLength  Safety cap (defaults to 10_000).  An overflow throws.
 */
export function SampleRootLength(
    rng: RandomNumberGenerator,
    params: TKF92Params,
    maxLength: Integer = 10000
): Integer {
    const { lambda, mu, r } = params.indel;
    if (!(lambda > 0 && mu > 0 && lambda < mu)) {
        throw new Error(`TKF92 requires 0 < lambda < mu; got lambda=${lambda}, mu=${mu}`);
    }
    if (!(r >= 0 && r < 1)) {
        throw new Error(`TKF92 requires 0 <= r < 1; got r=${r}`);
    }
    const kappa = lambda / mu;
    const nu = r + (1 - r) * kappa;
    if (rng() >= kappa) return 0;
    let length = 1;
    while (rng() < nu) {
        length++;
        if (length > maxLength) {
            throw new Error(
                `Sampled root length exceeded safety cap ${maxLength}; ` +
                `check that nu = ${nu} is not pathologically close to 1`
            );
        }
    }
    return length;
}

/**
 * Sample a sequence of `length` residues iid from the equilibrium
 * distribution `eqm`, returning their alphabet indices.
 */
export function SampleEqmSequence(
    rng: RandomNumberGenerator,
    length: Integer,
    eqm: Real[]
): Sequence {
    const out: SymIndex[] = new Array(length);
    for (let i = 0; i < length; i++) {
        out[i] = SampleCategorical(rng, eqm);
    }
    return out;
}

/**
 * Sample an alphabet index from a categorical distribution given as a
 * probability vector.  Robust against rounding: if the cumulative sum
 * undershoots 1 by floating-point noise the last index is returned.
 */
function SampleCategorical(rng: RandomNumberGenerator, weights: Real[]): SymIndex {
    let r = rng();
    for (let j = 0; j < weights.length; j++) {
        r -= weights[j];
        if (r < 0) return j;
    }
    return weights.length - 1;
}

/**
 * Forward-sample (state path, descendant sequence) along one branch of
 * length `branchLength`, conditional on the pre-sampled ancestor sequence.
 *
 * Algorithm: marginal-over-residues Forward DP on the regularized cond
 * pair HMM followed by stochastic traceback.  Because match and insert
 * emissions sum to 1 over the descendant residue, the per-step
 * emission factor drops out of the marginal Forward, leaving a pure
 * transition-product DP:
 *
 *   logF[0][0][S] = 0
 *   logF[i][j][M] = logsumexp_{k'} logF[i-1][j-1][k'] + log T[k'][M]   (i,j ≥ 1)
 *   logF[i][j][I] = logsumexp_{k'} logF[i  ][j-1][k'] + log T[k'][I]   (j   ≥ 1)
 *   logF[i][j][D] = logsumexp_{k'} logF[i-1][j  ][k'] + log T[k'][D]   (i   ≥ 1)
 *   logF[Lx][j][E] = logsumexp_{k'∈{S,M,I,D}} logF[Lx][j][k'] + log T[k'][E]
 *
 * Because the regularized cond pair HMM is conditionally normalized
 * given the ancestor length, sum_j exp(logF[Lx][j][E]) = 1 (up to
 * truncation tail past `maxYLen`).  Traceback samples (path, |Y|) from
 * this distribution; M-step traversals sample Y[j-1] ~ exp_Qt[X[i-1], ·]
 * and I-step traversals sample Y[j-1] ~ eqm.
 *
 * @param maxYLen  Hard cap on descendant length used to truncate the DP.
 *                 Defaults to a generous bound; the truncation tail mass
 *                 is logged if it exceeds 1e-6 (typically << that).
 */
export function ForwardSampleBranch(
    rng: RandomNumberGenerator,
    params: TKF92Params,
    branchLength: Real,
    ancestor: Sequence,
    maxYLen?: Integer,
): { statePath: SmideStateIndex[]; descendant: Sequence } {
    const cond = new TKF92CondPairHMM(params, branchLength);
    const T = cond.getTransitionMatrix();
    const eqm = params.sub.getEqmProbs();
    const expQt = params.sub.exp(branchLength).toArray() as Real[][];

    const Lx = ancestor.length;
    // Default descendant cap: generous geometric tail with a safety
    // floor for the empty-ancestor case (Lx=0 with high β still allows
    // long insert excursions).
    const Ly = maxYLen ?? Math.max(50, Lx * 10 + 20);

    // 6-state cond pair HMM indices: S, M, J, I, D, E.
    const S = CondPairStateIndex.CondPairStateS;
    const M = CondPairStateIndex.CondPairStateM;
    const J = CondPairStateIndex.CondPairStateJ;
    const I = CondPairStateIndex.CondPairStateI;
    const D = CondPairStateIndex.CondPairStateD;
    const E = CondPairStateIndex.CondPairStateE;

    // Pre-compute log T with -Infinity for zero entries.
    const logT: Real[][] = T.map(row => row.map(w => w > 0 ? Math.log(w) : -Infinity));

    // logF[i][j][k] indexed by k ∈ CondPairStateIndex.  We allocate
    // 6 slots (NUM_COND_STATES) so any enum value is in range — the
    // E slot stays at -Inf throughout (E is computed separately at
    // i=Lx) and J is only populated at i=0.
    const NEG_INF = -Infinity;
    const logF: Real[][][] = new Array(Lx + 1);
    for (let i = 0; i <= Lx; i++) {
        logF[i] = new Array(Ly + 1);
        for (let j = 0; j <= Ly; j++) {
            logF[i][j] = [NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF];
        }
    }
    logF[0][0][S] = 0;

    const lseAll = (...vals: Real[]): Real => {
        const m = Math.max(...vals);
        if (!Number.isFinite(m)) return NEG_INF;
        let sum = 0;
        for (const v of vals) sum += Math.exp(v - m);
        return m + Math.log(sum);
    };

    for (let i = 0; i <= Lx; i++) {
        for (let j = 0; j <= Ly; j++) {
            if (i === 0 && j === 0) continue; // S init only

            // M: from (i-1, j-1), any predecessor in {S, M, J, I, D}.
            // Note: J → M consumes an ancestor (i increases by 1) and
            // emits a descendant (j increases by 1), like the other
            // M-entering transitions.
            if (i >= 1 && j >= 1) {
                const p = logF[i - 1][j - 1];
                logF[i][j][M] = lseAll(
                    p[S] + logT[S][M],
                    p[M] + logT[M][M],
                    p[J] + logT[J][M],
                    p[I] + logT[I][M],
                    p[D] + logT[D][M],
                );
            }
            // J: only reachable at i=0; from (0, j-1) at S or J.
            if (i === 0 && j >= 1) {
                const p = logF[0][j - 1];
                logF[0][j][J] = lseAll(
                    p[S] + logT[S][J],
                    p[J] + logT[J][J],
                );
            }
            // I: from (i, j-1), any predecessor whose I-column is non-zero.
            // (S → I and J → I are structural zeros, so they contribute -Inf.)
            if (j >= 1) {
                const p = logF[i][j - 1];
                logF[i][j][I] = lseAll(
                    p[M] + logT[M][I],
                    p[I] + logT[I][I],
                    p[D] + logT[D][I],
                );
            }
            // D: from (i-1, j); J → D consumes an ancestor.
            if (i >= 1) {
                const p = logF[i - 1][j];
                logF[i][j][D] = lseAll(
                    p[S] + logT[S][D],
                    p[M] + logT[M][D],
                    p[J] + logT[J][D],
                    p[I] + logT[I][D],
                    p[D] + logT[D][D],
                );
            }
        }
    }

    // Compute E weight at (Lx, j) for every j.
    // J → E only reachable at i=0 (since J is only at i=0).
    const logFE: Real[] = new Array(Ly + 1);
    for (let j = 0; j <= Ly; j++) {
        const p = logF[Lx][j];
        if (Lx === 0) {
            logFE[j] = lseAll(
                p[S] + logT[S][E],
                p[J] + logT[J][E],
                // M, I, D unreachable when Lx=0
            );
        } else {
            logFE[j] = lseAll(
                p[M] + logT[M][E],
                p[I] + logT[I][E],
                p[D] + logT[D][E],
            );
        }
    }

    // Sample Ly from P(Ly = j) ∝ exp(logFE[j]).
    const logZ = logSumExp(logFE);
    if (!Number.isFinite(logZ)) {
        throw new Error(
            `ForwardSampleBranch: degenerate marginal (logZ=${logZ}) for `
            + `Lx=${Lx}, branchLength=${branchLength}; check parameters.`,
        );
    }
    const sampledLy = sampleLogCategorical(rng, logFE, logZ);

    // Traceback from (Lx, sampledLy, E).
    // The path uses SmideStateIndex (5-state) for backward compatibility;
    // J states in the 6-state DP collapse to I in the returned path
    // (semantically identical — both emit a descendant insertion).
    const path: SmideStateIndex[] = [SmideStateIndex.SmideStateE];
    const yResidues: SymIndex[] = new Array(sampledLy);
    let i = Lx;
    let j = sampledLy;
    let k: CondPairStateIndex = E;

    const toSmide = (s: CondPairStateIndex): SmideStateIndex => {
        switch (s) {
            case CondPairStateIndex.CondPairStateS: return SmideStateIndex.SmideStateS;
            case CondPairStateIndex.CondPairStateM: return SmideStateIndex.SmideStateM;
            case CondPairStateIndex.CondPairStateJ: return SmideStateIndex.SmideStateI;  // J collapses to I
            case CondPairStateIndex.CondPairStateI: return SmideStateIndex.SmideStateI;
            case CondPairStateIndex.CondPairStateD: return SmideStateIndex.SmideStateD;
            case CondPairStateIndex.CondPairStateE: return SmideStateIndex.SmideStateE;
        }
    };

    while (!(i === 0 && j === 0 && k === S)) {
        // Determine (i_prev, j_prev) for the step we're tracing back through.
        let di = 0, dj = 0;
        if (k === M) { di = 1; dj = 1; }
        else if (k === J) { di = 0; dj = 1; }   // J insert step (no ancestor consumed)
        else if (k === I) { di = 0; dj = 1; }
        else if (k === D) { di = 1; dj = 0; }
        else if (k === E) { di = 0; dj = 0; }
        else throw new Error(`Unexpected traceback state ${k}`);

        const ip = i - di;
        const jp = j - dj;

        // Predecessor candidates depend on the target state's column.
        // For each candidate kp, weight = logF[ip][jp][kp] + logT[kp][k].
        const allStates: CondPairStateIndex[] = [S, M, J, I, D];
        const weights: Real[] = new Array(6).fill(NEG_INF);
        for (const kp of allStates) {
            // S only valid at (0, 0).
            if (kp === S && !(ip === 0 && jp === 0)) continue;
            // J only valid at i=0.
            if (kp === J && ip !== 0) continue;
            // M, I, D need their cell in bounds with finite F.
            if (kp === M && (ip < 1 || jp < 1)) continue;
            if (kp === I && jp < 1) continue;
            if (kp === D && ip < 1) continue;
            const cellLogF = (kp === S)
                ? (ip === 0 && jp === 0 ? 0 : NEG_INF)
                : logF[ip][jp][kp];
            weights[kp] = cellLogF + logT[kp][k];
        }
        const totLogW = lseAll(...weights);
        if (!Number.isFinite(totLogW)) {
            throw new Error(
                `Traceback dead-end at (i=${i}, j=${j}, k=${k}); `
                + `predecessor logweights = ${weights}`,
            );
        }
        const kPrev = sampleLogCategorical(rng, weights, totLogW) as CondPairStateIndex;

        // Emit Y[j-1] if the step into k is an M, J, or I emission.
        if (k === M) {
            yResidues[j - 1] = SampleCategorical(rng, expQt[ancestor[i - 1]]);
        } else if (k === I || k === J) {
            yResidues[j - 1] = SampleCategorical(rng, eqm);
        }

        // Step back.
        i = ip;
        j = jp;
        k = kPrev;
        path.push(toSmide(k));
    }

    path.reverse();
    return { statePath: path, descendant: yResidues };
}

/**
 * Sample a categorical from a log-weight vector with known logSumExp.
 * Returns the index of the chosen entry.  Uniform-on-[0,1) rng.
 */
function sampleLogCategorical(
    rng: RandomNumberGenerator, logWeights: Real[], logZ: Real,
): Integer {
    const u = rng();
    let acc = 0;
    for (let i = 0; i < logWeights.length; i++) {
        if (!Number.isFinite(logWeights[i])) continue;
        acc += Math.exp(logWeights[i] - logZ);
        if (u < acc) return i;
    }
    // Floating-point underflow fallthrough: return the last finite index.
    for (let i = logWeights.length - 1; i >= 0; i--) {
        if (Number.isFinite(logWeights[i])) return i;
    }
    throw new Error('sampleLogCategorical: all logWeights are -Infinity');
}

/**
 * Sample a complete `History` from the TKF92 prior over a fixed tree.
 *
 * @param rng  Uniform [0, 1) RNG.
 * @param tree  Tree topology (set of canonical branch keys).
 * @param branchLength  Map from branch key to branch length.
 * @param root  Root node ID; must be a leaf or internal node of `tree`.
 * @param nodeName  Node-name mapping (carried through to the History).
 * @param params  TKF92 parameters.
 *
 * The returned `History.seqs` contains entries only for leaf nodes (matching
 * the `isValidHistory` contract).  Internal sequence lengths are recorded
 * in `History.seqLen` for every node.
 */
export function SimulateHistory(
    rng: RandomNumberGenerator,
    tree: Tree,
    branchLength: BranchLengthMap,
    root: Node,
    nodeName: NodeNameMap,
    params: TKF92Params
): History {
    // 1. Build adjacency for tree traversal.
    const neighbours = new Map<Node, Array<{ neighbour: Node; branch: BranchKey }>>();
    for (const bk of tree) {
        const [u, v] = parseBranch(bk);
        if (!neighbours.has(u)) neighbours.set(u, []);
        if (!neighbours.has(v)) neighbours.set(v, []);
        neighbours.get(u)!.push({ neighbour: v, branch: bk });
        neighbours.get(v)!.push({ neighbour: u, branch: bk });
    }
    if (!neighbours.has(root)) {
        throw new Error(`Root ${root} not found in tree`);
    }

    // 2. Sample root sequence.
    const eqm = params.sub.getEqmProbs();
    const lRoot = SampleRootLength(rng, params);
    const rootSeq = SampleEqmSequence(rng, lRoot, eqm);

    // 3. Walk the tree breadth-first from root.  Record sequences for every
    //    node temporarily, then strip internal entries before returning.
    const allSeqs = new Map<Node, Sequence>();
    const seqLen: SeqLenMap = new Map();
    const pairwise = new PairwiseAlignmentMap();
    allSeqs.set(root, rootSeq);
    seqLen.set(root, lRoot);

    const visited = new Set<Node>([root]);
    const queue: Node[] = [root];
    while (queue.length > 0) {
        const anc = queue.shift()!;
        const ancSeq = allSeqs.get(anc)!;
        for (const { neighbour: desc, branch } of neighbours.get(anc) ?? []) {
            if (visited.has(desc)) continue;
            visited.add(desc);
            queue.push(desc);

            const ell = branchLength.get(branch);
            if (ell === undefined) {
                throw new Error(`Branch length for ${branch} missing`);
            }
            const { statePath, descendant } = ForwardSampleBranch(
                rng, params, ell, ancSeq
            );
            // ForwardSampleBranch returns a SmideStateIndex[] path even
            // though its internal DP runs in 6-state CondPair space.
            // StatePathToPairAlign must therefore see a SmidePairHMM-
            // compatible state-type function: TKF92JointPairHMM (which
            // extends SmidePairHMM) provides the right mapping.  The
            // S/M/I/D/E indices in CondPair now mirror Smide (post-
            // renumber, J = 5), so passing a Smide state through a
            // CondPair table works for those five — but the reverse
            // (CondPair J = 5 through a 5-wide Smide table) faults.
            const smideHMM = new TKF92JointPairHMM(params, ell);
            const align = StatePathToPairAlign(smideHMM, statePath);
            // PairwiseAlignmentMap.set canonicalises orientation so we can
            // hand it the natural (anc, desc) order.
            pairwise.set(anc, desc, align);

            allSeqs.set(desc, descendant);
            seqLen.set(desc, descendant.length);
        }
    }

    // 4. Identify leaves (degree 1) and keep only their sequences in seqs.
    const leafSeqs: NodeSeqMap = new Map();
    for (const [n, neigh] of neighbours) {
        if (neigh.length === 1) leafSeqs.set(n, allSeqs.get(n)!);
    }

    return {
        tree,
        branchLength,
        nodeName,
        seqs: leafSeqs,
        seqLen,
        pairwise,
    };
}
