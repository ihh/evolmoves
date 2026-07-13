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
 * (`TKF92JointPairHMM` in `tkf.ts`) with the ancestor profile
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

import { Integer, Real, RandomNumberGenerator, logSumExp , Util } from './mathutil';
import { Node, Tree, BranchKey, BranchLengthMap, parseBranch, makeBranchKey } from './tree';
import { Sequence, SymIndex, NodeSeqMap, SeqLenMap } from './sequence';
import { History } from './history';
import { NodeNameMap } from './msa';
import { PairwiseAlignment, PairwiseAlignmentMap } from './pairalign';
import { TKF92Params, TKF92JointPairHMM } from './tkf';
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
    // Post-strip-J refactor: use the 5-state TKF92 joint pair HMM
    // directly.  Conditioning on the ancestor sequence cancels the
    // singlet's contribution, so the conditional distribution
    // P(state path, Y | ancestor) sampled via stochastic traceback
    // is the same as it would have been with the (removed) 6-state
    // conditional pair HMM, up to an overall (ancestor-only) factor.
    const joint = new TKF92JointPairHMM(params, branchLength);
    const logT = joint.getLogTransitionMatrix();
    const eqm = params.sub.getEqmProbs();
    // Per-block exp(Q·t): one bs×bs block per site class, NEVER assembling the
    // (C·bs)×(C·bs) augmented matrix (it is block-diagonal — off-block entries
    // are structurally zero).  Under a block-diagonal Q a residue in class c
    // stays in class c, so the M-emission samples within the ancestor residue's
    // own block, then offsets back to the augmented index.  Because the omitted
    // off-block entries are exact zeros (they contribute nothing to the
    // categorical CDF), the within-block draw is bit-identical to the legacy
    // full-row draw and consumes the same single RNG draw.
    const expBlocks = params.sub
        .expBlocks(branchLength)
        .map((m) => m.toArray() as Real[][]);
    const subBlockSize = expBlocks[0].length;

    const Lx = ancestor.length;

    // 5-state SMIDE indices.
    const S = SmideStateIndex.SmideStateS;
    const M = SmideStateIndex.SmideStateM;
    const I = SmideStateIndex.SmideStateI;
    const D = SmideStateIndex.SmideStateD;
    const E = SmideStateIndex.SmideStateE;
    const NEG_INF = -Infinity;

    const lseAll = (...vals: Real[]): Real => {
        const m = Math.max(...vals);
        if (!Number.isFinite(m)) return NEG_INF;
        let sum = 0;
        for (const v of vals) sum += Util.exp(v - m);
        return m + Util.log(sum);
    };

    // Marginal-over-residues Forward DP truncated at descendant length Ly.  logF[i][j][k] for
    // k ∈ {S,M,I,D,E}; E computed separately at i=Lx (stays −∞ during the main fill).  Returns the
    // matrix (kept for the traceback), the per-length E-weights logFE, their logSumExp logZ, and the
    // boundary-cell mass (the tail that a Ly-truncated window drops).
    const buildDP = (Ly: Integer): { logF: Real[][][]; logFE: Real[]; logZ: Real; boundaryProb: Real } => {
        const logF: Real[][][] = new Array(Lx + 1);
        for (let i = 0; i <= Lx; i++) {
            logF[i] = new Array(Ly + 1);
            for (let j = 0; j <= Ly; j++) logF[i][j] = [NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF];
        }
        logF[0][0][S] = 0;
        for (let i = 0; i <= Lx; i++) {
            for (let j = 0; j <= Ly; j++) {
                if (i === 0 && j === 0) continue; // S init only
                // M: from (i-1, j-1), any predecessor in {S, M, I, D}.
                if (i >= 1 && j >= 1) {
                    const p = logF[i - 1][j - 1];
                    logF[i][j][M] = lseAll(p[S] + logT[S][M], p[M] + logT[M][M], p[I] + logT[I][M], p[D] + logT[D][M]);
                }
                // I: from (i, j-1), any predecessor.
                if (j >= 1) {
                    const p = logF[i][j - 1];
                    logF[i][j][I] = lseAll(p[S] + logT[S][I], p[M] + logT[M][I], p[I] + logT[I][I], p[D] + logT[D][I]);
                }
                // D: from (i-1, j), any predecessor.
                if (i >= 1) {
                    const p = logF[i - 1][j];
                    logF[i][j][D] = lseAll(p[S] + logT[S][D], p[M] + logT[M][D], p[I] + logT[I][D], p[D] + logT[D][D]);
                }
            }
        }
        // E weight at (Lx, j) for every j.  At Lx=0 only S and I reach it; for Lx≥1 add M/D.
        const logFE: Real[] = new Array(Ly + 1);
        for (let j = 0; j <= Ly; j++) {
            const p = logF[Lx][j];
            logFE[j] = (Lx === 0)
                ? lseAll(p[S] + logT[S][E], p[I] + logT[I][E])
                : lseAll(p[M] + logT[M][E], p[I] + logT[I][E], p[D] + logT[D][E]);
        }
        const logZ = logSumExp(logFE);
        const boundaryProb = (Number.isFinite(logFE[Ly]) && Number.isFinite(logZ))
            ? Util.exp(logFE[Ly] - logZ) : 0;
        return { logF, logFE, logZ, boundaryProb };
    };

    // E4 (audit, 2026-07-13): eliminate the SILENT truncation of the descendant-length tail.  The old
    // fixed window Math.max(50, Lx*10+20) truncated the geometric tail on long branches, biasing SBC /
    // synthetic ground truth toward shorter descendants (a hidden result-shaping default — the shape the
    // audit set out to remove).  Instead GROW the window until the boundary-cell mass is numerically
    // negligible (< 1e-12) — a self-sizing, genuinely generous maxYLen — and only THROW if even a huge
    // window stays binding (a true κ→1 length-runaway, μ≤λ ⇒ no finite mean length; "a throw is a bug
    // signal").  Growing only adds ~zero-mass tail cells, so the sampled draw is unchanged for any seed
    // whose length quantile fell inside the old window (bit-neutral except in the far tail it now reaches).
    // An explicit caller-supplied maxYLen is honored verbatim (the caller then owns the window).
    const ABS_LY_CAP = 200000;
    let Ly = maxYLen ?? Math.max(50, Lx * 10 + 20);
    let dp = buildDP(Ly);
    if (maxYLen === undefined) {
        while (dp.boundaryProb > 1e-12 && Ly < ABS_LY_CAP) {
            Ly = Math.min(ABS_LY_CAP, Ly * 2);
            dp = buildDP(Ly);
        }
    }
    const { logF, logFE, logZ } = dp;
    if (!Number.isFinite(logZ)) {
        throw new Error(
            `ForwardSampleBranch: degenerate marginal (logZ=${logZ}) for `
            + `Lx=${Lx}, branchLength=${branchLength}; check parameters.`,
        );
    }
    if (dp.boundaryProb > 1e-9) {
        throw new Error(
            `ForwardSampleBranch: descendant-length window Ly=${Ly} still binding (boundary mass `
            + `${dp.boundaryProb.toExponential(2)}) after growth to the ${ABS_LY_CAP} cap for Lx=${Lx}, `
            + `branchLength=${branchLength} — the TKF92 descendant-length distribution has no finite mean `
            + `(κ=λ/μ→1 length-runaway regime). Check the indel parameters.`,
        );
    }
    const sampledLy = sampleLogCategorical(rng, logFE, logZ);

    // Traceback from (Lx, sampledLy, E).  Path entries are SmideStateIndex
    // values directly (the post-strip-J 5-state form).
    const path: SmideStateIndex[] = [SmideStateIndex.SmideStateE];
    const yResidues: SymIndex[] = new Array(sampledLy);
    let i = Lx;
    let j = sampledLy;
    let k: SmideStateIndex = E;

    while (!(i === 0 && j === 0 && k === S)) {
        // Determine (i_prev, j_prev) for the step we're tracing back through.
        let di = 0, dj = 0;
        if (k === M) { di = 1; dj = 1; }
        else if (k === I) { di = 0; dj = 1; }
        else if (k === D) { di = 1; dj = 0; }
        else if (k === E) { di = 0; dj = 0; }
        else throw new Error(`Unexpected traceback state ${k}`);

        const ip = i - di;
        const jp = j - dj;

        // Predecessor candidates: S (only at (0,0)), M, I, D.
        const allStates: SmideStateIndex[] = [S, M, I, D];
        const weights: Real[] = new Array(5).fill(NEG_INF);
        for (const kp of allStates) {
            if (kp === S && !(ip === 0 && jp === 0)) continue;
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
        const kPrev = sampleLogCategorical(rng, weights, totLogW) as SmideStateIndex;

        // Emit Y[j-1] if the step into k is a sub-emission.
        if (k === M) {
            const anc = ancestor[i - 1];
            const blk = Math.floor(anc / subBlockSize);
            const off = blk * subBlockSize;
            yResidues[j - 1] = off + SampleCategorical(rng, expBlocks[blk][anc - off]);
        } else if (k === I) {
            yResidues[j - 1] = SampleCategorical(rng, eqm);
        }

        // Step back.
        i = ip;
        j = jp;
        k = kPrev;
        path.push(k);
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
        acc += Util.exp(logWeights[i] - logZ);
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
    params: TKF92Params,
    /** Optional hard absolute cap on EVERY node's sequence length
     *  (leaf and internal alike).  When set, rejection-sample the
     *  entire history until every node's seq has length ≤
     *  `maxSeqLength`; each rejected attempt consumes more state from
     *  `rng` (the seed remains deterministic).
     *
     *  Pair this with `MCMCConfig.maxSeqLength` set to THE SAME value
     *  in the chain that conditions on the truth — then both target
     *  the identical truncated TKF92 prior `p(history) · I{max_n L_n ≤
     *  cap}` and SBC validity is preserved exactly (Talts theorem
     *  applies to the truncated model).  See
     *  [[simulator-leaf-length-cap]] for rationale.
     *
     *  Defaults to undefined (no cap; back-compatible). */
    maxSeqLength?: Integer,
    /** Optional ceiling on rejection-sampling attempts before throwing.
     *  Default 1000; tighten if you want to surface params with crazy
     *  acceptance fractions. */
    maxResampleAttempts: Integer = 1000,
): History {
    if (maxSeqLength !== undefined) {
        for (let attempt = 0; attempt < maxResampleAttempts; attempt++) {
            const h = simulateHistoryOnce(rng, tree, branchLength, root, nodeName, params);
            let ok = true;
            for (const len of h.seqLen.values()) {
                if (len > maxSeqLength) { ok = false; break; }
            }
            if (ok) return h;
        }
        throw new Error(`SimulateHistory: rejection-sampling for maxSeqLength=${maxSeqLength} exceeded ${maxResampleAttempts} attempts; check params for unreasonable acceptance fraction.`);
    }
    return simulateHistoryOnce(rng, tree, branchLength, root, nodeName, params);
}

function simulateHistoryOnce(
    rng: RandomNumberGenerator,
    tree: Tree,
    branchLength: BranchLengthMap,
    root: Node,
    nodeName: NodeNameMap,
    params: TKF92Params,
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
