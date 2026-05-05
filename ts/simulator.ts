/**
 * Forward TKF92 simulator.
 *
 * Walks a fixed (rooted) tree top-down, samples the root sequence from the
 * TKF92 equilibrium length distribution + per-position equilibrium residue
 * distribution, then for each branch samples the (state path, descendant
 * sequence) pair conditional on the parent sequence.
 *
 * The per-branch sampler walks the joint TKF92 pair HMM step-wise.  Where
 * a state would emit an *ancestor* residue (M, D), the next residue from
 * the pre-sampled parent is consumed instead of resampled — this is exactly
 * the conditional pair HMM sampler (the `eqm[ω]` factor in the joint
 * emission cancels with the `eqm[ω]` factor in the marginal P(ancestor),
 * so dropping it for the M / D rows reproduces the conditional density).
 * Allowed transitions at each step are the subset of the joint HMM's
 * transitions that respect the ancestor cursor: M and D require unread
 * ancestor residues, E requires the ancestor to be fully consumed, I is
 * always allowed.  The step-wise distribution is obtained by renormalising
 * the joint transition matrix over the allowed targets.
 *
 * NOTE: this renormalisation gives a "myopic" sampler — locally correct but
 * not exactly the proper conditional P(state path | ancestor).  Sampling
 * from the proper conditional requires Forward DP + stochastic traceback
 * (with an unbounded descendant axis).  For correctness-grade work
 * (simulation-based calibration, marginal-likelihood comparison against an
 * external oracle) revisit this; for prior-predictive checks, validity
 * tests, and likelihood-compatibility checks the myopic sampler is fine.
 *
 * Spec references (`doc/tex/main.tex`):
 *   §"TKF92 equilibrium length distribution"      → \rootlengthprob
 *   §"TKF92 joint pair HMM"                        → \jointpairhmm
 *   §"TKF92 parent-child transducer"               → \conditionalpairhmm
 *   §"The likelihood function"                     → factorisation we mirror
 */

import { Integer, Real, RandomNumberGenerator } from './mathutil';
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
 * The walk uses the joint TKF92 pair HMM's transition matrix with cursor-
 * aware renormalisation; descendant residues at M states are sampled from
 * the substitution row of `exp(Q · branchLength)`, and at I states from
 * the equilibrium distribution.  See the module docstring for the
 * mathematical justification.
 */
export function ForwardSampleBranch(
    rng: RandomNumberGenerator,
    params: TKF92Params,
    branchLength: Real,
    ancestor: Sequence,
    maxSteps: Integer = 100000
): { statePath: SmideStateIndex[]; descendant: Sequence } {
    const joint = new TKF92JointPairHMM(params, branchLength);
    const t = joint.getTransitionMatrix();
    const eqm = params.sub.getEqmProbs();
    const expQt = params.sub.exp(branchLength).toArray() as Real[][];

    const lAnc = ancestor.length;
    const statePath: SmideStateIndex[] = [SmideStateIndex.SmideStateS];
    const descendant: SymIndex[] = [];
    let cursor = 0;
    let state: SmideStateIndex = SmideStateIndex.SmideStateS;

    for (let step = 0; step < maxSteps; step++) {
        // Build the local distribution over allowed next states.
        const candidates: { next: SmideStateIndex; weight: Real }[] = [];
        const tryAdd = (next: SmideStateIndex, allowed: boolean): void => {
            if (!allowed) return;
            const w = t[state][next];
            if (w > 0) candidates.push({ next, weight: w });
        };
        tryAdd(SmideStateIndex.SmideStateM, cursor < lAnc);
        tryAdd(SmideStateIndex.SmideStateI, true);
        tryAdd(SmideStateIndex.SmideStateD, cursor < lAnc);
        tryAdd(SmideStateIndex.SmideStateE, cursor === lAnc);

        if (candidates.length === 0) {
            throw new Error(
                `Forward sampler stuck: no allowed transition from state ${state} ` +
                `with cursor ${cursor}/${lAnc}.  Either the joint HMM has a zero ` +
                `row or the renormalisation excluded every option.`
            );
        }

        const totalW = candidates.reduce((s, c) => s + c.weight, 0);
        let r = rng() * totalW;
        let chosen = candidates[candidates.length - 1];
        for (const c of candidates) {
            r -= c.weight;
            if (r < 0) { chosen = c; break; }
        }

        const next = chosen.next;
        statePath.push(next);

        if (next === SmideStateIndex.SmideStateM) {
            const ancRes = ancestor[cursor];
            const descRes = SampleCategorical(rng, expQt[ancRes]);
            descendant.push(descRes);
            cursor++;
        } else if (next === SmideStateIndex.SmideStateI) {
            descendant.push(SampleCategorical(rng, eqm));
        } else if (next === SmideStateIndex.SmideStateD) {
            cursor++;
        } else if (next === SmideStateIndex.SmideStateE) {
            return { statePath, descendant };
        }
        state = next;
    }
    throw new Error(`Forward sampler did not terminate within ${maxSteps} steps`);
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
            const joint = new TKF92JointPairHMM(params, ell);
            // StatePathToPairAlign treats the path as ancestor → descendant
            // (x = ancestor cursor, y = descendant cursor).
            const align = StatePathToPairAlign(joint, statePath);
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
