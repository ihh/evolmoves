/**
 * Simulation-based calibration (SBC) for the TKF92 MCMC kernel.
 *
 * Draws `R` synthetic problems from the prior, runs MCMC on each, and
 * tallies the rank of the truth in the marginal posterior for a set of
 * scalar parameters.  Under exact sampling the pooled rank histogram is
 * uniform on `[0, posteriorSize]` (Talts et al. 2018); systematic
 * deviations point at sampler bias.
 *
 * Spec: doc/plans/experimental-plan.md §2.6.
 *
 * Per-replicate flow:
 *   1. SimulateHistory(truthRNG, tree, branch, root, names, params)
 *      → `historyTrue` (drawn from the prior).
 *   2. runMCMC(historyTrue, mcmcConfig) starting from the truth.
 *      Post-burn-in samples are draws from `P(history|leaves)`.
 *   3. For each scalar `s`, rank = #{ posteriorSample : s(post) < s(true) }
 *      + 0.5 × #{ posteriorSample : s(post) == s(true) }.
 *      Rank is normalised to `[0, 1]` by dividing by `posteriorSize`.
 *
 * Tree topology and branch lengths are held fixed; SBC here checks
 * calibration of the alignment-sampling parts of the kernel.  Adding
 * tree-topology and branch-length moves to the calibration sweep is
 * future work (the rank machinery is move-agnostic; just enable the
 * relevant moves and ranking scalars).
 */

import { Integer, Real, RandomNumberGenerator, sampleUniformSimplex } from '../mathutil';
import { Node, Tree, BranchKey, BranchLengthMap, degree, GetTreeNodes, Parent, makeBranchKey } from '../tree';
import { NodeNameMap } from '../msa';
import { History, BuildMSA } from '../history';
import { Sequence } from '../sequence';
import { TKF92Params, tkf92MarginalLengthLogProb } from '../tkf';
import { makeTKFLogLikelihoodComponents } from '../mcmc';
import {
    MCMCMoveWeights,
} from '../mcmc-runner';
import { runMCMC, MCMCConfig } from '../mcmc-runner';
import { wallClockShouldStop } from '../run-controls';
import { GpuPolicy } from '../gpu-policy';
import { SimulateHistory } from '../simulator';
import { seededRNG } from '../rng';
import { LogTargetTerm } from '../priors';
import { runReplicaMCMC, ReplicaMCMCAsyncConfig } from '../replica-mcmc';

/**
 * A topology + root + node-name bundle.  Used when SBC draws a
 * topology per replicate from a finite set; each topology must be a
 * complete labeling of the SAME leaf set so the chain's per-topology
 * sub-marginals can be compared via topology-invariant scalars (logL,
 * tree height, total length, alignment length).
 */
export interface TopologyChoice {
    tree: Tree;
    rootNode: Node;
    nodeName: NodeNameMap;
}

/**
 * A scalar function of the History — anything we want to compute a
 * rank for.  Closures over `params` (e.g. the log-likelihood) are
 * captured in the entries of `SCALARS_FACTORY` below.
 */
export type Scalar = (h: History) => Real;

/**
 * Sync joint log-likelihood scalar for SBC ranking.
 *
 * `makeTKFLogLikelihood` is async (async rollup) and CANNOT be used as a sync
 * `Scalar`: passed directly it returns a `Promise`, and the rank loop's
 * `Number.isFinite(truthValue)` guard then silently SKIPS it — emptying the
 * `logLikelihood` rank histogram, which is the primary SBC metric (so a
 * post-rollup SBC run reports nothing for logL).  `makeTKFLogLikelihoodComponents`
 * forces T=1 and returns the joint logL components; their sum IS the untempered
 * joint logL == the old sync `makeTKFLogLikelihood` value at T=1 (the temperature
 * SBC samples at), and stays synchronous.
 */
function jointLogLScalar(params: TKF92Params): Scalar {
    const comp = makeTKFLogLikelihoodComponents(params);
    return (h: History) => { const c = comp(h); return c.logIndel + c.logSub; };
}

/**
 * Default scalar set: just the joint log-likelihood at the true
 * params.  Discrete scalars (sequence length, MSA column count) and
 * even ratio-based "continuous" scalars (e.g.\ pairwise identity)
 * are ineffective on tiny fixtures where the prior produces few
 * indels and the rank computation's tie-handling forces ranks into
 * one bin.  Log-likelihood is a real-valued sum over many
 * log-probability terms and stays continuous across the small-indel
 * regime, so it is the one robust default.
 *
 * Use `richScalars` instead on a larger fixture (longer branches,
 * higher indel rates) where pairwise identity is genuinely
 * informative.
 */
export function defaultScalars(params: TKF92Params): Record<string, Scalar> {
    const logL = jointLogLScalar(params);
    return { logLikelihood: logL };
}

/**
 * Richer scalar set including mean pairwise identity across leaf
 * pairs (column-co-occupancy ratio: #columns where both leaves
 * present / #columns where either is present).  Continuous-valued
 * in [0, 1] but only informative when the prior produces alignments
 * with enough indels to avoid saturation at 1.0.  Returns NaN when
 * no leaf pair has any shared column (SBC then filters that
 * replicate).
 */
/**
 * Topology-invariant scalars for full Tier-1.6 SBC where each
 * replicate samples its own topology + branch lengths from the prior.
 * Augments `richScalars` with three structural scalars that have
 * meaningful ranks regardless of which topology the truth was drawn
 * from:
 *   - `treeHeight`: longest root-to-leaf branch-length sum
 *   - `totalBranchLength`: Σ branch lengths in the tree
 *   - `alignmentLength`: number of MSA columns
 *
 * The first two probe `TreeScaling` and `BranchSliding` correctness;
 * the third probes the indel kernel + the alignment-sampling moves.
 */
/**
 * Per-leaf log-probability under the iid-stationary null model, i.e.\
 * the infinite-branch-length limit of TKF92 where each leaf decouples
 * into an independent draw from the equilibrium length distribution
 * times per-position equilibrium emissions.  Sum over leaves gives the
 * total null log-prob of the observed leaf sequences.
 *
 *   log p_null(leaf) = log marginalLengthProb(L_leaf; λ, μ, r)
 *                    + Σ_pos log eqm[leaf_pos]
 *
 * The corresponding "signal strength" diagnostic for a true history is
 * `truthLogL − Σ_leaves log p_null(leaf)`.  Under our SBC setup (truth
 * drawn from prior, chain conditions on leaves), if this gap is small
 * or negative for a replicate, the leaves carry little information
 * beyond what iid stationary already gives — the posterior over
 * histories is broad, the chain may not converge in finite iter, and
 * the SBC rank for that replicate may be biased independently of
 * kernel correctness.  See conversation log on saturation + SBC.
 *
 * Caveat: `truthLogL` is the JOINT history likelihood (sums paths but
 * not alignments / internal seqs), so it is a LOWER BOUND on the
 * unaligned-marginal `log p(leaves | tree, bls)`.  If even this lower
 * bound exceeds the null by a lot, signal is definitely present; if
 * the bound is around zero, signal might still exist via alignment
 * uncertainty — but the bound flags that replicate as potentially
 * convergence-limited.
 */
export function iidLeafLogProb(seq: Sequence, params: TKF92Params): Real {
    const eqm = params.sub.getEqmProbs();
    let logP = tkf92MarginalLengthLogProb(seq.length, params.indel);
    for (const c of seq) logP += Math.log(eqm[c]);
    return logP;
}

/**
 * Sum of `iidLeafLogProb` over all leaves (degree-1 nodes) of the
 * history's tree.  The leaves' sequences are read from `history.seqs`.
 */
export function nullLeavesLogProb(h: History, params: TKF92Params): Real {
    let total = 0;
    for (const n of GetTreeNodes(h.tree)) {
        if (degree(n, h.tree) === 1) {
            const seq = h.seqs.get(n);
            if (seq === undefined) continue;
            total += iidLeafLogProb(seq, params);
        }
    }
    return total;
}

export function fullSBCScalars(params: TKF92Params): Record<string, Scalar> {
    const rich = richScalars(params);
    const logL = jointLogLScalar(params);
    return {
        ...rich,
        /** Per-truth signal diagnostic: log-odds of the truth history
         *  vs an iid-stationary leaves null (infinite-bl limit of the
         *  TKF92 model).  See `iidLeafLogProb`.  At chain samples this
         *  scalar shifts by the same `nullLeaves` offset as truth (since
         *  leaves are fixed across the chain), so its rank pattern is
         *  identical to `logLikelihood`'s — the diagnostic value lives
         *  in the TRUTH field of the record, not in the rank. */
        truthVsNullLogOdds: (h: History) => logL(h) - nullLeavesLogProb(h, params),
        treeHeight: (h: History) => {
            // Root convention (matches isValidHistory): root = max node.
            const allNodes = Array.from(GetTreeNodes(h.tree));
            if (allNodes.length === 0) return 0;
            const root = Math.max(...allNodes);
            // Max root-to-leaf distance via DFS, summing branchLength.
            let best = 0;
            const stack: Array<[Node, Real]> = [[root, 0]];
            while (stack.length > 0) {
                const [n, depth] = stack.pop()!;
                // Children = neighbours other than parent.  Use Parent() to
                // identify direction.
                let isLeaf = true;
                for (const m of allNodes) {
                    if (m === n) continue;
                    if (Parent(m, h.tree, root) === n) {
                        isLeaf = false;
                        const bk = makeBranchKey(m, n);
                        const ell = h.branchLength.get(bk) ?? 0;
                        stack.push([m, depth + ell]);
                    }
                }
                if (isLeaf && depth > best) best = depth;
            }
            return best;
        },
        totalBranchLength: (h: History) => {
            let total = 0;
            for (const ell of h.branchLength.values()) total += ell;
            return total;
        },
        alignmentLength: (h: History) => BuildMSA(h).length,
    };
}

export function richScalars(params: TKF92Params): Record<string, Scalar> {
    const logL = jointLogLScalar(params);
    return {
        logLikelihood: logL,
        meanPairwiseIdentity: (h: History) => {
            const msa = BuildMSA(h);
            const leaves: Node[] = [];
            for (const n of GetTreeNodes(h.tree)) {
                if (degree(n, h.tree) === 1) leaves.push(n);
            }
            let totalRatioSum = 0;
            let pairsCounted = 0;
            for (let i = 0; i < leaves.length; i++) {
                for (let j = i + 1; j < leaves.length; j++) {
                    let bothPresent = 0;
                    let eitherPresent = 0;
                    for (const col of msa) {
                        const iHere = col.has(leaves[i]);
                        const jHere = col.has(leaves[j]);
                        if (iHere && jHere) bothPresent++;
                        if (iHere || jHere) eitherPresent++;
                    }
                    if (eitherPresent > 0) {
                        totalRatioSum += bothPresent / eitherPresent;
                        pairsCounted++;
                    }
                }
            }
            if (pairsCounted === 0) return NaN;
            return totalRatioSum / pairsCounted;
        },
    };
}

export interface SBCConfig {
    /** Number of synthetic replicates. */
    R: Integer;
    /** MCMC iterations per replicate (pre-thinning). */
    numIterations: Integer;
    /** Burn-in iterations to discard. */
    burnIn: Integer;
    /** Thinning factor: keep every `thinning`-th iteration. */
    thinning: Integer;
    /** Fixed tree topology used for every replicate. */
    tree: Tree;
    /** Fixed branch lengths used for every replicate. */
    branchLength: BranchLengthMap;
    /** Node-name map matching the tree. */
    nodeName: NodeNameMap;
    /** Root node for simulation traversal. */
    rootNode: Node;
    /** TKF92 parameters used for both simulation and MCMC target. */
    params: TKF92Params;
    /** Move weights for the MCMC kernel. */
    moveWeights: MCMCMoveWeights;
    /** Subtree-expansion probability for AlignSubtree etc. */
    subtreeExpansionProb: Real;
    /** Envelope band width for alignment proposals. */
    bandWidth: Integer;
    /** Log-scale bound for the TreeScaling move (unused if weight=0). */
    logScaleBound: Real;
    /** Seed offset.  Replicate `r` uses seeds `seedBase + 2r` (truth)
     *  and `seedBase + 2r + 1` (MCMC). */
    seedBase: Integer;
    /** Optional scalar set; defaults to `defaultScalars(params)`. */
    scalars?: Record<string, Scalar>;
    /**
     * Per-replicate branch-length resampling.  When `true`, each
     * replicate draws fresh branch lengths from the uniform simplex
     * with total `Σ config.branchLength` (the "sum-preserving simplex"
     * test prior implied by PGA/PG: both moves exactly preserve the
     * total tree branch length, so the chain's stationary marginal
     * over `BranchLengthMap` lives on that simplex).
     *
     * Required when the mixed-move SBC includes `pruneGraftAlign` or
     * `pruneGraft` — otherwise the truth sits at a fixed corner of the
     * simplex while the chain wanders the whole simplex, giving a
     * manifold mismatch that fails SBC even when the kernel is
     * detailed-balance correct.
     */
    sampleBranchLengthsPerReplicate?: boolean;
    /**
     * Per-replicate topology resampling.  When provided as a non-empty
     * list, each replicate draws a topology uniformly from this list.
     * Each entry is a `{tree, rootNode, nodeName}` triple — all entries
     * MUST share the same leaf set (same leaf names) so the chain's
     * per-topology sub-marginals can be compared via topology-invariant
     * scalars (logL, tree height, total length, alignment length).
     *
     * If unset or empty, the single fixed `tree`+`rootNode`+`nodeName`
     * at the top level of this config is used for every replicate
     * (backward-compatible with pre-Tier-1.6 SBC tests).
     *
     * Branch-length resampling (controlled by
     * `sampleBranchLengthsPerReplicate`) draws fresh bls per replicate
     * regardless of topology; combine with this for the full §2.6
     * Tier-1.6 SBC.
     */
    topologies?: TopologyChoice[];
    /**
     * Optional list of `LogTargetTerm`s for the chain target (e.g. tree
     * priors).  When provided, each replicate:
     *   - draws branch lengths via `term.sampleHistoryComponents`
     *     (composed in order across all terms that provide it),
     *     overriding the `sampleBranchLengthsPerReplicate` simplex path
     *   - the chain MCMC includes the same `terms` so the target is
     *     `likelihood(h) + Σ_t term[t].logProb(state)`
     * This is the full Tier-1.6 SBC path: the SBC truth-draw and the
     * chain target use the same priors, so chain marginal = SBC prior
     * marginal at convergence.
     */
    terms?: LogTargetTerm[];
    /**
     * Optional replica-exchange ladder for MCMC chains.  When provided,
     * each replicate runs `runReplicaMCMC` with this ladder instead of
     * a single-chain `runMCMC`.  The cold (T=1) chain's trace supplies
     * the posterior samples.  Required at high-κ fixtures (≥0.95) where
     * single-chain MCMC fails to bridge modes — see memory
     * `feedback_apply_replica_exchange_lesson` and the Phase B / E
     * survey results that established this empirically.
     */
    replicaLadder?: { temperatures: Real[] | { sub: Real[]; indel: Real[] }; swapInterval: Integer };
    /** Optional cap on internal-node sequence length, forwarded to the
     *  chain runner.  Required at high-κ × hot-T combinations where
     *  the hot rung allows alignment-length runaway (the κ=0.98 R=2 RE
     *  pilot OOM'd without this).  The runner already applies a
     *  default factor 2 unconditionally — see `MCMCConfig.maxInternalSeqLenRatio`. */
    maxInternalSeqLenRatio?: Real;
    /** Optional per-chain wall-clock cap (seconds) forwarded to the
     *  runner.  See `MCMCConfig.maxWallClockSeconds`.  The runner
     *  defaults to 1800 (30 min) unconditionally — set this here to
     *  override. */
    maxWallClockSeconds?: Real;
    /** Hard absolute cap on every node's sequence length (leaves AND
     *  internals).  Forwarded BOTH to `SimulateHistory` (rejection-
     *  samples any truth whose any node exceeds the cap) AND to the
     *  chain runner via `MCMCConfig.maxSeqLength` (rejects any
     *  proposal whose any node exceeds the cap).  Because BOTH the
     *  truth-draw and the chain target are restricted to the same
     *  truncated TKF92 prior `p(history) · I{max_n L_n ≤ cap}`,
     *  Talts SBC remains exact on the truncated model — we are
     *  sampling from the same model on both sides, just with the
     *  heavy tail removed.  Defaults to **500** — rejects <1% of
     *  κ=0.98 4-leaf draws but bounds the SMIDE Forward DP cost
     *  which is O(L²).  Set explicitly to a very large value to
     *  effectively disable. */
    maxSeqLength?: Integer;
    /** Forward-DP memory budget (envelope-cell count) forwarded to the
     *  chain runner via `MCMCConfig.forwardMemoryBudget` (and the
     *  replica runner's equivalent).  When finite and smaller than an
     *  alignment proposal's envelope, the SMIDE Forward uses the
     *  linear-space Hirschberg recursion instead of materialising the full
     *  O(Lx·Ly) matrix; the sampled path + reverse-move normaliser are read
     *  from the recursion.  Unset (Infinity) preserves the full-matrix
     *  WGSL>WASM>TS path bit-for-bit.  Exercised by the V1 linear-space
     *  integration check (post-WebGPU experimental plan §V1). */
    forwardMemoryBudget?: number;
    /** Program-wide GPU policy for every chain (`'neither' | 'felsenstein' |
     *  'both'`).  SBC runs many replicate chains in parallel; the GPU can't be
     *  shared across the swarm (and at SBC sizes the Forward's GPU win is
     *  small/negative), so the launcher (run-sbc.ts) defaults to `'felsenstein'`
     *  (Forward on CPU; Felsenstein/triad on GPU where a host exists).  Forwarded
     *  to the chain / replica runner as `gpuPolicy`. */
    gpuPolicy?: GpuPolicy;
    /** Optional set of `(replicate, scalarName)` tuples to skip.  Used to
     *  resume a partially-completed shard: read the existing records.jsonl,
     *  build the set, pass it here; `runSBC` will skip those (replicate,
     *  scalar) combinations and only run the missing ones.  The MCMC seed
     *  is deterministic per replicate, so resumed and from-scratch runs
     *  produce identical records. */
    skipRecords?: Set<string>;
}

/** Make the canonical key used by `skipRecords` from a record. */
export function recordKey(replicate: Integer, scalarName: string): string {
    return `${replicate}|${scalarName}`;
}

export interface SBCRankRecord {
    replicate: Integer;
    scalarName: string;
    truth: Real;
    /** SBC rank: count of posterior samples strictly less than truth
     *  plus 0.5 × count of ties.  Range: `[0, posteriorSize]`. */
    rank: Real;
    posteriorSize: Integer;
    /** Index into `SBCConfig.topologies` for this replicate's truth
     *  topology, or `-1` if topologies were not resampled. */
    topologyIndex: Integer;
}

/**
 * Full per-replicate truth record: the dataset that the SBC harness
 * generated for this replicate, plus the seeds used to generate it
 * and a couple of derived signal-strength diagnostics.  Together with
 * the SBC config, this is everything needed to (a) reproduce the
 * exact same truth + chain run from scratch, and (b) inspect the
 * truth history offline for debugging.
 *
 * Always emitted by `runSBC` via the required `onTruth` callback;
 * `run-sbc.ts` streams these to `truths.jsonl` alongside `records.jsonl`.
 */
export interface TruthSummary {
    replicate: Integer;
    /** Seed used by `seededRNG` for the truth draw (topology + bls +
     *  `SimulateHistory`).  Equals `seedBase + 2*replicate`. */
    truthSeed: Integer;
    /** Seed used for the MCMC chain on this replicate.  Equals
     *  `seedBase + 2*replicate + 1`. */
    mcmcSeed: Integer;
    /** Index into `SBCConfig.topologies` for this replicate's truth
     *  topology, or `-1` if topologies were not resampled. */
    topologyIndex: Integer;
    /** Serialised truth history (tree, bls, seqs, alignments, names).
     *  Encoded as plain JSON so consumers can reconstruct or inspect
     *  without depending on TS-specific Map types. */
    history: {
        tree: BranchKey[];
        branchLength: [BranchKey, Real][];
        rootNode: Node;
        nodeName: [Node, string][];
        seqs: [Node, Integer[]][];
        seqLen: [Node, Integer][];
        pairwise: [BranchKey, [Integer, Integer][]][];
    };
    /** `makeTKFLogLikelihood(history)` at truth — the chain's joint
     *  target log-likelihood, with paths summed but alignment fixed.
     *  See `truthVsNullLogOdds` scalar. */
    truthLogL: Real;
    /** `Σ_leaves iidLeafLogProb(leaf_seq)` — infinite-bl null. */
    nullLogL: Real;
    /** `truthLogL - nullLogL`.  Positive = signal exists (lower bound;
     *  actual unaligned marginal can be larger).  Near zero or negative
     *  = saturated / signal-limited regime, posterior is broad, finite-
     *  iter chain may not converge.  Use as a per-rep safety check
     *  before drawing conclusions from this replicate's SBC rank. */
    signalGap: Real;
}

/** Build a `TruthSummary` from a truth `History` + the per-rep seeds.
 *  `rootNode` is passed explicitly because `History` doesn't carry one
 *  (per the canonical convention, the root is `Math.max(...nodes)`).
 *  Pure (apart from the user-supplied loglikelihood closure). */
export function makeTruthSummary(
    replicate: Integer,
    truthSeed: Integer,
    mcmcSeed: Integer,
    topologyIndex: Integer,
    history: History,
    rootNode: Node,
    params: TKF92Params,
): TruthSummary {
    const logL = jointLogLScalar(params)(history);
    const nullL = nullLeavesLogProb(history, params);
    return {
        replicate, truthSeed, mcmcSeed, topologyIndex,
        history: {
            tree: Array.from(history.tree),
            branchLength: Array.from(history.branchLength.entries()),
            rootNode,
            nodeName: Array.from(history.nodeName.nodeToName.entries()),
            seqs: Array.from(history.seqs.entries()).map(([n, s]) => [n, Array.from(s)] as [Node, Integer[]]),
            seqLen: Array.from(history.seqLen.entries()),
            pairwise: Array.from(history.pairwise.entries()).map(([bk, pa]) => [bk, pa.getPairs()] as [BranchKey, [Integer, Integer][]]),
        },
        truthLogL: logL,
        nullLogL: nullL,
        signalGap: logL - nullL,
    };
}

export interface SBCSummary {
    config: SBCConfig;
    /** Sum of MCMC wall-clock times across all replicates. */
    elapsedMs: Real;
    /** Number of `(replicate, scalar)` records actually emitted (i.e.\
     *  not skipped by `skipRecords`). */
    recordsEmitted: Integer;
    /** Number of truth datasets emitted (replicates run, excluding
     *  fully-skipped resumed ones). */
    truthsEmitted: Integer;
    /** Number of replicates whose chain threw and were dropped (DB-safe
     *  per-replicate isolation — a kernel exception in one replicate must
     *  not kill the whole shard).  The truth is still emitted; only the
     *  rank records are skipped.  Non-zero here means a kernel bug to chase. */
    chainErrors: Integer;
}

/**
 * Run the SBC harness.  See module header for the protocol.
 *
 * Both `onRecord` and `onTruth` are REQUIRED — `runSBC` does NOT
 * accumulate records or truth datasets in memory.  Callers must wire
 * up sinks (stream to disk, push into a buffer, etc.) at the call site.
 * This removes two historical footguns:
 *
 *   1. `onRecord` not streaming — a kill mid-shard lost every
 *      completed replicate's rank records (was: buffered in
 *      `SBCResult.records` and dumped at end).
 *   2. `onTruth` not retained — truth datasets were discarded after
 *      scalar extraction, so post-hoc debugging required re-running
 *      the simulator from the seed.  Now every truth dataset is
 *      surfaced, including null-log-likelihood and a signal-strength
 *      diagnostic (`signalGap`).
 *
 * For the common diagnostic-script use case "I want both as arrays",
 * call `collectSBC(config)` — it makes the in-memory buffering
 * explicit at the call site.
 */
export async function runSBC(
    config: SBCConfig,
    onRecord: (rec: SBCRankRecord) => void,
    onTruth: (truth: TruthSummary) => void,
): Promise<SBCSummary> {
    const scalars = config.scalars ?? defaultScalars(config.params);
    const scalarNames = Object.keys(scalars);
    let recordsEmitted = 0;
    let truthsEmitted = 0;
    let elapsedMs = 0;
    let chainErrors = 0;

    // Precompute total tree length once; the simplex draws preserve
    // this total exactly across replicates and topologies.
    const totalBranchLength = Array.from(config.branchLength.values())
        .reduce((s, ell) => s + ell, 0);
    const topologies = config.topologies && config.topologies.length > 0
        ? config.topologies
        : null;

    const skipRecords = config.skipRecords ?? new Set<string>();
    for (let r = 0; r < config.R; r++) {
        // Resume short-circuit: if every scalar for this replicate is
        // already in `skipRecords`, skip the entire MCMC chain rather than
        // re-running it and discarding the result.
        if (scalarNames.every(name => skipRecords.has(recordKey(r, name)))) continue;
        const truthSeed = config.seedBase + 2 * r;
        const mcmcSeed = config.seedBase + 2 * r + 1;

        // 1. Sample truth from prior.
        const truthRng = seededRNG(truthSeed);

        // 1a. Topology choice (uniform if topologies provided).
        let topologyIndex = -1;
        let treeThisRep = config.tree;
        let rootNodeThisRep = config.rootNode;
        let nodeNameThisRep = config.nodeName;
        if (topologies !== null) {
            topologyIndex = Math.floor(truthRng() * topologies.length);
            if (topologyIndex >= topologies.length) topologyIndex = topologies.length - 1;
            const choice = topologies[topologyIndex];
            treeThisRep = choice.tree;
            rootNodeThisRep = choice.rootNode;
            nodeNameThisRep = choice.nodeName;
        }

        // 1b. Branch-length choice.  Priority order:
        //   (i) If any term in `config.terms` provides
        //       `sampleHistoryComponents`, compose them in order to
        //       produce the truth's branchLength map.  The chain uses
        //       the SAME terms, so chain marginal = SBC prior marginal.
        //  (ii) Else if `sampleBranchLengthsPerReplicate` or topologies
        //       were resampled, draw uniformly on the simplex with the
        //       same total length as `config.branchLength` (legacy
        //       Tier-1.6-without-terms path; PG/PGA preserve this).
        // (iii) Else use the fixed `config.branchLength`.
        let branchLengthThisRep: BranchLengthMap;
        const termsWithBL = (config.terms ?? []).filter(t => t.sampleHistoryComponents);
        if (termsWithBL.length > 0) {
            // Compose contributions from each term in order; the last
            // term to set a given key wins.
            branchLengthThisRep = new Map();
            for (const t of termsWithBL) {
                const partial = t.sampleHistoryComponents!(truthRng, treeThisRep, new Map());
                if (partial.branchLength) {
                    for (const [bk, ell] of partial.branchLength) {
                        branchLengthThisRep.set(bk, ell);
                    }
                }
            }
        } else if (config.sampleBranchLengthsPerReplicate || topologies !== null) {
            const branchKeysThisRep: BranchKey[] = topologies !== null
                ? Array.from(treeThisRep)
                : Array.from(config.branchLength.keys());
            const draw = sampleUniformSimplex(
                truthRng, branchKeysThisRep.length, totalBranchLength,
            );
            branchLengthThisRep = new Map();
            for (let i = 0; i < branchKeysThisRep.length; i++) {
                branchLengthThisRep.set(branchKeysThisRep[i], draw[i]);
            }
        } else {
            branchLengthThisRep = config.branchLength;
        }
        const maxSeqLen = config.maxSeqLength ?? 500;
        const historyTrue = SimulateHistory(
            truthRng, treeThisRep, branchLengthThisRep,
            rootNodeThisRep, nodeNameThisRep, config.params,
            maxSeqLen,
        );

        // 1c. Emit the truth dataset BEFORE the chain runs.  This
        //     ensures that even if the chain crashes or the process is
        //     killed mid-chain, the truth dataset is on disk and the
        //     replicate can be re-debugged.
        const truthSummary = makeTruthSummary(
            r, truthSeed, mcmcSeed, topologyIndex, historyTrue, rootNodeThisRep, config.params,
        );
        onTruth(truthSummary);
        truthsEmitted++;

        // 2. Compute truth scalars.
        const truthScalars: Record<string, Real> = {};
        for (const name of scalarNames) {
            truthScalars[name] = scalars[name](historyTrue);
        }

        // 3. Run MCMC starting from truth.  When `config.terms` is set,
        //    the runner adds `Σ_t term[t].logProb(state)` to the chain
        //    target.  When `config.replicaLadder` is set, runs as a
        //    replica-exchange chain and uses the cold-chain trace —
        //    required at κ≥0.95 fixtures where single-chain mixing fails.
        let posteriorHistories: History[];
        let elapsedMsThisRep: Real;
        try {
        if (config.replicaLadder) {
            const replicaConfig: ReplicaMCMCAsyncConfig = {
                seed: mcmcSeed,
                numIterations: config.numIterations,
                params: config.params,
                moveWeights: config.moveWeights,
                subtreeExpansionProb: config.subtreeExpansionProb,
                bandWidth: config.bandWidth,
                thinning: config.thinning,
                logScaleBound: config.logScaleBound,
                burnIn: config.burnIn,
                temperatures: config.replicaLadder.temperatures,
                swapInterval: config.replicaLadder.swapInterval,
                priorTerms: config.terms,
                // SBC: disable the ratio cap by default — the simulator
                // doesn't apply it, so keeping it on would produce a
                // chain target whose truncation differs from the
                // simulator's truncated prior (the absolute cap below
                // is what matches both sides).  Override by setting
                // config.maxInternalSeqLenRatio explicitly.
                maxInternalSeqLenRatio: config.maxInternalSeqLenRatio ?? Infinity,
                maxSeqLength: maxSeqLen,
                maxWallClockSeconds: config.maxWallClockSeconds,
                forwardMemoryBudget: config.forwardMemoryBudget,
                gpuPolicy: config.gpuPolicy,
            };
            const result = await runReplicaMCMC(historyTrue, replicaConfig);
            posteriorHistories = result.coldResult.sampledHistories;
            elapsedMsThisRep = result.elapsedMs;
        } else {
            const mcmcConfig: MCMCConfig = {
                seed: mcmcSeed,
                numIterations: config.numIterations,
                params: config.params,
                moveWeights: config.moveWeights,
                subtreeExpansionProb: config.subtreeExpansionProb,
                bandWidth: config.bandWidth,
                thinning: config.thinning,
                logScaleBound: config.logScaleBound,
                burnIn: config.burnIn,
                priorTerms: config.terms,
                // SBC: disable the ratio cap by default — the simulator
                // doesn't apply it, so keeping it on would produce a
                // chain target whose truncation differs from the
                // simulator's truncated prior (the absolute cap below
                // is what matches both sides).  Override by setting
                // config.maxInternalSeqLenRatio explicitly.
                maxInternalSeqLenRatio: config.maxInternalSeqLenRatio ?? Infinity,
                maxSeqLength: maxSeqLen,
                // Kernel owns no clock; the wall-clock cap lives at this boundary (same 1800s
                // default the old `maxWallClockSeconds` gave via runMCMC).
                shouldStop: wallClockShouldStop(config.maxWallClockSeconds ?? Infinity),  // no default wall cap (Ian 2026-07-12)
                forwardMemoryBudget: config.forwardMemoryBudget,
                gpuPolicy: config.gpuPolicy,
            };
            const startMs = Date.now();
            const mcmcResult = await runMCMC(historyTrue, mcmcConfig);
            elapsedMsThisRep = Date.now() - startMs;
            posteriorHistories = mcmcResult.sampledHistories;
        }
        } catch (e) {
            // DB-safe per-replicate isolation (user-confirmed 2026-06-06): a
            // kernel exception in one replicate's chain must NOT kill the whole
            // shard.  Drop this replicate (its truth is already emitted at the
            // onTruth call above), count it, and continue.  Dropping a whole
            // replicate is detailed-balance-neutral — unlike swallowing a
            // single move as a rejection, which the runner rightly refuses to
            // do (mcmc-runner.ts:1035).
            chainErrors++;
            const msg = e instanceof Error ? (e.stack ?? e.message) : String(e);
            console.error(`# CHAIN ERROR rep=${r} truthSeed=${truthSeed} (dropped, shard continues):\n${msg}`);
            continue;
        }
        elapsedMs += elapsedMsThisRep;

        const posteriorSize = posteriorHistories.length;

        // 4. Rank truth in posterior for each scalar.
        for (const name of scalarNames) {
            const truthValue = truthScalars[name];
            if (!Number.isFinite(truthValue)) continue;  // undefined truth (e.g. NaN identity on empty alignment)
            let rank = 0;
            let countedSamples = 0;
            for (const h of posteriorHistories) {
                const v = scalars[name](h);
                if (!Number.isFinite(v)) continue;
                countedSamples++;
                if (v < truthValue) rank += 1;
                else if (v === truthValue) rank += 0.5;
            }
            if (countedSamples === 0) continue;
            if (skipRecords.has(recordKey(r, name))) continue;
            const rec: SBCRankRecord = {
                replicate: r,
                scalarName: name,
                truth: truthValue,
                rank,
                posteriorSize: countedSamples,
                topologyIndex,
            };
            onRecord(rec);
            recordsEmitted++;
        }
    }

    return { config, elapsedMs, recordsEmitted, truthsEmitted, chainErrors };
}

/**
 * Diagnostic-script convenience: run an SBC and collect both records
 * AND truths in memory.  The buffering is explicit at the call site
 * (no surprises).  For long shards / production runs, prefer `runSBC`
 * with streaming sinks so a kill at any point preserves all completed
 * records and truth datasets.
 */
export async function collectSBC(config: SBCConfig): Promise<{
    config: SBCConfig;
    records: SBCRankRecord[];
    truths: TruthSummary[];
    elapsedMs: Real;
}> {
    const records: SBCRankRecord[] = [];
    const truths: TruthSummary[] = [];
    const summary = await runSBC(
        config,
        rec => records.push(rec),
        t => truths.push(t),
    );
    return { config: summary.config, records, truths, elapsedMs: summary.elapsedMs };
}

/**
 * Group SBC records by scalar name and return per-scalar normalised
 * ranks in `[0, 1]`.
 */
export function ranksByScalar(result: { records: SBCRankRecord[] }): Map<string, Real[]> {
    const out = new Map<string, Real[]>();
    for (const rec of result.records) {
        if (rec.posteriorSize === 0) continue;
        const normalised = rec.rank / rec.posteriorSize;
        const arr = out.get(rec.scalarName) ?? [];
        arr.push(normalised);
        out.set(rec.scalarName, arr);
    }
    return out;
}

/**
 * Bin ranks into `K` bins of equal width on `[0, 1]` and return the
 * counts.  Bin assignment: `floor(rank * K)`, clamped to `K-1`.
 */
export function histogramRanks(ranks: Real[], K: Integer): Integer[] {
    const counts = new Array<Integer>(K).fill(0);
    for (const r of ranks) {
        let bin = Math.floor(r * K);
        if (bin < 0) bin = 0;
        if (bin >= K) bin = K - 1;
        counts[bin] += 1;
    }
    return counts;
}

/**
 * Chi-squared statistic for uniformity of `counts` (sum N, K bins),
 * compared to the expected count `N/K` per bin.  Degrees of freedom
 * = K - 1.
 */
export function chiSquaredUniformity(counts: Integer[]): Real {
    const N = counts.reduce((s, c) => s + c, 0);
    const K = counts.length;
    const expected = N / K;
    let chi2 = 0;
    for (const c of counts) {
        const d = c - expected;
        chi2 += (d * d) / expected;
    }
    return chi2;
}
