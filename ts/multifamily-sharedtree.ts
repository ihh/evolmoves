/**
 * F2.8 Inc 6 — multi-family MODE-B: a SHARED TREE across families (`\secref{linkage}`).
 *
 * Mode (a) (`multifamily-mcmc.ts`) shares PARAMETERS while each family keeps its
 * own tree.  Mode (b) shares the TREE — one global topology + one set of branch
 * lengths `b_e` — across families/loci, while each family keeps its own alignment.
 * Each family `f` carries a scalar RATE MULTIPLIER `r_f`, so its effective branch
 * lengths are `r_f · b_e` (the classic partitioned-analysis / IQ-TREE `-p` setup,
 * and the substrate F2.6 dispatches onto).  The reference family (index 0) has
 * `r_0 = 1` fixed, which anchors `b_e`'s overall scale (breaking the `r_f` × global
 * scale ridge).
 *
 * State layout:
 *   - GLOBAL (`globalExtra`): `'tree.branchLengths'` = the shared `b_e`, plus the
 *     shared substitution/indel parameter slots (folded by `tkf92ParamsFromState`).
 *     The shared TOPOLOGY lives in each family's `History.tree` (kept identical).
 *   - PER-FAMILY (`familyExtra`): `'family.rateMultiplier'` = `[r_f]` (r_0 ≡ 1).
 *
 * Each family's `History.branchLength` is MATERIALIZED as `r_f · b_e` immediately
 * before it is scored, so `makeTargetLogLikelihood` (which reads
 * `history.branchLength` directly) needs no change.
 *
 * Increment status: 6a/6b here — per-family ALIGNMENT blocks (topology + `b_e`
 * fixed), the per-family rate-multiplier MH move, the shared-`b_e` scaling move
 * (accepted over `Σ_f`), and shared parameter moves (reused from mode (a)).
 * Shared TOPOLOGY moves (6c) re-topologize all families at once and are added
 * next; the runner already exposes a hook for them.
 */
import {
    runMCMC, MCMCConfig, MCMCResult, buildTargetConfig, bindExtra, nnAttachmentProposal,
    enumerateAttachmentCandidates, neighboursOf, OrientedCandidate, orientGibbsTarget,
    scoreCarriedEdge, pickProportionalLog, selectionLogQ, AttachmentPoint,
} from './mcmc-runner';
import { CollectionState, StateSlot, ChainState, LogTargetTerm, Operator } from './priors';
import { Real, logSumExp , Util } from './mathutil';
import { BranchLengthMap, makeBranchKey, parseBranch, degree, Node, GetTreeNodes } from './tree';
import { TKF92Params, tkf92ParamsFromState } from './tkf';
import { makeTargetLogLikelihood, PruneGraftAlign, pruneGraftAlignForward, PGAForwardBreakdown } from './mcmc';
import { NoTracebackPathError } from './smide';
import { mersenneTwisterRNG, forkRng } from './rng';
import { History, isValidHistory } from './history';
import { LinkageSpec, splitTermsByLinkage } from './linkage';
import { MultiFamilyResult, GlobalMoveTarget, globalMetropolisStep, GlobalProposal } from './multifamily-mcmc';

/** The canonical per-family rate-multiplier slot (mode-b). `r_0 ≡ 1` (reference). */
export const RATE_MULTIPLIER_SLOT = 'family.rateMultiplier';

/** Scale a shared branch-length map by a scalar rate multiplier `r` (the
 *  effective per-family branch lengths `r · b_e`). */
export function scaleBranchLengths(bE: BranchLengthMap, r: Real): BranchLengthMap {
    const out: BranchLengthMap = new Map();
    for (const [k, v] of bE) out.set(k, v * r);
    return out;
}

/** Materialize a family's `History` with effective branch lengths `r · b_e`
 *  (topology + everything else unchanged). */
export function materializeEffectiveLengths(history: History, bE: BranchLengthMap, r: Real): History {
    return { ...history, branchLength: scaleBranchLengths(bE, r) };
}

/** Read a family's rate multiplier from its extra (default 1.0 when unset). */
export function rateMultiplierOf(familyExtra: Map<string, StateSlot>): Real {
    const slot = familyExtra.get(RATE_MULTIPLIER_SLOT);
    return slot ? (slot.value as Real[])[0] : 1.0;
}

/**
 * F2.8 Inc 6d — assemble a mode-b {@link CollectionState} from family histories
 * that SHARE a tree (the partitioned-analysis / IQ-TREE `-p` substrate, and the
 * F2.6 dispatch target).  Family 0 is the rate reference (`r_0 ≡ 1`), so the
 * shared `b_e` is family 0's branch lengths; every family starts at multiplier 1.
 *
 * REQUIRES all families to share the exact tree (identical `BranchKey` set — i.e.
 * the same topology AND the same node-id labelling, which holds when they carry
 * the same Newick `#=GF NH` tree).  Throws a clear error otherwise (re-keying
 * isomorphic-but-differently-labelled trees onto the reference is a follow-on). */
export function buildSharedTreeCollection(histories: History[]): { collection: CollectionState } {
    if (histories.length === 0) throw new Error('buildSharedTreeCollection: no families');
    const refStr = [...histories[0].tree].sort((a, b) => a - b).join(',');
    // The node-id ↔ leaf-name map MUST also agree: the alignment is keyed by node
    // id, so two families that share a BranchKey set but map different leaves to
    // the same id (e.g. permuted leaf order, or a different topology that the
    // structural-position id assignment happens to key the same) would silently
    // mis-assign sequences to branches.
    const nameMap = (h: History): string =>
        [...h.nodeName.nodeToName.entries()].sort((a, b) => a[0] - b[0]).map(([id, nm]) => `${id}:${nm}`).join(',');
    const refNames = nameMap(histories[0]);
    for (let f = 1; f < histories.length; f++) {
        const keys = [...histories[f].tree].sort((a, b) => a - b).join(',');
        if (keys !== refStr || nameMap(histories[f]) !== refNames) {
            throw new Error(
                `buildSharedTreeCollection: family ${f}'s tree differs from family 0's — mode-b ` +
                `requires ONE shared tree (identical topology AND node↔leaf labelling; give every ` +
                `family the same #=GF NH Newick with the same leaf order).`,
            );
        }
    }
    const families: ChainState[] = histories.map((h) => ({
        history: h,
        extra: new Map<string, StateSlot>([[RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [1] }]]),
    }));
    const globalExtra = new Map<string, StateSlot>([
        ['tree.branchLengths', { kind: 'RealMap', value: new Map(histories[0].branchLength) } as StateSlot],
    ]);
    return { collection: { families, globalExtra } };
}

/**
 * Tuning for the mode-b shared-tree run. */
export interface SharedTreeOptions {
    /** Linkage spec for the shared PARAMETER slots (substitution/indel).  The
     *  tree (`'tree.branchLengths'` + topology) is shared by construction in
     *  mode-b; this governs the param channel exactly as in mode (a). */
    linkage?: LinkageSpec;
    /** (per-family-block, global-sweep) rounds (default 8). */
    rounds?: number;
    /** Global MH moves per round (default = number of global movers). */
    globalMovesPerRound?: number;
    /** Log-scale half-width for the shared-`b_e` scaling move (default 0.1). */
    blScaleBound?: Real;
    /** Log-scale half-width for the per-family rate-multiplier move (default 0.2). */
    rateScaleBound?: Real;
    /** Per-family move weights for the alignment blocks (default: alignSubtree 5,
     *  alignBranch 3, alignNode 3 — the alignment movers only; NO topology /
     *  branch-length movers, which would break the shared-tree invariant). */
    blockMoveWeights?: MCMCConfig['moveWeights'];
    /** Log-density of the SHARED branch-length prior on `b_e` (counted ONCE).
     *  Default: iid Exp(1) per branch. */
    branchLengthLogPrior?: (bE: BranchLengthMap) => Real;
    /** Log-density of the per-family rate-multiplier prior on `r_f` (f>0).
     *  Default: lognormal(0, 0.5) (median 1). */
    rateMultiplierLogPrior?: (r: Real) => Real;
    /** F2.8 Inc 6c: shared-topology (genuine NNI) moves per round (default 0 =
     *  off; opt-in, mirroring `--weight-tkfdp-topology`).  Each move applies ONE
     *  NNI to the shared tree, realigns every family (per-family `PruneGraftAlign`
     *  on its own RNG sub-stream), and accepts over `Σ_f pgaLogHR_f` + the shared
     *  branch-length-prior diff + offset Jacobian, each counted ONCE. */
    topologyMovesPerRound?: number;
    /** Log-density of the shared TOPOLOGY prior (counted ONCE).  Default: uniform
     *  (⇒ 0).  A non-uniform prior is what gives the DB gate power. */
    topologyLogPrior?: (h: History) => Real;
    /** F2.8 Inc 6c (lever 2): data-guided reattachment-edge selection.  When set,
     *  the shared NNI interchange is drawn ∝ exp(Σ_f β·carried-substitution-logSub_f)
     *  — a POOLED, tempered surrogate over every family's CARRIED alignment (the
     *  multifamily generalisation of the single-family `\proposal_L`/`--reattach-attach
     *  likelihood`).  The pooled per-family carried-substitution score is the
     *  RL-input-shaped scorer for the future reattachment network.  Selection is
     *  Hastings-corrected (DB-exact for any β); β≤0.3 is the validated range.
     *  Omitted ⇒ uniform NNI selection (symmetric, selection HR 0). */
    dataGuidedBeta?: number;
    /** F2.8 Inc 6c (Lever 1): number of OUTER tries for the multiple-try (MTM)
     *  shared-topology move (default 1 = the single-try move).  K>1 draws one
     *  shared attachment then K offset tries, selects ∝ exp(Σ_f pga-weight), and
     *  accepts via the pooled Liu-Liang-Wong ratio — recovering acceptance the
     *  single-try `∏_f p_f` loses for larger N.  DB-exact (K=1 is bit-identical to
     *  the single-try; the flux-DB stays balanced at K>1). */
    topologyMtmK?: number;
}

// Alignment movers only (NO topology / branch-length movers — they would break
// the shared-tree invariant).  pruneGraftAlign/pruneGraft are required fields,
// pinned to 0.
const DEFAULT_BLOCK_WEIGHTS: MCMCConfig['moveWeights'] = {
    alignSubtree: 5, alignBranch: 3, alignNode: 3, pruneGraftAlign: 0, pruneGraft: 0,
};
const expLogPrior = (rate: Real) => (bE: BranchLengthMap): Real => {
    let s = 0; for (const v of bE.values()) s += Util.log(rate) - rate * v; return s;
};
const lognormalLogPrior = (sigma: Real) => (r: Real): Real =>
    r > 0 ? -Util.log(r) - Util.log(sigma) - 0.5 * (Util.log(r) / sigma) ** 2 : -Infinity;

/** Golden-ratio odd stride to decorrelate per-family / per-round seed streams. */
const SEED_STRIDE = 0x9e3779b9;

/**
 * F2.8 Inc 6 mode-b runner: sample a SHARED tree + per-family alignments +
 * per-family rate multipliers + shared parameters jointly across families.
 *
 * The collection's families MUST share topology on entry (same `History.tree`);
 * `globalExtra` carries `'tree.branchLengths'` (the shared `b_e`) and the shared
 * parameter slots; family 0 is the rate reference (`r_0 ≡ 1`).
 */
export async function runSharedTreeMultiFamilyMCMC(
    collection: CollectionState,
    config: MCMCConfig,
    options: SharedTreeOptions = {},
): Promise<MultiFamilyResult> {
    const { families: families0, globalExtra: globalExtra0 } = collection;
    const N = families0.length;
    if (N === 0) throw new Error('runSharedTreeMultiFamilyMCMC: empty family collection');

    const bESlot = globalExtra0.get('tree.branchLengths');
    if (!bESlot) {
        throw new Error(
            "runSharedTreeMultiFamilyMCMC: globalExtra must carry the shared 'tree.branchLengths' (b_e). " +
            'Seed it from the shared tree before calling (e.g. buildSharedTreeCollection).',
        );
    }

    const rounds = options.rounds ?? 8;
    const blScaleBound = options.blScaleBound ?? 0.1;
    const rateScaleBound = options.rateScaleBound ?? 0.2;
    const blockWeights = options.blockMoveWeights ?? DEFAULT_BLOCK_WEIGHTS;
    const blLogPrior = options.branchLengthLogPrior ?? expLogPrior(1);
    const rLogPrior = options.rateMultiplierLogPrior ?? lognormalLogPrior(0.5);
    const topologyMovesPerRound = Math.max(0, Math.floor(options.topologyMovesPerRound ?? 0));
    const topologyLogPrior = options.topologyLogPrior ?? (() => 0);
    const dataGuidedBeta = options.dataGuidedBeta;
    const topologyMtmK = Math.max(1, Math.floor(options.topologyMtmK ?? 1));

    // Split the PARAMETER terms into shared (global) vs per-family by linkage
    // (the tree is shared structurally, independent of this).
    const { globalTerms, localTerms } = splitTermsByLinkage(config.priorTerms ?? [], options.linkage);
    const { targetConfig } = buildTargetConfig(config.priorTerms, config.finalTarget);

    // F2.8 override composition: a PER-FAMILY factor-override term (e.g.
    // `--sample-gy-omega`'s `codon.omega`, or a fixed-param `--mixdom`) lands in
    // `localTerms` (per-family scope), so it is scored + resampled inside each
    // per-family alignment block (the block's `runMCMC` builds its own targetConfig
    // over `localTerms` and flattens the override's operators into the move pool)
    // AND scored by the global target (`targetConfig` is built over ALL terms, and
    // each family's own override slot rides `families[f].extra`).  That composes
    // with the shared tree with NO extra wiring — the tree stays genuinely shared
    // (topology + b_e are the reference family's, materialised r_f·b_e into each
    // family) while each family carries its own override factor + slots (perFamily).
    //
    // Two shapes still CANNOT compose here and are refused:
    //   (1) a POOLED (global-scoped) override term (below): the shared-tree block
    //       adds no operator-stripped copy of a global override term, so the block
    //       would score base TKF92 while the global sweep scores the override — a
    //       wrong joint target.  (Seam-1 pooling is Mode-a only; the CLI refuses it
    //       upfront, and this is the runner backstop.)
    //   (2) shared-TOPOLOGY moves + any override (further below): the shared NNI/SPR
    //       scores per-family realignment via the bare PruneGraftAlign kernel (base
    //       TKF92 params), which silently ignores the override — its ΔLL would not
    //       match the override target.  (Override under topology moves is a later
    //       increment.)
    for (const t of globalTerms) {
        if ((t.likelihoodFactorOverrides?.size ?? 0) > 0) {
            throw new Error(
                `runSharedTreeMultiFamilyMCMC: a POOLED (global-scoped) factor-override term ` +
                `('${t.name}') is not supported under --shared-tree — the per-family alignment block ` +
                `does not score under a shared override (Seam-1 pooling is Mode-a only). Keep the ` +
                `override PER-FAMILY (do not mark its parameter slots global), or use Mode-a ` +
                `(separate trees).`,
            );
        }
    }
    if (topologyMovesPerRound > 0) {
        for (const t of config.priorTerms ?? []) {
            if ((t.likelihoodFactorOverrides?.size ?? 0) > 0) {
                throw new Error(
                    `runSharedTreeMultiFamilyMCMC: shared-topology moves are not yet supported with a ` +
                    `likelihood-factor override (term '${t.name}'); PruneGraftAlign scores base TKF92. ` +
                    `Drop the override or set topologyMovesPerRound: 0.`,
                );
            }
        }
    }

    // ---- working state ----
    const families = families0.map((cs) => ({ history: cs.history, extra: new Map(cs.extra) }));
    // family 0 is the reference: force r_0 = 1.
    families[0].extra.set(RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [1] });
    const rate: Real[] = families.map((f) => rateMultiplierOf(f.extra));

    // Seed any shared parameter slots the caller did not pre-populate.
    const seedRng = mersenneTwisterRNG((config.seed ^ 0x1234567) >>> 0);
    const globalExtra = new Map(globalExtra0);
    for (const t of globalTerms) {
        if (!t.stateSchema.every((s) => globalExtra.has(s.slotName))) {
            for (const [k, v] of t.sampleInitial(seedRng, { history: families[0].history, extra: globalExtra })) globalExtra.set(k, v);
        }
    }

    // Seed each family's PER-FAMILY (local) term slots the caller did not
    // pre-populate — e.g. a per-family override's `codon.omega` (`--sample-gy-omega`)
    // or a fixed-`--mixdom` within-gap ordering ψ.  Each family seeds against its OWN
    // history (the slot may depend on the family's data), with the shared global
    // params visible.  This MUST run BEFORE the first `familyDataLogLik` below: the
    // global target's `targetConfig` scores every override reading its slot from the
    // merged (global params + per-family) extra, so an unseeded family would make an
    // override that lacks a slot-absent fallback throw.  (Mirrors the coupled
    // Mode-a runner's local-slot seeding; the per-family alignment blocks re-seed via
    // their own `runMCMC`, but the global target evaluates first, so it seeds here.)
    for (let f = 0; f < N; f++) {
        for (const t of localTerms) {
            if (t.stateSchema.length === 0) continue;
            if (t.stateSchema.every((s) => families[f].extra.has(s.slotName))) continue;
            const init = t.sampleInitial(seedRng, { history: families[f].history, extra: mergedParamExtra(globalExtra, families[f].extra) });
            for (const [k, v] of init) if (!families[f].extra.has(k)) families[f].extra.set(k, v);
        }
    }

    // The shared-parameter global movers (single-ChainState ops + collection ops),
    // exactly as mode (a); the shared-b_e scaling move is added as a synthetic op.
    const paramOps: Operator[] = globalTerms.flatMap((t) => (t.operators ?? []).filter((op) => (op.weight ?? 1) > 0));
    for (const t of globalTerms) for (const op of t.operators ?? []) {
        if (op.kind === 'gibbs') {
            throw new Error(`runSharedTreeMultiFamilyMCMC: global Gibbs operator '${t.name}.${op.name}' is unsupported across families; use MH / collectionOperator.`);
        }
    }

    const gRng = mersenneTwisterRNG((config.seed ^ 0x9e3779b9) >>> 0);
    const bRng = mersenneTwisterRNG((config.seed ^ 0x55555555) >>> 0);
    // Dedicated stream for the shared-topology move (interchange pick + offset +
    // accept coin), distinct from the others so it never perturbs their cadence.
    const tRng = mersenneTwisterRNG((config.seed ^ 0x6c6c6c6c) >>> 0);

    // The global target: per-family data LL under the shared (b_e, params), with
    // EFFECTIVE lengths r_f · b_e materialized; shared prior = b_e prior (ONCE) +
    // shared-param priors (ONCE).
    const target: GlobalMoveTarget = makeSharedTreeGlobalTarget(families, rate, config, globalTerms, targetConfig, blLogPrior);

    let currentGlobal = globalExtra;
    let currentLL = await target.familyDataLogLik(currentGlobal);

    const blockIters = Math.max(1, Math.floor(config.numIterations / rounds));
    const globalMovesPerRound = options.globalMovesPerRound ?? (paramOps.length + 1);
    let gAccepted = 0, gProposed = 0;
    let rAccepted = 0, rProposed = 0;
    let tAccepted = 0, tProposed = 0;
    const lastBlocks: MCMCResult[] = new Array(N);

    for (let round = 0; round < rounds; round++) {
        const bE = currentGlobal.get('tree.branchLengths')!.value as BranchLengthMap;
        const famParams: TKF92Params = tkf92ParamsFromState(currentGlobal, config.params);

        // ---- per-family ALIGNMENT blocks (shared topology + b_e fixed) ----
        for (let f = 0; f < N; f++) {
            const seed = (config.seed + (round * N + f + 1) * SEED_STRIDE) >>> 0;
            // Materialize effective lengths r_f · b_e into THIS family's history.
            const matHist = materializeEffectiveLengths(families[f].history, bE, rate[f]);
            // The block resamples ONLY the alignment (no topology / branch-length
            // movers ⇒ the shared topology + b_e invariant is preserved).
            const block = await runMCMC(matHist, {
                ...config,
                params: famParams,
                moveWeights: blockWeights,
                priorTerms: localTerms.length > 0 ? localTerms : undefined,
                numIterations: blockIters,
                resumeExtra: stripTreeSlots(families[f].extra),
                seed,
                skipSampledHistoriesStorage: true,
            });
            families[f] = { history: block.finalHistory, extra: stripTreeSlots(block.finalExtra) };
            // Restore r_f (the block doesn't touch it; keep the slot canonical).
            families[f].extra.set(RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [rate[f]] });
            lastBlocks[f] = block;
        }
        // Histories (alignments) changed ⇒ refresh the cached per-family LL.
        currentLL = await target.familyDataLogLik(currentGlobal);

        // ---- per-family RATE-MULTIPLIER moves (single-family MH; r_0 fixed) ----
        for (let f = 1; f < N; f++) {
            const logAlpha = (bRng() * 2 - 1) * rateScaleBound;
            const rNew = rate[f] * Util.exp(logAlpha);
            const matHist = materializeEffectiveLengths(families[f].history, bE, rNew);
            const merged = mergedParamExtra(currentGlobal, families[f].extra);
            const params = tkf92ParamsFromState(merged, config.params);
            const llNew = await makeTargetLogLikelihood(params, bindExtra(targetConfig, merged))(matHist);
            // Single positive-real multiplicative proposal ⇒ Jacobian = logAlpha.
            const logAccept = (llNew - currentLL[f]) + (rLogPrior(rNew) - rLogPrior(rate[f])) + logAlpha;
            rProposed++;
            if (Util.log(bRng()) < logAccept) {
                rate[f] = rNew;
                families[f].extra.set(RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [rNew] });
                currentLL[f] = llNew;
                rAccepted++;
            }
        }

        // ---- global sweep: shared b_e scaling + shared parameters (accept over Σ_f) ----
        for (let m = 0; m < globalMovesPerRound; m++) {
            // Mover 0 = the shared-b_e scaling move; the rest = shared-param ops.
            const useBL = paramOps.length === 0 || (m % (paramOps.length + 1)) === 0;
            let proposal: GlobalProposal;
            if (useBL) {
                const logAlpha = (gRng() * 2 - 1) * blScaleBound;
                const bENew = scaleBranchLengths(currentGlobal.get('tree.branchLengths')!.value as BranchLengthMap, Util.exp(logAlpha));
                const candidate = new Map(currentGlobal);
                candidate.set('tree.branchLengths', { kind: 'RealMap', value: bENew } as StateSlot);
                proposal = { proposed: candidate, logHR: bENew.size * logAlpha }; // scale nBranches positive reals
            } else {
                const op = paramOps[(m - 1) % paramOps.length];
                const { proposed, logHR } = op.propose({ history: families[0].history, extra: currentGlobal }, gRng, famParams);
                const candidate = new Map(currentGlobal);
                for (const [k, v] of proposed.extra) candidate.set(k, v);
                proposal = { proposed: candidate, logHR };
            }
            const res = await globalMetropolisStep(gRng, currentGlobal, currentLL, proposal, target);
            gProposed++;
            if (res.accepted) { currentGlobal = res.globalExtra; currentLL = res.currentLL; gAccepted++; }
        }

        // ---- shared-TOPOLOGY moves (Inc 6c; opt-in): one genuine NNI applied to
        // the SHARED tree, every family realigned, accepted over Σ_f. -----------
        for (let m = 0; m < topologyMovesPerRound; m++) {
            const aRngBase = (config.seed ^ 0x6c6c6c6c ^ ((round * topologyMovesPerRound + m + 1) * SEED_STRIDE)) >>> 0;
            const res = topologyMtmK > 1
                ? await proposeSharedTopologyMTM(
                    tRng, aRngBase, families, rate, currentGlobal, currentLL, config, target,
                    blLogPrior, topologyLogPrior, config.bandWidth ?? Infinity, config.maxSeqLength ?? Infinity, topologyMtmK, dataGuidedBeta,
                )
                : await proposeSharedTopologyStep(
                    tRng, aRngBase, families, rate, currentGlobal, currentLL, config, target,
                    blLogPrior, topologyLogPrior, config.bandWidth ?? Infinity, config.maxSeqLength ?? Infinity, dataGuidedBeta,
                );
            tProposed++;
            if (res.accepted) { currentGlobal = res.currentGlobal; currentLL = res.currentLL; tAccepted++; }
        }
    }

    // Surface the final per-family rate multipliers on each block's finalExtra so
    // callers can read r_f (the result carries no dedicated per-family field).
    for (let f = 0; f < N; f++) lastBlocks[f].finalExtra.set(RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [rate[f]] });

    return {
        families: lastBlocks,
        globalExtra: currentGlobal,
        globalAcceptance: { accepted: gAccepted + rAccepted + tAccepted, proposed: gProposed + rProposed + tProposed },
    };
}

/**
 * F2.8 Inc 6c — ONE shared genuine-NNI topology move across all families.
 *
 * Picks a single NNI on the SHARED tree (`nnAttachmentProposal`, symmetric ⇒
 * selection Hastings 0) and a single offset fraction `u`, then applies the SAME
 * interchange to every family via the validated `PruneGraftAlign` kernel with
 * `l_lm = u·r_f·b_e[l,n]` (deterministic lengths ⇒ the tree stays SYNCED across
 * families; only the per-family realignment is stochastic, on its own RNG
 * sub-stream).  Accepts over
 *
 *     Σ_f pgaLogHR_f  +  logLengthCorrection  +  (b_e prior diff)  +  (topology prior diff)
 *
 * with the last three counted ONCE (shared coords).  This reduces EXACTLY to the
 * validated single-family NNIAlign (`tryTkfdpTopology`) at N=1, so DB-correctness
 * is inherited from the single-family kernel + the mode-a Σ_f once-counting.
 *
 * `families` is MUTATED IN PLACE on accept (the `target` closure holds the array
 * reference); `currentGlobal`/`currentLL` are returned.  `debug` (always present
 * when the move is scored) exposes the acceptance decomposition for the DB gates:
 * `dPriorBE` and `dTopoPrior` are SINGLE differences (counted once), the
 * load-bearing property a flux-DB gate is blind to. */
export interface SharedTopologyStepResult {
    accepted: boolean;
    currentGlobal: Map<string, StateSlot>;
    currentLL: Real[];
    debug?: {
        sumPgaLogHR: Real; logLengthCorrection: Real; dPriorBE: Real; dTopoPrior: Real; logAccept: Real;
        /** Reference family's proposed history + the shared b_e map, so a DB gate
         *  can recompute the once-counted prior/topology-prior diffs from scratch. */
        proposedRefHistory: History; proposedBE: BranchLengthMap;
    };
}
export async function proposeSharedTopologyStep(
    tRng: () => number,
    aRngBase: number,
    families: ChainState[],
    rate: Real[],
    currentGlobal: Map<string, StateSlot>,
    currentLL: Real[],
    config: MCMCConfig,
    target: GlobalMoveTarget,
    blLogPrior: (bE: BranchLengthMap) => Real,
    topologyLogPrior: (h: History) => Real,
    bandWidth: number,
    maxProposalSeqLen: number,
    dataGuidedBeta?: number,
): Promise<SharedTopologyStepResult> {
    const N = families.length;
    const reject: SharedTopologyStepResult = { accepted: false, currentGlobal, currentLL };
    const refHist = families[0].history;                    // shared topology
    const bE = currentGlobal.get('tree.branchLengths')!.value as BranchLengthMap;

    // Per-family materialized histories (effective r_f·b_e) + folded params — reused
    // by the data-guided edge scorer AND the PruneGraftAlign realignment.
    const matHists = families.map((fam, f) => materializeEffectiveLengths(fam.history, bE, rate[f]));
    const paramsPerFamily = families.map((fam) => tkf92ParamsFromState(mergedParamExtra(currentGlobal, fam.extra), config.params));

    // ---- choose ONE shared reattachment (prune (j,x), regraft target) ----
    const drawn = await drawSharedAttachment(tRng, refHist, matHists, paramsPerFamily, dataGuidedBeta);
    if (drawn === null) return reject;
    const { att, logQfwd, fwdJX } = drawn;
    const { i, j, x, k, l, n } = att;

    const l_ln = bE.get(makeBranchKey(l, n));
    const l_jx = bE.get(makeBranchKey(j, x));
    const l_ij = bE.get(makeBranchKey(i, j));
    const l_jk = bE.get(makeBranchKey(j, k));
    if (l_ln === undefined || l_jx === undefined || l_ij === undefined || l_jk === undefined) return reject;

    const u = tRng();                                       // shared split-offset fraction
    // Offset Jacobian, in SHARED coords (r_f cancels), counted ONCE — mirrors
    // tryTkfdpTopology's logLengthCorrection (mcmc-runner.ts:1637).
    const logLengthCorrection = Util.log(l_ln) - Util.log(l_ij + l_jk);

    // ---- per-family realignment via PruneGraftAlign, SAME attachment + offset ----
    const proposedHists: History[] = new Array(N);
    let sumPgaLogHR = 0;
    for (let f = 0; f < N; f++) {
        const r = rate[f];
        const aRng = mersenneTwisterRNG((aRngBase + (f + 1) * SEED_STRIDE) >>> 0);
        const l_lm = u * r * l_ln;                          // = r·(u·b_e[l,n]) ⇒ synced
        const l_mx = r * l_jx;                              // inherited pendant
        let proposed: History, pgaLogHR: Real;
        try {
            [proposed, pgaLogHR] = await PruneGraftAlign(forkRng(aRng), i, j, x, l, n, matHists[f], l_lm, l_mx, bandWidth, paramsPerFamily[f], maxProposalSeqLen);
        } catch (e) {
            if (e instanceof NoTracebackPathError) return reject;
            throw e;
        }
        if (!isValidHistory(proposed) || !Number.isFinite(pgaLogHR)) return reject;
        proposedHists[f] = proposed;
        sumPgaLogHR += pgaLogHR;
    }

    // ---- sync invariant: every family's proposed tree must be byte-identical ----
    // (same BranchKey set).  Guards re-key collisions / any per-family divergence.
    const refKeys = [...proposedHists[0].tree].sort((a, b) => a - b);
    if (proposedHists[0].tree.size !== refHist.tree.size) return reject;   // re-key collision guard
    for (let f = 1; f < N; f++) {
        const keys = [...proposedHists[f].tree].sort((a, b) => a - b);
        if (keys.length !== refKeys.length || keys.some((kk, ii) => kk !== refKeys[ii])) return reject;
    }

    // New SHARED b_e = the reference family's proposed lengths (r_0 ≡ 1).
    const newBE = proposedHists[0].branchLength;
    const dPriorBE = blLogPrior(newBE) - blLogPrior(bE);                    // once
    const dTopoPrior = topologyLogPrior(proposedHists[0]) - topologyLogPrior(refHist);  // once

    // ---- selection Hastings: 0 for the uniform pick; the pooled ∝-likelihood
    // importance ratio (logQ_rev − logQ_fwd) for the data-guided pick. ----------
    let selHR = 0;
    if (dataGuidedBeta !== undefined && fwdJX !== null) {
        // Reverse: prune the same (m=j, x) in the proposed tree; the target edge
        // that returns to the original is the merged (i,k) edge.  The uniform
        // (j,x) node/neighbour factors cancel (SPR preserves the internal-node
        // count and j/x degrees), so only the target-selection ratio remains.
        const m = j;   // PruneGraftAlign reuses j's index for the new midpoint
        const revCands = enumerateAttachmentCandidates(proposedHists[0].tree, m, x, neighboursOf(m, proposedHists[0].tree), false);
        const revScores = await pooledCarriedEdgeScores(proposedHists, paramsPerFamily, dataGuidedBeta, m, x, revCands);
        const ikKey = makeBranchKey(i, k);
        const revIdx = revCands.findIndex((c) => c.targetBranch === ikKey);
        if (revIdx < 0) return reject;          // reverse target not in the candidate set
        const logQrev = selectionLogQ(revScores, revIdx);
        if (!Number.isFinite(logQrev) || !Number.isFinite(logQfwd)) return reject;
        selHR = logQrev - logQfwd;
    }

    const logAccept = sumPgaLogHR + logLengthCorrection + dPriorBE + dTopoPrior + selHR;
    if (Number.isNaN(logAccept)) throw new Error('proposeSharedTopologyStep: NaN logAccept');
    const debug = { sumPgaLogHR, logLengthCorrection, dPriorBE, dTopoPrior, logAccept, proposedRefHistory: proposedHists[0], proposedBE: newBE };

    if (Util.log(tRng()) < logAccept) {
        for (let f = 0; f < N; f++) families[f].history = proposedHists[f];   // ATOMIC in-place swap
        const newGlobal = new Map(currentGlobal);
        newGlobal.set('tree.branchLengths', { kind: 'RealMap', value: newBE } as StateSlot);
        const newLL = await target.familyDataLogLik(newGlobal);              // refresh cache
        return { accepted: true, currentGlobal: newGlobal, currentLL: newLL, debug };
    }
    return { accepted: false, currentGlobal, currentLL, debug };
}

/**
 * Draw ONE shared reattachment for the shared-topology move (used by both the
 * single-try move and the offset-only MTM).  `dataGuidedBeta` unset ⇒ uniform NNI
 * (symmetric, selection HR 0); set ⇒ a shared SPR whose target edge is drawn
 * ∝ exp(Σ_f β·carried-logSub_f) — the pooled tempered surrogate, mirroring the
 * validated single-family `likelihoodWeightedAttachmentProposal` structure (fixed
 * (j,x), ∝-likelihood over targets).  Returns `null` if no valid attachment. */
async function drawSharedAttachment(
    tRng: () => number, refHist: History, matHists: History[], paramsPerFamily: TKF92Params[], dataGuidedBeta?: number,
): Promise<{ att: AttachmentPoint; logQfwd: Real; fwdJX: { jj: Node; xx: Node } | null } | null> {
    if (dataGuidedBeta !== undefined) {
        // CANONICAL (sorted) node/neighbour order — content-derived, not Set/Map insertion
        // order — so the rng-indexed j,x picks are reproducible from state content (2026-07-14 class).
        const internal = [...GetTreeNodes(refHist.tree)].filter((v) => degree(v, refHist.tree) >= 3).sort((p, q) => p - q);
        if (internal.length === 0) return null;
        const jj = internal[Math.floor(tRng() * internal.length)];          // uniform internal node
        const nbrs = neighboursOf(jj, refHist.tree).sort((p, q) => p - q);
        if (nbrs.length < 3) return null;
        const xx = nbrs[Math.floor(tRng() * nbrs.length)];                  // uniform pruned neighbour
        const cands = enumerateAttachmentCandidates(refHist.tree, jj, xx, nbrs, false);
        if (cands.length === 0) return null;
        const fwdScores = await pooledCarriedEdgeScores(matHists, paramsPerFamily, dataGuidedBeta, jj, xx, cands);
        const selIdx = pickProportionalLog(tRng, fwdScores);
        if (selIdx < 0) return null;
        const c = cands[selIdx];
        return { att: { j: jj, x: xx, i: c.i, k: c.k, l: c.l, n: c.n, targetBranch: c.targetBranch }, logQfwd: selectionLogQ(fwdScores, selIdx), fwdJX: { jj, xx } };
    }
    const a = await nnAttachmentProposal.sample(forkRng(tRng), refHist, true);       // uniform NNI, symmetric
    if (a === null) return null;
    return { att: a, logQfwd: 0, fwdJX: null };
}

/** Reverse-RNG separator so a reverse trial's per-family stream never collides
 *  with a forward try's. */
const MTM_REV_BASE = 0x5a5a5a5a;

/**
 * F2.8 Inc 6c (Lever 1) — OUTER-LEVEL Multiple-Try shared-topology move.
 *
 * One shared attachment is drawn ONCE (offset-only MTM, à la `reattachMTM`); then
 * K tries each draw a shared offset `u_t` and realign every family.  Each try's
 * JOINT weight pools the per-family **pga-law** weights
 *   `logWfam_fwd = logLHPrime − logProbSplit − logProbSampledPaths`
 *   `logWfam_home= logLHistory − logProbSplitPrime − logProbSampledPathsPrime`
 * (so `logWfam_fwd − logWfam_home = pgaLogHR_f` exactly ⇒ K=1 reduces to the
 * single-try move).  Select `t* ∝ exp(Σ_f logWfam_fwd)`; the reverse reference set
 * is the selected try's pooled home weight + (K−1) reverse offset tries grafting
 * `x` onto the merged `(i,k)` edge.  Accept on
 *   `(logZF − logZR) + logLengthCorrection + dPriorBE + dTopoPrior + selHR`,
 * the four tail terms counted ONCE (shared coords).  This is `reattachMTM`'s
 * proven LLW structure lifted to `Σ_f` with the shared terms pulled out once.
 *
 * Reductions (both exact-by-construction): K=1 ⇒ `proposeSharedTopologyStep`;
 * N=1 ⇒ the single-family `reattachMTM`. */
export async function proposeSharedTopologyMTM(
    tRng: () => number,
    aRngBase: number,
    families: ChainState[],
    rate: Real[],
    currentGlobal: Map<string, StateSlot>,
    currentLL: Real[],
    config: MCMCConfig,
    target: GlobalMoveTarget,
    blLogPrior: (bE: BranchLengthMap) => Real,
    topologyLogPrior: (h: History) => Real,
    bandWidth: number,
    maxProposalSeqLen: number,
    K: number,
    dataGuidedBeta?: number,
): Promise<SharedTopologyStepResult> {
    const N = families.length;
    const reject: SharedTopologyStepResult = { accepted: false, currentGlobal, currentLL };
    if (!(K >= 1)) throw new Error('proposeSharedTopologyMTM: K must be >= 1');
    const refHist = families[0].history;
    const bE = currentGlobal.get('tree.branchLengths')!.value as BranchLengthMap;
    const matHists = families.map((fam, f) => materializeEffectiveLengths(fam.history, bE, rate[f]));
    const paramsPerFamily = families.map((fam) => tkf92ParamsFromState(mergedParamExtra(currentGlobal, fam.extra), config.params));

    // Shared attachment drawn ONCE (offset-only MTM ⇒ fixed target ⇒ l_ln constant).
    const drawn = await drawSharedAttachment(tRng, refHist, matHists, paramsPerFamily, dataGuidedBeta);
    if (drawn === null) return reject;
    const { att, logQfwd, fwdJX } = drawn;
    const { i, j, x, k, l, n } = att;
    const l_ln = bE.get(makeBranchKey(l, n));
    const l_jx = bE.get(makeBranchKey(j, x));
    const l_ij = bE.get(makeBranchKey(i, j));
    const l_jk = bE.get(makeBranchKey(j, k));
    if (l_ln === undefined || l_jx === undefined || l_ij === undefined || l_jk === undefined) return reject;
    const logLengthCorrection = Util.log(l_ln) - Util.log(l_ij + l_jk);    // once (fixed attachment)

    // ---- forward K offset tries ----
    type Try = { proposedHists: History[]; bds: PGAForwardBreakdown[]; logWtry: Real };
    const tries: (Try | null)[] = [];
    for (let t = 0; t < K; t++) {
        const u = tRng();
        let logWtry = 0; let ok = true;
        const proposedHists: History[] = new Array(N);
        const bds: PGAForwardBreakdown[] = new Array(N);
        for (let f = 0; f < N; f++) {
            const r = rate[f];
            const aRng = mersenneTwisterRNG((aRngBase + (t * (N + 1) + (f + 1)) * SEED_STRIDE) >>> 0);
            const l_lm = u * r * l_ln, l_mx = r * l_jx;
            let bd: PGAForwardBreakdown;
            try {
                bd = await pruneGraftAlignForward(forkRng(aRng), i, j, x, l, n, matHists[f], l_lm, l_mx, bandWidth, paramsPerFamily[f], maxProposalSeqLen);
            } catch (e) { if (e instanceof NoTracebackPathError) { ok = false; break; } throw e; }
            if (!bd.valid || !isValidHistory(bd.h_prime)) { ok = false; break; }
            const logWfam = bd.logLHPrime - bd.logProbSplit - bd.logProbSampledPaths;
            if (!Number.isFinite(logWfam)) { ok = false; break; }
            logWtry += logWfam; proposedHists[f] = bd.h_prime; bds[f] = bd;
        }
        if (!ok) { tries.push(null); continue; }
        // sync invariant: every family's proposed tree byte-identical (re-key guard).
        const refKeys = [...proposedHists[0].tree].sort((a, b) => a - b);
        if (proposedHists[0].tree.size !== refHist.tree.size) { tries.push(null); continue; }
        let synced = true;
        for (let f = 1; f < N; f++) {
            const ks = [...proposedHists[f].tree].sort((a, b) => a - b);
            if (ks.length !== refKeys.length || ks.some((kk, ii) => kk !== refKeys[ii])) { synced = false; break; }
        }
        tries.push(synced ? { proposedHists, bds, logWtry } : null);
    }

    const logWs = tries.map((tr) => (tr ? tr.logWtry : -Infinity));
    const logZF = logSumExp(logWs);
    if (!Number.isFinite(logZF)) return reject;
    // K=1 ⇒ deterministic select (no rng draw) so the move is RNG-identical to the
    // single-try; K>1 ⇒ cumulative ∝exp pick.
    const starIdx = K === 1 ? (tries[0] ? 0 : -1) : pickProportionalLog(tRng, logWs);
    if (starIdx < 0 || !tries[starIdx]) return reject;
    const S = tries[starIdx]!;
    const Hp = S.proposedHists;
    const newBE = Hp[0].branchLength;

    // ---- reverse reference set at the selected joint state ----
    let logWHome = 0;
    for (let f = 0; f < N; f++) { const bd = S.bds[f]; logWHome += bd.logLHistory - bd.logProbSplitPrime - bd.logProbSampledPathsPrime; }
    const refWs: Real[] = [logWHome];

    const ikKey = makeBranchKey(i, k);
    if (!Hp[0].branchLength.has(ikKey)) return reject;
    const neighboursR: Node[] = [];
    for (const bk of Hp[0].tree) { const [a, b] = parseBranch(bk); if (a === j) neighboursR.push(b); else if (b === j) neighboursR.push(a); }
    const orientedR = orientGibbsTarget(Hp[0].tree, j, x, neighboursR, ikKey);
    if (orientedR === null) return reject;

    for (let tr = 0; tr < K - 1; tr++) {
        const uR = tRng();
        let logWrev = 0; let ok = true;
        for (let f = 0; f < N; f++) {
            const aRngR = mersenneTwisterRNG(((aRngBase ^ MTM_REV_BASE) + (tr * (N + 1) + (f + 1)) * SEED_STRIDE) >>> 0);
            const l_ik_f = Hp[f].branchLength.get(ikKey)!;
            const l_mx_f = Hp[f].branchLength.get(makeBranchKey(j, x))!;
            const l_lm = uR * l_ik_f;
            let bdR: PGAForwardBreakdown;
            try {
                bdR = await pruneGraftAlignForward(forkRng(aRngR), orientedR.i, j, x, orientedR.l, orientedR.n, Hp[f], l_lm, l_mx_f, bandWidth, paramsPerFamily[f], maxProposalSeqLen);
            } catch (e) { if (e instanceof NoTracebackPathError) { ok = false; break; } throw e; }
            if (!bdR.valid) { ok = false; break; }
            const w = bdR.logLHPrime - bdR.logProbSplit - bdR.logProbSampledPaths;
            if (!Number.isFinite(w)) { ok = false; break; }
            logWrev += w;
        }
        refWs.push(ok ? logWrev : -Infinity);
    }
    const logZR = logSumExp(refWs);
    if (!Number.isFinite(logZR)) return reject;

    // ---- shared-once terms ----
    const dPriorBE = blLogPrior(newBE) - blLogPrior(bE);
    const dTopoPrior = topologyLogPrior(Hp[0]) - topologyLogPrior(refHist);
    let selHR = 0;
    if (dataGuidedBeta !== undefined && fwdJX !== null) {
        const m = j;
        const revCands = enumerateAttachmentCandidates(Hp[0].tree, m, x, neighboursOf(m, Hp[0].tree), false);
        const revScores = await pooledCarriedEdgeScores(Hp, paramsPerFamily, dataGuidedBeta, m, x, revCands);
        const revIdx = revCands.findIndex((c) => c.targetBranch === ikKey);
        if (revIdx < 0) return reject;
        const logQrev = selectionLogQ(revScores, revIdx);
        if (!Number.isFinite(logQrev) || !Number.isFinite(logQfwd)) return reject;
        selHR = logQrev - logQfwd;
    }

    const logA = (logZF - logZR) + logLengthCorrection + dPriorBE + dTopoPrior + selHR;
    if (Number.isNaN(logA)) throw new Error('proposeSharedTopologyMTM: NaN logA');
    const debug = { sumPgaLogHR: logZF - logZR, logLengthCorrection, dPriorBE, dTopoPrior, logAccept: logA, proposedRefHistory: Hp[0], proposedBE: newBE };

    if (Util.log(tRng()) < logA) {
        for (let f = 0; f < N; f++) families[f].history = Hp[f];
        const newGlobal = new Map(currentGlobal);
        newGlobal.set('tree.branchLengths', { kind: 'RealMap', value: newBE } as StateSlot);
        const newLL = await target.familyDataLogLik(newGlobal);
        return { accepted: true, currentGlobal: newGlobal, currentLL: newLL, debug };
    }
    return { accepted: false, currentGlobal, currentLL, debug };
}

/**
 * F2.8 Inc 6c (lever 2) — the POOLED carried-substitution surrogate: for each
 * candidate interchange, `Σ_f β·(carried-alignment substitution logSub of family
 * f)`, each family scored on its OWN history with NO realignment (the bali-phy
 * `\proposal_L` edge score, generalised across families).  This pooled tempered
 * score is the RL-input-shaped scorer for the future reattachment-proposal
 * network.  Returns one score per move; `−∞` for any move unscoreable in some
 * family (so it is never selected). */
export async function pooledCarriedEdgeScores(
    histories: History[], paramsPerFamily: TKF92Params[], beta: Real,
    j: Node, x: Node, cands: OrientedCandidate[],
): Promise<Real[]> {
    const out = new Array<Real>(cands.length);
    for (let m = 0; m < cands.length; m++) {
        const c = cands[m];
        let s = 0;
        for (let f = 0; f < histories.length; f++) {
            const sf = await scoreCarriedEdge(paramsPerFamily[f], beta, histories[f], j, x, c.i, c.l, c.n, c.targetBranch);
            if (!Number.isFinite(sf)) { s = -Infinity; break; }
            s += sf;
        }
        out[m] = s;
    }
    return out;
}

/** A param-only merged extra: the family's NON-tree slots overlaid on the shared
 *  global parameter slots (drops the family's tree slots — the tree is shared). */
function mergedParamExtra(globalExtra: Map<string, StateSlot>, familyExtra: Map<string, StateSlot>): Map<string, StateSlot> {
    const out = new Map(globalExtra);
    for (const [k, v] of familyExtra) if (!isTreeSlot(k) && !out.has(k)) out.set(k, v);
    return out;
}

const isTreeSlot = (k: string): boolean =>
    k === 'tree.branchLengths' || k === 'tree.nodeTimes' || k === 'tree.clockRates';

/** Drop tree-state slots from a family extra (the tree is shared/materialized,
 *  not carried per-family). */
function stripTreeSlots(extra: Map<string, StateSlot>): Map<string, StateSlot> {
    const out = new Map<string, StateSlot>();
    for (const [k, v] of extra) if (!isTreeSlot(k)) out.set(k, v);
    return out;
}

/**
 * Build the {@link GlobalMoveTarget} for a mode-b run: each family's data LL is
 * `makeTargetLogLikelihood` over its history with effective lengths `r_f · b_e`
 * materialized; the shared prior is the b_e prior (ONCE) + the shared-param
 * priors (ONCE).  The per-family rate priors are NOT here — a rate-multiplier
 * move is single-family and folds its own prior. */
export function makeSharedTreeGlobalTarget(
    families: ChainState[],
    rate: Real[],
    config: MCMCConfig,
    globalTerms: LogTargetTerm[],
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- TargetConfig is internal to mcmc-runner
    targetConfig: any,
    branchLengthLogPrior: (bE: BranchLengthMap) => Real,
): GlobalMoveTarget {
    const dataLL = (globalExtra: Map<string, StateSlot>, f: number): Promise<Real> => {
        const bE = globalExtra.get('tree.branchLengths')!.value as BranchLengthMap;
        const merged = mergedParamExtra(globalExtra, families[f].extra);
        const params = tkf92ParamsFromState(merged, config.params);
        const matHist = materializeEffectiveLengths(families[f].history, bE, rate[f]);
        return makeTargetLogLikelihood(params, bindExtra(targetConfig, merged))(matHist);
    };
    return {
        familyDataLogLik: (globalExtra) => Promise.all(families.map((_, f) => dataLL(globalExtra, f))),
        globalLogPrior: (globalExtra) => {
            const bE = globalExtra.get('tree.branchLengths')!.value as BranchLengthMap;
            let s = branchLengthLogPrior(bE);                       // shared b_e prior, ONCE
            const st: ChainState = { history: families[0].history, extra: globalExtra };
            for (const t of globalTerms) s += t.logProb(st);        // shared-param priors, ONCE
            return s;
        },
    };
}
