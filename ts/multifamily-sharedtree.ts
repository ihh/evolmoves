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
import { runMCMC, MCMCConfig, MCMCResult, buildTargetConfig, bindExtra } from './mcmc-runner';
import { CollectionState, StateSlot, ChainState, LogTargetTerm, Operator } from './priors';
import { Real } from './mathutil';
import { TKF92Params, tkf92ParamsFromState } from './tkf';
import { BranchLengthMap } from './tree';
import { makeTargetLogLikelihood } from './mcmc';
import { mersenneTwisterRNG } from './rng';
import { History } from './history';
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
}

// Alignment movers only (NO topology / branch-length movers — they would break
// the shared-tree invariant).  pruneGraftAlign/pruneGraft are required fields,
// pinned to 0.
const DEFAULT_BLOCK_WEIGHTS: MCMCConfig['moveWeights'] = {
    alignSubtree: 5, alignBranch: 3, alignNode: 3, pruneGraftAlign: 0, pruneGraft: 0,
};
const expLogPrior = (rate: Real) => (bE: BranchLengthMap): Real => {
    let s = 0; for (const v of bE.values()) s += Math.log(rate) - rate * v; return s;
};
const lognormalLogPrior = (sigma: Real) => (r: Real): Real =>
    r > 0 ? -Math.log(r) - Math.log(sigma) - 0.5 * (Math.log(r) / sigma) ** 2 : -Infinity;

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

    // Split the PARAMETER terms into shared (global) vs per-family by linkage
    // (the tree is shared structurally, independent of this).
    const { globalTerms, localTerms } = splitTermsByLinkage(config.priorTerms ?? [], options.linkage);
    const { targetConfig } = buildTargetConfig(config.priorTerms, config.finalTarget);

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
            const rNew = rate[f] * Math.exp(logAlpha);
            const matHist = materializeEffectiveLengths(families[f].history, bE, rNew);
            const merged = mergedParamExtra(currentGlobal, families[f].extra);
            const params = tkf92ParamsFromState(merged, config.params);
            const llNew = await makeTargetLogLikelihood(params, bindExtra(targetConfig, merged))(matHist);
            // Single positive-real multiplicative proposal ⇒ Jacobian = logAlpha.
            const logAccept = (llNew - currentLL[f]) + (rLogPrior(rNew) - rLogPrior(rate[f])) + logAlpha;
            rProposed++;
            if (Math.log(bRng()) < logAccept) {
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
                const bENew = scaleBranchLengths(currentGlobal.get('tree.branchLengths')!.value as BranchLengthMap, Math.exp(logAlpha));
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
    }

    // Surface the final per-family rate multipliers on each block's finalExtra so
    // callers can read r_f (the result carries no dedicated per-family field).
    for (let f = 0; f < N; f++) lastBlocks[f].finalExtra.set(RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [rate[f]] });

    return {
        families: lastBlocks,
        globalExtra: currentGlobal,
        globalAcceptance: { accepted: gAccepted + rAccepted, proposed: gProposed + rProposed },
    };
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
