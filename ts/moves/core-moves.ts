/**
 * core-moves.ts — the data-driven dispatch registry for the runner's CORE (state-space) moves.
 *
 * WHY: `mcmc-runner.ts`'s per-iteration loop used to select a move via a long `} else if (moveType === '…')`
 * chain (~18 branches).  Each branch called a bespoke `tryXxx(…)` / `reattachMTM(…)` with its own argument
 * list and returned a complete {@link MoveOutcome} (acceptance already decided inside the kernel).  This module
 * replaces that chain with one {@link CoreMove} per `moveType`, keyed in {@link coreMoveRegistry}.  The runner
 * builds a {@link MoveExecContext} once at the dispatch point and does `coreMoveRegistry[moveType].execute(ctx)`.
 *
 * SPEC-FAITHFUL PROPOSAL FORM (M-A0(b0)): every `execute` returns a pure {@link MoveProposal} — the proposed
 * history + full `logHR` + its drawn `acceptDraw` — and does NOT decide acceptance.  The runner does the single
 * {@link kernelAccept} at the dispatch point (composing the axis-A move-type selection ratio).  Bit-identical
 * when that ratio is 0: the SAME kernel is called with the SAME args in the SAME order and draws its accept RNG
 * at the SAME position; `acceptDraw < logHR` reproduces the old in-move `log(u) < logHR`.  (The `mcmc.test.ts`
 * WASM-drift catcher + the `*bit-identical*` golden traces gate this.)
 *
 * NB — the FIRST dispatch branch (the plugin `op.propose(…)` / `termOp` path) is NOT a core move; it stays inline
 * in the runner and never routes through this registry.
 *
 * The `treeScale` / `branchSlide` moves are the only two that recompute `{LL, prior}` inside `execute` (to form
 * their `logHR`).  They READ the caches via `ctx.currentLL` / `ctx.currentPrior` and hand the recomputed values
 * back on the proposal as `newLL` / `newPrior`; the runner adopts them on accept (so the exact number of
 * `evalLL` calls is unchanged and the cache semantics match the old inline update).
 */
import { gpuBatchDeferredForward } from '../webgpu/dispatchers/batched-deferred-forward';
import { Util } from '../mathutil';
import type { History } from '../history';
import type { Real, RandomNumberGenerator } from '../mathutil';
import type { TKF92Params } from '../tkf';
import type { StateSlot, LogTargetTerm } from '../priors';
import type { TargetConfig, TreeScaling, BranchSliding } from '../mcmc';
import type { forkRng } from '../rng';
import type { branchLengthsStateSlot } from '../tree-state';
import type { MoveDescriptor } from './move-descriptor';
import type {
    MoveType, MoveProposal, MCMCConfig, LikelihoodWeightConfig, RepairAccept,
    reattachMTMProposal, batchReattachMTMProposal, sliceBranchMoveProposal, bindExtra, stripFactorOverrides,
    tryAlignSubtreeProposal, tryAlignBranchProposal, tryAlignNodeProposal, tryTkfdpTopologyProposal,
} from '../mcmc-runner';
import {
    alignSubtreeDescriptor, alignBranchDescriptor, alignNodeDescriptor,
    alignBranchFullDescriptor, alignNodeFullDescriptor,
    pruneGraftAlignDescriptor, pruneGraftDescriptor, sliceBranchDescriptor,
    slideNodeDescriptor, slideNodeAlignDescriptor, reattachMtmDescriptor,
    batchReattachDescriptor, timeValidSlideMtmDescriptor, timeValidSlideDescriptor,
    nniAlignDescriptor, nniDescriptor, tkfdpTopologyDescriptor,
    treeScaleDescriptor, branchSlideDescriptor,
} from './move-registry';

/** Every runner local (and helper) a core-move branch reads — bundled once per iteration at the dispatch point.
 *  Field-for-field the closure the old `else-if` chain captured; the function fields keep their exact kernel
 *  signatures via `typeof`, so an argument-order drift is a COMPILE error. */
export interface MoveExecContext {
    // --- chain state / per-iteration locals ---
    rng: RandomNumberGenerator;
    current: History;
    iterParams: TKF92Params;
    config: MCMCConfig;
    priorLogProb: (h: History) => Real;
    currentExtra: Map<string, StateSlot>;
    targetConfig: TargetConfig | undefined;
    proposalSeqCap: number;
    repairAccept: RepairAccept | undefined;
    anchorTerm: LogTargetTerm | undefined;
    cfgAttach: 'uniform' | LikelihoodWeightConfig;
    terms: LogTargetTerm[];
    repairFactorKeys: Set<string>;
    evalLL: (h: History) => Promise<Real>;

    // --- run-constant move tunables ---
    slideReach: number;
    slideDecay: number;
    sliceWidth: number;
    sliceSteps: number;
    pendantTries: number;
    pendantSigma: number;
    uclnHyper: { logMean: Real; logSd: Real } | undefined;
    bmtrN: number;
    bmtrExternal: 'carried' | 'uniform';
    bmtrRealign: boolean;
    bmtrReach: number;
    bmtrBeta: number;
    bmtrDeferPendant: boolean;
    bmtrOversample: number;
    logScaleBound: number;

    // --- the runner's {LL, prior} caches (treeScale/branchSlide READ these to form logHR; the
    //     recomputed values ride the proposal as `newLL`/`newPrior`, applied by the runner on accept) ---
    currentLL: Real;
    currentPrior: Real;

    // --- helpers used inline by the branches (module-level; carried so the wrap stays call-for-call identical) ---
    forkRng: typeof forkRng;
    bindExtra: typeof bindExtra;
    stripFactorOverrides: typeof stripFactorOverrides;
    branchLengthsStateSlot: typeof branchLengthsStateSlot;
    TreeScaling: typeof TreeScaling;
    BranchSliding: typeof BranchSliding;
    // The pure PROPOSAL variants (the runner does the single kernelAccept; see {@link CoreMove}).
    sliceBranchMoveProposal: typeof sliceBranchMoveProposal;
    reattachMTMProposal: typeof reattachMTMProposal;
    batchReattachMTMProposal: typeof batchReattachMTMProposal;
    tryAlignSubtreeProposal: typeof tryAlignSubtreeProposal;
    tryAlignBranchProposal: typeof tryAlignBranchProposal;
    tryAlignNodeProposal: typeof tryAlignNodeProposal;
    tryTkfdpTopologyProposal: typeof tryTkfdpTopologyProposal;
}

/** A self-describing core move: its {@link MoveDescriptor} (metadata) + an `execute` that reproduces the old
 *  dispatch branch verbatim, reading from {@link MoveExecContext}. */
export interface CoreMove {
    readonly descriptor: MoveDescriptor;
    /** Pure PROPOSAL (spec-faithful): compute the proposed history + `logHR` + drawn `acceptDraw`, no
     *  decision.  The runner does the single {@link kernelAccept}, composing the axis-A selection ratio. */
    execute(ctx: MoveExecContext): Promise<MoveProposal>;
}

/** The data-driven replacement for the runner's core-move `else-if` chain.  One entry per built-in `MoveType`
 *  (all except `'termOperator'`, which is the plugin-operator path handled inline in the runner). */
export const coreMoveRegistry: Record<Exclude<MoveType, 'termOperator'>, CoreMove> = {
    alignSubtree: {
        descriptor: alignSubtreeDescriptor,
        async execute(ctx) {
            return await ctx.tryAlignSubtreeProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.subtreeExpansionProb, ctx.config.bandWidth,
                ctx.priorLogProb,
                ctx.config.proposeEnvCoords, ctx.config.logEnvCoordsProposalProb,
                // #157: alignment moves don't change owned plugin state ⇒ bind the
                // current extra; the kernel scores current vs proposed history both
                // at this binding, so the override's owned-state factor cancels right.
                // DP-6: under a repair term the realign is scored with the cluster
                // overrides stripped (decoupled ℓ_sing) and `repairAccept` re-seats.
                ctx.currentExtra, ctx.proposalSeqCap, ctx.bindExtra(ctx.stripFactorOverrides(ctx.targetConfig, ctx.repairFactorKeys), ctx.currentExtra), ctx.repairAccept,
            );
        },
    },
    alignBranch: {
        descriptor: alignBranchDescriptor,
        async execute(ctx) {
            return await ctx.tryAlignBranchProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.currentExtra, ctx.proposalSeqCap, ctx.bindExtra(ctx.stripFactorOverrides(ctx.targetConfig, ctx.repairFactorKeys), ctx.currentExtra), ctx.repairAccept, ctx.anchorTerm,
            );
        },
    },
    alignNode: {
        descriptor: alignNodeDescriptor,
        async execute(ctx) {
            return await ctx.tryAlignNodeProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.currentExtra, ctx.proposalSeqCap, ctx.bindExtra(ctx.stripFactorOverrides(ctx.targetConfig, ctx.repairFactorKeys), ctx.currentExtra), ctx.repairAccept, ctx.anchorTerm,
            );
        },
    },
    alignBranchFull: {
        descriptor: alignBranchFullDescriptor,
        async execute(ctx) {
            // Unbanded (full-envelope) Holmes-Bruno: forces Infinity regardless of
            // config.bandWidth, so it's a true Gibbs move (~100% accept) that
            // resamples the whole alignment, not just a +-band excursion.
            return await ctx.tryAlignBranchProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, Infinity, ctx.priorLogProb, ctx.currentExtra, ctx.proposalSeqCap,
            );
        },
    },
    alignNodeFull: {
        descriptor: alignNodeFullDescriptor,
        async execute(ctx) {
            return await ctx.tryAlignNodeProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, Infinity, ctx.priorLogProb, ctx.currentExtra, ctx.proposalSeqCap,
            );
        },
    },
    pruneGraftAlign: {
        descriptor: pruneGraftAlignDescriptor,
        async execute(ctx) {
            // Stage 2 (reattach rewire): \pgamtm through the unified engine —
            // K=1, inherited pendant.  DB-equivalent to the old tryPruneGraftMove
            // PGA (\secref{prunegraftalign} Gate 1, maxDev 0.288); the w_z weight
            // carries the length correction the old PGA applied explicitly (log
            // ℓ_ln − log ℓ_ik).  Scores ONE branch.  Attach = the SHARED cfgAttach
            // policy (likelihood-weighted when configured — the bali-phy edge
            // selection of \secref{attachpolicy} \proposal_L — else uniform); the
            // single-try (K=1) is its only structural difference from reattachMtm.
            return await ctx.reattachMTMProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.proposalSeqCap,
                { realign: true, K: 1, pendant: 'inherited', attach: ctx.cfgAttach, logTrajectory: ctx.config.logTrajectory,
                  // F2.10 default-ON: unset MCMCConfig ⇒ both minimal-envelope features engaged.
                  realignOnlyWhenNecessary: ctx.config.realignOnlyWhenNecessary ?? true,
                  minimalRealignEnvelope: ctx.config.minimalRealignEnvelope ?? true }, ctx.currentExtra, ctx.terms,
            );
        },
    },
    pruneGraft: {
        descriptor: pruneGraftDescriptor,
        async execute(ctx) {
            // Stage 2: \pgmtm (non-realigning) through the unified engine.  Same
            // shared cfgAttach policy as SPRA (\secref{attachpolicy}).
            return await ctx.reattachMTMProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.proposalSeqCap,
                { realign: false, K: 1, pendant: 'inherited', attach: ctx.cfgAttach, logTrajectory: ctx.config.logTrajectory }, ctx.currentExtra, ctx.terms,
            );
        },
    },
    sliceBranch: {
        descriptor: sliceBranchDescriptor,
        async execute(ctx) {
            // \slicebranch — Gibbs slice-sample one branch length (\secref{slicesample}).
            return ctx.sliceBranchMoveProposal(
                ctx.rng, ctx.current, ctx.iterParams, ctx.priorLogProb, ctx.sliceWidth, ctx.sliceSteps, ctx.currentExtra,
            );
        },
    },
    slideNode: {
        descriptor: slideNodeDescriptor,
        async execute(ctx) {
            // Stage 2: SlideNode = \pgmtm under the distance-weighted (reach-d)
            // attachment proposal, now one engine (\secref{prunegraftalign}
            // Gate 4, reach-d DB maxDev 0.267).  The exact log Z_fwd − log Z_rev
            // selection term rides in via opts.attach.
            return await ctx.reattachMTMProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.proposalSeqCap,
                { realign: false, K: 1, pendant: 'inherited', attach: { reach: ctx.slideReach, decay: ctx.slideDecay } }, ctx.currentExtra, ctx.terms,
            );
        },
    },
    slideNodeAlign: {
        descriptor: slideNodeAlignDescriptor,
        async execute(ctx) {
            // Stage 2: SlideNodeAlign = \pgamtm under the reach-d attach proposal.
            return await ctx.reattachMTMProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.proposalSeqCap,
                { realign: true, K: 1, pendant: 'inherited', attach: { reach: ctx.slideReach, decay: ctx.slideDecay } }, ctx.currentExtra, ctx.terms,
            );
        },
    },
    reattachMtm: {
        descriptor: reattachMtmDescriptor,
        async execute(ctx) {
            // Unified single-target reattachment MTM (\secref{prunegraftalign}, \pgamtm):
            // K-try (offset, pendant) MTM on ONE uniform-chosen target branch, scored by
            // the w_z augmented-target weight.  This is the engine that subsumes the
            // SPRA-with-pendant-resample move (the old spraPendantMtm): realign=true ⇒
            // \pgamtm, resampled pendant ⇒ logNormal multiplier of the current pendant (σ=pendantSigma), shared cfgAttach policy
            // (likelihood-weighted when configured — same as SPRA/SPR now).  Its only
            // structural difference from SPRA is K>1 tries + the resampled pendant.
            // `reattachRealign=false` selects \pgmtm (non-realigning) instead.
            return await ctx.reattachMTMProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.proposalSeqCap,
                {
                    realign: ctx.config.reattachRealign ?? true, K: ctx.pendantTries, pendant: { sigma: ctx.pendantSigma },
                    attach: ctx.cfgAttach, logTrajectory: ctx.config.logTrajectory,
                    // The minimal-realign envelope is CONFIGURABLE on reattachMtm (the default topology mover)
                    // but defaults OFF (`?? false`, matching the opt-in `--minimal-realign-envelope` spec default):
                    // full-envelope realign is the default.  It is DB-exact + ~18% cheaper/move, but an RFdist/sec
                    // A/B (globins, 2026-07-15) showed it HALVES topology acceptance (3.2%→1.5%) AND biases toward
                    // SMALLER regrafts (RF/accept 3.78→2.32) — the pin forbids re-aligning the persistent columns,
                    // so a topology change that needs to shift them is rejected — net ≈ 0.34× RFdist/sec (3× WORSE
                    // topology mixing) despite the moves/sec win.  reattachMtm does NOT use realignOnlyWhenNecessary
                    // (it always realigns = full envelope).  Opt in via config for experiments (the discriminating-
                    // pin follow-up).  See CLAUDE.md F2.10.
                    minimalRealignEnvelope: ctx.config.minimalRealignEnvelope ?? false,
                    minimalEnvFlankErode: ctx.config.minimalEnvFlankErode,
                },
                ctx.currentExtra, ctx.terms,
            );
        },
    },
    batchReattach: {
        descriptor: batchReattachDescriptor,
        async execute(ctx) {
            // BMTR (\secref{batchreattach}): the batched product-space multiple-try
            // reattachment — reattachMtm generalised along the branch axis.  Mode-1 only
            // (v1); disabled in Mode-2 via MODE1_TOPOLOGY_MOVES.  The external proposal
            // `g` (carried surrogate / uniform) shapes the trial set; MH owns correctness.
            return await ctx.batchReattachMTMProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.proposalSeqCap,
                {
                    realign: ctx.bmtrRealign, N: ctx.bmtrN, pendant: { sigma: ctx.pendantSigma },
                    external: ctx.bmtrExternal, beta: ctx.bmtrBeta, reach: ctx.bmtrReach,
                    logTrajectory: ctx.config.logTrajectory,
                    // M3b: defer the pendant + route the batched marginal Forward to GPU (self-falls-back
                    // to the TS loop when no GPU host — the deferred move is bit-identical either tier at f64).
                    deferPendant: ctx.bmtrDeferPendant,
                    deferBatchImpl: ctx.bmtrDeferPendant ? gpuBatchDeferredForward : undefined,
                    // Stage 3: oversample the trial set (multiple u/l_mx per edge).  EXPLICIT opt-in only
                    // (`--bmtr-oversample`); NOT auto-enabled on GPU — a measured 6× RFdist/sec LOSS on
                    // globins (acc 16%→9.5%, moves/s 3.1× slower), because the per-candidate MIDPOINT
                    // forward (Phase A) is still CPU and scales with N — the GPU only offloads the pendant
                    // Forward.  Enabling it as a GPU default awaits Phase-A-on-GPU (see [[bmtr-gpu-ctxbuild]]).
                    oversample: ctx.bmtrOversample,
                },
                ctx.currentExtra, ctx.terms,
            );
        },
    },
    timeValidSlideMtm: {
        descriptor: timeValidSlideMtmDescriptor,
        async execute(ctx) {
            // Mode-2 time-valid subtree-slide, reach-d MULTIPLE-TRY, routed through the
            // unified reattachMTM (\secref{timingwrapper}, dated wrapper, scheme iii): K
            // age+rate tries on ONE B_valid target edge, |B_valid| count selection.
            // `uclnHyper` is the created-rate marginal (validated present above when wTVSM > 0).
            return await ctx.reattachMTMProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.proposalSeqCap,
                { realign: true, K: ctx.pendantTries, pendant: 'inherited', attach: 'uniform',
                  dated: { ucln: ctx.uclnHyper!, reach: ctx.slideReach,
                           attachLikelihood: ctx.config.reattachAttach === 'likelihood' ? { beta: ctx.config.reattachAttachBeta ?? 1 } : undefined } },
                ctx.currentExtra, ctx.terms,
            );
        },
    },
    timeValidSlide: {
        descriptor: timeValidSlideDescriptor,
        async execute(ctx) {
            // Mode-2 SINGLE-TRY time-valid subtree-slide (K=1, full B_valid), routed
            // through reattachMTM-dated (\secref{timingwrapper}).
            return await ctx.reattachMTMProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.proposalSeqCap,
                { realign: true, K: 1, pendant: 'inherited', attach: 'uniform',
                  dated: { ucln: ctx.uclnHyper!, reach: Infinity,
                           attachLikelihood: ctx.config.reattachAttach === 'likelihood' ? { beta: ctx.config.reattachAttachBeta ?? 1 } : undefined } },
                ctx.currentExtra, ctx.terms,
            );
        },
    },
    nniAlign: {
        descriptor: nniAlignDescriptor,
        async execute(ctx) {
            // Stage 3: NNIA = \pgamtm under the symmetric nearest-neighbour-interchange
            // attach policy (uniform over the 2(n-3) interchanges, ratio 1 — replaces
            // the asymmetric node-first selection).  \secref{attachpolicy}.
            return await ctx.reattachMTMProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.proposalSeqCap,
                { realign: true, K: 1, pendant: 'inherited', attach: 'nn',
                  // F2.10 default-ON: unset MCMCConfig ⇒ both minimal-envelope features engaged.
                  realignOnlyWhenNecessary: ctx.config.realignOnlyWhenNecessary ?? true,
                  minimalRealignEnvelope: ctx.config.minimalRealignEnvelope ?? true }, ctx.currentExtra, ctx.terms,
            );
        },
    },
    nni: {
        descriptor: nniDescriptor,
        async execute(ctx) {
            // Stage 3: NNI = \pgmtm under the symmetric interchange attach policy.
            return await ctx.reattachMTMProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.proposalSeqCap,
                { realign: false, K: 1, pendant: 'inherited', attach: 'nn' }, ctx.currentExtra, ctx.terms,
            );
        },
    },
    tkfdpTopology: {
        descriptor: tkfdpTopologyDescriptor,
        async execute(ctx) {
            // DP-6 (#230): symmetric NNI + decoupled realign routed through the born-only
            // column-changing repair (`acceptAlignProposal` + `repairAccept`).  TKF-DP-gated.
            return await ctx.tryTkfdpTopologyProposal(
                ctx.forkRng(ctx.rng), ctx.current, ctx.iterParams, ctx.config.bandWidth, ctx.priorLogProb, ctx.currentExtra,
                ctx.proposalSeqCap, ctx.repairAccept,
            );
        },
    },
    treeScale: {
        descriptor: treeScaleDescriptor,
        async execute(ctx) {
            // F3.2 Stage B — TreeScaling returns the new branch lengths
            // via `proposedBranchLengths`; wrap in an extraPatch with the
            // `'tree.branchLengths'` canonical slot.  h_prime.branchLength
            // is also populated for downstream compatibility.
            const { h_prime, proposedBranchLengths, logHastingsRatio: hr } = ctx.TreeScaling(ctx.rng, ctx.current, ctx.logScaleBound);
            const newLL = await ctx.evalLL(h_prime);
            const newPrior = ctx.priorLogProb(h_prime);
            const logAccept = hr + (newLL - ctx.currentLL) + (newPrior - ctx.currentPrior);
            if (Number.isNaN(logAccept)) throw new Error(`TreeScaling returned NaN logAccept.`);
            const patchedExtra = new Map(ctx.currentExtra);
            patchedExtra.set('tree.branchLengths', ctx.branchLengthsStateSlot(proposedBranchLengths));
            // Proposal form: draw the accept RNG here (unchanged position), defer the decision + cache update
            // to the runner (which adopts `newLL`/`newPrior` on accept).
            return { proposed: h_prime, acceptDraw: Util.log(ctx.rng()), logHR: logAccept, proposedExtra: patchedExtra, newLL, newPrior };
        },
    },
    branchSlide: {
        descriptor: branchSlideDescriptor,
        async execute(ctx) {
            // F3.2 Stage B — BranchSliding returns the new branch lengths
            // via `proposedBranchLengths`; wrap in an extraPatch.
            const bsResult = ctx.BranchSliding(ctx.rng, ctx.current);
            if (!bsResult) {
                throw new Error(`BranchSliding returned null (kernel/state invariant violation).`);
            }
            const newLL = await ctx.evalLL(bsResult.h_prime);
            const newPrior = ctx.priorLogProb(bsResult.h_prime);
            const logAccept = bsResult.logHastingsRatio + (newLL - ctx.currentLL) + (newPrior - ctx.currentPrior);
            if (Number.isNaN(logAccept)) throw new Error(`BranchSliding returned NaN logAccept.`);
            const patchedExtra = new Map(ctx.currentExtra);
            patchedExtra.set('tree.branchLengths', ctx.branchLengthsStateSlot(bsResult.proposedBranchLengths));
            return { proposed: bsResult.h_prime, acceptDraw: Util.log(ctx.rng()), logHR: logAccept, proposedExtra: patchedExtra, newLL, newPrior };
        },
    },
};
