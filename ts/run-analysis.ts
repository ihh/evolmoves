/**
 * run-analysis — the pure, fs-free, browser-safe SINGLE-CHAIN MCMC run core.
 *
 * This module contains EVERYTHING the CLI's single-chain `mcmc` path does AFTER
 * the input alignment + model files have been read into an in-memory
 * `initialHistory` / `params` / `alphabet`: sampling-term (plugin) registration,
 * the Mode-2 time-tree setup, the initial-log-likelihood report, runner-config
 * assembly, and (for {@link runSingleChainAnalysis}) the `runMCMC` call itself.
 *
 * It was extracted verbatim (a MECHANICAL MOVE — no target/algorithm/config
 * change) from `ts/cli/evolmoves.ts` so a Web Worker can run a chain from an
 * in-memory alignment (EvolBrew Phase 2b-i).  Byte-identical to the pre-extraction
 * CLI: the same terms are registered in the same order and the same `MCMCConfig`
 * is assembled.
 *
 * BROWSER-SAFETY CONTRACT:
 *   - This module imports NO node builtin (`fs`/`os`/`path`/…) and reads NO file.
 *     Its STATIC import closure is fs-free (all fs-tainted term factories are
 *     reached only through the lazy `import('./term-codec')` etc. below).
 *   - Anything that genuinely needs the filesystem is threaded in as plain data:
 *       * the `--final-target` swap target, `--masco`/`--bdmm` deme lists, and the
 *         raw contents of a `--mixfrag` / `--sample-mixfrag` file  →  {@link AnalysisResolvedInputs}
 *       * the live-trace / nn-trajectory sinks + the stderr logger + the
 *         validation-abort action  →  {@link AnalysisHooks}
 *   - `process` is never referenced directly: stderr goes through `hooks.log`
 *     and validation aborts go through `hooks.fail` (the CLI wires these to
 *     `process.stderr.write` + `process.exit(1)`; a browser can throw instead).
 */

import { Util } from './mathutil';
import type { History } from './history';
import { BuildMSA } from './history';
import { parsePartition } from './substmodels/partition-rate';
import { TKF92Params, tkf92ParamsFromState } from './tkf';
import type { Alphabet } from './sequence';
import { GetTreeNodes, parseBranch, BranchKey } from './tree';
import { BlockyRateMatrix } from './submat';
import { seededRNG } from './rng';
import { uniformAdmissibleProposeEnvCoords, uniformAdmissibleLogEnvCoordsProposalProb } from './envelope';
import { makeTKFLogLikelihood } from './mcmc';
import { parseDateOrNumber } from './io/decimal-year';
// mcmc-runner statically imports `fs` (its checkpoint snapshot writer), so pull its
// VALUES lazily (below) to keep this module's static import closure node-builtin-free;
// only the erased TYPES come in statically here.
import type { MCMCConfig, MCMCResult, MCMCMoveWeights } from './mcmc-runner';
import type { LogTargetTermSpec } from './term-codec';
import type { MTState } from './rng';
import type { StateSlot, EffectClass } from './priors';
import type { CheckpointStore } from './checkpoint-store-memory';
import { parseOptions } from './options-spec';

/**
 * Default cross-class TOPOLOGY weight (`C_topology`) applied when `--class-weight-topology` is unset.
 * Data-driven: `calibrate-weights` (topology trace-ESS on simulated protein fixtures, 8+12 leaves,
 * 3000-iter chains) found topology up-weighting ~DOUBLES topology ESS with a plateau knee at ≈3 —
 * `topoESS` 20.5→32.2→42.6→43.1 for `C_topology` 1→2→3→4, then flat (no further reliable gain and no
 * collapse out to C=12).  3 sits at the knee: it captures the full reliable mixing gain without
 * over-weighting topology (which could waste effort on hard, divergent alignments where topology moves
 * reject).  A well-chosen fixed operator weighting matches the best learned move-type policy we could
 * train (`doc/findings/nn-movetype-kernel-2026-07-11.md`), so this default hands users that calibrated
 * policy with no per-run step; recalibrate for atypical data.  Set to `1` for byte-identical
 * pre-calibration behaviour.
 */
export const DEFAULT_CLASS_WEIGHT_TOPOLOGY = 3;

/**
 * Filesystem-resolved inputs the CLI reads and threads in (the module never
 * touches the disk itself).  All optional: a browser worker that uses none of
 * these features passes `{}` (or omits it).
 */
export interface AnalysisResolvedInputs {
    /** `--final-target`: the substitution-only swap target (built via
     *  `makeSubstitutionSwapTarget` from a second model file). */
    finalTarget?: MCMCConfig['finalTarget'];
    /** `--masco` deme ordering (derived from the `--masco-deme-data` TSV). */
    mascoDemes?: string[];
    /** `--bdmm` type ordering (derived from the `--bdmm-deme-data` TSV). */
    bdmmTypes?: string[];
    /** `--seir-phydyn` deme ordering (derived from the `--seir-phydyn-deme-data` TSV). */
    seirPhydynDemes?: string[];
    /** Raw JSON text of a `--mixfrag <file>` (only when the flag is a path). */
    mixfragContent?: string;
    /** Raw JSON text of a `--sample-mixfrag <file>` (only when the flag is a path). */
    sampleMixfragContent?: string;
    /** F4.6 — an opaque run-identity fingerprint (the model+data+run options hash) the CLI
     *  computes; stamped into `--checkpoint` snapshots so `--resume` can refuse a mismatched run. */
    manifestHash?: string;
    /** F4.6 — the fs checkpoint sink for `--checkpoint`, injected by the CLI (this module is
     *  fs-free, so the concrete `fsCheckpointStore(path)` is constructed CLI-side and passed in). */
    checkpointStore?: CheckpointStore;
    /** F4.6 — resume state deserialized by the CLI from a `--resume <file>` checkpoint (fs read +
     *  cigartree/extra/RNG decode happen in the CLI so this module stays fs-free).  When present,
     *  {@link buildAnalysisConfig} continues the chain from this exact position for `--iterations`
     *  MORE iterations, bit-identically. */
    resumeState?: {
        /** The checkpointed history (used as the run's initial state). */
        history: History;
        /** Restored `ChainState.extra` (owned slots; tree.* regenerated from branch lengths). */
        extra: Map<string, StateSlot>;
        /** Exact MT19937 stream position, when the checkpoint carried it (bit-exact resume). */
        rngState?: MTState;
        /** Legacy RNG replay count (used when `rngState` is absent). */
        rngCallCount?: number;
        /** Per-move adaptation state to restore. */
        moveState: Record<string, unknown>;
        /** F4.6 (#39) — the mid-window adaptive-op acceptance counters (absent on legacy checkpoints). */
        adaptWindow?: Record<string, { accepted: number; proposed: number }>;
        /** F4.6 (#39) — the checkpoint's cached log-target (adopted when it matches to rounding). */
        logLikelihood?: number;
        /** Iteration index to resume AT (snapshot iter + 1). */
        startIter: number;
    };
}

/**
 * Host sinks + logging, all optional.  The CLI wires these to fs/stderr/exit; a
 * browser worker supplies whatever it needs (or nothing).
 */
export interface AnalysisHooks {
    /** stderr-style progress/announce writer (defaults to a no-op). */
    log?: (msg: string) => void;
    /** Aborts on an option-validation failure (defaults to throwing).  The CLI
     *  wires this to `process.exit(1)` after `log`-ing the error line. */
    fail?: () => never;
    /** Live per-thinned-sample trace sink (single-chain trace file). */
    onThinnedSample?: MCMCConfig['onThinnedSample'];
    /** Per-iteration state sink (fired every iteration with the current history +
     *  `ChainState.extra`).  A browser dashboard caches the latest `extra` here to
     *  read sampled-term scalars in `onThinnedSample`.  The CLI passes none, so it
     *  stays `undefined` and the Node result path is byte-identical. */
    onSampleState?: MCMCConfig['onSampleState'];
    /** nn attachment-trajectory proposal sink (`--nn-log-trajectories`). */
    onProposal?: MCMCConfig['onProposal'];
    /** Whether to capture the reattach attachment-selection trajectory. */
    logTrajectory?: boolean;
    /** Fired with the assembled setup just before it is returned (the single-chain
     *  path goes through {@link runSingleChainAnalysis}, which does not otherwise
     *  surface the setup).  The CLI uses it to capture the initial move-weights for
     *  its post-run adapted-move-mix report. */
    onSetup?: (setup: AnalysisSetup) => void;
    /** Cooperative-cancellation predicate ({@link MCMCConfig.shouldStop}) — a Web Worker's Stop button
     *  wires this so the chain halts yet RETURNS NORMALLY, its partial trace preserved. */
    shouldStop?: () => boolean;
    /** Cooperative scheduler yield ({@link MCMCConfig.cooperativeYield}) — a Web Worker wires a macrotask
     *  yield so its Stop message is delivered mid-run (so `shouldStop` becomes responsive).  CLI: unset. */
    cooperativeYield?: () => Promise<void> | void;
}

/** Everything the CLI's dispatch paths (single / replica / multichain / families)
 *  need out of the shared setup. */
export interface AnalysisSetup {
    config: MCMCConfig;
    /** Wall-clock budget (seconds) from `--max-seconds`, or undefined if unset.  The kernel
     *  owns no clock (see `ts/run-controls.ts`); a single-chain runner folds this into
     *  `config.shouldStop` at its boundary, so the shared `config` here stays clock-free
     *  (the browser worker consumes `config` directly and adds only its own cancel stop). */
    maxSeconds: number | undefined;
    /** Possibly re-derived history (strict-clock re-derives branch lengths). */
    initialHistory: History;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- LogTargetTerm[], kept loose as in the CLI
    priorTerms: any[];
    priorTermSpecs: LogTargetTermSpec[];
    moveWeights: MCMCMoveWeights;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- StateSlot map, kept loose as in the CLI
    resumeExtra: Map<string, any> | undefined;
}

/**
 * Register all sampling terms, build the Mode-2 time-tree state (if any), report
 * the initial folded-model log-likelihood, and assemble the single-chain
 * `MCMCConfig`.  Shared by the CLI's single-chain path (via
 * {@link runSingleChainAnalysis}) AND its replica / multichain / families paths
 * (which reuse `config` + the returned term arrays).  fs-free.
 */
export async function buildAnalysisConfig(
    initialHistory: History,
    params: TKF92Params,
    alphabet: Alphabet,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- raw commander opts, mirrors the CLI handler
    opts: any,
    resolved?: AnalysisResolvedInputs,
    hooks?: AnalysisHooks,
): Promise<AnalysisSetup> {
    // Re-derive the coerced run config exactly as the CLI does (parseOptions is
    // pure — calling it again yields the same scalars).
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- kept loose (the CLI casts to McmcOptions, a CLI-private type)
    const cfg = parseOptions(opts) as any;
    const log: (msg: string) => void = hooks?.log ?? (() => { /* no-op */ });
    const fail: () => never = hooks?.fail ?? ((): never => {
        throw new Error('runSingleChainAnalysis: option validation failed (see preceding log output).');
    });
    const quiet: boolean = cfg.quiet;
    const seed: number = cfg.seed;
    const iterations: number = cfg.iterations;
    // F4.6 checkpoint/resume.  On resume, continue from the checkpointed position for
    // `--iterations` MORE iterations: the run's total numIterations is startIter + iterations,
    // and the checkpointed history/extra/RNG/move-state (decoded by the CLI) seed the run so the
    // continuation is bit-identical to one uninterrupted run of the same total length.
    const resumeState = resolved?.resumeState;
    if (resumeState) initialHistory = resumeState.history;
    const numIterations: number = resumeState ? resumeState.startIter + iterations : iterations;
    const thinning: number = cfg.thinning;
    const burnIn: number = cfg.burnIn;
    const maxSeconds: number | undefined = cfg.maxSeconds;
    const targetESS: number | undefined = cfg.targetEss;
    const autoMode: boolean = cfg.auto || targetESS !== undefined;
    const essMetric = cfg.essMetric;
    const diagnosticInterval = Math.max(8, cfg.diagnosticInterval || 50);
    const finalTarget = resolved?.finalTarget;
    const mascoDemes: string[] = resolved?.mascoDemes ?? [];
    const bdmmTypes: string[] = resolved?.bdmmTypes ?? [];
    const seirPhydynDemes: string[] = resolved?.seirPhydynDemes ?? [];
    // Tree-prior selection (registry-driven, pure): recompute here so the module
    // is self-contained.  The CLI already computed the same value up-front to
    // drive its opts normalisation.
    const { selectTreePrior } = await import('./timetree/tree-prior-registry');
    const activeTreePrior = selectTreePrior(opts);
    // Issue #54 item 5: the FBD sampled-ancestor toggle is not yet an exact move on a dated-tree run
    // (see fbdSampledAncestorUnsupportedReason) — refuse here too so manifest/web launches fail cleanly.
    {
        const { fbdSampledAncestorUnsupportedReason } = await import('./timetree/tree-prior-registry');
        const saReason = fbdSampledAncestorUnsupportedReason(opts);
        if (saReason) { log(saReason); fail(); }
    }
    // buildTerm reaches fs-tainted factories (trait-ctmc → leaf-annotations) — load
    // it lazily so this module's STATIC import closure stays fs-free.
    const { buildTerm } = await import('./term-codec');
    // mcmc-runner's values are loaded lazily too (it statically imports `fs`).
    const {
        buildTargetConfig,
        MODE1_TOPOLOGY_MOVES, MODE1_BRANCH_LENGTH_MOVES, MODE2_NATIVE_TOPOLOGY_MOVES, ALIGNMENT_MOVES,
        FIXED_ALIGNMENT_DISABLED_MOVES, FIXED_TOPOLOGY_DISABLED_MOVES,
    } = await import('./mcmc-runner');
    // The Electric Monk fixed-alignment profile's disabled-move set is DECLARED on its descriptor
    // (`PluginDescriptor.disablesMoves`); the runner applies it from there (see the `opts.electricMonk`
    // block below).  `ELECTRIC_MONK_DISABLED_MOVES` (mcmc-runner) is the effect-derived canonical set
    // the descriptor must equal (pinned by the `electric-monk-plugin` membership test).
    const { factorPluginRegistry, normalizeElectricMonkAlias } = await import('./factor-registry');
    // Back-compat: `--beast-mode` selects the same profile as `--electric-monk` (+ old manifests
    // carry `beastMode:true`).  Normalise onto the canonical `electricMonk` opts key up front so the
    // term registration + move-disable + `indel-pairhmm` override all see one flag.
    normalizeElectricMonkAlias(opts);
    // F2.9: the ancestral-sequence Gibbs term registered by --summed-out-msa
    // (built below; pushed onto priorTerms once the array exists).
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- LogTargetTerm, kept loose like priorTerms
    let summedOutAncestralTerm: any;

        const moveWeights: MCMCMoveWeights = {
            alignSubtree: cfg.weightAlign,
            alignBranch: cfg.weightBranch,
            alignNode: cfg.weightNode,
            pruneGraftAlign: cfg.weightSpra,
            pruneGraft: cfg.weightSpr,
            nniAlign: cfg.weightNnia,
            nni: cfg.weightNni,
            treeScale: cfg.weightScale,
            branchSlide: cfg.weightSlide,
            sliceBranch: cfg.weightSliceBranch,
            slideNode: cfg.weightSlideNode,
            slideNodeAlign: cfg.weightSlideNodeAlign,
            reattachMtm: cfg.weightSpraPendantMtm,
            batchReattach: cfg.weightBatchReattach,
            timeValidSlideMtm: cfg.weightTimevalidSlideMtm,
            timeValidSlide: cfg.weightTimevalidSlide,
        };

        if (opts.sampleTkfdp) {
            // TKF-DP is FIXED-ALIGNMENT in this version (column-changing realignment is a
            // later increment): disable every move that changes the alignment columns OR the
            // topology (the partition / Potts / α_z resampling are the term's own operators).
            // The disabled set is DERIVED from the canonical effect-class sets
            // (ALIGNMENT_MOVES ∪ MODE1_TOPOLOGY_MOVES ∪ MODE2_NATIVE_TOPOLOGY_MOVES) so a new
            // alignment/topology move is caught automatically — the old hand-list had gone
            // stale (it omitted alignBranchFull / alignNodeFull).  Branch-length SCALING moves
            // (treeScale / branchSlide) are KEPT — they change the substitution likelihood, not
            // the columns, so the partition stays valid.  EXCEPTION (bespoke, preserved):
            // sliceBranch is ALSO disabled even though it's a branch-length move — its
            // peeled-likelihood fast-path does NOT route through the 'substitution-felsenstein'
            // override TKF-DP installs, so it would mis-score the branch.  Do NOT re-enable
            // without confirming sliceBranch honours the factor override.
            const tkfdpDisabled: (keyof MCMCMoveWeights)[] = [
                ...FIXED_ALIGNMENT_DISABLED_MOVES,
            ];
            // --tkfdp-realign keeps alignBranch LIVE (the pinned-pair realign co-samples the
            // alignment within a partition-preserving span via proposeRealignAnchors).
            const keepAlignBranch = !!opts.tkfdpRealign;
            const requested = tkfdpDisabled.filter((k) => !(keepAlignBranch && k === 'alignBranch') && (moveWeights[k] ?? 0) > 0);
            for (const k of tkfdpDisabled) {
                if (keepAlignBranch && k === 'alignBranch') continue;
                moveWeights[k] = 0;
            }
            if (requested.length > 0 && !quiet) {
                log(`--sample-tkfdp (fixed-alignment): DISABLED alignment/topology move(s) [${requested.join(', ')}] — TKF-DP samples the partition + coupling, not the alignment or topology. Branch-length scaling (treeScale/branchSlide) stays; opt into topology with --weight-tkfdp-topology.\n`);
            }
            // #230: TKF-DP TOPOLOGY co-sampling — opt-in via --weight-tkfdp-topology (default 0 ⇒
            // fixed topology).  tkfdpTopology was disabled above (it's in MODE1_TOPOLOGY_MOVES);
            // re-enable it here if requested.  It is the ONLY topology move compatible with the
            // born-only column-changing repair (the reattachMTM-routed nni/pruneGraft fold the
            // prior into w_z and throw on a repair term).
            const wTkfdpTopo = parseFloat(opts.weightTkfdpTopology);
            if (wTkfdpTopo > 0) moveWeights.tkfdpTopology = wTkfdpTopo;
        }

        if (opts.sampleDynfield) {
            // dynfield (cap>2 latent-dynamic-field) is FIXED-ALIGNMENT in this CLI version
            // (column-changing realignment routes through the born-only repair — a later
            // increment): disable every move that changes the alignment columns OR the topology
            // (the partition / site-class / field-parameter resampling are the term's own
            // operators).  Same canonical disabled set + branch-length-scaling-kept rationale as
            // --sample-tkfdp above (sliceBranch is also disabled: its peeled-likelihood fast-path
            // does NOT route through the 'substitution-felsenstein' override dynfield installs).
            const dynfieldDisabled: (keyof MCMCMoveWeights)[] = [
                ...FIXED_ALIGNMENT_DISABLED_MOVES,
            ];
            const requested = dynfieldDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of dynfieldDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                log(`--sample-dynfield (fixed-alignment): DISABLED alignment/topology move(s) [${requested.join(', ')}] — dynfield samples the partition + site-classes + field parameters, not the alignment or topology. Branch-length scaling (treeScale/branchSlide) stays.\n`);
            }
        }

        if (opts.sampleCat) {
            // CAT (CAT-Poisson DP site-profile mixture, \secref{cat}) now CO-SAMPLES the alignment
            // via the born-only column repair (\secref{cat-moving-align}): alignSubtree / alignBranch
            // / alignNode stay LIVE (each strips the CAT 'substitution-felsenstein' override, realigns
            // decoupled, and fires the term's onHistoryProposed to re-key persisting columns' classes +
            // seat born columns from the CRP prior predictive).  Everything else that changes the
            // column set or topology is still disabled: the *Full realign variants (they do not route
            // the repair strip), the TOPOLOGY moves (nni/pruneGraft/reattachMtm/batchReattach — the
            // reattachMTM-routed ones fold the prior into w_z and THROW on a repair term; native
            // topology co-sampling is a later increment), and sliceBranch (its peeled fast-path
            // bypasses the override).  Branch-length SCALING (treeScale/branchSlide) stays.
            const catKeepAlign = new Set<keyof MCMCMoveWeights>(['alignSubtree', 'alignBranch', 'alignNode']);
            const catDisabled = (FIXED_ALIGNMENT_DISABLED_MOVES as readonly (keyof MCMCMoveWeights)[])
                .filter((k) => !catKeepAlign.has(k));
            const requested = catDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of catDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                log(`--sample-cat: co-samples the alignment via alignSubtree/alignBranch/alignNode + the born-only column repair; DISABLED topology/other move(s) [${requested.join(', ')}]. Branch-length scaling (treeScale/branchSlide) stays; opt into topology with --weight-cat-topology.\n`);
            }
            // CAT TOPOLOGY co-sampling (\secref{cat-topology}) — opt-in via --weight-cat-topology (default 0
            // ⇒ fixed topology).  tkfdpTopology was zeroed above (it's in FIXED_ALIGNMENT_DISABLED_MOVES); it
            // is the ONLY topology move compatible with the born-only column repair (the reattachMTM-routed
            // nni/pruneGraft fold the prior into w_z and throw on a repair term), so re-enable it here.  It
            // fires the CAT term's onHistoryProposed (catColumnChangingRepair) exactly as an alignment move
            // does — the same born-only re-seat across the tree change.
            const wCatTopo = parseFloat(opts.weightCatTopology ?? '0');
            if (wCatTopo > 0) moveWeights.tkfdpTopology = wCatTopo;
        }

        if (opts.sampleSiteOmega) {
            // Codon site-ω (\secref{codonsiteomega}) is FIXED-ALIGNMENT (the per-column ω-class
            // partition is keyed by column): disable alignment/topology moves — same canonical
            // disabled set + kept branch-length-scaling rationale as --sample-cat above.
            const siteOmegaDisabled: (keyof MCMCMoveWeights)[] = [
                ...FIXED_ALIGNMENT_DISABLED_MOVES,
            ];
            const requested = siteOmegaDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of siteOmegaDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                log(`--sample-site-omega (fixed-alignment): DISABLED alignment/topology move(s) [${requested.join(', ')}] — the per-site ω-class mixture is column-keyed. Branch-length scaling stays.\n`);
            }
        }

        if (opts.sampleMutselSites) {
            // Site-heterogeneous MutSel (MutSel-CAT, \secref{mutselsites}) is FIXED-ALIGNMENT for
            // exactly the reason --sample-site-omega just above is: its latent `site.mutselClass`
            // (a StringMap) is keyed by COLUMN COORDINATE, and — unlike `cat` / `branch-site-omega` —
            // it declares NO `onHistoryProposed` repair hook and no `realignDecoupledFactors`.
            //
            // ★ THE BUG.  This block did not exist, so the alignment/topology moves stayed LIVE while
            // the registration log claimed "FIXED alignment".  A realign changes the column coord keys,
            // and `site.mutselClass` is seeded as an EMPTY Map whose missing keys read as class 0 — so
            // every BORN column was silently re-seated to profile 0.  That is a wrong but FINITE
            // likelihood: no throw, exit 0.  Reproduced: `--sample-mutsel-sites 2` on a codon fixture
            // logged "FIXED alignment" and then "Subtree realignment 1 / 2 (50.0%)" — an accepted
            // realign.  Same canonical disabled set + kept branch-length scaling as its siblings.
            const mutselSitesDisabled: (keyof MCMCMoveWeights)[] = [
                ...FIXED_ALIGNMENT_DISABLED_MOVES,
            ];
            const requested = mutselSitesDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of mutselSitesDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                log(`--sample-mutsel-sites (fixed-alignment): DISABLED alignment/topology move(s) [${requested.join(', ')}] — the per-site fitness-profile class is column-keyed and has no realign repair hook. Branch-length scaling stays.\n`);
            }
        }

        if (opts.partition) {
            // F2.6 given-label partition rates (\secref{partitionrate}) are FIXED-ALIGNMENT: the
            // per-column category label is column-index-keyed (the alignment column order IS the
            // partition), so disable alignment/topology moves — same canonical disabled set + kept
            // branch-length-scaling rationale as --sample-site-omega above.
            const partitionDisabled: (keyof MCMCMoveWeights)[] = [
                ...FIXED_ALIGNMENT_DISABLED_MOVES,
            ];
            const requested = partitionDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of partitionDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                log(`--partition (fixed-alignment): DISABLED alignment/topology move(s) [${requested.join(', ')}] — the per-column category partition is column-keyed. Branch-length scaling stays.\n`);
            }
        }

        if (opts.sampleRaserPersite) {
            // Per-site RASER (\secref{raserpersite}) is FIXED-ALIGNMENT (the per-column ν-class
            // partition site.nuClass is keyed by column) — UNLIKE the global-ν v1 (--sample-raser),
            // which has no column latent and co-samples the alignment freely.  Same canonical
            // disabled set + kept branch-length-scaling as --sample-site-omega / --sample-cat.
            const raserPersiteDisabled: (keyof MCMCMoveWeights)[] = [
                ...FIXED_ALIGNMENT_DISABLED_MOVES,
            ];
            const requested = raserPersiteDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of raserPersiteDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                log(`--sample-raser-persite (fixed-alignment): DISABLED alignment/topology move(s) [${requested.join(', ')}] — the per-site ν-class mixture is column-keyed. Branch-length scaling stays.\n`);
            }
        }

        if (opts.branchSiteOmega) {
            // Branch-SITE ω (\secref{branchsite}, Yang-Nielsen model A) is column-keyed (the per-site
            // 4-class partition) AND branch-keyed (the foreground clade's branch set).  Default v1 is
            // FIXED-ALIGNMENT + FIXED-TOPOLOGY.  With --branch-site-omega-moving
            // (\secref{branchsite-moving-align}) it CO-SAMPLES THE ALIGNMENT via the born-only column
            // repair — alignBranch/alignNode stay LIVE (each strips the branch-site override, realigns
            // decoupled, and fires onHistoryProposed to re-seat born columns from the Cat(w) prior).
            // Topology stays fixed either way (the foreground clade must stay monophyletic).  (The
            // whole-subtree alignSubtree stays disabled here — it has a codon-alphabet rewind bug
            // unrelated to this plugin; alignBranch/alignNode suffice for column co-sampling.)
            const bsKeepAlign = opts.branchSiteOmegaMoving
                ? new Set<keyof MCMCMoveWeights>(['alignBranch', 'alignNode'])
                : new Set<keyof MCMCMoveWeights>();
            const branchSiteDisabled = (FIXED_ALIGNMENT_DISABLED_MOVES as readonly (keyof MCMCMoveWeights)[])
                .filter((k) => !bsKeepAlign.has(k));
            const requested = branchSiteDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of branchSiteDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                log(opts.branchSiteOmegaMoving
                    ? `--branch-site-omega --branch-site-omega-moving: co-samples the alignment via alignBranch/alignNode + the born-only column repair; DISABLED topology/subtree move(s) [${requested.join(', ')}]. Branch-length scaling stays.\n`
                    : `--branch-site-omega (fixed-alignment + fixed-topology): DISABLED alignment/topology move(s) [${requested.join(', ')}] — the per-site ω-class mixture is column-keyed and the foreground clade is topology-keyed. Branch-length scaling stays.\n`);
            }
        }

        if (opts.branchOmega) {
            // Branch-site ω (\secref{branchmodel}) is FIXED-TOPOLOGY (the foreground clade's branch
            // set — the κ branch→class map — is derived from the topology + node ids): disable
            // TOPOLOGY moves only.  UNLIKE the per-column mixtures, alignment moves are FINE (κ is
            // branch-keyed, not column-keyed), as are branch-length moves.
            const branchOmegaDisabled: (keyof MCMCMoveWeights)[] = [
                ...FIXED_TOPOLOGY_DISABLED_MOVES,
            ];
            const requested = branchOmegaDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of branchOmegaDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                log(`--branch-omega (fixed-topology): DISABLED topology move(s) [${requested.join(', ')}] — the foreground clade's branch set is topology-keyed. Alignment + branch-length moves stay.\n`);
            }
        }

        if (opts.mixdom || opts.sampleMixdom) {
            // MixDom v1 is FIXED-TOPOLOGY.  The within-gap ordering ψ ('indel.ordering')
            // is keyed by BRANCH, so a topology move that creates a new branch leaves ψ
            // without a path for it during the move's transient forward eval (the
            // mixdomColumnOrder composer throws).  The ALIGNMENT is still co-sampled —
            // alignSubtree/alignBranch/alignNode route through the decoupled-realign +
            // reconcileOrdering machinery (DB-validated by the joint-(H,ψ) gate) — and so
            // are branch lengths (treeScale/branchSlide/sliceBranch change lengths, not the
            // branch SET, so ψ stays valid).  Topology co-sampling under MixDom (reconciling
            // ψ across new/removed branches, then DB-validating the joint (H,ψ,topology)) is
            // a clearly-scoped follow-up — mirroring TKF-DP's fixed-alignment→topology path.
            // Every TOPOLOGY-changing builtin (Mode-1 topology moves incl. tkfdpTopology,
            // plus the Mode-2-native time-valid slides) — from the canonical classification
            // in mcmc-runner, so a future topology move is caught here automatically.
            // Branch-length moves (treeScale/branchSlide/sliceBranch) are KEPT: they change
            // lengths, not the branch SET, so ψ stays valid.
            const mixdomTopoMoves = [...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES];
            const requested = mixdomTopoMoves.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const key of mixdomTopoMoves) moveWeights[key] = 0;
            if (requested.length > 0 && !quiet) {
                log(`Note: --mixdom is fixed-topology in v1; disabling topology move(s) ${requested.join(', ')} (set weight 0). The alignment + within-gap ordering ψ are still co-sampled.\n`);
            }
        }
        if (opts.electricMonk) {
            // F1.7 Electric Monk (the "take-the-alignment-on-faith" fixed-alignment profile):
            // a fixed-alignment, indel-OFF, gaps-as-missing-data run (BEAST/RevBayes semantics —
            // pure Felsenstein on the fixed alignment).  The disabled move set is DECLARED by the
            // plugin (`PluginDescriptor.disablesMoves`) — every RE-ALIGNING move (the alignment
            // moves + the realigning topology moves) + sliceBranch; the indel factor is dropped by
            // the `electricMonkIndelTarget` term (an `indel-pairhmm` override → 0) registered
            // below.  UNLIKE the fixed-alignment substitution plugins, the NON-realigning topology
            // moves (pruneGraft/nni/slideNode/timeValidSlide) STAY — a BEAST-style run searches
            // topology — as do the branch-length scaling moves (treeScale/branchSlide).
            const emDesc = factorPluginRegistry.find((p) => p.name === 'electric-monk')!;
            const emDisabled = (emDesc.disablesMoves ?? []) as (keyof MCMCMoveWeights)[];
            const requested = emDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of emDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                log(`--electric-monk (fixed alignment, gaps as missing data, indel model off): DISABLED re-aligning move(s) [${requested.join(', ')}]. Tree topology (SPR/NNI), branch-length, and substitution-parameter moves stay.\n`);
            }
        }
        // ── The GENERIC descriptor-driven move disable ────────────────────────────────────────────
        // The generalisation of the Electric-Monk block just above (which keeps its own bespoke log
        // wording): apply `PluginDescriptor.disablesMoves` for EVERY active factor owner, so a move a
        // plugin cannot score correctly is zeroed from the DECLARATION, not from a hand-written block.
        //
        // Today this is what zeroes `sliceBranch` for every `factorComposition: 'override-single-class'`
        // owner — DERIVED in `ts/factor-registry.ts deriveFactorComposition`, see its doc comment for
        // the bug.  In short: `sliceBranchMoveProposal` takes no `TargetConfig`, scores
        // `makePeeledLogSub(history, params.sub, …) + computeLogIndel(…)` on the BASE model, and
        // returns `kind:'gibbs', logHR: 0` — so under a factor override it accepted a wrongly-scored
        // slice with probability one (a wrong stationary law).  Reproduced LIVE at 6/6 accepts under
        // `--sample-raser`, `--mixfrag`, `--mixdom`, `--branch-omega` and `--summed-out-msa`.
        // (`--weight-slice-branch` defaults to 0, so this bites only when the user opts in.)
        //
        // Idempotent: the owners that already zeroed `sliceBranch` via `FIXED_ALIGNMENT_DISABLED_MOVES`
        // re-zero it here to no effect, and Electric Monk's moves are already 0 by this point, so its
        // `requested` list is empty and it logs nothing twice.
        for (const p of factorPluginRegistry) {
            if (!p.disablesMoves?.length || !opts[p.flagKey]) continue;
            const declared = p.disablesMoves as (keyof MCMCMoveWeights)[];
            const requested = declared.filter((k) => (moveWeights[k] ?? 0) > 0);
            if (requested.length === 0) continue;
            for (const k of requested) moveWeights[k] = 0;
            if (!quiet) {
                log(`${p.cliFlag}: DISABLED move(s) [${requested.join(', ')}] — this plugin supplies its own likelihood factor, which those moves do not score.\n`);
            }
        }
        const expansionProb = cfg.expansionProb;
        const bandWidth = cfg.bandWidth;
        const scaleBound = cfg.scaleBound;
        const forwardMemoryBudget = cfg.forwardMemoryBudget;
        // Length caps (audit H1, 2026-07-13): now documented CLI options with documented
        // defaults, instead of a hidden `?? 2` inside the runner.  The relative cap (default 2×
        // longest leaf) guards the indel length-runaway; the absolute caps default to Infinity.
        const maxInternalSeqLenRatio = cfg.maxInternalSeqLenRatio;
        const maxSeqLength = cfg.maxSeqLength;
        const maxBranchLength = cfg.maxBranchLength;
        // --local-envelope (off by default): the subtree realignment move (--weight-align)
        // resamples within a LOCAL window — two anchor columns of the guide MSA, drawn
        // uniformly — instead of the whole subtree (\alignsubtree's `\proposal_\envcoords`).
        // The augmented-MH env-coordinate Hastings correction (mcmc.ts) folds q(env|h')/q(env|h),
        // so it stays detailed-balance-correct.  Absent ⇒ full-subtree realign (today's default).
        const proposeEnvCoords = cfg.localEnvelope ? uniformAdmissibleProposeEnvCoords : undefined;
        const logEnvCoordsProposalProb = cfg.localEnvelope ? uniformAdmissibleLogEnvCoordsProposalProb : undefined;
        // #71 — auto-adjusting kernel (move-mix) weights.
        const adaptMoveWeights = cfg.adaptWeights;
        const moveWeightAdaptInterval = cfg.adaptWeightsInterval;
        const moveWeightAdaptGain = cfg.adaptWeightsGain;
        const moveWeightAdaptObjective = cfg.adaptObjective;
        if (opts.summedOutMsa) {
            // --summed-out-msa: sample the summed-out-MSA target
            //     π(H, anc)  ∝  P_seq(all node seqs) · P(align | seqs)
            // via ts/ancestral-target.ts `withAncestralSeqs` (+ ts/summed-out-examples.ts).  P_seq
            // is a FULL-sequence model (the MSA is summed OUT of each per-branch marginal); the
            // explicit MSA the chain still samples is re-weighted to a nuisance by P(align|seqs).
            // The ancestral residues persist in the 'ancestral.sequences' slot and are resampled
            // by an MH independence sampler; alignment moves reconcile them (with the rjMCMC
            // density folded into the H-R).
            //
            // GUARDS.  The term OWNS both likelihood factors (substitution + indel) and declares
            // realignDecoupledFactors, so it is mutually exclusive with --final-target and the
            // other factor-owning plugins.
            if (opts.finalTarget) {
                log('Error: --summed-out-msa installs a factor-owning summed-out target, so it is mutually exclusive with --final-target\n');
                fail();
            }
            // (substitution + indel factor single-ownership enforced centrally by
            // checkFactorExclusivity, ts/factor-registry.ts.)
            const alignAux = String(opts.alignAux ?? 'tkf92');
            if (alignAux !== 'uniform' && alignAux !== 'tkf92') {
                log(`Error: --align-aux must be 'uniform' or 'tkf92', got '${alignAux}'\n`);
                fail();
            }
            const soModel = String(opts.summedOutModel ?? 'fixed-pairhmm');
            const { fixedPairHMMAncestralTarget, tkf92IdentityAncestralTarget } = await import('./summed-out-examples');
            if (soModel === 'tkf92-identity') {
                // P_seq = P(seqs)_tkf92 — provably reproduces the base-TKF92 chain (the identity golden).
                summedOutAncestralTerm = tkf92IdentityAncestralTarget(params, { alignAux: alignAux as ('uniform' | 'tkf92') });
            } else if (soModel === 'fixed-pairhmm') {
                // P_seq = a fixed, time-independent, non-TKF92 pair HMM (the example demonstrator).
                summedOutAncestralTerm = fixedPairHMMAncestralTarget(params, params.sub.getEqmProbs(), { alignAux: alignAux as ('uniform' | 'tkf92') });
            } else {
                log(`Error: --summed-out-model must be 'fixed-pairhmm' or 'tkf92-identity', got '${soModel}'\n`);
                fail();
            }
            // Move-pool restriction.  The term's realignDecoupledFactors activates the
            // onHistoryProposed reconcile on the ALIGNMENT moves (which keeps the ancestral slot
            // length-valid + carries the rjMCMC density) but also trips the runner's reattachMTM
            // DB guard on the TOPOLOGY moves — so disable MODE1/MODE2 topology moves (a
            // topology-aware ancestral reconcile through reattachMTM is future work).  KEEP: the
            // alignment moves (fire the reconcile), treeScale/branchSlide/sliceBranch (change
            // branch lengths, not columns), and the resampleAncestral MH op.
            const summedOutDisabled: (keyof MCMCMoveWeights)[] = [
                ...FIXED_TOPOLOGY_DISABLED_MOVES,
            ];
            const soDisabled = summedOutDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of summedOutDisabled) moveWeights[k] = 0;
            if (!quiet) log(
                `Registered summed-out-MSA target (P_seq='${soModel}', Service-A '${alignAux}' alignment auxiliary). ` +
                `Samples π(H,anc) ∝ P_seq(seqs)·P(align|seqs); ancestral residues resampled by an MH ` +
                `independence sampler and reconciled on alignment moves.` +
                (soDisabled.length > 0 ? ` Disabled topology moves [${soDisabled.join(', ')}] ` +
                    `(realignDecoupledFactors trips the reattachMTM DB guard; alignment + branch-length + ` +
                    `ancestral moves remain).` : '') + '\n');
        }
        // Sampling-term registration (F2.1 GTR, F2.4 +Γ/+I, F5.10 tabulated,
        // Exp BL prior).  Each --flag adds a LogTargetTerm to priorTerms;
        // Stage 2B's term-operator scheduling picks up the corresponding
        // operators alongside the built-in moves.
        const priorTerms: any[] = [];
        // Phase 1 (doc/archive/worker-term-serialization.md): plain-data specs parallel
        // to `priorTerms`, built from the SAME opts object so the two never drift.
        // They let the replica ladder run parameter sampling on the CONCURRENT path
        // (the worker rebuilds the live terms via buildTerm).  Time-tree terms have
        // no spec — but Mode-2 is single-chain only, so they never need one.
        const priorTermSpecs: LogTargetTermSpec[] = [];
        // R4: register a sampling term ONCE.  Build the live term FROM its plain-data
        // spec (via `buildTerm`) and push both, so the serialized spec and the live
        // term cannot drift apart — the term IS `buildTerm(spec)`, not a separate
        // factory call.  `base` is read only by terms whose factory needs the model
        // params (gtrBlockGibbs); harmless for the rest.  Build first so a throw (e.g.
        // an invalid MixFrag mixture) leaves neither array half-updated.
        const pushTerm = (spec: LogTargetTermSpec): void => {
            const term = buildTerm(spec, { base: params });
            priorTermSpecs.push(spec);
            priorTerms.push(term);
        };
        // F2.9: register the ancestral-sequence Gibbs term (built above alongside the
        // summed-out final target).  It owns the 'ancestral.sequences' slot + the
        // resampleAncestral Gibbs operator + the onHistoryProposed reconcile, and declares
        // realignDecoupledFactors so alignment/topology moves score against the
        // Felsenstein-marginal base.  No serializable spec (replica/multi-family are not
        // supported for --summed-out-msa; the single-chain runner rebuilds it directly).
        if (summedOutAncestralTerm !== undefined) {
            priorTerms.push(summedOutAncestralTerm);
        }
        if (opts.gtr) {
            // GTR substitution sampling = the data-informed Holmes-Rubin block-Gibbs
            // moves (\secref{subparamgibbs}).  SEED exch/freq from the model's
            // substitution matrix (e.g. LG), so the chain starts at the model and
            // samples AROUND it.  Frequencies are sampled by default (weight 1);
            // exchangeabilities default to weight 0 (weakly identified for protein —
            // see ts/experiments/diag-hr-essbench.ts) — opt in with --weight-gtr-exch.
            const { gtrParamsFromRateMatrix } = await import('./substmodels/gtr');
            const exchW = parseFloat(opts.weightGtrExch);
            const gtrOpts = {
                init: gtrParamsFromRateMatrix(params.sub),
                blockSize: parseInt(opts.gtrBlockSize, 10),
                exchWeight: exchW,
                freqWeight: parseFloat(opts.weightGtrFreq),
                normalize: opts.gtrNormalize !== false,
            };
            pushTerm({ type: 'gtrBlockGibbs', opts: gtrOpts });
            if (!quiet) log(`Registered GTR substitution prior (Holmes-Rubin block-Gibbs \\secref{subparamgibbs}; seeded from model, freq weight ${opts.weightGtrFreq}, exch weight ${exchW}${exchW > 0 ? `, block size ${opts.gtrBlockSize}` : ' (exch fixed)'}${opts.gtrNormalize !== false ? ', unit-rate normalized' : ', UN-normalized (--no-gtr-normalize)'}).\n`);
        }
        if (opts.gamma) {
            const K = parseInt(opts.gamma, 10);
            const gammaOpts = { K, alphaOpWeight: parseFloat(opts.weightGammaAlpha) };
            pushTerm({ type: 'gammaIidRateMixture', opts: gammaOpts });
            if (!quiet) log(`Registered +Γ IID rate mixture (K=${K} categories).\n`);
        }
        if (opts.invariable) {
            const invOpts = { pInvOpWeight: parseFloat(opts.weightInvariablePinv) };
            pushTerm({ type: 'invariableSites', opts: invOpts });
            if (!quiet) log(`Registered +I invariable-sites class.\n`);
        }
        if (opts.sampleIndel) {
            const priorMean = opts.indelRatePriorMean ? parseFloat(opts.indelRatePriorMean) : params.indel.lambda;
            if (!(priorMean > 0)) {
                log(`Error: --indel-rate-prior-mean must be > 0\n`);
                fail();
            }
            const kappaMax = parseFloat(opts.indelKappaMax);
            if (!(kappaMax > 0 && kappaMax <= 1)) {
                log(`Error: --indel-kappa-max must be in (0, 1]\n`);
                fail();
            }
            const indelOpts = {
                lambdaPriorRate: 1 / priorMean,
                init: { lambda: params.indel.lambda, mu: params.indel.mu, r: params.indel.r },
                kappaWeight: parseFloat(opts.weightIndelKappa),
                rateWeight: parseFloat(opts.weightIndelRate),
                rWeight: parseFloat(opts.weightIndelR),
                // Audit M4 (2026-07-13): κ=λ/μ prior support, now a documented CLI flag
                // (--indel-kappa-max) instead of the buried indelRatesPrior `?? [0,1]` default.
                kappaRange: [0, kappaMax] as [number, number],
            };
            pushTerm({ type: 'indelRates', opts: indelOpts });
            if (!quiet) log(`Registered indel-parameter resampling (λ,μ,r); Exp(λ) prior mean ${priorMean.toFixed(4)}.\n`);
        }
        if (opts.electricMonk) {
            // F1.7 Electric Monk (fixed-alignment profile): register the `indel-pairhmm`
            // override → constant 0 (the "indel → constant" plugin piece).  It OWNS the indel
            // factor, so the base TKF92 pair-HMM is never built (the speed win) and it is auto
            // mutually-exclusive with the other indel owners (--mixfrag / --sample-indel /
            // --summed-out-msa / --mixdom) via checkFactorExclusivity + the term-ownership check.
            // The gaps-as-missing ingest + the re-aligning-move disable are the descriptor's
            // other two declarative seams (build-run.ts / the move-disable block above).
            pushTerm({ type: 'electricMonk' });
            if (!quiet) log('Registered Electric Monk fixed-alignment profile (indel model off — pure Felsenstein substitution over the fixed columns; gaps ingested as missing data; re-aligning moves disabled, tree-search + branch-length + substitution moves stay).\n');
        }
        if (opts.mixfrag) {
            const { MIXFRAG_F2_PFAM } = await import('./substmodels/mixfrag');
            let mixture = MIXFRAG_F2_PFAM;
            let src = 'bundled trained F=2 Pfam';
            if (typeof opts.mixfrag === 'string') {
                const raw = JSON.parse(resolved?.mixfragContent ?? '');
                if (!Array.isArray(raw.exts) || !Array.isArray(raw.weights)) {
                    log(`Error: --mixfrag file ${opts.mixfrag} must contain numeric "exts" and "weights" arrays\n`);
                    fail();
                }
                mixture = { exts: raw.exts.map(Number), weights: raw.weights.map(Number) };
                src = opts.mixfrag;
            }
            const mixfragOpts = { mixture };
            try {
                pushTerm({ type: 'mixfrag', opts: mixfragOpts });
            } catch (e) {
                log(`Error: invalid MixFrag mixture: ${(e as Error).message}\n`);
                fail();
            }
            if (!quiet) log(`Registered MixFrag indel target (F=${mixture.exts.length}, ${src}); λ,μ ${opts.sampleIndel ? 'resampled via --sample-indel (TKF92 priors; r-slide auto-disabled)' : 'HELD FIXED at the model (add --sample-indel to resample them under their TKF92 priors)'}, proposals stay TKF92.\n`);
        }
        if (opts.sampleMixfrag) {
            if (opts.mixfrag) {
                log('Error: use either --mixfrag (fixed mixture) or --sample-mixfrag (resampled), not both\n');
                fail();
            }
            const { MIXFRAG_F2_PFAM } = await import('./substmodels/mixfrag');
            let mixture = MIXFRAG_F2_PFAM;
            let src = 'bundled trained F=2 Pfam';
            if (typeof opts.sampleMixfrag === 'string') {
                const raw = JSON.parse(resolved?.sampleMixfragContent ?? '');
                if (!Array.isArray(raw.exts) || !Array.isArray(raw.weights)) {
                    log(`Error: --sample-mixfrag file ${opts.sampleMixfrag} must contain numeric "exts" and "weights" arrays\n`);
                    fail();
                }
                mixture = { exts: raw.exts.map(Number), weights: raw.weights.map(Number) };
                src = opts.sampleMixfrag;
            }
            try {
                pushTerm({ type: 'mixfragSampling', opts: { mixture } });
            } catch (e) {
                log(`Error: invalid MixFrag mixture: ${(e as Error).message}\n`);
                fail();
            }
            if (!quiet) log(`Registered MixFrag mixture SAMPLING (F=${mixture.exts.length}, start ${src}); resampling {r_f,w_f}; λ,μ ${opts.sampleIndel ? 'resampled via --sample-indel (TKF92 priors; r-slide auto-disabled)' : 'HELD FIXED at the model (add --sample-indel to resample them under their TKF92 priors)'}, proposals stay TKF92.\n`);
        }
        if (opts.sampleCmixture) {
            // Site-class substitution mixture sampling = the data-informed
            // Holmes-Rubin block-Gibbs moves of \secref{subparamgibbsmix}: mixing
            // weights, per-class profiles, shared exchangeabilities.  Requires a
            // profile-mixture (BlockyRateMatrix) model; SEED from it (mixtureParamsFromRateMatrix).
            // (Mutual exclusion with --gtr / --gamma / --invariable is now enforced upfront by
            // checkFactorExclusivity (gtr) + findDeclaredOptsConflict on the c-mixture descriptor's
            // conflictsWith (gamma / invariable) — see the exclusivity block above; one source.)
            if (!(params.sub instanceof BlockyRateMatrix)) {
                log('Error: --sample-cmixture requires a profile-mixture substitution model (e.g. -m lg-c10.json); the loaded model is not a class mixture\n');
                fail();
            }
            const { mixtureParamsFromRateMatrix } = await import('./substmodels/cmixture');
            const exchW = parseFloat(opts.weightCmixtureExch);
            const cmixOpts = {
                init: mixtureParamsFromRateMatrix(params.sub),
                weightWeights: parseFloat(opts.weightCmixtureWeights),
                weightProfiles: parseFloat(opts.weightCmixtureProfiles),
                weightExch: exchW,
                normalize: opts.cmixtureNormalize !== false,
            };
            pushTerm({ type: 'cMixtureBlockGibbs', opts: cmixOpts });
            if (!quiet) log(`Registered C-mixture substitution sampling (Holmes-Rubin block-Gibbs \\secref{subparamgibbsmix}; ${params.sub.getNumClasses()} classes seeded from model, weights weight ${opts.weightCmixtureWeights}, profiles weight ${opts.weightCmixtureProfiles}, exch weight ${exchW}${exchW > 0 ? '' : ' (exch fixed)'}${opts.cmixtureNormalize !== false ? ', unit-rate normalized' : ', UN-normalized (--no-cmixture-normalize)'}).\n`);
        }
        if (opts.sampleGyOmega) {
            // Goldman-Yang M0 codon Ka/Ks (roadmap F5.5 worked example; LaTeX spec
            // deferred): rebuild a 61-codon reversible GY94 Q from ω (+ optionally κ) and
            // REPLACE the substitution-felsenstein factor.  The codon equilibrium
            // frequencies come from the loaded codon model (e.g. ecm-rest.json), so
            // `-m ecm-rest.json --sample-gy-omega` = the ECM's codon frequencies with a
            // sampled dN/dS.  Owns the substitution factor ⇒ mutually exclusive with the
            // other substitution samplers.
            // (substitution-factor single-ownership enforced centrally, ts/factor-registry.ts.)
            const codonFreqs = params.sub.getEqmProbs();
            if (codonFreqs.length !== 61) {   // 61 sense codons of the standard code
                log(`Error: --sample-gy-omega requires a 61-codon substitution model (e.g. -m ecm-rest.json); the loaded model has ${codonFreqs.length} states.\n`);
                fail();
            }
            pushTerm({ type: 'goldmanYangKaKs', opts: {
                codonFreqs,
                sampleKappa: !!opts.sampleGyKappa,
                omegaWeight: parseFloat(opts.weightGyOmega),
                kappaWeight: parseFloat(opts.weightGyKappa),
            } });
            if (!quiet) log(`Registered Goldman-Yang M0 codon Ka/Ks sampling (dN/dS ω${opts.sampleGyKappa ? ' + ts/tv κ' : ', κ fixed at 2'}; GY94 Q from the 61-codon model equilibrium, unit-rate normalized; multiplicative RW Metropolis, ω weight ${opts.weightGyOmega}${opts.sampleGyKappa ? `, κ weight ${opts.weightGyKappa}` : ''}).\n`);
        }
        if (opts.sampleSiteOmega) {
            // Codon site-ω selection mixture (\secref{codonsiteomega}): a per-column ω-class over
            // a FIXED grid of GY94 matrices (the FUBAR/M8 lineage) — positive-selection detection.
            // Owns the substitution factor (single-ownership enforced centrally, ts/factor-registry.ts).
            const codonFreqs = params.sub.getEqmProbs();
            if (codonFreqs.length !== 61) {
                log(`Error: --sample-site-omega requires a 61-codon substitution model (e.g. -m ecm-rest.json); the loaded model has ${codonFreqs.length} states.\n`);
                fail();
            }
            const omegaGrid = opts.siteOmegaGrid ? String(opts.siteOmegaGrid).split(',').map((x: string) => parseFloat(x.trim())) : undefined;
            pushTerm({ type: 'codonSiteOmega', opts: {
                codonFreqs,
                gridSize: parseInt(opts.siteOmegaClasses, 10),
                omegaGrid,
                dirichletConc: parseFloat(opts.siteOmegaConc),
                reassignWeight: parseFloat(opts.weightSiteOmegaReassign),
                weightUpdateWeight: parseFloat(opts.weightSiteOmegaWeights),
            } });
            const G = omegaGrid ? omegaGrid.length : parseInt(opts.siteOmegaClasses, 10);
            if (!quiet) log(`Registered codon site-ω selection mixture (\\secref{codonsiteomega}; ${G}-cell ω-grid${omegaGrid ? ` [${omegaGrid.join(',')}]` : ''}, GY94 Q per cell, Dirichlet(${opts.siteOmegaConc}) weights via conjugate Gibbs + per-site reassignment Gibbs; per-site P(ω>1) reported; FIXED alignment).\n`);
        }
        if (opts.sampleMutsel) {
            // MutSel mutation-selection codon model (\secref{mutsel}): a 61-codon Q built from a
            // nucleotide mutation matrix × per-amino-acid scaled fitnesses (Halpern-Bruno /
            // Yang-Nielsen FMutSel). Owns the substitution factor (single-ownership enforced
            // centrally, ts/factor-registry.ts). Nucleotide mutation freqs default to the codon
            // model's marginal composition; --mutsel-nuc-freqs overrides.
            const codonFreqs = params.sub.getEqmProbs();
            if (codonFreqs.length !== 61) {
                log(`Error: --sample-mutsel requires a 61-codon substitution model (e.g. -m ecm-rest.json); the loaded model has ${codonFreqs.length} states.\n`);
                fail();
            }
            const { nucFreqsFromCodonEqm } = await import('./substmodels/mutsel');
            let nucFreqs: number[];
            if (opts.mutselNucFreqs) {
                nucFreqs = String(opts.mutselNucFreqs).split(',').map((x: string) => parseFloat(x.trim()));
                if (nucFreqs.length !== 4 || nucFreqs.some(f => !(f >= 0))) {
                    log(`Error: --mutsel-nuc-freqs must be 4 non-negative comma-separated values (A,C,G,T), got '${opts.mutselNucFreqs}'.\n`);
                    fail();
                }
            } else {
                nucFreqs = nucFreqsFromCodonEqm(codonFreqs);
            }
            const mutselMode = String(opts.mutselFitness ?? 'aa');
            if (mutselMode !== 'aa' && mutselMode !== 'codon') {
                log(`Error: --mutsel-fitness must be 'aa' or 'codon', got '${opts.mutselFitness}'.\n`);
                fail();
            }
            pushTerm({ type: 'mutSel', opts: {
                nucFreqs,
                initialKappa: parseFloat(opts.mutselKappa),
                sampleKappa: !!opts.sampleMutselKappa,
                fitnessPriorSd: parseFloat(opts.mutselFitnessSd),
                fitnessWeight: parseFloat(opts.weightMutselFitness),
                kappaWeight: parseFloat(opts.weightMutselKappa),
                fitnessMode: mutselMode as 'aa' | 'codon',
            } });
            const fitnessDesc = mutselMode === 'codon' ? 'per-codon fitness (60 free)' : 'per-AA fitness (19 free)';
            if (!quiet) log(`Registered MutSel mutation-selection codon model (\\secref{mutsel}; 61-codon Q = nucleotide mutation (κ=${opts.mutselKappa}${opts.sampleMutselKappa ? ', sampled' : ', fixed'}) × ${fitnessDesc}, N(0,${opts.mutselFitnessSd}) prior; additive RW Metropolis, fitness weight ${opts.weightMutselFitness}; nucleotide freqs [${nucFreqs.map(f => f.toFixed(3)).join(',')}]; FIXED alignment).\n`);
        }
        if (opts.sampleMutselSites) {
            // Site-heterogeneous MutSel (MutSel-CAT, \secref{mutselsites}): each column carries its own
            // amino-acid fitness profile drawn from a shared mixture of K sampled profiles. Owns the
            // substitution factor (single-ownership enforced centrally, ts/factor-registry.ts).
            const K = parseInt(String(opts.sampleMutselSites), 10);
            if (!(K >= 1)) {
                log(`Error: --sample-mutsel-sites requires a positive integer number of profiles K, got '${opts.sampleMutselSites}'.\n`);
                fail();
            }
            const codonFreqs = params.sub.getEqmProbs();
            if (codonFreqs.length !== 61) {
                log(`Error: --sample-mutsel-sites requires a 61-codon substitution model (e.g. -m ecm-rest.json); the loaded model has ${codonFreqs.length} states.\n`);
                fail();
            }
            const { nucFreqsFromCodonEqm } = await import('./substmodels/mutsel');
            let nucFreqs: number[];
            if (opts.mutselSitesNucFreqs) {
                nucFreqs = String(opts.mutselSitesNucFreqs).split(',').map((x: string) => parseFloat(x.trim()));
                if (nucFreqs.length !== 4 || nucFreqs.some(f => !(f >= 0))) {
                    log(`Error: --mutsel-sites-nuc-freqs must be 4 non-negative comma-separated values (A,C,G,T), got '${opts.mutselSitesNucFreqs}'.\n`);
                    fail();
                }
            } else {
                nucFreqs = nucFreqsFromCodonEqm(codonFreqs);
            }
            pushTerm({ type: 'mutSelSites', opts: {
                numClasses: K,
                nucFreqs,
                kappa: parseFloat(opts.mutselSitesKappa),
                fitnessPriorSd: parseFloat(opts.mutselSitesFitnessSd),
                dirichletConc: parseFloat(opts.mutselSitesConc),
                fitnessWeight: parseFloat(opts.weightMutselSitesFitness),
                reassignWeight: parseFloat(opts.weightMutselSitesReassign),
                weightUpdateWeight: parseFloat(opts.weightMutselSitesWeights),
            } });
            if (!quiet) log(`Registered site-heterogeneous MutSel (MutSel-CAT, \\secref{mutselsites}; ${K} amino-acid fitness profiles, κ=${opts.mutselSitesKappa}, N(0,${opts.mutselSitesFitnessSd}) prior, Dirichlet(${opts.mutselSitesConc}) weights via conjugate Gibbs + per-site reassignment Gibbs + per-class fitness slides; nucleotide freqs [${nucFreqs.map(f => f.toFixed(3)).join(',')}]; FIXED alignment).\n`);
        }
        if (opts.partition) {
            // F2.6 given-label partition relative rates (\secref{partitionrate}): the user-supplied
            // per-column category → its own relative rate over the shared base model, Σ p_k r_k = 1.
            // Owns the substitution factor (single-ownership enforced centrally, ts/factor-registry.ts).
            // The partition is baked to a per-column category-index array from the actual alignment.
            const nCols = BuildMSA(initialHistory).length;
            const parsed = parsePartition(String(opts.partition), nCols);
            const K = Math.max(...parsed.labels) + 1;
            const unlinked = String(opts.partitionModel ?? 'linked-rate') === 'unlinked-gtr';
            if (opts.partitionModel !== undefined && !['linked-rate', 'unlinked-gtr'].includes(String(opts.partitionModel))) {
                log(`Error: --partition-model must be 'linked-rate' or 'unlinked-gtr', got '${opts.partitionModel}'.\n`);
                fail();
            }
            pushTerm({ type: 'partitionRate', opts: {
                labels: parsed.labels,
                names: parsed.names,
                dirichletConc: parseFloat(opts.partitionConc),
                weight: parseFloat(opts.weightPartitionRate),
                model: unlinked ? 'unlinked-gtr' : 'linked-rate',
                freqConc: parseFloat(opts.partitionFreqConc),
                exchConc: parseFloat(opts.partitionExchConc),
                freqWeight: parseFloat(opts.weightPartitionFreq),
                exchWeight: parseFloat(opts.weightPartitionExch),
            } });
            if (!quiet) {
                if (unlinked) {
                    log(`Registered UNLINKED per-partition substitution models (\\secref{partitionunlinked}; ${K} categories [${parsed.names.join(', ')}] over ${nCols} columns, each with its OWN GTR generator [frequencies + exchangeabilities] on top of a per-category relative rate, Σ p_k r_k = 1; per-category Dirichlet(freq ${opts.partitionFreqConc}, exch ${opts.partitionExchConc}) base measures via random-walk moves; FIXED alignment).\n`);
                } else {
                    log(`Registered partitioned relative-rate substitution (\\secref{partitionrate}; ${K} categories [${parsed.names.join(', ')}] over ${nCols} columns, shared base Q scaled per category, Σ p_k r_k = 1, Dirichlet(${opts.partitionConc}) on the rate mass via a random-walk move; FIXED alignment).\n`);
                }
            }
        }
        if (opts.sampleRaser) {
            // RASER covarion / SSRV (\secref{raser}): the substitution factor is REPLACED by the
            // dense compound (rate-class × residue) generator Q = ν(F−I)⊗I + I⊗diag(r_k·Q_base),
            // built from the loaded model's substitution matrix (any alphabet).  The compound
            // Felsenstein is the ordinary per-column pruning on the m·A state.  v1 samples one
            // GLOBAL switching rate ν (+ optionally the Γ shape α) — heterotachy across lineages.
            // Owns the substitution factor (single-ownership enforced centrally, ts/factor-registry.ts).
            // NOT fixed-alignment: ν/α are global scalars (no column-keyed latent), so the alignment
            // and topology co-sample freely — the compound prefels cache re-keys on branch lengths.
            pushTerm({ type: 'raser', opts: {
                gammaK: parseInt(opts.raserClasses, 10),
                gammaAlpha: parseFloat(opts.raserAlpha),
                sampleAlpha: !!opts.sampleRaserAlpha,
                nuWeight: parseFloat(opts.weightRaserNu),
                alphaWeight: parseFloat(opts.weightRaserAlpha),
            } });
            if (!quiet) log(`Registered RASER covarion / SSRV (\\secref{raser}; global switching rate ν sampled${opts.sampleRaserAlpha ? ' + Γ shape α' : `, Γ shape α fixed at ${opts.raserAlpha}`}, m=${opts.raserClasses} rate classes; compound m·A Felsenstein; ν=0 ⇒ +Γ, m=1 ⇒ base; heterotachy across lineages).\n`);
        }
        if (opts.sampleRaserPersite) {
            // Per-site RASER (\secref{raserpersite}, increment 2): a PER-COLUMN switching-rate ν over
            // a FIXED grid of compound generators (the FUBAR pattern of \secref{codonsiteomega}, but
            // the grid axis is ν not ω) + the shift-branch report.  Owns the substitution factor
            // (single-ownership enforced centrally, ts/factor-registry.ts).  FIXED-ALIGNMENT.
            const nuGrid = opts.raserPersiteNuGrid ? String(opts.raserPersiteNuGrid).split(',').map((x: string) => parseFloat(x.trim())) : undefined;
            pushTerm({ type: 'raserPerSite', opts: {
                gammaK: parseInt(opts.raserClasses, 10),
                gammaAlpha: parseFloat(opts.raserAlpha),
                nuGrid,
                gridSize: parseInt(opts.raserPersiteGrid, 10),
                dirichletConc: parseFloat(opts.raserPersiteConc),
                reassignWeight: parseFloat(opts.weightRaserPersiteReassign),
                weightUpdateWeight: parseFloat(opts.weightRaserPersiteWeights),
            } });
            const G = nuGrid ? nuGrid.length : parseInt(opts.raserPersiteGrid, 10);
            if (!quiet) log(`Registered RASER per-site rate shifts (\\secref{raserpersite}; ${G}-cell ν-grid${nuGrid ? ` [${nuGrid.join(',')}]` : ' [0 + geometric]'}, m=${opts.raserClasses} rate classes, Dirichlet(${opts.raserPersiteConc}) weights via conjugate Gibbs + per-site reassignment Gibbs; per-site P(ν>0) + shift-branch report; FIXED alignment).\n`);
        }
        if (opts.branchOmega) {
            // Branch-site ω (\secref{branchmodel}, F2.12 worked example): the PAML two-ratio branch
            // model — a foreground clade under its own dN/dS ω vs a background ω.  Per-BRANCH GY94
            // generator dispatch (Route-A prefels splice), NOT a per-column mixture.  Owns the
            // substitution factor (single-ownership enforced centrally, ts/factor-registry.ts).
            const codonFreqs = params.sub.getEqmProbs();
            if (codonFreqs.length !== 61) {
                log(`Error: --branch-omega requires a 61-codon substitution model (e.g. -m ecm-rest.json); the loaded model has ${codonFreqs.length} states.\n`);
                fail();
            }
            const foregroundTaxa = String(opts.branchOmega).split(',').map((x: string) => x.trim()).filter((x: string) => x.length > 0);
            if (foregroundTaxa.length === 0) { log('Error: --branch-omega needs at least one foreground taxon name.\n'); fail(); }
            const mode = (String(opts.branchOmegaMode) === 'clade') ? 'clade' : 'stem';
            pushTerm({ type: 'branchOmega', opts: {
                codonFreqs,
                foregroundTaxa,
                mode,
                kappa: parseFloat(opts.branchOmegaKappa),
                initialOmegas: [0.4, 1.0],
                omegaWeight: parseFloat(opts.weightBranchOmega),
            } });
            if (!quiet) log(`Registered branch-site ω (\\secref{branchmodel}; foreground [${foregroundTaxa.join(',')}] (${mode}) under ω_fg vs background ω_bg, GY94 per-branch dispatch, κ=${opts.branchOmegaKappa}; multiplicative RW slides; positive selection on the lineage if ω_fg>1; FIXED topology).\n`);
        }
        if (opts.branchSiteOmega) {
            // Branch-SITE ω (\secref{branchsite}, Yang-Nielsen 2002 branch-site model A): a 4-class
            // site×branch dN/dS mixture — a foreground clade can carry sites under positive selection
            // (ω2 ≥ 1) while the background stays purifying (ω0) or neutral.  Per-site Gibbs
            // reassignment + conjugate Dirichlet weights + ω0/ω2 RW slides; per-site empirical-Bayes
            // P(positive).  Owns the substitution factor (single-ownership enforced centrally).
            const codonFreqs = params.sub.getEqmProbs();
            if (codonFreqs.length !== 61) {
                log(`Error: --branch-site-omega requires a 61-codon substitution model (e.g. -m ecm-rest.json); the loaded model has ${codonFreqs.length} states.\n`);
                fail();
            }
            const foregroundTaxa = String(opts.branchSiteOmega).split(',').map((x: string) => x.trim()).filter((x: string) => x.length > 0);
            if (foregroundTaxa.length === 0) { log('Error: --branch-site-omega needs at least one foreground taxon name.\n'); fail(); }
            const mode = (String(opts.branchSiteOmegaMode) === 'clade') ? 'clade' : 'stem';
            const omegaWeight = parseFloat(opts.weightBranchSiteOmega);
            pushTerm({ type: 'branchSiteOmega', opts: {
                codonFreqs,
                foregroundTaxa,
                mode,
                kappa: parseFloat(opts.branchSiteOmegaKappa),
                omega0Weight: omegaWeight,
                omega2Weight: omegaWeight,
                // Moving-alignment (\secref{branchsite-moving-align}): the codec injects ctx.base so the
                // born-only column repair can score the decoupled realign's base Felsenstein.
                moving: !!opts.branchSiteOmegaMoving,
            } });
            if (!quiet) log(`Registered branch-SITE ω (\\secref{branchsite}, Yang-Nielsen model A; foreground [${foregroundTaxa.join(',')}] (${mode}), 4-class site×branch mixture, κ=${opts.branchSiteOmegaKappa}; per-site reassignment + conjugate weight Gibbs + ω0/ω2 RW slides; per-site P(positive-selection); ω2≥1; ${opts.branchSiteOmegaMoving ? 'MOVING alignment (born-only column repair), FIXED topology' : 'FIXED alignment + topology'}).\n`);
        }
        if (opts.mixdom || opts.sampleMixdom) {
            // MixDom generalised Phylo-HMM (\secref{mixdom}): the term owns BOTH
            // likelihood factors (substitution-felsenstein AND indel-pairhmm) — the
            // alignment is partitioned into contiguous DOMAIN segments, each under its
            // own TKF92 indel + substitution profile, marginalised over per-column
            // domain assignments by the O(L²) Forward over the columns in chain order
            // (\secref{mixdom-colorder}).  The within-gap insert/delete ordering ψ (which
            // fixes the domain membership of inserted columns) is co-sampled via the
            // indel-ordering plugin's resampleOrdering move.  --sample-mixdom additionally
            // resamples ALL MixDom parameters under their priors (\secref{mixdomtrain}).
            // Since it owns both factors it is mutually exclusive with every other
            // substitution/indel sampler.
            if (opts.mixdom && opts.sampleMixdom) {
                log('Error: use either --mixdom (fixed parameters) or --sample-mixdom (resampled), not both\n');
                fail();
            }
            // (substitution + indel factor single-ownership enforced centrally, ts/factor-registry.ts.)
            const { MIXDOM_D3F1_ALPHABET } = await import('./io/mixdom-d3f1');
            // The d3f1 per-domain rate matrices are indexed by the PAML residue ORDER
            // (ARNDCQEGHILKMFPSTWYV); a History residue's integer index — not its
            // character — drives the substitution lookup, so the model alphabet only
            // has to agree in ORDER (case is a parsing concern, e.g. lg.json is
            // lowercase but the same PAML order).
            if (alphabet.join('').toUpperCase() !== MIXDOM_D3F1_ALPHABET) {
                log(`Error: --mixdom requires the 20-amino-acid PAML residue order '${MIXDOM_D3F1_ALPHABET}' (the bundled d3f1 model's index order); the loaded -m model alphabet is '${alphabet.join('')}'.\n`);
                fail();
            }
            if (opts.sampleMixdom) {
                pushTerm({ type: 'mixdomTrain', opts: {} });
                if (!quiet) log(`Registered MixDom parameter training (\\secref{mixdomtrain}; bundled d3f1 model seed, owns substitution+indel factors; resamples per-domain π/exchangeabilities (HR block-Gibbs) + per-domain λ,μ slides + top-level ν Dirichlet + κ_main Beta, with priors; within-gap ordering ψ co-sampled). The -m substitution matrix is OVERRIDDEN by d3f1's per-domain profiles.\n`);
            } else {
                pushTerm({ type: 'mixdom', opts: {} });
                if (!quiet) log(`Registered MixDom generalised Phylo-HMM (\\secref{mixdom}; bundled d3f1 model, owns substitution+indel factors; within-gap ordering ψ co-sampled via resampleOrdering). The -m substitution matrix is OVERRIDDEN by d3f1's per-domain profiles.\n`);
            }
        }
        if (opts.sampleTkfdp) {
            // Cap-2 TKF-DP coevolution (\secref{tkfdp}): the term owns the
            // substitution-felsenstein factor (so it conflicts with the other
            // SUBSTITUTION-model samplers) + its column-partition / Potts / α_z operators.
            // FIXED ALIGNMENT (the align/topo moves were already zeroed above).
            // It does NOT conflict with --mixfrag / --sample-mixfrag: those own the
            // ORTHOGONAL `indel-pairhmm` factor (the indel half), so the two compose —
            // the combined target is TKF-DP's substitution/coupling half × MixFrag's
            // indel half (pinned by tkfdp-mixfrag-compose.test.ts).
            // (substitution-factor single-ownership enforced centrally, ts/factor-registry.ts.)
            if (!(params.sub instanceof BlockyRateMatrix)) {
                log('Error: --sample-tkfdp requires a profile-mixture substitution model (e.g. -m lg-c10.json); the loaded model is not a class mixture\n');
                fail();
            }
            const kDp = params.sub.getRepresentativeDense().getSize();
            // Seed the shared Potts H (K_H=1) from the bundled trained K_c8 default
            // when the alphabet is the 20 amino acids (PAML order, matching the asset);
            // else start at zeros (the factorable-null point).
            let initH: number[][] | undefined;
            if (kDp === 20) {
                const { getDefaultPottsModel } = await import('./io/potts-model');
                initH = getDefaultPottsModel().H;
            }
            const sampleAlphaZ = !!opts.sampleTkfdpAlphaz;
            const tkfdpOpts = {
                sigmaH: parseFloat(opts.tkfdpSigmaH),
                alphaZ: parseFloat(opts.tkfdpAlphaz),
                reassignWeight: parseFloat(opts.weightTkfdpReassign),
                reassignSubsample: parseFloat(opts.tkfdpReassignSubsample),
                pottsSlideWeight: parseFloat(opts.weightTkfdpPotts),
                alphaZWeight: sampleAlphaZ ? parseFloat(opts.weightTkfdpAlphaz) : 0,
                pairCacheMaxEntries: parseFloat(opts.tkfdpPairCacheMax),
                pinnedRealign: !!opts.tkfdpRealign,
                annealRungs: parseInt(opts.tkfdpAnnealRungs, 10),
                ...(initH ? { initH } : {}),
            };
            // DP-6b annealed repair (n>0) is DB-VALIDATED: the double-count + down-pass bugs are
            // fixed and the exact-oracle matched gate (8×360k, potts-on) gives TV 0.012 ≈ the n=0
            // baseline floor 0.0138 with max|z| DROPPING as samples grow (convergence, not a fixed
            // bias) — doc/plans/dp6b-annealed-repair.md.  EXPERIMENTAL: opt-in, perf-unoptimized
            // (an extra pair-Felsenstein pass per rung) and the acceptance lift is not yet
            // demonstrated on a non-degenerate fixture, so it stays off by default (annealRungs=0).
            if (tkfdpOpts.annealRungs > 0 && !quiet) {
                log(`Note: --tkfdp-anneal-rungs ${tkfdpOpts.annealRungs} enables the DB-validated DP-6b annealed column-changing repair (EXPERIMENTAL; perf-unoptimized).\n`);
            }
            pushTerm({ type: 'columnCRPCap2', opts: tkfdpOpts });
            if (!quiet) log(`Registered cap-2 TKF-DP coevolution (\\secref{tkfdp}; ${params.sub.getNumClasses()} site classes, k=${kDp}, Potts ${initH ? 'seeded from bundled K_c8 default' : 'zero-init'}, σ_H ${opts.tkfdpSigmaH}, reassign weight ${opts.weightTkfdpReassign} subsample ${opts.tkfdpReassignSubsample}, Potts-slide weight ${opts.weightTkfdpPotts}, α_z ${opts.tkfdpAlphaz}${sampleAlphaZ ? ` SAMPLED (weight ${opts.weightTkfdpAlphaz})` : ' fixed'}; ${opts.tkfdpRealign ? `S-1 PINNED REALIGN on (alignBranch weight ${opts.weightBranch})` : 'FIXED ALIGNMENT'}).\n`);
        }
        if (opts.sampleDynfield) {
            // dynfield (cap>2 latent-dynamic-field coevolution, \secref{tkfdp-dynfield}): the term
            // owns the substitution-felsenstein factor (the moment-matching ELBO latent-field scorer
            // REPLACES the per-column Felsenstein), so it conflicts with every other SUBSTITUTION-model
            // sampler that owns that factor.  FIXED ALIGNMENT (the align/topo moves were zeroed above).
            // (substitution-factor single-ownership enforced centrally, ts/factor-registry.ts.
            // dynfield composes with --mixfrag, exactly like its cap-2 sibling --sample-tkfdp:
            // dynfield owns only the substitution factor, MixFrag only the indel factor.)
            const KcDyn = parseInt(opts.dynfieldClasses, 10);
            const LDyn = parseInt(opts.dynfieldFields, 10);
            if (!(KcDyn >= 1)) { log('Error: --dynfield-classes must be a positive integer\n'); fail(); }
            if (!(LDyn >= 1)) { log('Error: --dynfield-fields must be a positive integer\n'); fail(); }
            const rhoChainDyn = parseFloat(opts.dynfieldRhoChain);
            if (!(rhoChainDyn > 0)) { log('Error: --dynfield-rho-chain must be > 0\n'); fail(); }
            // Build sensible default field params from the -m model: piField seeded from the model
            // equilibrium π (every (class,field) starts at π), S from the model exchangeabilities
            // (Q_ij/π_j, symmetrised; falls back to all-ones), ρ uniform over L, piClass uniform over
            // K_c, η=1.  Every field parameter is then RESAMPLED by the field-parameter moves (on by
            // default), so these are just the chain's starting point.
            const dyn = params.sub.getRepresentativeDense();
            const A = dyn.getSize();
            const piEqm = dyn.getEqmProbs();
            const Qarr = dyn.getMatrix().toArray() as number[][];
            const SDyn: number[][] = Array.from({ length: A }, () => new Array<number>(A).fill(0));
            for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) {
                const sij = piEqm[j] > 0 ? Qarr[i][j] / piEqm[j] : 0;
                const sji = piEqm[i] > 0 ? Qarr[j][i] / piEqm[i] : 0;
                const s = 0.5 * (sij + sji);
                SDyn[i][j] = s > 0 && Number.isFinite(s) ? s : 1;   // floor degenerate/zero entries at 1
            }
            const piFieldDyn: number[][][] = [];
            for (let c = 0; c < KcDyn; c++) { piFieldDyn.push([]); for (let th = 0; th < LDyn; th++) piFieldDyn[c].push([...piEqm]); }
            const rhoDyn = new Array<number>(LDyn).fill(1 / LDyn);
            const piClassDyn = new Array<number>(KcDyn).fill(1 / KcDyn);
            const dynParams = { rho: rhoDyn, piField: piFieldDyn, S: SDyn, piClass: piClassDyn, eta: 1, rhoChain: rhoChainDyn };
            // Increments B/C: the discretised-Γ+I field-flip-rate and per-site substitution-rate
            // axes.  Bins default 1 (a single unit-rate bin) and the hyperparameter-move weights
            // default 0, so the axes are OFF by default and the scorer is bit-identical to the base
            // (Increment-A) dynfield (proven Object.is in dynfield-rate-axes.test.ts).  One weight per
            // axis drives BOTH that axis's α-Γ-shape and p_inv slides.
            const fieldRateWeight = parseFloat(opts.weightDynfieldFieldRate);
            const siteRateWeight = parseFloat(opts.weightDynfieldSiteRate);
            const dynOpts = {
                alphaZ: parseFloat(opts.dynfieldAlphaz),
                // Audit M5 (2026-07-13): the archetype-DP base concentration α_prior, now a
                // documented CLI flag (--dynfield-arch-conc, default 0.5 = deliberately sparse)
                // instead of a buried `?? 0.5` inside column-dynfield.ts.
                alphaPrior: parseFloat(opts.dynfieldArchConc),
                reassignWeight: parseFloat(opts.weightDynfieldReassign),
                reassignSubsample: parseFloat(opts.dynfieldReassignSubsample),
                siteClassWeight: parseFloat(opts.weightDynfieldSiteclass),
                siteClassSubsample: parseFloat(opts.dynfieldSiteclassSubsample),
                piClassWeight: parseFloat(opts.weightDynfieldPiclass),
                piFieldWeight: parseFloat(opts.weightDynfieldPifield),
                rhoWeight: parseFloat(opts.weightDynfieldRho),
                rhoChainWeight: parseFloat(opts.weightDynfieldRhochain),
                // Increment B (per-cluster field-flip-rate Γ+I):
                fieldRateBinsK: parseInt(opts.dynfieldFieldRateBins, 10),
                fieldRateAlpha: parseFloat(opts.dynfieldFieldRateAlpha),
                fieldRatePinv: parseFloat(opts.dynfieldFieldRatePinv),
                fieldRateAlphaWeight: fieldRateWeight,
                fieldRatePinvWeight: fieldRateWeight,
                // Increment C (per-site substitution-rate Γ+I):
                siteRateBinsK: parseInt(opts.dynfieldSiteRateBins, 10),
                siteRateAlpha: parseFloat(opts.dynfieldSiteRateAlpha),
                siteRatePinv: parseFloat(opts.dynfieldSiteRatePinv),
                siteRateAlphaWeight: siteRateWeight,
                siteRatePinvWeight: siteRateWeight,
                // Archetype split-merge (full Jain-Neal MH; default 0 = off). When > 0 the term forces
                // the F81-only single-cell archetype reassignment off (archReassignWeight → 0).
                splitMergeWeight: parseFloat(opts.weightDynfieldSplitMerge),
                archReassignWeight: parseFloat(opts.weightDynfieldSplitMerge) > 0 ? 0 : undefined,
                splitMergeRowTemper: parseFloat(opts.dynfieldSplitMergeRowTemper),
                splitMergeSelectEps: opts.dynfieldSplitMergeTarget ? 0.1 : 1,
                splitMergeSelectBeta: parseFloat(opts.dynfieldSplitMergeSelectBeta),
            };
            const frK = dynOpts.fieldRateBinsK, srK = dynOpts.siteRateBinsK;
            const rateAxes = (frK > 1 || dynOpts.fieldRatePinv > 0 || srK > 1 || dynOpts.siteRatePinv > 0)
                ? `; field-rate Γ+I bins ${frK}/p_inv ${dynOpts.fieldRatePinv} (α ${dynOpts.fieldRateAlpha}${fieldRateWeight > 0 ? ' SAMPLED' : ''}), site-rate Γ+I bins ${srK}/p_inv ${dynOpts.siteRatePinv} (α ${dynOpts.siteRateAlpha}${siteRateWeight > 0 ? ' SAMPLED' : ''})`
                : '; rate axes OFF (bit-identical base dynfield)';
            const smNote = dynOpts.splitMergeWeight > 0
                ? `; archetype SPLIT-MERGE ON (full Jain-Neal MH, weight ${dynOpts.splitMergeWeight}, row-temper ${dynOpts.splitMergeRowTemper}${dynOpts.splitMergeSelectEps < 1 ? `, TARGETED selection ε=${dynOpts.splitMergeSelectEps} β=${dynOpts.splitMergeSelectBeta}` : ''}; single-cell reassignment forced OFF)`
                : '';
            pushTerm({ type: 'columnDynfield', params: dynParams, opts: dynOpts });
            if (!quiet) log(`Registered cap>2 dynfield latent-field coevolution (\\secref{tkfdp-dynfield}; K_c=${KcDyn} site classes, L=${LDyn} fields, A=${A}, piField seeded from -m equilibrium, ρ_chain ${rhoChainDyn}, α_z ${opts.dynfieldAlphaz}; reassign weight ${dynOpts.reassignWeight} subsample ${dynOpts.reassignSubsample}, site-class weight ${dynOpts.siteClassWeight}; field-param moves piClass/piArch/ρ/ρ_chain weights ${dynOpts.piClassWeight}/${dynOpts.piFieldWeight}/${dynOpts.rhoWeight}/${dynOpts.rhoChainWeight}${rateAxes}${smNote}; FIXED ALIGNMENT).\n`);
        }
        if (opts.sampleCat) {
            // CAT-Poisson DP site-profile mixture (\secref{cat}): the term owns the
            // substitution-felsenstein factor (each column is scored under its assigned
            // class's F81 Q), so it conflicts with every other substitution-model sampler.
            // FIXED ALIGNMENT (the align/topo moves were zeroed above).
            // (substitution-factor single-ownership enforced centrally, ts/factor-registry.ts;
            // CAT composes with --mixfrag — it owns only the substitution factor.)
            const catGtr = !!opts.catGtr;
            const catOpts = {
                alphaZ: parseFloat(opts.catAlpha),
                auxClasses: parseInt(opts.catAuxClasses, 10),
                reassignWeight: parseFloat(opts.weightCatReassign),
                profileWeight: parseFloat(opts.weightCatProfile),
                profileInformedWeight: parseFloat(opts.weightCatProfileInformed ?? '0'),
                alphaWeight: parseFloat(opts.weightCatAlpha),
                gtr: catGtr,
                rhoWeight: parseFloat(opts.weightCatRho ?? '1'),
            };
            pushTerm({ type: 'catPoisson', opts: catOpts });
            const wCatTopo = parseFloat(opts.weightCatTopology ?? '0');
            const modelName = catGtr ? 'CAT-GTR' : 'CAT-Poisson';
            if (!quiet) log(`Registered ${modelName} DP site-profile mixture (\\secref{cat}${catGtr ? '/\\secref{cat-gtr}' : ''}; A=${params.sub.getRepresentativeDense().getSize()}, start = 1 class at the -m equilibrium, α ${catOpts.alphaZ}${catOpts.alphaWeight > 0 ? ' SAMPLED' : ' fixed'}, Neal Alg-8 m=${catOpts.auxClasses}; reassign weight ${catOpts.reassignWeight}, profile weight ${catOpts.profileWeight}${catGtr ? `, shared-ρ weight ${catOpts.rhoWeight}` : ''}; co-samples the alignment via the born-only column repair${wCatTopo > 0 ? `, and the TOPOLOGY via tkfdpTopology (weight ${wCatTopo}, \\secref{cat-topology})` : ''}).\n`);
        }
        // Announce any plugin-imposed move-weight overrides on already-registered
        // moves (e.g. MixFrag zeroing the inert indel-r move under --sample-indel).
        {
            const { collectMoveWeightOverrides } = await import('./priors');
            const mwo = collectMoveWeightOverrides(priorTerms);
            if (mwo && !quiet) {
                const opNames = new Set(priorTerms.flatMap((t) => (t.operators ?? []).map((o: { name: string }) => o.name)));
                for (const [opName, w] of mwo) {
                    if (opNames.has(opName)) {
                        log(`Plugin override: move '${opName}' weight → ${w} (a target-likelihood plugin made it inert).\n`);
                    }
                }
            }
        }
        if (opts.blPriorRate !== undefined) {
            const rate = parseFloat(opts.blPriorRate);
            if (!(rate > 0)) {
                log(`Error: --bl-prior-rate must be > 0\n`);
                fail();
            }
            pushTerm({ type: 'exponentialBranchLength', rate });
            if (!quiet) log(`Registered Exp(${rate}) per-branch length prior.\n`);
        }
        if (opts.tabulateTimeGrid) {
            const parts = String(opts.tabulateTimeGrid).split(':');
            if (parts.length !== 3) {
                log(`Error: --tabulate-time-grid expects "cMin:ratio:K" (e.g. 1e-4:1.414:30)\n`);
                fail();
            }
            const cMin = parseFloat(parts[0]);
            const ratio = parseFloat(parts[1]);
            const K = parseInt(parts[2], 10);
            const tabOpts = { cMin, ratio, K, mode: 'piecewise-constant' as const };
            pushTerm({ type: 'tabulatedLikelihood', opts: tabOpts });
            if (!quiet) log(`Registered F5.10 tabulated likelihood (cMin=${cMin}, ratio=${ratio}, K=${K} grid points, piecewise-constant).\n`);
        }
        if (opts.traitCtmc) {
            // F3.6(a) — the Lemey trait CTMC factor (annotations already loaded + attached above).
            const states = String(opts.traitCtmc).split(',').map((s) => s.trim()).filter((s) => s.length > 0);
            if (states.length < 2) { log(`Error: --trait-ctmc needs ≥2 comma-separated states\n`); fail(); }
            // The four move weights: `traitCTMCTerm` has accepted `exchWeight`/`freqWeight`/
            // `rateWeight`/`bssvsWeight` (default 1 each) since the term was written, and its own
            // MoveDescriptors declare `--weight-trait-{exch,freq,rate,bssvs}` — but the option spec
            // carried no row for them, so commander never registered the flags and nothing read them.
            // The flags existed in the native clap; the spec rows + this line make them real on BOTH
            // tiers, which is what lets a cross-tier gate compare them at all.
            pushTerm({ type: 'traitCTMC', opts: {
                states, annotationKind: opts.traitKind ?? 'phylogeography.deme', bssvs: !!opts.traitBssvs,
                exchWeight: cfg.weightTraitExch, freqWeight: cfg.weightTraitFreq,
                rateWeight: cfg.weightTraitRate, bssvsWeight: cfg.weightTraitBssvs,
            } });
            if (!quiet) log(`Registered Lemey trait CTMC factor (states [${states.join(',')}]${opts.traitBssvs ? ', BSSVS on' : ''}; tempered axis 'trait').\n`);
        }

        // F3 Mode-2 (time-tree): derive node times × per-branch clock rates from the
        // warm-start tree (exact, likelihood-preserving — B = ρ·duration), register the
        // coalescent × UCLN prior + the time/rate move operators, and hand the chain the
        // Mode-2 extra-state.  This is what lets `--weight-timevalid-slide-mtm` run.
        let resumeExtra: Map<string, any> | undefined;
        if (opts.timeTree) {
            // Mode-2 (time-tree) under --replica (MC³): the SERIAL rung path (--rung-concurrency 1,
            // the default) threads the warm-start tree-state (`resumeExtra`) into every rung via
            // `ReplicaMCMCAsyncConfig.initialExtra`.  The PARALLEL-rung path (--rung-concurrency > 1)
            // now works for EVERY Mode-2 tree prior: the tree priors + clock + moves cross the worker
            // boundary via term-codec specs (emitted below through `pushTerm`), the tree state rides the
            // `initialExtra` channel, and the structured priors' (BDMM/MASCO/SEIR-PhyDyn) + trait-CTMC's
            // per-leaf annotations ride the name-keyed leafAnnotations channel.  ONE Mode-2 case still
            // lacks a worker-boundary spec and MUST stay serial (refused explicitly, not silently
            // downgraded): the opt-in Heled-Drummond calibration correction (--calibrate-correction),
            // whose tree-prior marginal is function-valued.  (The `!buildSpec` guard below is a defensive
            // fallback for any FUTURE tree prior that ships without a codec spec — currently all have one.)
            if (opts.replica) {
                const rcReq = Math.max(1, parseInt(String(opts.rungConcurrency ?? '1'), 10) || 1);
                if (rcReq > 1) {
                    if (activeTreePrior && !activeTreePrior.buildSpec) {
                        log(`Error: ${activeTreePrior.cliFlag} has no worker-boundary term-codec spec, so --time-tree `
                            + '--replica with it requires the SERIAL rung path (--rung-concurrency 1). Other Mode-2 tree '
                            + 'priors run on the parallel path.\n');
                        fail();
                    }
                    if (opts.calibrateCorrection && opts.calibrate) {
                        // Only an actual --calibrate creates an HD-corrected term; --calibrate-correction alone
                        // is a no-op, so don't refuse a config that carries no function-valued term.
                        log('Error: --calibrate-correction (Heled-Drummond) uses a function-valued tree-prior marginal that '
                            + 'cannot cross the worker boundary; run with --rung-concurrency 1, or drop --calibrate-correction '
                            + '(the naive calibration runs on the parallel path).\n');
                        fail();
                    }
                }
            }
            const { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, deriveBranchLengths } = await import('./tree-state');
            const { constantCoalescentTermFixedNe, coalescentIntervals, coalescentRootAgeMarginalProvider, coalescentMonophyleticCladeAgeMarginalProvider } = await import('./timetree/coalescent');
            const { uclnClockTerm, strictClockTerm } = await import('./timetree/clocks');
            const { timeTreeMovesTerm, timeTreeRateMovesTerm } = await import('./timetree/moves');
            const { makeBranchKey, Children, degree } = await import('./tree');
            let tree = initialHistory.tree;
            let nodes = [...GetTreeNodes(tree)];
            // Root pick canonicalised to the LOWEST-id degree-2 node (else lowest-id degree≥3): `nodes.find`
            // picked the first in Set-iteration (build-history-dependent) order — a latent ledger-reproducibility
            // hazard (the #12/#109 class) + a native-CLI-port divergence point.  Unique for the common single-root
            // case (byte-neutral); canonical when multiple degree-2 nodes exist.
            let root = nodes.filter(n => degree(n, tree) === 2).sort((a, b) => a - b)[0];
            if (root === undefined) root = nodes.filter(n => degree(n, tree) >= 3).sort((a, b) => a - b)[0];
            if (root === undefined) { log('Error: --time-tree needs an internal node (tree too small)\n'); fail(); }
            // Layer 1 — tree-arity plugin compatibility (`PluginDescriptor.requiresBinaryTree`): the
            // pairwise structured coalescents (MASCO / SEIR-PhyDyn) and BDMM require a ROOTED-BINARY
            // tree, but a BioNJ warm start is unrooted (the chosen `root` above is a degree-3 node ⇒
            // three children ⇒ the density's per-node `Children()` recursion is out of support).
            // Insert a genuine binary root before deriving node times.  Arity-tolerant priors leave
            // the flag unset and are byte-unchanged (this branch never fires for them).
            if (activeTreePrior?.requiresBinaryTree && degree(root!, tree) > 2) {
                const { insertBinaryRoot } = await import('./timetree/root-binary');
                const rerooted = insertBinaryRoot(initialHistory, root!);
                initialHistory = rerooted.history;
                root = rerooted.root;
                tree = initialHistory.tree;
                nodes = [...GetTreeNodes(tree)];
                if (!quiet) log(`Time-tree: ${activeTreePrior.displayName} requires a rooted-binary tree — inserted a binary root (node ${root}) into the unrooted BioNJ warm-start.\n`);
            }
            // F3.5 tip-dating: seed nonzero leaf ages from --dates (the 'sampling.date' leaf
            // annotation, \secref{coalescent} serial coalescent).  Ages are time-before-present:
            // the most-recent sample (largest decimal-year date) is age 0, older samples positive.
            const sampleDates = initialHistory.leafAnnotations?.get('sampling.date') as Map<number, number> | undefined;
            const tipDated = sampleDates !== undefined && sampleDates.size > 0;
            let dateOrigin = 0;
            if (tipDated) {
                for (const n of nodes) {
                    if (degree(n, tree) <= 1 && !sampleDates!.has(n)) {
                        const nm = initialHistory.nodeName?.nodeToName.get(n) ?? String(n);
                        log(`Error: --dates supplied but leaf '${nm}' has no sampling date.\n`); fail();
                    }
                }
                dateOrigin = Math.max(...[...sampleDates!.values()]);   // most-recent sample = present (age 0)
            }
            const leafAge = (n: number): number => tipDated ? dateOrigin - (sampleDates!.get(n) as number) : 0;
            // Node times by depth-from-leaves: t_n = max_c (t_c + B(n,c)) ⇒ t_parent > t_child everywhere.
            // (leaf ages are the tip dates above — internal ages float above their dated children.)
            const nodeTimes = new Map<number, number>();
            const visit = (n: number): number => {
                const kids = Children(n, tree, root!);
                if (kids.length === 0) { const a = leafAge(n); nodeTimes.set(n, a); return a; }
                let t = 0;
                for (const c of kids) t = Math.max(t, visit(c) + initialHistory.branchLength.get(makeBranchKey(n, c))!);
                nodeTimes.set(n, t); return t;
            };
            visit(root);
            if (tipDated && !quiet) log(`Time-tree: tip-dated — ${sampleDates!.size} leaves seeded from sampling dates (serial coalescent, \\secref{coalescent}); most-recent tip at age 0, oldest at ${Math.max(...nodes.filter(n => degree(n, tree) <= 1).map(leafAge)).toFixed(4)}.\n`);
            // Per-branch clock rate ρ = B / duration (exact: deriveBranchLengths(extra) reproduces B).
            const clockRates = new Map<BranchKey, number>();
            const logr: number[] = [];
            // Iterate in ASCENDING BranchKey order (not Set-insertion order): `logr` is summed into the clock
            // prior's M/σ fit below, and f64 + is non-associative, so a build-history-dependent order is a
            // ledger-reproducibility hazard (the #12/#109 class) AND a native-CLI-port divergence point (the
            // native binary sums ascending).  clockRates is a hashmap downstream so its insertion order is inert.
            for (const bk of [...tree].sort((a, b) => a - b)) {
                const [a, b] = parseBranch(bk);
                const [p, c] = (nodeTimes.get(a)! > nodeTimes.get(b)!) ? [a, b] : [b, a];
                const dur = nodeTimes.get(p)! - nodeTimes.get(c)!;
                const rho = dur > 0 ? initialHistory.branchLength.get(bk)! / dur : 1;
                clockRates.set(bk, rho > 0 ? rho : 1e-6);
                logr.push(Util.log(clockRates.get(bk)!));
            }
            const M = opts.clockMean !== undefined ? parseFloat(opts.clockMean) : logr.reduce((s, x) => s + x, 0) / logr.length;
            const sigma = opts.clockSd !== undefined ? parseFloat(opts.clockSd)
                : Math.max(0.25, Math.sqrt(logr.reduce((s, x) => s + (x - M) * (x - M), 0) / logr.length));
            if (opts.strictClock) {
                // A STRICT clock shares ONE rate across all branches. Collapse the per-branch warm-start
                // fit to its geometric mean exp(M) so the initial state satisfies the all-rates-equal
                // invariant; branch lengths are re-derived below (a strict clock implies an ultrametric
                // time-tree, which the warm-start is not, so the initial lengths shift and the chain
                // re-times from here). Only the global upDown rate move runs (timeTreeRateMovesTerm strict).
                const shared = Util.exp(M);
                for (const bk of clockRates.keys()) clockRates.set(bk, shared);
            }
            resumeExtra = new Map<string, any>([
                ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
                ['tree.clockRates', clockRatesStateSlot(clockRates)],
                ['tree.root', rootStateSlot(root)],
            ]);
            if (opts.strictClock) {
                // Re-derive branch lengths from (node times × the shared rate) so the initial history is
                // consistent with the collapsed rates (else the first move would jump).
                initialHistory = { ...initialHistory, branchLength: deriveBranchLengths(resumeExtra, tree) };
            }
            const { N, S } = coalescentIntervals(tree, nodeTimes);
            const Ne = opts.coalescentNe !== undefined ? parseFloat(opts.coalescentNe) : Math.max(1e-3, S / Math.max(1, N - 1));
            // F3.6(b): MASCO REPLACES the panmictic coalescent as the (single-owner) genealogy
            // prior; both set ownsTreePrior, so validateTreePriorOwnership rejects having both.
            // Genealogy prior: the registry-selected tree prior (activeTreePrior, chosen above),
            // else the default panmictic coalescent.  MASCO's build reads the loaded demes.
            // Genealogy prior + clock + Mode-2 moves.  Route each through `pushTerm` so a plain-data
            // term-codec spec is emitted alongside the live term (the term IS `buildTerm(spec)` — no
            // drift) — this lets them cross the worker boundary for `--time-tree --replica
            // --rung-concurrency > 1` (the PARALLEL rung path).  Every registry tree prior (incl. the
            // STRUCTURED BDMM/MASCO/SEIR-PhyDyn, whose per-leaf demes ride the name-keyed leafAnnotations
            // channel) now has a `buildSpec`; the default coalescent + clock + moves + tipDate/monophyly/
            // naive-calibration all have codec specs too.
            if (!activeTreePrior) {
                pushTerm({ type: 'constantCoalescentFixedNe', ne: Ne });
            } else {
                // Run `build` for the LIVE term (it performs the registry's config validation — e.g. the
                // structured priors' deme-length checks — which `buildSpec` intentionally omits) AND emit
                // the matching `buildSpec` spec.  `build == buildTerm(buildSpec)` is pinned by the drift
                // guard, so the serial live term and the worker's rebuilt term are identical.
                const ctx = { mascoDemes, bdmmTypes, seirPhydynDemes };
                priorTerms.push(await activeTreePrior.build(opts, ctx));
                if (activeTreePrior.buildSpec) priorTermSpecs.push(activeTreePrior.buildSpec(opts, ctx));
            }
            pushTerm(opts.strictClock
                ? { type: 'strictClock', opts: { logMean: M, logSd: sigma } }
                : { type: 'uclnClock', opts: { logMean: M, logSd: sigma } });
            // Honor the user's --scale-bound (spec default 0.1) for the Mode-2 node-time + clock-rate
            // scaling moves too — it was hardcoded 0.5 here (audit M1, 2026-07-13). `scaleBound` above.
            pushTerm({ type: 'timeTreeMoves', opts: { logScaleBound: scaleBound } });
            pushTerm({ type: 'timeTreeRateMoves', opts: { logScaleBound: scaleBound, strict: !!opts.strictClock } });
            // F3.5 sampled tip-date uncertainty (\secref{coalescent}, tip-date uncertainty; proposed
            // spec doc/proposals/tip-date-uncertainty-latex-amendment.md).  When a tip's sampling date
            // is uncertain, its age is a random variable with a prior + a bounded slide move.  The
            // user gives the uncertainty in DATE units (centred on the --dates point date); we convert
            // to the AGE prior the term reads (age = dateOrigin − date).
            if (opts.dateUncertainty) {
                if (!tipDated) { log('Error: --date-uncertainty requires --dates (the point date each prior is centred on).\n'); fail(); }
                const { tipDatePriorTerm, validateTipDateSpecs } = await import('./timetree/tip-dates');
                type TDSpec = import('./timetree/tip-dates').TipDateSpec;
                const nameToNode = initialHistory.nodeName?.nameToNode;
                const specs: TDSpec[] = [];
                for (const raw of String(opts.dateUncertainty).split('|').map((s: string) => s.trim()).filter(Boolean)) {
                    const f = raw.split(':').map((s: string) => s.trim());
                    const name = f[0] ?? '';
                    const famName = (f[1] ?? '').toLowerCase();
                    // Bounds may be calendar dates (YYYY-MM-DD / YYYY-MM / YYYY) or decimal years;
                    // a half-width / sd is a plain duration (a bare number, unchanged).  Malformed → NaN.
                    const params = (f[2] ?? '').split(',').map(parseDateOrNumber);
                    const node = nameToNode?.get(name);
                    if (node === undefined) { log(`Error: --date-uncertainty '${raw}': no leaf named '${name}'.\n`); fail(); }
                    if (degree(node!, tree) > 1) { log(`Error: --date-uncertainty '${raw}': node '${name}' is not a leaf.\n`); fail(); }
                    const pointDate = sampleDates!.get(node!);
                    if (pointDate === undefined) { log(`Error: --date-uncertainty '${raw}': leaf '${name}' has no --dates entry.\n`); fail(); }
                    const pointAge = dateOrigin - (pointDate as number);
                    let family: import('./timetree/tip-dates').LeafAgePriorFamily;
                    if (famName === 'uniform') {
                        if (params.length === 1 && Number.isFinite(params[0]) && params[0] > 0) {
                            // half-width w (date units) ⇒ symmetric age window [pointAge−w, pointAge+w].
                            family = { kind: 'uniform', lo: pointAge - params[0], hi: pointAge + params[0] };
                        } else if (params.length >= 2 && params.slice(0, 2).every((x) => Number.isFinite(x)) && params[1] > params[0]) {
                            // explicit date bounds [lo, hi] ⇒ age interval [origin−hi, origin−lo].
                            family = { kind: 'uniform', lo: dateOrigin - params[1], hi: dateOrigin - params[0] };
                        } else { log(`Error: --date-uncertainty '${raw}': uniform needs a positive half-width, or two increasing date bounds lo,hi.\n`); fail(); }
                    } else if (famName === 'normal') {
                        if (!(params.length >= 1 && Number.isFinite(params[0]) && params[0] > 0)) { log(`Error: --date-uncertainty '${raw}': normal needs a positive sd.\n`); fail(); }
                        family = { kind: 'normal', mean: pointAge, sd: params[0] };
                    } else { log(`Error: --date-uncertainty '${raw}': unknown family '${famName}' (uniform|normal).\n`); fail(); }
                    specs.push({ node: node!, name, family });
                }
                validateTipDateSpecs(specs, tree);
                // Via pushTerm so it crosses the worker boundary (specs are plain-data; the leaf `node`
                // ids are preserved by the cigar round-trip's stored-id mode).
                pushTerm({
                    type: 'tipDatePrior',
                    specs,
                    windowScale: opts.tipDateWindow !== undefined ? parseFloat(String(opts.tipDateWindow)) : 1,
                    weight: opts.weightTipDate !== undefined ? parseFloat(String(opts.weightTipDate)) : 1,
                });
                if (!quiet) log(`Time-tree: ${specs.length} tip(s) with sampled date uncertainty (leaf-age prior + bounded slide move) registered.\n`);
            }
            // F3.3 monophyly constraints + node-age calibrations (\secref{nodecalibration}).
            if (opts.constraint || opts.calibrate) {
                const { monophylyConstraintTerm, firstNonConformingClade } = await import('./timetree/monophyly');
                const { nodeAgeCalibrationTerm } = await import('./timetree/calibration');
                type Fam = import('./timetree/calibration').CalibrationFamily;
                const conformClades: { name?: string; taxa: string[] }[] = [];
                // --constraint "A,B,C|D,E" : monophyly clade(s).
                if (opts.constraint) {
                    for (const grp of String(opts.constraint).split('|').map((s: string) => s.trim()).filter(Boolean)) {
                        const taxa = grp.split(',').map((s: string) => s.trim()).filter(Boolean);
                        if (taxa.length < 2) { log(`Error: --constraint clade '${grp}' needs ≥2 taxa\n`); fail(); }
                        // Via pushTerm so it crosses the worker boundary (clades are name-keyed; the term
                        // resolves names→nodes against history.nodeName, which the cigar round-trip preserves).
                        pushTerm({ type: 'monophylyConstraint', opts: { clades: [{ name: grp, taxa }] } });
                        conformClades.push({ name: grp, taxa });
                    }
                }
                // Heled-Drummond correction (\secref{nodecalibration}, opt-in --calibrate-correction):
                // condition the tree prior on the calibrated node age so the calibration density is the
                // ONLY prior on that node (removes the double count).  v2 supports a ROOT-age calibration
                // (calibrated taxa == all leaves) under the default constant-size coalescent; the general
                // internal-node marginal needs ranked-history machinery (deferred, shares FBD's).
                const hdCorrection = !!opts.calibrateCorrection;
                const coalescentActive = !activeTreePrior && !opts.masco;
                const allLeafNames = new Set<string>();
                for (const n of GetTreeNodes(tree)) if (degree(n, tree) <= 1) {
                    const nm = initialHistory.nodeName?.nodeToName.get(n);
                    if (nm !== undefined) allLeafNames.add(nm);
                }
                // --calibrate "A,B:lognormal:0.5,0.3:0.1|C,D:exponential:1" — taxa:family:params[:offset].
                if (opts.calibrate) {
                    for (const spec of String(opts.calibrate).split('|').map((s: string) => s.trim()).filter(Boolean)) {
                        const f = spec.split(':').map((s: string) => s.trim());
                        const taxa = (f[0] ?? '').split(',').map((s: string) => s.trim()).filter(Boolean);
                        const famName = (f[1] ?? '').toLowerCase();
                        const p = (f[2] ?? '').split(',').map(Number);
                        const offset = f[3] !== undefined && f[3] !== '' ? Number(f[3]) : 0;
                        let family: Fam;
                        switch (famName) {
                            case 'lognormal': family = { kind: 'lognormal', logMean: p[0], logSd: p[1] }; break;
                            case 'exponential': family = { kind: 'exponential', mean: p[0] }; break;
                            case 'gamma': family = { kind: 'gamma', shape: p[0], rate: p[1] }; break;
                            case 'uniform': family = { kind: 'uniform', width: p[0] }; break;
                            case 'normal': family = { kind: 'normal', mean: p[0], sd: p[1] }; break;
                            default: log(`Error: --calibrate '${spec}': unknown family '${famName}' (lognormal|exponential|gamma|uniform|normal)\n`); fail();
                        }
                        const needed = famName === 'exponential' || famName === 'uniform' ? 1 : 2;
                        if (p.length < needed || p.slice(0, needed).some((x) => !Number.isFinite(x)) || !Number.isFinite(offset)) {
                            log(`Error: --calibrate '${spec}': family '${famName}' needs ${needed} finite parameter(s) (and a finite offset)\n`); fail();
                        }
                        let treePriorMarginalLogDensity: ((age: number, st: any) => number) | undefined;
                        if (hdCorrection) {
                            const isRoot = taxa.length === allLeafNames.size && taxa.every((t) => allLeafNames.has(t));
                            if (!coalescentActive) {
                                log(`Error: --calibrate-correction currently supports only the default constant-size coalescent tree prior; drop the tree-prior flag or --calibrate-correction.\n`); fail();
                            } else if (isRoot) {
                                treePriorMarginalLogDensity = coalescentRootAgeMarginalProvider(N, Ne);
                            } else {
                                // Non-root internal clade: the EXACT monophyly-conditioned coalescent
                                // clade-MRCA age marginal (ranked-history / coalescent-interval combinatorics
                                // over the n leaves, m = #calibrated taxa), superseding the older
                                // sampling-consistency sub-genealogy approximation.
                                treePriorMarginalLogDensity = coalescentMonophyleticCladeAgeMarginalProvider(N, taxa.length, Ne);
                                if (!quiet) log(`Time-tree: --calibrate-correction on internal clade '${spec}' uses the exact monophyly-conditioned coalescent clade-age marginal.\n`);
                            }
                        }
                        if (treePriorMarginalLogDensity) {
                            // The Heled-Drummond marginal is function-valued ⇒ no worker-boundary codec
                            // spec: pushed as a LIVE term only (a named parallel-path deferral — the CLI
                            // refuses --calibrate-correction + --rung-concurrency>1).
                            priorTerms.push(nodeAgeCalibrationTerm({ taxa, offset, family, treePriorMarginalLogDensity }));
                        } else {
                            // Naive multiplicative calibration — plain-data, crosses the worker boundary.
                            pushTerm({ type: 'nodeAgeCalibration', opts: { taxa, offset, family } });
                        }
                        conformClades.push({ name: spec, taxa });   // a calibration implies monophyly of its taxa
                    }
                }
                const bad = firstNonConformingClade(conformClades, initialHistory, root);
                if (bad !== null) {
                    log(`Error: the initial tree does not make constrained/calibrated clade '${bad}' monophyletic; supply a conforming starting tree.\n`); fail();
                }
                if (!quiet) log(`Time-tree: ${conformClades.length} monophyly/calibration clade(s) registered (\\secref{nodecalibration}; initial tree conforms).\n`);
            }
            if (!quiet) log(opts.masco
                ? `Time-tree: rooted at node ${root}, MASCO structured coalescent (K=${mascoDemes.length} demes [${mascoDemes.join(',')}]) × UCLN(logMean=${M.toFixed(3)}, logSd=${sigma.toFixed(3)}) + time/rate moves registered.\n`
                : opts.yule
                ? `Time-tree: rooted at node ${root}, Yule pure-birth prior (\\secref{yuleprior}; λ~Exp(${opts.yuleLambdaPrior}) sampled, root age~Exp(${opts.yuleRootPrior})) × UCLN(logMean=${M.toFixed(3)}, logSd=${sigma.toFixed(3)}) + time/rate moves registered.\n`
                : opts.birthDeath
                ? `Time-tree: rooted at node ${root}, constant-rate birth-death prior (\\secref{bdpriors}; d=λ−μ~Exp(${opts.bdDiversificationPrior}) + ε=μ/λ~Uniform(0,1) sampled, ρ=${opts.bdSamplingFraction}, root age~Exp(${opts.bdRootPrior})) × UCLN(logMean=${M.toFixed(3)}, logSd=${sigma.toFixed(3)}) + time/rate moves registered.\n`
                : `Time-tree: rooted at node ${root}, Ne=${Ne.toFixed(4)} (coalescent MLE), UCLN(logMean=${M.toFixed(3)}, logSd=${sigma.toFixed(3)}); coalescent×UCLN prior + time/rate moves registered.\n`);
            // Mode-2 footgun guard.  Two classes of Mode-1 move are incompatible with the
            // time-tree state and are disabled here (Mode-2 supplies replacements):
            //  (a) TOPOLOGY moves re-topologize the tree but do NOT re-key the
            //      clockRates/nodeTimes slots → clock-state ↔ tree mismatch (a later
            //      deriveBranchLengths throws).  Replacement: the time-valid slides.
            //  (b) BRANCH-LENGTH moves write tree.branchLengths directly, but in Mode-2 the
            //      lengths are DERIVED from node ages × clock rates — the write is at best a
            //      silently-ignored no-op and at worst an invalid both-modes extra
            //      (validateTreeStateMode).  Replacement: the time/rate-axis term moves
            //      (timeTreeMovesTerm / timeTreeRateMovesTerm, registered above).
            // Lists come from the canonical move classification in mcmc-runner, so a future
            // builtin topology/branch-length move is caught automatically (the old hand-kept
            // list silently missed tkfdpTopology and ALL three branch-length moves — the
            // latter default to nonzero weights, so a default --time-tree run hit them).
            // See memory mode2-mode1-topology-move-corruption.
            const mode2Disabled: (keyof MCMCMoveWeights)[] = [
                ...MODE1_TOPOLOGY_MOVES, ...MODE1_BRANCH_LENGTH_MOVES,
            ];
            const disabledTopo = mode2Disabled.filter(mk => (moveWeights[mk] ?? 0) > 0);
            for (const mk of disabledTopo) moveWeights[mk] = 0;
            if (disabledTopo.length > 0) {
                log(`Time-tree: DISABLED the untimed-tree topology/branch-length moves [${disabledTopo.join(', ')}] — they corrupt or are ignored by the time-tree state (topology moves don't re-key clockRates; branch-length moves are overridden by node-age×rate derivation). Use the time-valid slides (--weight-timevalid-slide / --weight-timevalid-slide-mtm) for topology and the time/rate-axis moves for lengths under the time-tree.\n`);
            }
            // Layer 3 — tree-arity plugin compatibility (`requiresBinaryTree`): a prior whose density
            // is only defined on a rooted-BINARY tree must never see an arity-breaking move.  The
            // MODE1 topology moves (pruneGraft/nni/reattach/… — the moves that can create/remove
            // non-binary nodes) are already zeroed above for ALL Mode-2 runs; here we make that a
            // DECLARED consequence of the flag (belt-and-suspenders, attributed to the plugin) and
            // note that the Mode-2-native time-valid slides are SPR-shaped ⇒ binarity-preserving ⇒
            // stay enabled.  Any residual arity violation is caught by the Layer-2 −∞ reject.
            if (activeTreePrior?.requiresBinaryTree) {
                const arityBreaking = MODE1_TOPOLOGY_MOVES.filter(mk => (moveWeights[mk] ?? 0) > 0);
                for (const mk of arityBreaking) moveWeights[mk] = 0;
                if (arityBreaking.length > 0) {
                    log(`Time-tree: ${activeTreePrior.displayName} requires a rooted-binary tree — also DISABLED arity-breaking topology moves [${arityBreaking.join(', ')}] (the time-valid slides preserve binarity and stay).\n`);
                }
            }
        }

        // #164: report the initial log-likelihood of the FOLDED model — base params
        // with the sampling terms' initial state folded in (GTR/+Γ/+I/indel), not the
        // raw base model (the old `makeTKFLogLikelihood(params)` printed a likelihood
        // for a model the chain never runs).  Mirrors the runner's startup exactly:
        // walk each term's `sampleInitial` in registration order with `seededRNG(seed)`
        // (sampleInitial is the runner's first RNG consumer, so this reproduces its
        // initial `extra`), fold via `tkf92ParamsFromState`, and evaluate through the
        // same finalTarget-aware likelihood the runner uses.  Mode-2 uses the prebuilt
        // `resumeExtra` (its derived branch lengths are likelihood-preserving).
        {
            let initExtra: Map<string, any>;
            if (resumeState) {
                // F4.6 resume: report the initial log-likelihood of the CHECKPOINTED state
                // (its restored owned slots), not a freshly re-seeded one.
                initExtra = resumeState.extra;
            } else if (resumeExtra !== undefined) {
                initExtra = resumeExtra;
            } else {
                const initRng = seededRNG(seed);
                initExtra = new Map<string, any>();
                for (const term of priorTerms) {
                    if (typeof term.sampleInitial !== 'function') continue;
                    for (const [k, v] of term.sampleInitial(initRng, { history: initialHistory, extra: initExtra })) initExtra.set(k, v);
                }
            }
            const { targetConfig: initTargetConfig } = buildTargetConfig(priorTerms.length > 0 ? priorTerms : undefined, finalTarget);
            const foldedParams = tkf92ParamsFromState(initExtra, params);
            const initialLL = await makeTKFLogLikelihood(foldedParams, { ...initTargetConfig, boundExtra: initExtra })(initialHistory);
            if (!quiet) {
                const folded = (priorTerms.length > 0 || finalTarget) ? ' (folded model)' : '';
                // Under --summed-out-msa the term owns both factors, so this initial
                // log-likelihood IS the summed-out target log P_seq(seqs)·P(align|seqs).
                log(`Initial log-likelihood: ${initialLL.toFixed(4)}${folded}\n`);
                log(`Running ${iterations} MCMC iterations (seed=${seed}, thinning=${thinning})...\n`);
            }
        }
        // Class×move product weights (sampler-intent-redesign §2): the user's cross-class effort levers
        // C_class.  Each `--class-weight-*` (no default) maps to an EffectClass; ABSENT or 1 ⇒ omit, so a
        // default run leaves `classWeights` undefined ⇒ the runner's product is `w_i = 1·m_i = m_i` ⇒
        // byte-identical.  A non-1 value scales that class's effective selection weight without touching
        // the within-class mix or the other classes' balance (the runner owns the product + adaptation).
        // The topology share defaults to DEFAULT_CLASS_WEIGHT_TOPOLOGY (the data-driven value from
        // `calibrate-weights`, topology-ESS calibration) when the user doesn't set
        // --class-weight-topology; 1 is byte-identical to the pre-calibration default.
        const classWeightPairs: [EffectClass, number | undefined][] = [
            ['alignment', cfg.classWeightAlignment],
            ['topology', cfg.classWeightTopology ?? DEFAULT_CLASS_WEIGHT_TOPOLOGY],
            ['branchLength', cfg.classWeightBranchLength],
            ['param', cfg.classWeightParam],
        ];
        const classWeights: Partial<Record<EffectClass, number>> = {};
        for (const [cls, v] of classWeightPairs) {
            if (typeof v === 'number' && Number.isFinite(v) && v !== 1) classWeights[cls] = v;
        }
        const classWeightsField = Object.keys(classWeights).length > 0 ? classWeights : undefined;
        const config: MCMCConfig = {
            seed,
            numIterations,
            params,
            moveWeights,
            classWeights: classWeightsField,
            slideReach: cfg.slideReach,
            slideDecay: cfg.slideDecay,
            sliceWidth: cfg.sliceWidth,
            sliceSteps: cfg.sliceSteps,
            pendantTries: cfg.pendantTries,
            pendantSigma: cfg.pendantSigma,
            reattachAttach: cfg.reattachAttach,
            reattachAttachBeta: cfg.reattachAttachBeta,
            // BMTR (\secref{batchreattach}) tunables; reach 0 ⇒ ∞ (whole tree).
            bmtrCandidates: cfg.bmtrCandidates,
            bmtrExternal: cfg.bmtrExternal,
            bmtrRealign: !cfg.bmtrNoRealign,
            bmtrDeferPendant: cfg.bmtrDeferPendant,
            bmtrReach: cfg.bmtrReach > 0 ? cfg.bmtrReach : Infinity,
            // F2.10 minimal-envelope features — DEFAULT-ON (2026-07-10), toggled OFF by the
            // commander --no-... negation flags (property defaults true; false when passed).
            // Defaults live in options-spec (applied once by parseOptions); read the coerced value,
            // do NOT re-derive the default here.  realignOnlyWhenNecessary: negation flag ⇒ default true;
            // minimalRealignEnvelope: opt-in `--minimal-realign-envelope` ⇒ default false.
            realignOnlyWhenNecessary: cfg.realignOnlyWhenNecessary,
            minimalRealignEnvelope: cfg.minimalRealignEnvelope,
            // The single-rung stepping-stone primitive.  `runMCMC` has declared and VALIDATED
            // `betaPower` (in [0,1]) all along; the native clap exposed `--beta-power`; only the
            // spec row and this hop were missing, so the flag was native-only and unreachable
            // through a manifest.  Default 1 ⇒ the untempered posterior ⇒ byte-identical.
            betaPower: cfg.betaPower,
            // EvolBrew 0D: capture the reattach attachment-selection trajectory into
            // MoveOutcome.reattachTrace and stream it to JSONL via onProposal.  Only the
            // likelihood-weighted policy fills the trace; off ⇒ both undefined ⇒ bit-identical.
            logTrajectory: hooks?.logTrajectory,
            onProposal: hooks?.onProposal,
            shouldStop: hooks?.shouldStop,
            cooperativeYield: hooks?.cooperativeYield,
            adaptMoveWeights,
            moveWeightAdaptObjective,
            moveWeightAdaptInterval,
            moveWeightAdaptGain,
            subtreeExpansionProb: expansionProb,
            bandWidth,
            // MixDom v1 is fixed-topology — surface that to the runner's term-op
            // compatibility gate (rejects a future topology TERM-op; builtin topology
            // moves are already zeroed above).
            fixedTopology: (opts.mixdom || opts.sampleMixdom) ? true : undefined,
            // --local-envelope: windowed subtree realignment (off by default ⇒ both undefined).
            proposeEnvCoords,
            logEnvCoordsProposalProb,
            thinning,
            burnIn,
            // Trace-averaged OutputType→renderer plumbing (ts/plugin-reports.ts): record each
            // thinned sample's `extra` so a per-site / per-node / trajectory report can be rendered
            // from the WHOLE trace (not just the final state) for the active reporting plugins.
            // Off ⇒ sampledExtras undefined ⇒ byte-identical result path.
            recordSampledExtras: !!(opts.sampleSiteOmega || opts.sampleRaserPersite || opts.branchSiteOmega
                || opts.rate4site || opts.bdsir || opts.phydyn || opts.growthCoalescentExp
                || opts.growthCoalescentLogistic || opts.bdmm
                // --trace-dashboard renders per-parameter scalar traces from the thinned `extra`s
                // (pure additive storage ⇒ DB-neutral; the kernel is byte-identical when off).
                || opts.traceDashboard
                // --samples writes each draw's sampled model parameters into the posterior trace
                // (issue #46, consumed by posterior-predictive) — the same pure additive storage.
                || opts.samples),
            logScaleBound: scaleBound,
            maxInternalSeqLenRatio,
            maxSeqLength,
            maxBranchLength,
            forwardMemoryBudget,
            priorTerms: priorTerms.length > 0 ? priorTerms : undefined,
            finalTarget,
            // F4.6 checkpoint: write a resumable snapshot every --snapshot-interval iters
            // (+ at the end) through the injected fs store (the CLI supplies it — this module
            // stays fs-free).  The runner needs `alphabet` to cigartree-encode the history.
            checkpointStore: opts.checkpoint ? resolved?.checkpointStore : undefined,
            snapshotInterval: opts.checkpoint ? (cfg.snapshotInterval ?? 1000) : undefined,
            alphabet: opts.checkpoint ? [...alphabet] : undefined,
            manifestHash: resolved?.manifestHash,
            // F4.6 resume: the checkpointed history is `initialHistory` (set above); these seed the
            // exact RNG position, move-adaptation state, owned slots, and start iteration, so the
            // continuation is bit-identical.  A full resumeExtra ⇒ no term re-seeded ⇒ no RNG drawn.
            resumeExtra: resumeState ? resumeState.extra : resumeExtra,
            resumeRngState: resumeState?.rngState,
            resumeRngCallCount: resumeState && resumeState.rngState === undefined ? resumeState.rngCallCount : undefined,
            resumeMoveState: resumeState?.moveState,
            resumeAdaptWindow: resumeState?.adaptWindow,
            resumeLogLikelihood: resumeState?.logLikelihood,
            resumeIter: resumeState?.startIter,
            // Live trace: write + fsync each thinned row as it is sampled, so the
            // file is tailable while the chain runs.  Single-chain only; the
            // replica path batch-writes the cold chain's trace at the end (a
            // per-rung onThinnedSample would mix the ladder).
            onThinnedSample: hooks?.onThinnedSample,
            // Per-iteration state sink (browser dashboard caches latest extra).
            // CLI passes none => undefined => Node result path byte-identical.
            onSampleState: hooks?.onSampleState,
            // Hands-free: ESS-targeted auto-stop + live mixing diagnostics.
            targetESS: targetESS,
            essMetric: autoMode ? essMetric : undefined,
            essCheckIntervalSamples: autoMode ? diagnosticInterval : undefined,
            onDiagnostic: autoMode && !quiet ? (s) => {
                const tgt = s.essMetric === 'alignment' ? s.essAlignment
                    : s.essMetric === 'topology' ? s.essTopology
                    : s.essMetric === 'mixed' ? Math.min(s.essAlignment, s.essTopology) : s.essLL;
                log(
                    `  [autopilot] iter ${s.iter}  samples ${s.samples} ` +
                    `(${s.postBurnIn} post-burn-in)  ` +
                    `ESS(${s.essMetric})=${Number.isFinite(tgt) ? tgt.toFixed(0) : 'n/a'} ` +
                    `[logL=${s.essLL.toFixed(0)}, aln=${Number.isFinite(s.essAlignment) ? s.essAlignment.toFixed(0) : 'n/a'}, topo=${Number.isFinite(s.essTopology) ? s.essTopology.toFixed(0) : 'n/a'}]  ` +
                    `R̂=${Number.isFinite(s.rHatLL) ? s.rHatLL.toFixed(3) : 'n/a'}` +
                    `${targetESS !== undefined ? `  target ${targetESS}` : ''}\n`
                );
            } : undefined,
        };

    const setup: AnalysisSetup = { config, maxSeconds, initialHistory, priorTerms, priorTermSpecs, moveWeights, resumeExtra };
    hooks?.onSetup?.(setup);
    return setup;
}

/**
 * Run a single MCMC chain end-to-end from an already-parsed in-memory alignment:
 * build the target + config via {@link buildAnalysisConfig}, then `runMCMC`.
 * This is the browser / Web-Worker entry point (EvolBrew Phase 2b-i) and the CLI's
 * single-chain dispatch.  fs-free — everything the disk provides is threaded in
 * through `resolved` / `hooks`.
 */
export async function runSingleChainAnalysis(
    initialHistory: History,
    params: TKF92Params,
    alphabet: Alphabet,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- raw commander opts, mirrors the CLI handler
    opts: any,
    resolved?: AnalysisResolvedInputs,
    hooks?: AnalysisHooks,
): Promise<MCMCResult> {
    const setup = await buildAnalysisConfig(initialHistory, params, alphabet, opts, resolved, hooks);
    const { runMCMC } = await import('./mcmc-runner');
    const { wallClockShouldStop, combineShouldStop } = await import('./run-controls');
    // No default wall-clock cap (Ian, 2026-07-12): the chain is bounded by -n; a wall cap applies
    // ONLY when the user explicitly passes --max-seconds.  The kernel owns no wall clock; when set,
    // the cap lives here at the boundary, AND-combined with any cooperative-cancel `shouldStop` the
    // caller already supplied.
    return runMCMC(setup.initialHistory, {
        ...setup.config,
        shouldStop: setup.maxSeconds !== undefined
            ? combineShouldStop(setup.config.shouldStop, wallClockShouldStop(setup.maxSeconds))
            : setup.config.shouldStop,
    });
}
