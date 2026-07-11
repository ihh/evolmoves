/**
 * sampler-protocol.ts — the message types shared by the in-browser MCMC Worker
 * (`sampler.worker.ts`) and the hook that owns it (`useSampler.ts`).  ONE source
 * of truth so the two sides can never drift.  All messages are discriminated on
 * `type` and are structured-cloneable (they cross the Worker boundary).
 *
 * `RunManifest` is the app's `built.manifest` — the same self-contained manifest
 * `evolmoves launch` runs, carrying inline `inputData` (prepared Stockholm) so the
 * browser needs no filesystem.
 */
import type { RunManifest } from '../../ts/evolbrew/manifest-builder';
import type { GpuPolicy } from '../../ts/gpu-policy';
import type { BlockClaim } from '../../ts/ledger/block';
import type { MoveClass } from '../../ts/moves/move-descriptor';

// ---- main -> worker ----
export type ToWorker =
    | { type: 'start'; manifest: RunManifest; gpuPolicy?: GpuPolicy }   // built.manifest + compute-backend choice
    | { type: 'runMore' }                         // "Run N more": run ONE more epoch from the retained checkpoint
    | { type: 'cancel' };                         // best-effort; the hook also terminate()s

// ---- worker -> main ----

/** MsaOverview props (== web/src/panels/MsaOverview.tsx): rows = leaves, cols = alignment
 *  columns, `matrix[r][c]` = residue code (≥0) or -1 for a gap; `symbols[code]` = char.
 *  Still used by the post-run consensus (`ResultsMsg.consensusMsa`). */
export interface MsaSnapshot {
    names: string[];
    symbols: string[];
    matrix: number[][];
}

/** The LIVE-dashboard history snapshot: leaves AND internal (ancestral) nodes in ONE shared
 *  top-to-bottom row order (an in-order tree traversal, ladderized by min leaf-descendant name so the
 *  order is deterministic across samples).  Every array is parallel, indexed by ROW, so the alignment
 *  matrix and the tree glyph render the SAME rows and line up node-for-node.  Built worker-side by
 *  `liveSnapshot` (it needs the `History`). */
export interface LiveSnapshot {
    symbols: string[];
    /** matrix[row][col] = residue code (≥0) or -1 for a gap. */
    matrix: number[][];
    /** History Node id of each row (leaves + internals). */
    nodeIds: number[];
    /** degree===1 per row — needed for the leaf-only column entropy. */
    isLeaf: boolean[];
    /** display name per row ('' for anonymous internal nodes). */
    names: string[];
    /** normalized [0,1] tree x per row (phylogram by cumulative branch length; cladogram fallback). */
    treeX: number[];
    /** row index of each node's parent, or -1 for the root. */
    parentRow: number[];
    /** OPTIONAL "boil" — K independent EXACT ancestral posterior draws (each from the same sampler that
     *  fills `matrix`'s internal rows), so the client can shimmer each internal cell among the K draws per
     *  frame: uncertain ancestral positions flicker among their plausible residues, confident ones stay
     *  put.  `boilRows[i]` is the ROW of the i-th internal node; `boilDraws[k][i][col]` its residue (≥0) or
     *  -1 for a gap in draw k.  Absent for huge alignments / mixture models (then internal rows just show
     *  `matrix`). */
    boilRows?: number[];
    boilDraws?: number[][][];
}

/** One thinned sample's scalar values.  `logL`/`logPrior` are always present; the rest
 *  are auto-discovered small RealArray/number extra slots (see the worker's `scalarsFromExtra`).
 *  Keyed by display-series name (e.g. "λ", "tree length"). */
export interface SampleMsg {
    type: 'sample';
    iter: number;                     // runner iteration index of this thinned record
    logL: number;
    logPrior: number;
    params: Record<string, number>;   // e.g. { "λ": .., "tree length": .., "MSA width": .. }
}

export type FromWorker =
    | { type: 'setup'; totalIterations: number; seriesNames: string[]; seedInfo: string; initialLogL?: number }
    | { type: 'progress'; iter: number; total: number }
    | SampleMsg
    | { type: 'msa'; iter: number; snapshot: LiveSnapshot }
    | ResultsMsg
    | { type: 'done'; summary: RunSummary }
    | { type: 'diag'; text: string }                       // copyable debug breadcrumb (prod debugging)
    | { type: 'error'; message: string; stack?: string };

/** The post-run posterior consensus: the MEA consensus alignment (as an {@link MsaSnapshot} the
 *  MsaOverview renders) + the maximum-clade-credibility consensus tree (Newick) + their scores.
 *  Posted once, when a completed / stopped run has ≥ 2 sampled histories (skipped otherwise, and on
 *  a soft decode failure — the run still finishes). */
export interface ResultsMsg {
    type: 'results';
    consensusMsa: MsaSnapshot;
    consensusNewick: string;
    meaScore: number;                 // total posterior weight along the chosen MEA alignment
    mccScore: number;                 // Σ log P(clade) of the MCC tree (clade-credibility)
    nSamples: number;                 // sampled histories the consensus was decoded from
    columnReliabilities?: number[];   // per-consensus-column posterior weight in [0,1]
    /** The MCC Newick WITH `[&prob=…,length_mean=…]` clade annotations — the source for the Results
     *  view's per-branch clade-support labels (the plain `consensusNewick` above has them stripped so the
     *  live TreeGlyph parser never chokes).  Absent on a decode that yields no annotations. */
    annotatedNewick?: string;
    /** Each thinned sampled tree as a plain Newick (`historyToNewick`), for the Results view's `.trees`
     *  NEXUS export.  Capped (see `computeConsensus`) so the worker→main message stays bounded; the cap
     *  is surfaced so a truncated export is labelled honestly rather than silently short. */
    sampledNewicks?: string[];
    sampledTreesTruncated?: boolean;  // true iff `sampledNewicks` is a capped subset of all sampled trees
}

/** One thinned draw of the numeric trace, accumulated UNstrided on the main thread (`useSampler`) so
 *  the Results-view diagnostics (ESS, burn-in) + the Tracer `.log` export are faithful — distinct from
 *  the strided, plot-only `series` buffers.  `sample` = the runner iteration index of this record. */
export interface TraceRecord {
    sample: number;
    logL: number;
    logPrior: number;
    params: Record<string, number>;
}

export interface RunSummary {
    iterations: number;              // iterations actually run (may be < total on ESS auto-stop / cancel)
    samples: number;                 // thinned post-burn-in records emitted
    finalLogL: number;
    acceptance: Record<string, { accepted: number; proposed: number }>; // from MCMCResult.trace.acceptanceRates
    stoppedReason?: string;          // MCMCResult.stoppedReason if any
    // --- ledger / epoch chain (the resumable, verifiable checkpoint) ---
    epochSize: number;               // N — the epoch size (a full epoch runs N iterations)
    epochIter: number;               // iterations already done into the CURRENT (not-yet-complete) epoch; 0 at
                                     // an N-boundary. The next "Run more" runs (epochSize - epochIter) to reach
                                     // the boundary — so after a mid-epoch stop it is LESS than a full N.
    chainHeight: number;             // number of completed epochs (each a signed ledger block)
    blockHash: string[];             // per-epoch blockId, a hash chain (see ts/ledger/epoch.ts)
    chainId: string;                 // the chain's seed / identity
    tier: string;                    // execution tier (wasm-f64 = bit-exact; gpu-f32 = statistical)
    latestBlock?: BlockClaim;        // the newest epoch's unsigned claim — the main thread signs + posts it to the ledger
    /** Per-move-class mixing diagnostics (sampler-intent-redesign inc-4): the structure/scalar ESS and the
     *  wall-clock spent in each move class's moves, computed on the compounding trace at epoch end.  The
     *  dashboard turns this into an ESS-per-second strip + a "class is starving → raise its effort lever"
     *  suggestion (`web/src/panels/ess-guidance.ts`).  ADDITIVE + DIAGNOSTIC-ONLY: absent on older runs and
     *  never touches the sampler (the run is byte-identical whether or not this is computed). */
    classEss?: {
        ess: Partial<Record<MoveClass, number>>;
        wallSeconds: Partial<Record<MoveClass, number>>;
    };
}
