#!/usr/bin/env npx tsx
/**
 * evolmoves — MCMC sampler for joint phylogenetic alignment and tree estimation.
 *
 * Reads an evolutionary history in Stockholm format (with embedded Newick tree),
 * runs an MCMC chain under the TKF92 indel model, and writes the sampled history.
 *
 * Usage:
 *   npx ts-node ts/cli/evolmoves.ts --help
 *   npx ts-node ts/cli/evolmoves.ts -i input.stk -m model.json -n 1000
 *   npx ts-node ts/cli/evolmoves.ts -i input.stk -m model.json -n 5000 -o output.stk --trace trace.tsv
 */

// MUST be the first import: makes the WASM kernel loadable under ESM on every Node version (before
// `mathutil`/`detmath` bind their transcendentals at module load).  See ts/wasm/node-preload.ts.
import '../wasm/node-preload';
// Informational invocations select a non-probing backend before any compute imports evaluate.
import './informational';
import { Util } from '../mathutil';
import { Command } from 'commander';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import { execSync } from 'child_process';
import { Alphabet, indexOfResidue } from '../sequence';
import { tokenizeCodonRow } from '../substmodels/codon';
import { isGapToken } from '../gap-config';
import { History, parseStockholm, historyToStockholm, isValidHistory, suppressDegree2Nodes } from '../history';
import { extendedObservedAlphabet, decodeResidue, InputTolerance, ExtendedAlphabet } from '../iupac';
import { TKF92Params, tkf92ParamsFromState } from '../tkf';
import {
    sampleParamGFFields, parseSampleParamGF, SIMULABLE_FACTOR_PLUGINS,
    PARAM_UNSIMULABLE_TAG, PARAM_UNRECORDED_TAG,
} from '../postproc/sample-params';
import { BlockyRateMatrix } from '../submat';
import { MCMCMoveWeights } from '../mcmc-runner';
import { runMCMC, MCMCConfig, buildTargetConfig,
    MODE1_TOPOLOGY_MOVES, MODE1_BRANCH_LENGTH_MOVES, MODE2_NATIVE_TOPOLOGY_MOVES, ALIGNMENT_MOVES } from '../mcmc-runner';
import type { MCMCSnapshot, CheckpointTraceRecord } from '../mcmc-runner';
import { applyHistoryKeyOrder } from '../mcmc-runner';
import { findPathCollision, PathArg } from './path-collisions';
import { OUTPUT_RENDERERS } from '../output-renderers';
import { cigarTreeToHistory } from '../cigartree';
import { deserializeExtra, type StateSlot } from '../priors';
import { manifestDigest } from '../ledger/transition';
import { fsCheckpointStore, CheckpointStore } from '../checkpoint-store';
import { makeTrajectoryLogger, TrajectoryLogger } from '../nn-trajectory-logger';
import { runReplicaMCMC, ReplicaMCMCAsyncConfig } from '../replica-mcmc';
import { LogTargetTermSpec, buildTerm } from '../term-codec';
import { runMultiChainMCMC } from '../multichain-mcmc';
import { buildMultiFamilyDefault, runMultiFamilyMCMC } from '../multifamily-mcmc';
import { prepareOverrideSharing } from '../multifamily-override-sharing';
import { buildSharedTreeCollection, runSharedTreeMultiFamilyMCMC, SharedTreeOptions, RATE_MULTIPLIER_SLOT } from '../multifamily-sharedtree';
import { makeTKFLogLikelihood } from '../mcmc';
import { runSingleChainAnalysis, buildAnalysisConfig, AnalysisResolvedInputs, AnalysisHooks } from '../run-analysis';
import { GetTreeNodes, parseBranch, BranchKey } from '../tree';
import {
    treeHeight, totalTreeLength, totalAlignmentLength,
    autoBurnIn, convergenceReport,
    alignmentTraceESS, topologyTraceESSGuarded, perParameterESS,
    traceStopESS,
} from '../diagnostics';
import { renderTraceDashboardHTML, extractScalarParamSeries, TraceDashboardData } from '../trace-dashboard';
import { releaseHost } from '../webgpu/host';
import { setGpuPolicy, setSubgroupsDisabled, setGpuExplicitlyRequested } from '../gpu-policy';
import { setDebugFlags, DEBUG_CHANNELS } from '../debug-flags';
import { summarizeTierUsage, setRequiredTier } from '../tier-usage';
import { wasmAvailable } from '../wasm/smide-wasm';
import { detMathDeterministic } from '../detmath';
import { initialAlignmentPipelineAuto } from '../wasm/fsa-wasm';
import { relabelTreeToInputOrder } from '../fsa/pipeline';
import { decodeMEA, ConsensusResult, MEAObjective } from '../consensus';
import { fsaConsensusFromTrace } from '../fsa-consensus';
import { maxCladeCredibilityTree, cladeSupportTSV } from '../tree-consensus';
import { BuildMSA } from '../history';
import { uniformAdmissibleProposeEnvCoords, uniformAdmissibleLogEnvCoordsProposalProb } from '../envelope';
import { registerTraitAnnotationKinds } from '../phylogeo/trait-ctmc';
import { loadLeafAnnotationsTSV, mergeLeafAnnotations, validateLeafAnnotations, registerLeafAnnotationKind, LEAF_ANNOTATION_SPECS, leafAnnotationsFromStockholmGS, leafAnnotationsFromNewickMetadata, coerceRegisteredAnnotations } from '../leaf-annotations';
import { parseNewickWithMetadata } from '../io/newick-meta';
import { FileResolver, fsFileResolver } from '../io/file-resolver';
import { renderBaliPhyMAP, renderTreeAnnotatorNexus } from '../io/writers';
import { parseGappedMSA, scoreMSA } from '../msa-score';
import {
    posteriorPredictiveCheck, renderPosteriorPredictiveTSV,
    renderPosteriorPredictiveHTML,
} from '../postproc/posterior-predictive';
import { mersenneTwisterRNG, seededRNG, mtStateFromHex } from '../rng';
import { CommandName, OptionSpec, optionSpecsFor, parseOptions } from '../options-spec';
import { applyModelSelectors } from '../model-selectors';

// ============================================================
// Model loading + input assembly
// ============================================================
// S2.3b: the model loading + input-parse + degree-2-suppression assembly, and the
// tolerant-decoder / alphabet helpers it needs, are now the browser-safe,
// FileResolver-threaded `ts/evolbrew/build-run.ts` — the CLI-side counterpart of
// the web worker's `resolveRunInputs`.  Imported back here (the CLI is fs-tainted;
// build-run is not) and re-exported for the file-resolver seam test + other CLI
// commands (init / consensus / launch).
import {
    loadModel, isMultiCharAlphabet, tolerantInput, noteDegenerate, buildRunFromConfig, buildModellessParams, restoreFixedLeafRows,
} from '../evolbrew/build-run';
import type { CalibFixture } from '../calibrate-weights';
export { loadModel };

/** Lenient tolerant `parseStockholm` for read-only consumers of sample traces
 *  (consensus / posterior-predictive / launch): a trace written by `mcmc` may
 *  carry IUPAC degenerate residues, so parse against the extended alphabet with
 *  the lenient decoder rather than silently dropping those rows. */
function parseStockholmLenient(content: string, baseAlph: Alphabet): ReturnType<typeof parseStockholm> {
    const { ext, decodeChar } = tolerantInput(baseAlph, false);
    return parseStockholm(content, ext.alphabet, '-', decodeChar);
}

// ============================================================
// Trace output
// ============================================================

// Trace rows are written SYNCHRONOUSLY to the file descriptor (fs.writeSync),
// not via a buffered WriteStream — the MCMC loop never yields to the event
// loop's I/O phase, so a WriteStream's buffer would never drain until close
// (the trace would be invisible mid-run).  writeSync lands in the OS page
// cache immediately, so the trace is live/tailable while the chain runs.
function writeTraceHeader(fd: number): void {
    fs.writeSync(fd, [
        'iteration',
        'log_likelihood',
        'tree_height',
        'total_tree_length',
        'alignment_length',
        'tree_distance',
        'alignment_distance',
        'wall_clock_ms',
    ].join('\t') + '\n');
}

function writeTraceRow(
    fd: number,
    iter: number,
    ll: number,
    th: number,
    ttl: number,
    al: number,
    td: number,
    ad: number,
    ms: number
): void {
    fs.writeSync(fd, [iter, ll, th, ttl, al, td, ad, ms].join('\t') + '\n');
}

/** #39 — legacy-checkpoint resume: recover the pre-checkpoint rows (iteration ≤ `maxIter`)
 *  from an existing trace TSV written by {@link writeTraceRow}.  Numbers round-trip exactly
 *  (JS number → string → number). */
function readTraceRecordsFromFile(tracePath: string, maxIter: number): CheckpointTraceRecord[] {
    const out: CheckpointTraceRecord[] = [];
    const lines = fs.readFileSync(tracePath, 'utf-8').split('\n');
    for (const line of lines.slice(1)) {
        if (line.trim().length === 0) continue;
        const f = line.split('\t').map(Number);
        if (!(f[0] <= maxIter)) continue;
        out.push({ iter: f[0], logL: f[1], stats: [f[2], f[3], f[4]] });
    }
    return out;
}

/** #45 — every file the `mcmc` run READS and every file it WRITES (known before the run), labelled
 *  with the user-facing flag, for {@link findPathCollision}.  Per-plugin `<output>.<name>.tsv`
 *  sidecars are checked separately once the active report sources are known. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any -- raw commander opts
function mcmcPathArgs(opts: any): { inputs: PathArg[]; outputs: PathArg[] } {
    const str = (v: unknown): string | undefined => (typeof v === 'string' && v.length > 0 ? v : undefined);
    const list = (v: unknown): string[] => (Array.isArray(v) ? v.map(String) : (str(v) ? [String(v)] : []));
    const inputs: PathArg[] = [];
    const addIn = (label: string, v: unknown) => { const x = str(v); if (x) inputs.push({ label, path: x }); };
    addIn('-i/--input', opts.input);
    addIn('-m/--model', opts.model);
    for (const f of list(opts.families)) inputs.push({ label: '--families', path: f });
    addIn('--final-target', opts.finalTarget);
    for (const e of list(opts.leafAnnotations)) {
        const eq = e.indexOf('=');
        if (eq >= 0) inputs.push({ label: `--leaf-annotations ${e.slice(0, eq).trim()}`, path: e.slice(eq + 1).trim() });
    }
    addIn('--dates', opts.dates);
    addIn('--weights', opts.weights);
    addIn('--seir-phydyn-deme-data', opts.seirPhydynDemeData);
    addIn('--bdmm-deme-data', opts.bdmmDemeData);
    addIn('--mixfrag', opts.mixfrag);
    addIn('--sample-mixfrag', opts.sampleMixfrag);
    addIn('--trait-data', opts.traitData);
    addIn('--masco-deme-data', opts.mascoDemeData);
    addIn('--resume', opts.resume);
    const outputs: PathArg[] = [];
    const addOut = (label: string, v: unknown) => { const x = str(v); if (x) outputs.push({ label, path: x }); };
    addOut('-o/--output', opts.output);
    addOut('--trace', opts.trace);
    addOut('--samples', opts.samples);
    addOut('--manifest', opts.manifest);
    addOut('--diagnostics-json', opts.diagnosticsJson);
    addOut('--trace-dashboard', opts.traceDashboard);
    addOut('--nn-log-trajectories', opts.nnLogTrajectories);
    addOut('--checkpoint', opts.checkpoint);
    // Multi-family mode writes one `<output-stem>.fam<N>.sto` per family (primary + --families).
    const fam = list(opts.families);
    const out = str(opts.output);
    if (fam.length > 0 && out) {
        const stem = out.replace(/\.(sto|stk|stockholm)$/i, '');
        for (let f = 0; f <= fam.length; f++) outputs.push({ label: `-o/--output (family ${f})`, path: `${stem}.fam${f}.sto` });
    }
    return { inputs, outputs };
}

/** #45 — the `<output>.<name>.<ext>` sidecar paths the trace-report sources will write. */
function sidecarPathArgs(sources: Array<{ name: string; outputType: string }>, output: string): PathArg[] {
    const out: PathArg[] = [];
    for (const src of sources) {
        const r = OUTPUT_RENDERERS.get(src.outputType as Parameters<typeof OUTPUT_RENDERERS.get>[0]);
        if (!r) continue;
        out.push({ label: `the ${src.name} report`, path: `${output}.${src.name}.${r.ext}` });
    }
    return out;
}

/** #45 — build the active report sources (names only matter) and return their sidecar paths. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any -- raw commander opts
async function reportSidecarPathArgs(opts: any, params: TKF92Params, output: string): Promise<PathArg[]> {
    const { buildTraceReportSources } = await import('../plugin-reports');
    const sources = await buildTraceReportSources(opts, params, parseInt(opts.seed, 10), { bdmmTypes: [] });
    return sidecarPathArgs(sources, output);
}

/** #45 — `--checkpoint` and `--resume` naming the same file is intentional (resume, keep checkpointing). */
const MCMC_ALLOWED_SAME_PATH: Array<[string, string]> = [['--resume', '--checkpoint']];

/** #45 — exit(1) with a clear message if any output collides with an input or another output. */
function refusePathCollision(inputs: PathArg[], outputs: PathArg[]): void {
    const msg = findPathCollision(inputs, outputs, MCMC_ALLOWED_SAME_PATH);
    if (msg !== null) {
        process.stderr.write(`Error: ${msg}\n`);
        process.exit(1);
    }
}

/** #39 — split a multi-record Stockholm sample trace into its records (each ending `//\n`). */
function splitStockholmRecords(text: string): string[] {
    const recs: string[] = [];
    let cur = '';
    for (const line of text.split('\n')) {
        if (cur.length === 0 && line.length === 0) continue;
        cur += line + '\n';
        if (line === '//') { recs.push(cur); cur = ''; }
    }
    return recs;
}

// ============================================================
// Progress display
// ============================================================

function progressBar(current: number, total: number, width: number = 30): string {
    const fraction = current / total;
    const filled = Math.round(width * fraction);
    const bar = '\u2588'.repeat(filled) + '\u2591'.repeat(width - filled);
    return `[${bar}] ${(100 * fraction).toFixed(0)}%`;
}

// ============================================================
// Run manifest (F1.3): a JSON record sufficient to re-run an
// `evolmoves mcmc` invocation bit-identically.  Captures the CLI
// options, tool version, git SHA (when in a git repo), and
// resolved absolute input/output paths.  Written when the user
// passes `--manifest <file>`; consumed by `evolmoves launch`.
//
// Schema is deliberately small and self-describing — third-party
// pipelines (Snakemake, Nextflow) can read it without an evolmoves
// dependency.
// ============================================================

interface RunManifest {
    /** Format-version of THIS manifest schema (bump when fields are
     *  renamed or semantics change). */
    manifestVersion: 1;
    /** evolmoves tool version (from package.json). */
    evolmovesVersion: string;
    /** `git rev-parse HEAD` if the CLI is invoked inside a git repo;
     *  `null` when not in one or git is unavailable. */
    gitSha: string | null;
    /** ISO-8601 timestamp at which the run STARTED.  Informational
     *  only — `launch` does not use it. */
    timestamp: string;
    /** Name of the subcommand that wrote the manifest. */
    command: 'mcmc';
    /** The parsed CLI option object exactly as commander produced it.
     *  All values are JSON-safe (numbers, strings, booleans).  Loaded
     *  verbatim into `launch`'s dispatch — paths re-resolved through
     *  `inputs`/`outputs` so the manifest stays relocatable when run
     *  from a different cwd. */
    options: Record<string, unknown>;
    /** Resolved absolute paths to input files at write time. */
    inputs: {
        /** Absolute path to the input alignment.  May be an empty string / placeholder when the
         *  alignment is carried INLINE in `inputData` (a self-contained manifest built in the browser). */
        inputAbsPath: string;
        /** Absolute path to the -m model file, or null when the run used --alphabet + a built-in model,
         *  OR when the model JSON is carried INLINE in `modelData`. */
        modelAbsPath: string | null;
        /** F1.6 — resolved absolute paths of the per-leaf annotation
         *  sidecar TSVs (`--leaf-annotations feature=file`, plus a
         *  synthetic `sampling.date` entry for `--dates`), so `launch`
         *  reproduces the annotations from a different cwd.  Omitted when
         *  no annotation sidecar was supplied (older manifests + the
         *  no-annotation common case stay unchanged). */
        leafAnnotationAbsPaths?: { feature: string; path: string }[];
        /** INLINE input alignment (prepared Stockholm content).  When present, `launch` writes it to a
         *  temp file and runs against that instead of `inputAbsPath` — so a manifest built from data
         *  entered in the browser is fully self-contained (no external file to ship).  A manifest with
         *  inline data runs BYTE-IDENTICALLY to one pointing at a file with the same content. */
        inputData?: string;
        /** INLINE model JSON content (same self-contained/temp-file semantics as `inputData`). */
        modelData?: string;
        /** INLINE per-leaf annotation sidecars (feature + TSV content); `launch` materialises each to a
         *  temp file routed through `--leaf-annotations feature=file` — the inline analogue of
         *  `leafAnnotationAbsPaths` (tip dates carried under `sampling.date`). */
        leafAnnotationData?: { feature: string; content: string }[];
    };
    /** Resolved absolute paths to output files at write time (null
     *  when the flag was not set). */
    outputs: {
        outputAbsPath: string | null;
        traceAbsPath: string | null;
    };
}

function readEvolmovesVersion(): string {
    try {
        const pkgPath = path.resolve(__dirname, '..', '..', 'package.json');
        const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf-8'));
        return typeof pkg.version === 'string' ? pkg.version : '0.0.0';
    } catch {
        return '0.0.0';
    }
}

function readGitSha(): string | null {
    try {
        const sha = execSync('git rev-parse HEAD', {
            cwd: process.cwd(),
            stdio: ['ignore', 'pipe', 'ignore'],
        }).toString().trim();
        if (/^[0-9a-f]{40}$/.test(sha)) return sha;
        return null;
    } catch {
        return null;
    }
}

export function writeManifest(
    manifestPath: string,
    opts: Record<string, unknown>,
    inputs: RunManifest['inputs'],
    outputs: RunManifest['outputs'],
): void {
    const manifest: RunManifest = {
        manifestVersion: 1,
        evolmovesVersion: readEvolmovesVersion(),
        gitSha: readGitSha(),
        timestamp: new Date().toISOString(),
        command: 'mcmc',
        options: opts,
        inputs,
        outputs,
    };
    fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + '\n');
}

/** #159: the camelCase option attribute-names a `mcmc` manifest may contain — the
 *  single source of truth for "what a manifest may carry".  The command's own keys
 *  come straight from the {@link OPTION_SPECS} registry (web-readiness §8 — the same
 *  source the commander generator uses, so they cannot drift); commander's auto-added
 *  program globals (`--version`) are still read from `program.options`.  Because
 *  `launch` replays `manifest.options` through the SAME `executeMcmcRun` handler as
 *  `mcmc`, a flag is automatically valid in both the moment it is registered; this
 *  set lets {@link readManifest} REJECT a key the CLI doesn't understand (a
 *  renamed/removed option, or a hand-authored typo) instead of commander silently
 *  applying the default. */
export function validMcmcOptionKeys(): Set<string> {
    const keys = new Set<string>(optionSpecsFor('mcmc').map((s) => s.key));
    for (const o of program.options) keys.add(o.attributeName());   // commander globals (--version)
    return keys;
}

export function readManifest(manifestPath: string, fileResolver: FileResolver = fsFileResolver): RunManifest {
    if (!fs.existsSync(manifestPath)) {
        throw new Error(`Manifest not found: ${manifestPath}`);
    }
    const raw = fileResolver(manifestPath);
    const parsed = JSON.parse(raw);
    const isRecord = (value: unknown): value is Record<string, unknown> =>
        value !== null && typeof value === 'object' && !Array.isArray(value);
    if (!isRecord(parsed)) throw new Error(`Invalid manifest at ${manifestPath}: expected an object.`);
    if (parsed.manifestVersion !== 1) {
        throw new Error(
            `Manifest at ${manifestPath} has manifestVersion=${parsed.manifestVersion}, expected 1`,
        );
    }
    if (parsed.command !== 'mcmc') {
        throw new Error(
            `Manifest at ${manifestPath} has command='${parsed.command}', only 'mcmc' supported`,
        );
    }
    for (const field of ['options', 'inputs', 'outputs'] as const) {
        if (!isRecord(parsed[field])) {
            throw new Error(`Invalid manifest at ${manifestPath}: required field '${field}' must be an object.`);
        }
    }
    const inputs = parsed.inputs as Record<string, unknown>;
    const outputs = parsed.outputs as Record<string, unknown>;
    for (const [field, value, nullable] of [
        ['inputs.inputAbsPath', inputs.inputAbsPath, false],
        ['inputs.modelAbsPath', inputs.modelAbsPath, true],
        ['outputs.outputAbsPath', outputs.outputAbsPath, true],
        ['outputs.traceAbsPath', outputs.traceAbsPath, true],
    ] as const) {
        if (typeof value !== 'string' && !(nullable && value === null)) {
            throw new Error(`Invalid manifest at ${manifestPath}: '${field}' must be a string${nullable ? ' or null' : ''}.`);
        }
    }
    for (const field of ['inputData', 'modelData'] as const) {
        if (inputs[field] !== undefined && typeof inputs[field] !== 'string') {
            throw new Error(`Invalid manifest at ${manifestPath}: 'inputs.${field}' must be a string.`);
        }
    }
    for (const [field, contentKey] of [['leafAnnotationAbsPaths', 'path'], ['leafAnnotationData', 'content']] as const) {
        const entries = inputs[field];
        if (entries === undefined) continue;
        if (!Array.isArray(entries) || entries.some((entry) => !isRecord(entry)
            || typeof entry.feature !== 'string' || entry.feature.trim() === ''
            || typeof entry[contentKey] !== 'string')) {
            throw new Error(`Invalid manifest at ${manifestPath}: 'inputs.${field}' must be an array of objects with a nonempty string 'feature' and string '${contentKey}'.`);
        }
    }
    // #159: reject option keys the `mcmc` command does not register, so a stale /
    // hand-authored manifest can't silently no-op a misspelled flag.
    const opts = (parsed.options ?? {}) as Record<string, unknown>;
    const valid = validMcmcOptionKeys();
    const unknown = Object.keys(opts).filter((k) => !valid.has(k));
    if (unknown.length > 0) {
        throw new Error(
            `Manifest at ${manifestPath} has option key(s) not registered on the \`mcmc\` ` +
            `command: ${unknown.join(', ')}.  Renamed/removed option, or a hand-authored typo?  ` +
            `Valid keys: ${[...valid].sort().join(', ')}.`,
        );
    }
    return parsed as unknown as RunManifest;
}

// ============================================================
// Main
// ============================================================

/**
 * Register one command's options from the single-source {@link OptionSpec}
 * registry (web-readiness §8), replacing the inline `.option()` chains.  Iterates
 * in registry (= commander registration) order so `--help` ordering is preserved.
 * Bit-identical to the previous hand-written chain — pinned by `cli.test.ts` and
 * `cli-manifest-drift.test.ts`.
 */
/**
 * The camelCase attribute name commander derives from a flag string, e.g.
 * `"--epiinf-re-mean <m>"` → `epiinfReMean`, `"-i, --input <file>"` → `input`,
 * `"--no-gtr-normalize"` → `gtrNormalize` (negation flags key off the positive name).
 * Mirrors commander's own derivation so a spec `key` can be validated against its `cliFlag`.
 */
function commanderAttributeName(cliFlag: string): string | undefined {
    const longTok = cliFlag.split(/[\s,|]+/).find(t => t.startsWith('--'));
    if (longTok === undefined) return undefined;          // short-only flag: skip (rare)
    let name = longTok.replace(/^--/, '');
    if (name.startsWith('no-')) name = name.slice(3);      // --no-foo ⇒ attribute `foo`
    return name.replace(/-([a-z0-9])/g, (_, c: string) => c.toUpperCase());
}

/**
 * Model-vs-Sampler help taxonomy (CLI reframe, task #16).  Projects each fine-grained
 * options-spec `group` to a `--help` heading with a MODEL / SAMPLER / OUTPUT macro-prefix, so
 * `mcmc --help` splits cleanly into "what am I inferring" (the target/posterior) vs "how am I
 * sampling it" (the proposal machinery).  The `group` data field stays the fine-grained
 * subheading (the web config form reads it) — this projection is help-only.  `rank` orders the
 * groups (all MODEL first, then SAMPLER, then OUTPUT); commander merges same-named headings.
 */
const HELP_GROUP_TAXONOMY: Record<string, { heading: string; rank: number }> = {
    'Model':                { heading: 'MODEL — input & model structure', rank: 0 },
    'Input tolerance':      { heading: 'MODEL — input data & annotations', rank: 1 },
    'Sampling terms':       { heading: 'MODEL — substitution / indel / tree priors / mixtures', rank: 2 },
    'Move weights':         { heading: 'SAMPLER — move weights', rank: 10 },
    'Algorithm parameters': { heading: 'SAMPLER — envelopes & algorithm', rank: 11 },
    'Replica exchange':     { heading: 'SAMPLER — replica exchange (tempering)', rank: 12 },
    'Hands-free':           { heading: 'SAMPLER — convergence & auto-stop', rank: 13 },
    'MCMC parameters':      { heading: 'SAMPLER — run controls', rank: 14 },
    'Output':               { heading: 'OUTPUT — files & manifest', rank: 20 },
    'Display':              { heading: 'OUTPUT — files & manifest', rank: 20 },
};

/** The help heading + sort rank for one option spec.  Parameter-sampling MOVE WEIGHTS filed
 *  under "Sampling terms" (their `weight*` keys) are sampler machinery, so they route to the
 *  SAMPLER move-weights heading.  Groups outside the taxonomy (init / consensus / … utility
 *  commands) keep their own name and a trailing rank so they retain registration order. */
function helpGroupInfo(s: OptionSpec): { heading: string; rank: number } {
    if (s.group === 'Sampling terms' && /^weight/.test(s.key)) return HELP_GROUP_TAXONOMY['Move weights'];
    return HELP_GROUP_TAXONOMY[s.group] ?? { heading: s.group, rank: 100 };
}

function applyOptionSpecs(cmd: Command, command: CommandName): Command {
    const specs = optionSpecsFor(command);
    // Cluster the `mcmc` help by the Model-vs-Sampler taxonomy (a stable sort by group rank, then
    // registration order).  Reordering is a pure PRESENTATION change: commander parses by flag
    // name regardless of registration order, and the manifest key set is order-independent.  Other
    // commands keep their registration order (their groups all share the trailing rank).
    const ordered = command === 'mcmc'
        ? specs.map((s, i) => ({ s, i })).sort((a, b) => (helpGroupInfo(a.s).rank - helpGroupInfo(b.s).rank) || (a.i - b.i)).map((x) => x.s)
        : specs;
    for (const s of ordered) {
        cmd.optionsGroup(helpGroupInfo(s).heading);
        // Enforce the options-spec contract: `key` MUST equal the attribute commander derives
        // from `cliFlag` (options-spec.ts §"key").  A mismatch is a DEAD option — commander stores
        // the parsed value under its derived name, so every `opts[s.key]` read returns undefined and
        // the flag is silently ignored (the `epiinfR0Mean`/`--epiinf-re-mean` bug).  Fail loudly at
        // CLI build time instead.
        const derived = commanderAttributeName(s.cliFlag);
        if (derived !== undefined && s.key !== derived) {
            throw new Error(`options-spec: key '${s.key}' does not match the attribute commander derives from '${s.cliFlag}' ('${derived}'). This is a DEAD option — reads of opts.${s.key} are always undefined, so the flag is silently ignored. Rename the key to '${derived}'.`);
        }
        if (s.mandatory) {
            cmd.requiredOption(s.cliFlag, s.help, s.default);
        } else if (s.parseArg) {
            // custom argParser form: .option(flags, desc, fn, default?)
            cmd.option(s.cliFlag, s.help, s.parseArg, s.default);
        } else {
            cmd.option(s.cliFlag, s.help, s.default);
        }
    }
    return cmd;
}

export const program = new Command();

program
    .name('evolmoves')
    .description('MCMC sampler for joint phylogenetic alignment and tree estimation under the TKF92 indel model')
    .version('1.0.0');

const mcmcCommand = program.command('mcmc', { isDefault: true })
    .description('Run an MCMC chain on a pre-aligned Stockholm input (the default action)');
applyOptionSpecs(mcmcCommand, 'mcmc');
mcmcCommand.action(executeMcmcRun);

/**
 * The typed projection of the `mcmc` option set (web-readiness §8 `RunConfig`) —
 * what {@link parseOptions} yields after kind/choices coercion.  The handler reads
 * its scalar run config from `cfg`; the raw `opts` (commander's `any`) is kept only
 * for the feature-block presence gates (`if (opts.gtr)` …), the `--no-gtr-normalize`
 * negation, and the computed-default params (clock / indel-rate means).
 */
interface McmcOptions {
    input: string; model: string;
    output?: string; trace?: string; samples?: string; manifest?: string; maxSeconds?: number;
    nnLogTrajectories?: string; traceDashboard?: string;
    iterations: number; seed: number; thinning: number; burnIn: number;
    quiet: boolean; auto: boolean; targetEss?: number;
    essMetric: 'logL' | 'alignment' | 'topology' | 'mixed';
    diagnosticInterval: number; replica: boolean; chains: number; asdsf: number;
    verbose: boolean; autoBurnIn: boolean; strictInput: boolean;
    weightAlign: number; weightBranch: number; weightNode: number; weightSpra: number;
    weightSpr: number; weightNnia: number; weightNni: number; weightScale: number;
    weightSlide: number; weightSliceBranch: number; weightSlideNode: number;
    weightSlideNodeAlign: number; weightSpraPendantMtm: number;
    weightTimevalidSlideMtm: number; weightTimevalidSlide: number;
    expansionProb: number; bandWidth: number; localEnvelope: boolean; scaleBound: number; forwardMemoryBudget: number;
    realignOnlyWhenNecessary: boolean; minimalRealignEnvelope: boolean;
    adaptWeights: boolean; adaptWeightsInterval: number; adaptWeightsGain: number;
    adaptObjective: 'esjd' | 'mixed';
    slideReach: number; slideDecay: number; sliceWidth: number; sliceSteps: number;
    pendantTries: number; pendantSigma: number;
    reattachAttach: 'likelihood' | 'uniform'; reattachAttachBeta: number;
    weightBatchReattach: number; bmtrCandidates: number;
    bmtrExternal: 'carried' | 'uniform'; bmtrNoRealign: boolean; bmtrReach: number;
}

/**
 * F2.8 Inc 5b — multi-family (`--families`) run.  Treats the primary `-i` input
 * plus each `--families` Stockholm file as a COLLECTION of families that SHARE
 * the canonical substitution+indel parameters present in the sampling terms (via
 * `buildMultiFamilyDefault`'s shared-slot linkage + pooled-frequency collection
 * operator), each sampling its own tree + alignment (`\secref{linkage}`).  The
 * coupled `runMultiFamilyMCMC` accepts shared-parameter moves over Σ_f ΔLL.
 *
 * First cut: single-chain and parameter-folding only — `--replica`, `--time-tree`,
 * hands-free auto-stop, and the factor-override plugins (cross-family override
 * sharing is the next increment, Seam 1) are refused loudly rather than silently
 * mis-run.
 */
async function runFamiliesMode(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- raw commander opts, for the presence gates
    opts: any,
    config: MCMCConfig,
    primary: History,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- LogTargetTerm[], kept loose as in the handler
    priorTerms: any[],
    params: TKF92Params,
    ext: ExtendedAlphabet,
    decodeChar: (c: string) => number,
    quiet: boolean,
    outputPath: string | undefined,
    fileResolver: FileResolver = fsFileResolver,
): Promise<void> {
    // --- Guards: this cut is single-chain, parameter-folding only. ---
    const refuse = (msg: string): never => { process.stderr.write(`Error: ${msg}\n`); process.exit(1); };
    if (opts.replica) refuse('--families is single-chain only (not --replica).');
    if (opts.timeTree) refuse('--families does not support --time-tree (time-tree × multi-family coupling is a later increment).');
    if (opts.auto || opts.targetEss !== undefined) refuse('--families does not support --auto / --target-ess hands-free convergence yet.');
    // Seam-1 cross-family override sharing is LIVE for the factor-override plugins
    // (MixFrag / MixDom / TKF-DP): their MODEL PARAMETERS are pooled across families
    // (global), each family keeps its own alignment + latent structure (ψ / column
    // partition).  See ts/multifamily-override-sharing.ts for the global/local split
    // and the DB-safety reasoning (α_z stays per-family).  `--sample-cmixture` (a
    // substitution sub-model, not an override plugin) is still refused under
    // --families — its data-informed proposals are not yet pooled across families.
    if (opts.sampleCmixture) refuse(
        '--families does not yet support --sample-cmixture (a substitution sub-model whose ' +
        'data-informed moves are not yet pooled across families); run each family separately for now.');

    // --- Load the extra families (mirror the primary input loading + Mode-1 un-rooting). ---
    const families: History[] = [primary];
    for (const famPath of opts.families as string[]) {
        const content = fileResolver(famPath);
        let { history } = parseStockholm(content, ext.alphabet, '-', decodeChar);
        noteDegenerate(history, ext, quiet, (m) => process.stderr.write(m));
        history = suppressDegree2Nodes(history);
        if (!isValidHistory(history)) process.stderr.write(`Warning: family '${famPath}' failed validation\n`);
        families.push(history);
    }
    if (!quiet) process.stderr.write(`Multi-family: ${families.length} families (1 primary + ${families.length - 1} via --families).\n`);

    // --- F2.8 Seam 1: cross-family sharing of factor-OVERRIDE plugins (MixFrag /
    // MixDom / TKF-DP).  Mark their MODEL-PARAMETER slots global (pooled) and keep
    // each family's latent structure (ψ / column partition) per-family — splitting
    // a mixed-scope plugin term into a global-param term + a per-family-latent term
    // where needed (ts/multifamily-override-sharing.ts).  No override plugin ⇒ the
    // terms pass through unchanged. ---
    const shared = prepareOverrideSharing(priorTerms);
    const sharedTerms = shared.terms;
    const overrideGlobalSlots = shared.globalSlots;
    if (!quiet) for (const n of shared.notes) process.stderr.write(`${n}\n`);

    // --- Mode-b: ONE shared tree across families (--shared-tree). ---
    if (opts.sharedTree) {
        const topoMoves = Math.max(0, parseInt(String(opts.sharedTopologyMoves ?? '0'), 10) || 0);
        // F2.8 override × --shared-tree composition.  A PER-FAMILY factor-override
        // (e.g. `--sample-gy-omega`, a fixed `--mixdom`) COMPOSES: its term stays
        // per-family (`prepareOverrideSharing` leaves it unshared, so it is NOT in
        // `overrideGlobalSlots`), so the shared-tree per-family alignment block scores
        // + resamples it, and the global sweep scores each family's own override slot.
        // The tree stays genuinely shared; each family carries its own override factor.
        // Two shapes still can't compose and are refused:
        //   (1) a POOLED override (`--sample-mixdom`, `--sample-tkfdp` — their param
        //       slots go global): the shared-tree block adds no operator-stripped copy
        //       of a shared override, so the block would score base TKF92 while the
        //       sweep scores the override (Seam-1 pooling is Mode-a only); and
        //       `splitTermsByLinkage` would route the global override to the sweep-only
        //       path.
        //   (2) an override + shared-topology moves: the shared NNI/SPR scores
        //       per-family realignment via the bare PruneGraftAlign (base TKF92),
        //       silently ignoring the override.
        const overrideTerms = sharedTerms.filter((t) => (t.likelihoodFactorOverrides?.size ?? 0) > 0);
        const globalSlotSet = new Set(overrideGlobalSlots);
        const pooledOverrideTerms = overrideTerms.filter((t) => t.stateSchema.some((s) => globalSlotSet.has(s.slotName)));
        if (pooledOverrideTerms.length > 0) {
            return refuse(
                '--families --shared-tree does not support POOLED (cross-family shared) factor-override ' +
                `plugins (${pooledOverrideTerms.map((t) => t.name).join(', ')}); the shared-tree per-family ` +
                'block does not score under a shared override (Seam-1 pooling is Mode-a only).  Use a PER-FAMILY ' +
                'override (e.g. --sample-gy-omega, which composes with --shared-tree), or drop --shared-tree ' +
                '(run shared-parameters / separate trees).');
        }
        if (overrideTerms.length > 0 && topoMoves > 0) {
            return refuse(
                '--families --shared-tree with a factor-override plugin does not support --shared-topology-moves; ' +
                'the shared-topology move scores per-family realignment as base TKF92, ignoring the override.  ' +
                'Set --shared-topology-moves 0 (fixed shared topology), or drop the override plugin.');
        }
        let collection;
        try { ({ collection } = buildSharedTreeCollection(families)); }
        catch (e) { return refuse((e as Error).message); }
        const d = buildMultiFamilyDefault(families, sharedTerms, params, undefined, overrideGlobalSlots);   // param-sharing linkage + terms
        const beta = parseFloat(String(opts.sharedTopologyBeta ?? '0'));
        const mtmK = Math.max(1, parseInt(String(opts.sharedTopologyMtm ?? '1'), 10) || 1);
        const stOpts: SharedTreeOptions = {
            linkage: d.linkage,
            topologyMovesPerRound: topoMoves,
            dataGuidedBeta: beta > 0 ? beta : undefined,
            topologyMtmK: mtmK,
        };
        if (!quiet) process.stderr.write(
            `Mode-b shared tree: ${families.length} families on ONE tree (${families[0].tree.size} branches); ` +
            `per-locus rates + alignments; topology moves/round ${topoMoves}` +
            `${topoMoves > 0 ? ` (MTM K=${mtmK}${beta > 0 ? `, data-guided β=${beta}` : ''})` : ''}.\n`);
        const stConfig: MCMCConfig = { ...config, priorTerms: d.priorTerms.length > 0 ? d.priorTerms : undefined };
        const stResult = await runSharedTreeMultiFamilyMCMC(collection, stConfig, stOpts);
        const stBase = outputPath ? outputPath.replace(/\.(sto|stk|stockholm)$/i, '') : undefined;
        for (let f = 0; f < stResult.families.length; f++) {
            const stk = historyToStockholm(stResult.families[f].finalHistory, ext.alphabet);
            const rf = (stResult.families[f].finalExtra.get(RATE_MULTIPLIER_SLOT)?.value as number[] | undefined)?.[0] ?? 1;
            if (stBase !== undefined) {
                const p = `${stBase}.fam${f}.sto`;
                fs.writeFileSync(p, stk);
                if (!quiet) process.stderr.write(`Family ${f} written to ${p} (rate multiplier r=${rf.toFixed(3)})\n`);
            } else { process.stdout.write(stk); }
        }
        if (stResult.globalAcceptance && !quiet) {
            const { accepted, proposed } = stResult.globalAcceptance;
            process.stderr.write(`Shared tree/param moves: ${accepted}/${proposed} accepted (${proposed > 0 ? (100 * accepted / proposed).toFixed(1) : '0.0'}%).\n`);
        }
        return;
    }

    // --- Mode-a: shared parameters, separate trees. ---
    const d = buildMultiFamilyDefault(families, sharedTerms, params, undefined, overrideGlobalSlots);
    const sharedSlots = [...d.linkage.scopeBySlot.entries()].filter(([, sc]) => sc === 'global').map(([s]) => s);
    if (!quiet) process.stderr.write(
        sharedSlots.length > 0
            ? `Shared (global) parameters: ${sharedSlots.join(', ')}; each family samples its own tree + alignment.\n`
            : 'No shared sampling terms — families share the FIXED -m parameters; each samples its own tree + alignment.\n');

    const famConfig: MCMCConfig = { ...config, priorTerms: d.priorTerms.length > 0 ? d.priorTerms : undefined };
    // F2.8 parallel FamilyWorkerPool: only the UNCOUPLED case (families share the
    // FIXED -m params — no shared sampled slots) runs across the pool; when
    // parameters are shared the run is coupled and stays serial (the option is a
    // no-op there).  The concurrency knob is user-facing `--family-workers`.
    const familyWorkers = Math.max(1, parseInt(String(opts.familyWorkers ?? '1'), 10) || 1);
    if (familyWorkers > 1 && sharedSlots.length === 0 && !quiet) {
        process.stderr.write(`Running up to ${Math.min(familyWorkers, families.length)} independent families concurrently across worker threads.\n`);
    }
    const result = await runMultiFamilyMCMC(d.collection, famConfig, { linkage: d.linkage, familyWorkers });

    // --- Write per-family output (<output>.fam<N>.sto, or concatenated to stdout). ---
    const base = outputPath ? outputPath.replace(/\.(sto|stk|stockholm)$/i, '') : undefined;
    for (let f = 0; f < result.families.length; f++) {
        const stk = historyToStockholm(result.families[f].finalHistory, ext.alphabet);
        if (base !== undefined) {
            const p = `${base}.fam${f}.sto`;
            fs.writeFileSync(p, stk);
            if (!quiet) process.stderr.write(`Family ${f} written to ${p}\n`);
        } else {
            process.stdout.write(stk);
        }
    }
    if (result.globalAcceptance && !quiet) {
        const { accepted, proposed } = result.globalAcceptance;
        process.stderr.write(
            `Shared-parameter moves: ${accepted}/${proposed} accepted ` +
            `(${proposed > 0 ? (100 * accepted / proposed).toFixed(1) : '0.0'}%).\n`);
    }
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any -- commander hands
// back the parsed-options object as `any`; the typed run config is `cfg`
// (parseOptions), while `opts` stays `any` for the feature-block presence gates.
async function executeMcmcRun(opts: any): Promise<void> {
        // High-level MODEL structure selectors (`--subst-model` / `--indel-model`, task #18): translate
        // a name into the concrete plugin flags BEFORE anything reads them, so every downstream gate
        // (`if (opts.gtr)` …), `validateComposition`, and `buildRunFromConfig` sees the resolved opts.
        // Idempotent, so the `launch`-replay path (which re-enters here) is safe.  Explicit flags win.
        try {
            applyModelSelectors(opts);
        } catch (e) {
            process.stderr.write(`Error: ${e instanceof Error ? e.message : String(e)}\n`);
            process.exit(1);
        }
        // Parse options.  `parseOptions` does the per-option scalar coercion
        // (kind/choices-driven, web-readiness §8); cross-option derivations and
        // single-option clamps stay here (§8.3).  `cfg` reproduces the previous
        // inline parseInt / parseFloat / enum-fallback / `!!` exactly.
        const cfg = parseOptions(opts) as unknown as McmcOptions;
        // parseInt accepts partial strings and returns NaN for other invalid inputs.
        // Validate the original value as well, before any run or output side effects.
        if (!Number.isSafeInteger(cfg.iterations) || cfg.iterations <= 0 ||
            Number(opts.iterations ?? cfg.iterations) !== cfg.iterations) {
            process.stderr.write('Error: --iterations must be a positive finite integer.\n');
            process.exit(1);
            return;
        }

        // --weights: load calibrated cross-class weights (from `calibrate-weights --emit-weights`).
        // Set the raw class-weight flags that were NOT explicitly passed, BEFORE buildAnalysisConfig
        // re-parses `opts` — so the file provides the class shares and an explicit --class-weight-*
        // still wins.  Within-class move weights are left as the run's own (the file records the mix
        // it was calibrated under, informational).
        if (opts.weights) {
            let loaded: { classWeights?: Record<string, number> };
            try {
                loaded = JSON.parse(fs.readFileSync(String(opts.weights), 'utf-8'));
            } catch (e) {
                process.stderr.write(`Error: cannot read --weights file ${opts.weights}: ${e instanceof Error ? e.message : String(e)}\n`);
                process.exit(1);
                return;
            }
            const classToFlag: Record<string, string> = {
                topology: 'classWeightTopology', alignment: 'classWeightAlignment',
                branchLength: 'classWeightBranchLength', param: 'classWeightParam',
            };
            for (const [cls, v] of Object.entries(loaded.classWeights ?? {})) {
                const flag = classToFlag[cls];
                if (flag && opts[flag] === undefined && typeof v === 'number') opts[flag] = v;
            }
            if (!opts.quiet) process.stderr.write(`Loaded calibrated class weights from ${opts.weights}: ${JSON.stringify(loaded.classWeights ?? {})}\n`);
        }
        // Compute backend (opt-in GPU). Default OFF ⇒ CPU/WASM (f64): bit-exact + reproducible, so a run is a
        // wasm-f64 (verifiable) ledger chain. --gpu selects WebGPU/WGSL (f32): faster on large alignments but
        // NOT bit-reproducible ⇒ a gpu-f32 (statistical) chain. The backend honestly determines the tier.
        const useGpu = !!opts.gpu;
        setGpuPolicy(useGpu ? 'both' : 'neither');
        if (!opts.quiet) process.stderr.write(useGpu
            ? 'Compute backend: GPU (WebGPU/WGSL f32) — faster on large data, NOT bit-reproducible → ledger tier gpu-f32.\n'
            : 'Compute backend: CPU/WASM (f64) — bit-exact & reproducible → ledger tier wasm-f64.\n');
        if (useGpu && opts.ledgerTier === 'wasm-f64') process.stderr.write('Note: --gpu output is not bit-exact; its ledger tier is gpu-f32 regardless of --ledger-tier.\n');
        // Boundary translation: env vars are read ONLY here (the CLI), never in kernel/shim code (a web/CLI
        // + ledger hazard, enforced by kernel-firewall-guard).  Translate the developer debug/behaviour
        // env vars into the run-scoped config setters (ts/debug-flags.ts, ts/gpu-policy.ts).
        {
            const ch: string[] = [];
            if (process.env.EVOLMOVES_DEBUG_WGSL === '1' || process.env.EVOLMOVES_WEBGPU_DEBUG === '1') ch.push(DEBUG_CHANNELS.wgsl);
            if (process.env.EVOLMOVES_FELS_DEBUG === '1') ch.push(DEBUG_CHANNELS.fels);
            if (process.env.SMIDE_PROF === '1') ch.push(DEBUG_CHANNELS.smideProf);
            setDebugFlags(ch);
            setSubgroupsDisabled(process.env.EVOLMOVES_DISABLE_SUBGROUPS === '1');
            setGpuExplicitlyRequested(process.env.EVOLMOVES_GPU === '1');
        }
        // WASM is REQUIRED BY DEFAULT (Ian, 2026-07-13): a WASM-unavailable run fails loudly rather than
        // silently dropping to the ~2× slower TS reference (the tsx WASM-load bug ran everything on TS for
        // ages, unnoticed).  `--allow-ts-fallback` opts into the TS reference (still warns loudly).
        // Explicit, deterministic check here at the boundary (the lazy loader's warnAccelFallback may fire
        // on a probe before this point, and only once); the floor is a belt-and-suspenders for later drops.
        if (!opts.allowTsFallback) {
            setRequiredTier('wasm');
            if (!wasmAvailable()) {
                process.stderr.write(
                    `❌ EvolMoves: the WASM-accelerated kernel is unavailable (the ⚠ line above gives the cause).  `
                    + `Build it with \`npm run build:wasm\` (needs a Rust toolchain and wasm-pack; see README "Installation"), `
                    + `or pass --allow-ts-fallback to run on the ~2× slower (bit-identical) TypeScript reference.\n`);
                process.exit(1);
            }
            // The det-math substrate binds ONCE, eagerly at module load: if WASM was not loadable at that
            // moment (e.g. the entry point skipped ts/wasm/node-preload) it settles on native Math.* for good,
            // even if the kernel loads later — and the run would NOT be bit-exact despite the wasm-f64 banner.
            if (!detMathDeterministic()) {
                process.stderr.write(
                    `❌ EvolMoves: the deterministic transcendentals are on the native Math.* fallback (WASM was not `
                    + `loadable when ts/detmath.ts initialised) — the run would not be bit-exact.  Pass `
                    + `--allow-ts-fallback to run anyway.\n`);
                process.exit(1);
            }
        }
        // F3.6(b) MASCO structured coalescent REQUIRES Mode-2 (it reads tree.nodeTimes) and is a
        // single-chain, single-family prior.  Force --time-tree on (and reject the incompatible
        // multi-chain/multi-family modes) before the Mode-2 block reads opts.timeTree.
        // Tree-prior selection (\secref{yuleprior},\secref{bdpriors},\secref{fbd},\secref{bdsky},
        // \secref{bdsir}, MASCO): the exclusiveGroup:'tree-prior' terms are single-owner — the
        // registry (ts/timetree/tree-prior-registry.ts) enforces one-active + the "implies
        // --time-tree" line (the panmictic coalescent is the default, NOT in the group).  MASCO
        // adds its own extra restrictions (single-chain, no --trait-ctmc).
        const { selectTreePrior } = await import('../timetree/tree-prior-registry');
        const activeTreePrior = selectTreePrior(opts);
        // (task #69 Inc 2) --trait-ctmc + the structured priors (BDMM/MASCO/SEIR-PhyDyn) now run on the
        // PARALLEL rung path too: their per-leaf annotations are transported name-keyed across the worker
        // boundary (leafAnnotationsByName) + re-attached worker-side.  The former --trait-ctmc/--masco
        // parallel refusals are removed.
        if (opts.masco) {
            // MASCO (the structured-coalescent genealogy prior) COMPOSES with the Lemey trait-CTMC (a
            // separate trait-LIKELIHOOD factor): they own different factors and the runner seeds the
            // trait plugin's own slots even alongside MASCO's Mode-2 tree-state.  The ONE requirement is
            // that they read DISTINCT leaf-annotation kinds — MASCO owns 'phylogeography.deme', so the
            // trait-CTMC must use a different --trait-kind (else the deme TSV and the trait TSV collide
            // under one annotation key: mergeLeafAnnotations would silently overwrite per leaf).
            if (opts.traitCtmc && (opts.traitKind ?? 'phylogeography.deme') === 'phylogeography.deme') {
                process.stderr.write("Error: --masco and --trait-ctmc both default to the 'phylogeography.deme' leaf annotation. MASCO owns that (the deme structuring the genealogy); give the trait CTMC a DISTINCT annotation with --trait-kind <key> (e.g. --trait-kind trait.host) so the two read separate per-leaf data.\n");
                process.exit(1);
            }
        }
        if (activeTreePrior) {
            if (opts.families) { process.stderr.write(`Error: ${activeTreePrior.cliFlag} is not compatible with --families (time-tree × multi-family is a later increment).\n`); process.exit(1); }
            if (!opts.timeTree) {
                opts.timeTree = true;
                if (!opts.quiet) process.stderr.write(activeTreePrior.impliesTimeTreeMessage + '\n');
            }
        }
        if (opts.strictClock && !opts.timeTree) {
            opts.timeTree = true;
            if (!opts.quiet) process.stderr.write('--strict-clock implies --time-tree.\n');
        }
        if (opts.strictClock && (parseFloat(opts.weightTimevalidSlide) > 0 || parseFloat(opts.weightTimevalidSlideMtm) > 0)) {
            // The time-valid subtree-slide RESAMPLES the reattached branches' clock rates from the
            // per-branch (UCLN) marginal, which breaks the strict clock's single-shared-rate invariant
            // (and the runner refuses it without a uclnClockTerm).  A strict clock is fixed-topology in
            // Mode-2 v1: the shared rate + node ages are sampled by the up-down + node-time moves.
            process.stderr.write('Error: --strict-clock does not support the time-valid subtree-slide topology moves (--weight-timevalid-slide / --weight-timevalid-slide-mtm): they resample per-branch clock rates, which a single shared rate forbids. Drop those weights (a strict clock is fixed-topology here), or use the per-branch relaxed clock (omit --strict-clock).\n');
            process.exit(1);
        }
        // FBD sampled-ancestor toggle (--weight-fbd-sa): REFUSED upfront (issue #54 item 5).  The
        // degree-2 likelihood works (fbd-sa-likelihood.test), but the toggle itself is exact only on
        // its library DB fixtures (clock rates fixed at 1, no clock prior, single-column alignment).
        // A dated-tree CLI run always has a clock prior + multi-residue alignments, where the toggle
        // adds/removes a clock-rate dimension without a proposal density and is not an alignment
        // involution — and the runner's dated-tree compatibility check rejects it at the first move.
        // See fbdSampledAncestorUnsupportedReason (ts/timetree/tree-prior-registry.ts).
        {
            const { fbdSampledAncestorUnsupportedReason } = await import('../timetree/tree-prior-registry');
            const saReason = fbdSampledAncestorUnsupportedReason(opts);
            if (saReason) { process.stderr.write(saReason); process.exit(1); }
        }
        // Likelihood-factor single-ownership (substitution-felsenstein / indel-pairhmm): at most
        // one owner of each factor may be active.  The registry (ts/factor-registry.ts) drives
        // this centrally, replacing the ~8 scattered per-plugin "mutually exclusive with X / Y / Z"
        // lists — so a new substitution plugin is a registry entry, not an edit to every sibling.
        const { checkFactorExclusivity } = await import('../factor-registry');
        checkFactorExclusivity(opts);
        // Cross-category exclusions DECLARED via `conflictsWith` on the descriptors (the SINGLE source
        // the EvolBrew builder's validateSelection + the UI also read) — e.g. --sample-cmixture vs
        // --gamma / --invariable (which carry no exclusive group, so checkFactorExclusivity can't see
        // them; gtr+cmixture IS caught above, both owning the substitution factor).  Derives the rule
        // from the c-mixture descriptor's conflictsWith — no hard-coded list here or in the UI.
        const { allPlugins } = await import('../plugin-registry-index');
        const { findDeclaredOptsConflict } = await import('../plugin-registry');
        const declaredConflict = findDeclaredOptsConflict(opts, allPlugins());
        if (declaredConflict) {
            const [a, b] = declaredConflict;
            process.stderr.write(`Error: ${a.cliFlag ?? a.flagKey} and ${b.cliFlag ?? b.flagKey} are mutually exclusive (distinct substitution sub-models); choose one.\n`);
            process.exit(1);
        }
        // F3.3 node-age calibration + monophyly constraint (\secref{nodecalibration}); both are
        // Mode-2 (a calibration scores node ages; monophyly is DB-validated via the Mode-2
        // reattach support restriction).
        if ((opts.calibrate || opts.constraint) && !opts.timeTree) {
            opts.timeTree = true;
            if (!opts.quiet) process.stderr.write('--calibrate / --constraint imply --time-tree.\n');
        }
        const inputPath = cfg.input;
        const modelPath = cfg.model;
        // S2.3a host seam: all INPUT-DATA reads on the run path go through this resolver
        // (Node default = read off disk; a web host injects a `mapFileResolver` over its
        // upload map).  OUTPUT writes + host-local infra (package.json) stay on `fs`.
        const fileResolver: FileResolver = fsFileResolver;
        const outputPath = cfg.output;
        const tracePath = cfg.trace;
        const samplesPath = cfg.samples;
        // EvolBrew 0D (neural-proposal groundwork): --nn-log-trajectories writes each
        // regraft move's forward attachment-selection trajectory to versioned JSONL (the
        // logger fills it from already-computed logits — a pure sink, chain unchanged).
        const nnLogPath = cfg.nnLogTrajectories;
        const maxSeconds = cfg.maxSeconds;
        const manifestPath = cfg.manifest;
        const iterations = cfg.iterations;
        const seed = cfg.seed;
        const thinning = cfg.thinning;
        const burnIn = cfg.burnIn;
        const quiet = cfg.quiet;
        // Hands-free ("autopilot") mode.  --target-ess implies --auto; --auto
        // implies --auto-burn-in + the live/final mixing report.
        const targetESS = cfg.targetEss;
        const autoMode = cfg.auto || targetESS !== undefined;
        const essMetric = cfg.essMetric;
        const diagnosticInterval = Math.max(8, cfg.diagnosticInterval || 50);
        // Hands-free DEFAULT stop = multi-chain ASDSF (topology convergence).
        // Single-chain ESS stop is opt-in via --target-ess; --replica is its own
        // path.  A single chain cannot certify topology convergence, so ASDSF is
        // the default for bare --auto.
        const useAsdsf = autoMode && !cfg.replica && targetESS === undefined;
        const numChains = Math.max(2, cfg.chains || 2);
        const asdsfThreshold = cfg.asdsf;
        const verbose = cfg.verbose || autoMode;
        // The ASDSF path applies per-chain burn-in internally before pooling, so
        // skip the downstream Geweke auto-burn-in (it would re-cut a pooled,
        // multi-chain trace nonsensically).
        const autoBurn = (cfg.autoBurnIn || autoMode) && !useAsdsf;
        const strictInput = cfg.strictInput;

        // EvolBrew 0D: --nn-log-trajectories is single-chain only — the replica /
        // multi-family / multi-chain-ASDSF paths build their own configs (or interleave
        // rungs/chains), so a shared `onProposal` sink would either be ignored (silent
        // no-output) or mix trajectories across chains.  Refuse loudly; --target-ess is a
        // single-chain hands-free stop and stays compatible.
        if (nnLogPath && (cfg.replica || (opts.families && opts.families.length > 0) || useAsdsf)) {
            process.stderr.write(
                'Error: --nn-log-trajectories is single-chain only — not compatible with ' +
                '--replica, --families, or the multi-chain --auto/ASDSF stop. Use --target-ess ' +
                'for a single-chain hands-free stop.\n');
            process.exit(1);
        }
        // A trajectory file under the uniform attachment policy would stay empty (only the
        // likelihood-weighted policy records a per-candidate selection); warn rather than
        // silently produce a zero-row file.
        if (nnLogPath && cfg.reattachAttach === 'uniform') {
            process.stderr.write(
                'Warning: --nn-log-trajectories with --reattach-attach uniform records NO rows ' +
                '(only the likelihood-weighted attachment policy has per-candidate selection logits to log).\n');
        }

        const expansionProb = cfg.expansionProb;
        const bandWidth = cfg.bandWidth;
        const scaleBound = cfg.scaleBound;
        const forwardMemoryBudget = cfg.forwardMemoryBudget;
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

        // Validate
        if (!fs.existsSync(inputPath)) {
            process.stderr.write(`Error: Input file not found: ${inputPath}\n`);
            process.exit(1);
        }
        if (modelPath && !fs.existsSync(modelPath)) {
            process.stderr.write(`Error: Model file not found: ${modelPath}\n`);
            process.exit(1);
        }
        if (thinning <= 0) {
            process.stderr.write(`Error: --thinning must be positive\n`);
            process.exit(1);
        }

        // #45 — refuse input/output and output/output path collisions BEFORE any sink (the manifest
        // below is the first) is opened: an output aliasing an input would destroy it, and two
        // outputs sharing a file would silently lose one of the requested artifacts.
        const pathArgs = mcmcPathArgs(opts);
        refusePathCollision(pathArgs.inputs, pathArgs.outputs);

        // F1.3 run manifest.  Written BEFORE the chain starts so an
        // interrupted run still leaves a re-runnable record.
        if (manifestPath) {
            const inputAbsPath = path.resolve(process.cwd(), inputPath);
            const modelAbsPath = modelPath ? path.resolve(process.cwd(), modelPath) : null;
            const outputAbsPath = outputPath ? path.resolve(process.cwd(), outputPath) : null;
            const traceAbsPath = tracePath ? path.resolve(process.cwd(), tracePath) : null;
            // F1.6 — resolve per-leaf annotation sidecars to absolute paths so `launch` finds them.
            const leafAnnotationAbsPaths: { feature: string; path: string }[] = [];
            const laManifestArg = (opts as Record<string, unknown>).leafAnnotations;
            const laManifestList: string[] = Array.isArray(laManifestArg)
                ? (laManifestArg as string[]) : (laManifestArg ? [String(laManifestArg)] : []);
            for (const entry of laManifestList) {
                const eq = String(entry).indexOf('=');
                if (eq < 0) continue;
                leafAnnotationAbsPaths.push({
                    feature: String(entry).slice(0, eq).trim(),
                    path: path.resolve(process.cwd(), String(entry).slice(eq + 1).trim()),
                });
            }
            if ((opts as Record<string, unknown>).dates) {
                leafAnnotationAbsPaths.push({ feature: 'sampling.date', path: path.resolve(process.cwd(), String((opts as Record<string, unknown>).dates)) });
            }
            writeManifest(
                path.resolve(process.cwd(), manifestPath),
                // Like the primary inputs, calibrated weights must resolve from the original cwd.
                // Copy only for serialization: the live options also define checkpoint identity.
                { ...opts, ...(opts.weights ? { weights: path.resolve(process.cwd(), String(opts.weights)) } : {}) },
                { inputAbsPath, modelAbsPath, ...(leafAnnotationAbsPaths.length > 0 ? { leafAnnotationAbsPaths } : {}) },
                { outputAbsPath, traceAbsPath },
            );
            if (!quiet) process.stderr.write(`Wrote run manifest to ${manifestPath}\n`);
        }

        // S2.3b — model loading + input parse (Stockholm-with-tree OR BioNJ warm-start) +
        // Mode-1 degree-2 root suppression + validation is now the browser-safe,
        // FileResolver-threaded buildRunFromConfig (ts/evolbrew/build-run.ts).  The CLI kept
        // the fs-existence pre-checks (above) + manifest writing; the OPTIONAL per-leaf
        // annotation / deme feature glue (below) runs on the returned initialHistory.
        // opts is passed AS-IS — the --time-tree implications were already applied above.
        // B6 (Ian 2026-10-17): surface an ingest throw (e.g. the multifurcating-tree reject from
        // parseTreeAndMSA) CLEANLY — a one-line `Error: <msg>` + exit 1 — instead of letting it escape
        // as an uncaught Node.js stack trace.  Matches the native binary's clean `evolmoves: <msg>` +
        // exit 1 reject.  (`families` already has its own try/catch→refuse; this covers mcmc + launch,
        // both of which route through executeMcmcRun.)
        let built: Awaited<ReturnType<typeof buildRunFromConfig>>;
        try {
            built = await buildRunFromConfig(opts, fileResolver, {
                log: (m) => process.stderr.write(m),
                fail: (): never => process.exit(1),
            });
        } catch (e) {
            process.stderr.write(`Error: ${e instanceof Error ? e.message : String(e)}\n`);
            process.exit(1);
        }
        let initialHistory = built.initialHistory;
        const { params, alphabet, ext, decodeChar, stkContent, finalTarget, fixedLeafRows } = built;
        // #45 — the per-plugin `<output>.<name>.<ext>` trace-report sidecars are known once the model
        // is loaded; check them too, before the run opens its trace/sample sinks.  (Best-effort here —
        // a builder needing run-time context is re-checked just before the sidecars are written.)
        if (opts.output) {
            let sidecars: PathArg[] = [];
            try { sidecars = await reportSidecarPathArgs(opts, params, String(opts.output)); } catch { /* re-checked before writing */ }
            refusePathCollision(pathArgs.inputs, [...pathArgs.outputs, ...sidecars]);
        }
        // Fixed-alignment profile (--electric-monk): write each leaf's ORIGINAL input row back out
        // (its gaps are wildcard observations internally and would otherwise print as residues).
        const writeStockholm = (stk: string): string =>
            fixedLeafRows ? restoreFixedLeafRows(stk, fixedLeafRows) : stk;
        // Issue #46: the `#=GF` fields of one --samples record — logL, the draw's sampled model
        // parameters (`param.<slot>`, ts/postproc/sample-params.ts) and the unsimulable-plugin marker.
        // Shared by the final writer and the auto-burn-in checkpoint's persisted sample text (#39), so
        // a resumed samples file is byte-identical to a straight run's.
        const { factorPluginRegistry } = await import('../factor-registry');
        const unsimulable = factorPluginRegistry
            .filter(p => (opts as Record<string, unknown>)[p.flagKey] && !SIMULABLE_FACTOR_PLUGINS.has(p.name))
            .map(p => p.cliFlag);
        const sampleRecordGF = (ll: number | undefined, extra: Map<string, StateSlot> | undefined, paramsSampled: boolean): Array<[string, string]> => {
            const gf: Array<[string, string]> = ll !== undefined ? [['logL', ll.toString()]] : [];
            if (extra) gf.push(...sampleParamGFFields(extra));
            else if (paramsSampled) gf.push([PARAM_UNRECORDED_TAG, '1']);
            if (unsimulable.length > 0) gf.push([PARAM_UNSIMULABLE_TAG, unsimulable.join(',')]);
            return gf;
        };

        // F1.6 — per-leaf annotation input data (static; consumed by downstream plugins such as the
        // phylogeography trait CTMC / MASCO, NOT part of the sequence likelihood).  Loaded HERE onto
        // the FINAL (degree-2-suppressed) history so leaf node ids match `nodeName.nameToNode`; the
        // History ops then carry it through every move.  Two sources, merged in ascending precedence
        // (highest-precedence source LAST, per mergeLeafAnnotations): (1) `#=GS <name> <feature>
        // <value>` lines embedded in the input Stockholm file; (2) the `--leaf-annotations` /
        // `--dates` sidecar TSVs, which WIN on conflict.  No annotations supplied ⇒ leafAnnotations
        // stays undefined and the chain is byte-identical.
        {
            const nameToNode = initialHistory.nodeName!.nameToNode;
            // Compute leaves once (degree ≤1 in the unrooted tree).
            const deg = new Map<number, number>();
            for (const bk of initialHistory.tree) { const [u, v] = parseBranch(bk); deg.set(u, (deg.get(u) ?? 0) + 1); deg.set(v, (deg.get(v) ?? 0) + 1); }
            const leafNodes = new Set(Array.from(GetTreeNodes(initialHistory.tree)).filter((n) => (deg.get(n) ?? 0) <= 1));

            // Register the ad-hoc sidecar kinds FIRST, so the single coercion pass below sees
            // the right valueType for every feature regardless of the order sources were read
            // (an embedded `#=GS a sampling.date 2003.5` must coerce to a number once `--dates`
            // has declared `sampling.date` numeric — see coerceRegisteredAnnotations).
            const sidecarSpecs: Array<{ feature: string; file: string; numeric: boolean }> = [];
            const laArg = opts.leafAnnotations;
            const laList: string[] = Array.isArray(laArg) ? laArg : (laArg ? [String(laArg)] : []);
            for (const entry of laList) {
                const eq = String(entry).indexOf('=');
                if (eq < 0) { process.stderr.write(`Error: --leaf-annotations entry '${entry}' must be feature=file\n`); process.exit(1); }
                sidecarSpecs.push({ feature: String(entry).slice(0, eq).trim(), file: String(entry).slice(eq + 1).trim(), numeric: false });
            }
            if (opts.dates) sidecarSpecs.push({ feature: 'sampling.date', file: String(opts.dates), numeric: true });
            for (const { feature, numeric } of sidecarSpecs) {
                if (!(feature in LEAF_ANNOTATION_SPECS)) {
                    registerLeafAnnotationKind(feature, { valueType: numeric ? 'number' : 'string', doc: `per-leaf annotation (${feature})`, requiredPerLeaf: false });
                }
            }

            // (1) Embedded Stockholm #=GS annotations (lowest precedence).  Captured as RAW
            // strings (leaf-only); numeric/boolean features are coerced in the single pass below.
            let merged: Map<string, Map<number, unknown>> | undefined = initialHistory.leafAnnotations;
            const embedded = leafAnnotationsFromStockholmGS(stkContent, nameToNode, leafNodes);
            let nEmbedded = 0;
            for (const [feature, byLeaf] of embedded) {
                merged = mergeLeafAnnotations(merged, feature, byLeaf, quiet ? undefined : (m) => process.stderr.write(m + '\n'));
                nEmbedded += byLeaf.size;
            }

            // (1b) Newick `[&kind=…]` leaf-node metadata on the #=GF NH tree (same lowest tier as
            // #=GS).  parseStockholm strips the brackets so the topology parses with clean names;
            // here we re-parse the tree WITH metadata and thread the LEAF `[&…]` comments through.
            // The newick-meta parser numbers nodes independently, so we remap by NAME onto the
            // (degree-2-suppressed) history's node ids.  Only present when the #=GF NH line carries
            // a `[&…]` comment; otherwise skipped (byte-identical no-annotation path).
            let nNewickMeta = 0;
            const nhLine = stkContent.split(/\r?\n/).find((l) => /^#=GF\s+NH/.test(l));
            if (nhLine !== undefined && nhLine.includes('[&')) {
                const nhNewick = nhLine.replace(/^#=GF\s+NH\s+/, '').replace(/;?$/, ';');
                const parsedMeta = parseNewickWithMetadata(nhNewick);
                // Leaves in the newick-meta parser's OWN numbering.
                const metaDeg = new Map<number, number>();
                for (const bk of parsedMeta.tree) { const [u, v] = parseBranch(bk); metaDeg.set(u, (metaDeg.get(u) ?? 0) + 1); metaDeg.set(v, (metaDeg.get(v) ?? 0) + 1); }
                const metaLeaves = new Set(parsedMeta.nodeNames.map((_, i) => i).filter((i) => (metaDeg.get(i) ?? 0) <= 1));
                const byMetaFeature = leafAnnotationsFromNewickMetadata(parsedMeta.nodeMetadata, metaLeaves);
                for (const [feature, byMetaNode] of byMetaFeature) {
                    // Remap newick-meta node ids → history node ids by NAME (leaf-only).
                    const byHistoryNode = new Map<number, unknown>();
                    for (const [metaNode, value] of byMetaNode) {
                        const name = parsedMeta.nodeNames[metaNode];
                        const histNode = nameToNode.get(name);
                        if (histNode === undefined || !leafNodes.has(histNode)) continue;
                        byHistoryNode.set(histNode, value);
                    }
                    if (byHistoryNode.size === 0) continue;
                    merged = mergeLeafAnnotations(merged, feature, byHistoryNode, quiet ? undefined : (m) => process.stderr.write(m + '\n'));
                    nNewickMeta += byHistoryNode.size;
                }
            }

            // (2) Sidecar TSVs from --leaf-annotations <feature=file...> and --dates <file> (win on conflict).
            let nSidecar = 0;
            for (const { feature, file } of sidecarSpecs) {
                const byLeaf = loadLeafAnnotationsTSV(file, feature, nameToNode, fileResolver);
                merged = mergeLeafAnnotations(merged, feature, byLeaf, quiet ? undefined : (m) => process.stderr.write(m + '\n'));
                nSidecar += byLeaf.size;
            }

            if (merged !== undefined && merged.size > 0) {
                // Single coercion pass AFTER all sources merged + all kinds registered: raw #=GS
                // strings for registered numeric/boolean features become the declared type
                // (order-independent), so validation below never sees a stale string mismatch.
                coerceRegisteredAnnotations(merged, initialHistory.nodeName!);
                initialHistory = { ...initialHistory, leafAnnotations: merged };
                // Validate only kinds registered in the registry (unregistered features stay raw,
                // never reaching the validator — it throws only on registered-but-malformed data).
                const registered = new Map<string, Map<number, unknown>>();
                for (const [feature, byLeaf] of merged) if (feature in LEAF_ANNOTATION_SPECS) registered.set(feature, byLeaf);
                if (registered.size > 0) validateLeafAnnotations({ ...initialHistory, leafAnnotations: registered }, leafNodes, initialHistory.nodeName!);
                if (!quiet && (nEmbedded > 0 || nSidecar > 0 || nNewickMeta > 0)) {
                    process.stderr.write(`Loaded per-leaf annotations: ${merged.size} feature(s) [${[...merged.keys()].join(', ')}] (#=GS: ${nEmbedded} value(s); Newick [&…]: ${nNewickMeta} value(s); sidecar: ${nSidecar} value(s)).\n`);
                }
            }
        }

        // F3.6(a) — Lemey trait CTMC: load per-leaf discrete traits BEFORE the term is built (the
        // sidecar TSV loader requires the annotation kind registered, and the term reads
        // `initialHistory.leafAnnotations` at chain start).  Attach to the FINAL (degree-2-suppressed)
        // history so leaf node ids match `nodeName.nameToNode`; the History ops then carry the
        // annotations through every move (F1.6 persistence).
        if (opts.traitCtmc) {
            const traitKind: string = opts.traitKind ?? 'phylogeography.deme';
            registerTraitAnnotationKinds();   // idempotent: the three standard phylogeography kinds
            if (!(traitKind in LEAF_ANNOTATION_SPECS)) {
                registerLeafAnnotationKind(traitKind, { valueType: 'string', doc: `discrete trait (${traitKind})`, requiredPerLeaf: false });
            }
            if (!opts.traitData) {
                process.stderr.write('Error: --trait-ctmc requires --trait-data <file> (leaf→state TSV)\n');
                process.exit(1);
            }
            const byLeaf = loadLeafAnnotationsTSV(opts.traitData, traitKind, initialHistory.nodeName!.nameToNode, fileResolver);
            initialHistory = { ...initialHistory, leafAnnotations: mergeLeafAnnotations(initialHistory.leafAnnotations, traitKind, byLeaf) };
            const deg = new Map<number, number>();
            for (const bk of initialHistory.tree) { const [u, v] = parseBranch(bk); deg.set(u, (deg.get(u) ?? 0) + 1); deg.set(v, (deg.get(v) ?? 0) + 1); }
            const leafNodes = new Set(Array.from(GetTreeNodes(initialHistory.tree)).filter((n) => (deg.get(n) ?? 0) <= 1));
            validateLeafAnnotations(initialHistory, leafNodes, initialHistory.nodeName!);
            if (!quiet) process.stderr.write(`Registered Lemey trait CTMC '${traitKind}' (${byLeaf.size} leaves annotated from ${opts.traitData}).\n`);
        }

        // F3.6(b) — MASCO: load per-leaf demes under the shared 'phylogeography.deme' kind (the
        // same annotation --trait-ctmc uses), and derive the deme ordering.  Declared at function
        // scope so the Mode-2 block below can read it when it builds the structured-coalescent term.
        let mascoDemes: string[] = [];
        if (opts.masco) {
            const kind = 'phylogeography.deme';
            registerTraitAnnotationKinds();
            if (!(kind in LEAF_ANNOTATION_SPECS)) {
                registerLeafAnnotationKind(kind, { valueType: 'string', doc: 'phylogeography deme', requiredPerLeaf: false });
            }
            // --masco is self-contained: it loads its own deme TSV into 'phylogeography.deme'.  When
            // --trait-ctmc composes it reads a DISTINCT --trait-kind annotation (the guard above), so
            // the two never collide under one annotation key.  (The runner seeds the trait plugin's own
            // slots even in Mode-2, mcmc-runner.ts:3570 — the earlier "resumeExtra doesn't init trait
            // slots" concern is stale.)
            if (!opts.mascoDemeData) {
                process.stderr.write("Error: --masco requires --masco-deme-data <file> (leaf→deme TSV)\n");
                process.exit(1);
            }
            const byLeaf = loadLeafAnnotationsTSV(opts.mascoDemeData, kind, initialHistory.nodeName!.nameToNode, fileResolver) as Map<number, string>;
            initialHistory = { ...initialHistory, leafAnnotations: mergeLeafAnnotations(initialHistory.leafAnnotations, kind, byLeaf) };
            const deg = new Map<number, number>();
            for (const bk of initialHistory.tree) { const [u, v] = parseBranch(bk); deg.set(u, (deg.get(u) ?? 0) + 1); deg.set(v, (deg.get(v) ?? 0) + 1); }
            const leafNodes = new Set(Array.from(GetTreeNodes(initialHistory.tree)).filter((n) => (deg.get(n) ?? 0) <= 1));
            validateLeafAnnotations(initialHistory, leafNodes, initialHistory.nodeName!);
            const observed = [...new Set<string>([...byLeaf.values()])].sort();
            mascoDemes = opts.mascoDemes ? String(opts.mascoDemes).split(',').map((s: string) => s.trim()).filter((s: string) => s.length > 0) : observed;
            for (const d of observed) if (!mascoDemes.includes(d)) { process.stderr.write(`Error: --masco-demes omits observed deme '${d}'\n`); process.exit(1); }
            if (mascoDemes.length < 1) { process.stderr.write('Error: --masco found no demes (empty deme data)\n'); process.exit(1); }
            if (!quiet) process.stderr.write(`MASCO structured coalescent: K=${mascoDemes.length} demes [${mascoDemes.join(',')}] (${byLeaf.size} leaves) from ${opts.mascoDemeData}.\n`);
        }

        let bdmmTypes: string[] = [];
        if (opts.bdmm) {
            // BDMM multi-type birth-death: per-leaf TYPE from the same 'phylogeography.deme'
            // annotation as MASCO (a leaf→type TSV via --bdmm-deme-data).  Mirrors the MASCO block.
            const kind = 'phylogeography.deme';
            registerTraitAnnotationKinds();
            if (!(kind in LEAF_ANNOTATION_SPECS)) {
                registerLeafAnnotationKind(kind, { valueType: 'string', doc: 'phylogeography deme', requiredPerLeaf: false });
            }
            if (!opts.bdmmDemeData) {
                process.stderr.write("Error: --bdmm requires --bdmm-deme-data <file> (leaf→type TSV)\n");
                process.exit(1);
            }
            const byLeaf = loadLeafAnnotationsTSV(opts.bdmmDemeData, kind, initialHistory.nodeName!.nameToNode, fileResolver) as Map<number, string>;
            initialHistory = { ...initialHistory, leafAnnotations: mergeLeafAnnotations(initialHistory.leafAnnotations, kind, byLeaf) };
            const deg = new Map<number, number>();
            for (const bk of initialHistory.tree) { const [u, v] = parseBranch(bk); deg.set(u, (deg.get(u) ?? 0) + 1); deg.set(v, (deg.get(v) ?? 0) + 1); }
            const leafNodes = new Set(Array.from(GetTreeNodes(initialHistory.tree)).filter((n) => (deg.get(n) ?? 0) <= 1));
            validateLeafAnnotations(initialHistory, leafNodes, initialHistory.nodeName!);
            const observed = [...new Set<string>([...byLeaf.values()])].sort();
            bdmmTypes = opts.bdmmTypes ? String(opts.bdmmTypes).split(',').map((s: string) => s.trim()).filter((s: string) => s.length > 0) : observed;
            for (const d of observed) if (!bdmmTypes.includes(d)) { process.stderr.write(`Error: --bdmm-types omits observed type '${d}'\n`); process.exit(1); }
            if (bdmmTypes.length < 1) { process.stderr.write('Error: --bdmm found no types (empty type data)\n'); process.exit(1); }
            if (!quiet) process.stderr.write(`BDMM multi-type birth-death: K=${bdmmTypes.length} types [${bdmmTypes.join(',')}] (${byLeaf.size} leaves) from ${opts.bdmmDemeData}.\n`);
        }

        // --seir-phydyn (structured SIR coalescent): per-leaf DEME from the same
        // 'phylogeography.deme' annotation as MASCO/BDMM (a leaf→deme TSV via
        // --seir-phydyn-deme-data).  Mirrors the MASCO block.
        let seirPhydynDemes: string[] = [];
        if (opts.seirPhydyn) {
            const kind = 'phylogeography.deme';
            registerTraitAnnotationKinds();
            if (!(kind in LEAF_ANNOTATION_SPECS)) {
                registerLeafAnnotationKind(kind, { valueType: 'string', doc: 'phylogeography deme', requiredPerLeaf: false });
            }
            if (!opts.seirPhydynDemeData) {
                process.stderr.write("Error: --seir-phydyn requires --seir-phydyn-deme-data <file> (leaf→deme TSV)\n");
                process.exit(1);
            }
            const byLeaf = loadLeafAnnotationsTSV(opts.seirPhydynDemeData, kind, initialHistory.nodeName!.nameToNode, fileResolver) as Map<number, string>;
            initialHistory = { ...initialHistory, leafAnnotations: mergeLeafAnnotations(initialHistory.leafAnnotations, kind, byLeaf) };
            const deg = new Map<number, number>();
            for (const bk of initialHistory.tree) { const [u, v] = parseBranch(bk); deg.set(u, (deg.get(u) ?? 0) + 1); deg.set(v, (deg.get(v) ?? 0) + 1); }
            const leafNodes = new Set(Array.from(GetTreeNodes(initialHistory.tree)).filter((n) => (deg.get(n) ?? 0) <= 1));
            validateLeafAnnotations(initialHistory, leafNodes, initialHistory.nodeName!);
            const observed = [...new Set<string>([...byLeaf.values()])].sort();
            seirPhydynDemes = opts.seirPhydynDemes ? String(opts.seirPhydynDemes).split(',').map((s: string) => s.trim()).filter((s: string) => s.length > 0) : observed;
            for (const d of observed) if (!seirPhydynDemes.includes(d)) { process.stderr.write(`Error: --seir-phydyn-demes omits observed deme '${d}'\n`); process.exit(1); }
            if (seirPhydynDemes.length < 1) { process.stderr.write('Error: --seir-phydyn found no demes (empty deme data)\n'); process.exit(1); }
            if (!quiet) process.stderr.write(`Structured PhyDyn (multi-deme SIR coalescent): K=${seirPhydynDemes.length} demes [${seirPhydynDemes.join(',')}] (${byLeaf.size} leaves) from ${opts.seirPhydynDemeData}.\n`);
        }

        // Input summary (model-independent).  The initial log-likelihood + the
        // "Running …" line are printed AFTER the sampling terms are assembled (#164),
        // so the reported LL is for the FOLDED model the chain actually runs (base
        // params + the terms' initial sampled state), not the raw base model.
        if (!quiet) {
            const nNodes = GetTreeNodes(initialHistory.tree).size;
            const nBranches = initialHistory.tree.size;
            process.stderr.write(`Input: ${nNodes} nodes, ${nBranches} branches\n`);
        }

        // EvolBrew 0D: open the trajectory logger (single-chain only — guarded above).
        // A pure JSONL sink filled from the reattach move's already-computed logits; the
        // config wires its `onProposal` + `logTrajectory` below and closes it at teardown.
        const nnTrajLogger: TrajectoryLogger | undefined =
            nnLogPath ? makeTrajectoryLogger(nnLogPath) : undefined;

        // — EvolBrew Phase 2b-i: the single-chain run core now lives in ts/run-analysis.ts
        //   (pure + fs-free — a Web Worker can call runSingleChainAnalysis directly). The CLI
        //   keeps its file reads and threads the fs-resolved inputs + host sinks in.
        const mixfragContent = typeof opts.mixfrag === 'string' ? fileResolver(opts.mixfrag) : undefined;
        const sampleMixfragContent = typeof opts.sampleMixfrag === 'string' ? fileResolver(opts.sampleMixfrag) : undefined;

        // F4.6 checkpoint/resume.  The full resumable state (history + sampled params + move
        // adaptation + exact RNG position) rides the existing MCMCSnapshot serialization
        // (serializeExtra / mtStateToHex / cigartree).  v1 is single-chain, free-branch-length
        // (no --time-tree), non-adaptive-weights — the regimes where the trajectory is
        // iteration-index-independent, so a --resume continuation is bit-identical to one
        // uninterrupted run.  Refuse the incompatible modes with a clear message.
        let checkpointManifestHash: string | undefined;
        let checkpointResumeState: AnalysisResolvedInputs['resumeState'];
        // #39 — trace/sample continuity across --resume.  `prevRecords` = the pre-checkpoint
        // thinned records (from the checkpoint's host-stamped `traceRecords`, or — legacy
        // checkpoints — the existing trace file); null ⇒ the prefix is unknown.
        let resumeStartIter: number | undefined;
        let prevRecords: CheckpointTraceRecord[] | null = null;
        if (opts.checkpoint || opts.resume) {
            const refuse = (why: string): never => { process.stderr.write(`Error: ${why}\n`); process.exit(1); };
            if (opts.replica) refuse('--checkpoint / --resume is single-chain only (not --replica).');
            if (opts.families && (opts.families as string[]).length > 0) refuse('--checkpoint / --resume is single-chain only (not --families).');
            if (opts.auto || opts.targetEss !== undefined) refuse('--checkpoint / --resume is not compatible with --auto / --target-ess (their early-stop makes the run length non-deterministic).');
            if (opts.adaptWeights) refuse('--checkpoint / --resume is not compatible with --adapt-weights (move-weight adaptation is iteration-index-dependent, so a resumed run would not be bit-identical). This is a named deferred extension.');
            if (opts.timeTree) refuse('--checkpoint / --resume does not yet support --time-tree / dated tree priors (Mode-2 state carry is a named deferred extension); free-branch-length runs are supported.');
            // Run-identity fingerprint: a hash over the model + data + run options, EXCLUDING the
            // per-invocation controls (checkpoint/resume paths, the iteration count, output sinks).
            // --resume refuses a checkpoint whose fingerprint differs (a changed model/data/seed).
            const DENY = new Set([
                'checkpoint', 'resume', 'snapshotInterval', 'iterations', 'maxSeconds',
                'output', 'trace', 'samples', 'manifest', 'diagnosticsJson', 'nnLogTrajectories',
                'quiet', 'familyWorkers', 'rungConcurrency', 'targetEss', 'auto', 'version',
            ]);
            const fpObj: Record<string, unknown> = {};
            for (const k of Object.keys(opts as Record<string, unknown>)) {
                if (!DENY.has(k)) fpObj[k] = (opts as Record<string, unknown>)[k];
            }
            checkpointManifestHash = manifestDigest(fpObj);
        }
        if (opts.resume) {
            const resumePath = String(opts.resume);
            if (!fs.existsSync(resumePath)) { process.stderr.write(`Error: --resume checkpoint not found: ${resumePath}\n`); process.exit(1); }
            let snap: MCMCSnapshot;
            try {
                snap = JSON.parse(fs.readFileSync(resumePath, 'utf-8')) as MCMCSnapshot;
            } catch (e) {
                process.stderr.write(`Error: --resume checkpoint at ${resumePath} is corrupt (invalid JSON): ${(e as Error).message}\n`);
                process.exit(1);
            }
            if (typeof snap!.iter !== 'number' || snap!.history === undefined) {
                process.stderr.write(`Error: --resume checkpoint at ${resumePath} is not a valid MCMC checkpoint (missing iter/history).\n`);
                process.exit(1);
            }
            if (checkpointManifestHash !== undefined && snap!.manifestHash !== undefined
                && checkpointManifestHash !== snap!.manifestHash) {
                process.stderr.write(
                    `Error: --resume checkpoint at ${resumePath} was written for a DIFFERENT run ` +
                    `(model/data/options changed). Resume with the same options that produced it.\n`);
                process.exit(1);
            }
            // #39 — burn-in is judged on the ABSOLUTE iteration index, so the resumed run discards
            // exactly the burn-in iterations still remaining (none if burn-in already finished).
            // That only makes sense under the SAME burn-in/thinning the checkpoint was taken with
            // (the fingerprint already covers them; this also guards fingerprint-less checkpoints).
            if (snap!.burnIn !== undefined && snap!.burnIn !== burnIn) {
                process.stderr.write(`Error: --resume checkpoint at ${resumePath} was taken with --burn-in ${snap!.burnIn}; resume with the same --burn-in (got ${burnIn}).\n`);
                process.exit(1);
            }
            if (snap!.thinning !== undefined && snap!.thinning !== thinning) {
                process.stderr.write(`Error: --resume checkpoint at ${resumePath} was taken with --thinning ${snap!.thinning}; resume with the same --thinning (got ${thinning}).\n`);
                process.exit(1);
            }
            const snapStartIter = snap!.failedIter ? snap!.iter : snap!.iter + 1;
            resumeStartIter = snapStartIter;
            if (snap!.traceRecords !== undefined) {
                // Drop any record past the checkpoint (the resumed run regenerates those).
                prevRecords = snap!.traceRecords.filter((r) => r.iter <= snapStartIter);
            } else if (autoBurn) {
                process.stderr.write(
                    `Error: --resume checkpoint at ${resumePath} predates trace-record persistence, so the ` +
                    `--auto-burn-in cut cannot be computed over the whole (pre- + post-checkpoint) trace. ` +
                    `Re-run from the start, or resume without --auto-burn-in.\n`);
                process.exit(1);
            } else if (tracePath && fs.existsSync(tracePath)) {
                // Legacy checkpoint: recover the pre-checkpoint prefix from the trace file itself.
                prevRecords = readTraceRecordsFromFile(tracePath, snapStartIter);
            }
            const resumeAlph = snap!.alphabet ?? [...alphabet];
            const resumeHistory = applyHistoryKeyOrder(
                cigarTreeToHistory(snap!.history as Record<string, unknown>, resumeAlph as Alphabet), snap!.historyKeyOrder);
            checkpointResumeState = {
                history: resumeHistory,
                extra: snap!.extra !== undefined ? deserializeExtra(snap!.extra) : new Map(),
                rngState: snap!.rngState !== undefined ? mtStateFromHex(snap!.rngState) : undefined,
                rngCallCount: snap!.rngCallCount,
                moveState: snap!.moveState ?? {},
                adaptWindow: snap!.adaptWindow,
                logLikelihood: typeof snap!.currentLogLikelihood === 'number' ? snap!.currentLogLikelihood : undefined,
                startIter: snapStartIter,
            };
            if (!quiet) process.stderr.write(`Resuming from checkpoint ${resumePath} at iteration ${checkpointResumeState.startIter} (+${cfg.iterations} more)\n`);
        }

        // #39 — set up the trace file (synchronous fd; written live during the run via the
        // runner's onThinnedSample hook, see below).  On --resume the file is rebuilt as
        // header + the pre-checkpoint rows + (live) the continuation rows, so the observation
        // history is preserved with a single header and no duplicated (post-checkpoint) rows.
        let traceFd: number | null = null;
        if (tracePath) {
            traceFd = fs.openSync(tracePath, 'w');
            writeTraceHeader(traceFd);
            if (resumeStartIter !== undefined) {
                const withStats = (prevRecords ?? []).filter((r) => r.stats !== undefined);
                if (prevRecords !== null && withStats.length === prevRecords.length) {
                    for (const r of prevRecords) writeTraceRow(traceFd, r.iter, r.logL, r.stats![0], r.stats![1], r.stats![2], 0, 0, 0);
                } else if (!quiet) {
                    process.stderr.write(`Warning: no pre-checkpoint trace rows are available (no --trace before the checkpoint?); ${tracePath} holds only the resumed iterations.\n`);
                }
            }
        }
        // #39 — every recorded thinned sample (single-chain).  The checkpoint store wrapper
        // below stamps these into each snapshot (`traceRecords`) so a later --resume can rebuild
        // the whole trace, and the end-of-run auto-burn-in cut is computed over prev ++ new.
        const newRecords: CheckpointTraceRecord[] = [];
        const persistSampleText = !!(samplesPath && autoBurn && opts.checkpoint);
        let checkpointStore: CheckpointStore | undefined;
        if (opts.checkpoint) {
            const base = fsCheckpointStore(String(opts.checkpoint));
            // Unknown prefix (legacy resume with no trace file) ⇒ stamp nothing, so a later resume
            // falls back to the legacy path instead of trusting an incomplete record list.
            const prefixKnown = resumeStartIter === undefined || prevRecords !== null;
            checkpointStore = {
                save(snapshot: unknown): void {
                    const sn = snapshot as MCMCSnapshot;
                    if (prefixKnown) {
                        const lim = sn.failedIter ? sn.iter : sn.iter + 1;
                        sn.traceRecords = [...(prevRecords ?? []), ...newRecords.filter((r) => r.iter <= lim)];
                    }
                    base.save(sn);
                },
                load: () => base.load(),
            };
        }
        const resolved: AnalysisResolvedInputs = { finalTarget, mascoDemes, bdmmTypes, seirPhydynDemes, mixfragContent, sampleMixfragContent, manifestHash: checkpointManifestHash, resumeState: checkpointResumeState, checkpointStore };
        // Captured via onSetup so the post-run adapted-move-mix report can show initial → final %.
        let capturedMoveWeights: MCMCMoveWeights | undefined;
        const hooks: AnalysisHooks = {
            log: (m) => process.stderr.write(m),
            fail: (): never => process.exit(1),
            onSetup: (s) => { capturedMoveWeights = s.moveWeights; },
            onThinnedSample: !opts.replica
                ? (h: History, ll: number, _lp: number, it: number, extra: Map<string, StateSlot>) => {
                    const rec: CheckpointTraceRecord = { iter: it + 1, logL: ll };
                    if (tracePath) {
                        rec.stats = [treeHeight(h), totalTreeLength(h), totalAlignmentLength(h)];
                        if (traceFd !== null) writeTraceRow(traceFd, it + 1, ll, rec.stats[0], rec.stats[1], rec.stats[2], 0, 0, 0);
                    }
                    if (persistSampleText) rec.sto = writeStockholm(historyToStockholm(h, ext.alphabet, '-', '*', sampleRecordGF(ll, extra, false)));
                    newRecords.push(rec);
                }
                : undefined,
            onProposal: nnTrajLogger ? nnTrajLogger.onProposal : undefined,
            logTrajectory: nnTrajLogger ? true : undefined,
        };

        // F2.8 Inc 5b: multi-family mode.  Run the primary input PLUS the
        // --families Stockholm files as a COLLECTION sharing common substitution
        // + indel parameters, each sampling its OWN tree + alignment
        // (\secref{linkage}).  Returns its own per-family output; bypasses the
        // single-history dispatch + reporting below.
        if (opts.families && opts.families.length > 0) {
            const setup = await buildAnalysisConfig(initialHistory, params, alphabet, opts, resolved, hooks);
            initialHistory = setup.initialHistory;
            await runFamiliesMode(opts, setup.config, initialHistory, setup.priorTerms, params, ext, decodeChar, quiet, outputPath, fileResolver);
            releaseHost();
            process.exitCode = 0;
            return;
        }

        // Run.  `runMCMC` may dispatch SMIDE Forward to WGSL on
        // capable hosts (Node + Dawn, or browser) and falls back to
        // WASM otherwise.
        const startTime = Date.now();
        let result: Awaited<ReturnType<typeof runMCMC>>;
        if (opts.replica) {
            const setup = await buildAnalysisConfig(initialHistory, params, alphabet, opts, resolved, hooks);
            initialHistory = setup.initialHistory;
            const { moveWeights, priorTerms, priorTermSpecs } = setup;
            // Task #37 — Mode-2 (time-tree) under MC³: the warm-start tree-state (nodeTimes/
            // clockRates/root) `buildAnalysisConfig` derived once is threaded to EVERY rung via
            // `initialExtra` so the tree-prior terms resolve dated-time-tree mode from block 0
            // (each rung deep-clones it — no aliasing).  Undefined for free-branch-length runs
            // ⇒ the rungs draw their initial state via `sampleInitial` as before.  The parallel
            // path with Mode-2 was already refused upstream in buildAnalysisConfig.
            const mode2InitialExtra = setup.resumeExtra;
            // Replica exchange: geometric temperature ladder 1 = T_0 < … < T_{K-1} = hotTemp.
            // The cold (T=1) chain's thinned trace is the posterior sample.  Rungs run
            // concurrently (rungConcurrency=K) unless priorTerms (function-valued) are set,
            // which can't cross the worker boundary → fall back to serial.
            const K = Math.max(1, parseInt(opts.rungs, 10) || 4);
            const hot = parseFloat(opts.hotTemp) || 4;
            const ladder = Array.from({ length: K }, (_, k) => (K === 1 ? 1 : Util.pow(hot, k / (K - 1))));
            let swapInterval = Math.max(1, parseInt(opts.swapInterval, 10) || 10);
            // Each swap block is an independent thinned sub-run (the thinning counter
            // does NOT carry across blocks), so swapInterval < thinning records zero
            // samples.  Bump it to thinning to avoid the silent footgun.
            if (swapInterval < thinning) {
                if (!quiet) process.stderr.write(`Note: --swap-interval ${swapInterval} < --thinning ${thinning}; bumping swap interval to ${thinning} (blocks shorter than the thinning stride record no samples).\n`);
                swapInterval = thinning;
            }
            const adaptLadder = !!opts.adaptLadder;
            // F2.5b DP-7: the coupling tempering axis (\secref{tkfdp-tempering}).
            // `--ladder-coup` (explicit per-rung T_coup) wins; else geometric via
            // `--s-coup`.  Either ⇒ serial rungs (the worker pool can't evaluate the
            // TKF-DP coupling factor).  Default off (sCoup 0 ⇒ T_coup=1 everywhere).
            const sCoup = (() => { const v = parseFloat(opts.sCoup); return Number.isFinite(v) ? v : 0; })();
            const ladderCoup: number[] | undefined = (opts.ladderCoup && opts.ladderCoup.trim().length > 0)
                ? opts.ladderCoup.split(',').map((s: string) => parseFloat(s.trim()))
                : undefined;
            const coupAxisOn = ladderCoup !== undefined ? ladderCoup.some((t: number) => t !== 1) : sCoup !== 0;
            if (coupAxisOn && !opts.sampleTkfdp && !quiet) {
                process.stderr.write('Note: --s-coup / --ladder-coup has no effect without --sample-tkfdp (no coupling factor to temper).\n');
            }
            const rcReq = Math.max(1, parseInt(opts.rungConcurrency, 10) || 1);
            // adaptLadder + adaptMoveWeights both need serial rungs (the worker
            // pool bakes per-position temps + one fixed move-mix and relabels on
            // swap, so neither per-position adaptation can ride along).
            // Phase 1 (doc/archive/worker-term-serialization.md): priorTerms now run on
            // the CONCURRENT path IF every term carries a matching spec (the worker
            // rebuilds them).  finalTarget is still serial-only (Phase 3); adaptLadder
            // / adaptMoveWeights need serial (per-position state can't ride the pool).
            const specsComplete = priorTerms.length > 0 && priorTermSpecs.length === priorTerms.length;
            const rc = (adaptLadder || adaptMoveWeights) ? 1
                : finalTarget ? 1
                : coupAxisOn ? 1
                : (priorTerms.length > 0 && !specsComplete) ? 1
                : rcReq;
            if (!quiet) {
                const forcedSerialReason = adaptLadder ? 'adaptLadder'
                    : adaptMoveWeights ? 'adaptWeights'
                    : finalTarget ? 'finalTarget set'
                    : coupAxisOn ? 'coupling axis (--s-coup/--ladder-coup)'
                    : (priorTerms.length > 0 && !specsComplete) ? 'priorTerms without specs'
                    : '';
                process.stderr.write(
                    `Replica exchange: ${K} rungs, ladder [${ladder.map(t => t.toFixed(2)).join(', ')}], ` +
                    `swap every ${swapInterval} iters, rungConcurrency=${rc}` +
                    `${rc === 1 && rcReq > 1 && forcedSerialReason ? ` (forced serial — ${forcedSerialReason})` : ''}` +
                    `${adaptLadder ? ', adaptive spacing ON' : ''}` +
                    `${adaptMoveWeights ? ', adaptive weights ON (per rung, per swap-block)' : ''}` +
                    `${coupAxisOn ? `, coupling axis ON (T_coup ${ladderCoup ? `[${ladderCoup.join(', ')}]` : `2^(${sCoup}·c)`})` : ''}\n`);
                if (targetESS !== undefined) process.stderr.write(
                    `Replica ESS auto-stop: stop when the cold (T=1) chain reaches ESS(${essMetric})=${targetESS} ` +
                    `(checked after each swap block; still capped by -n / --max-seconds)\n`);
            }
            const replicaConfig: ReplicaMCMCAsyncConfig = {
                seed, numIterations: iterations, params, moveWeights,
                // Class×move product weights (sampler-intent-redesign §2): the cross-class effort levers
                // buildAnalysisConfig derived from --class-weight-*; undefined ⇒ byte-identical.
                classWeights: setup.config.classWeights,
                // Task #37 — Mode-2 warm-start pre-seed for every rung (undefined in Mode-1).
                initialExtra: mode2InitialExtra,
                subtreeExpansionProb: expansionProb, bandWidth, thinning, burnIn,
                // F2.10 minimal-envelope features — DEFAULT-ON (2026-07-10), toggled off by --no-... flags.
                realignOnlyWhenNecessary: cfg.realignOnlyWhenNecessary,
                minimalRealignEnvelope: cfg.minimalRealignEnvelope,
                // --local-envelope: windowed subtree realignment (off by default ⇒ both undefined).
                proposeEnvCoords, logEnvCoordsProposalProb,
                logScaleBound: scaleBound, forwardMemoryBudget, maxWallClockSeconds: maxSeconds,
                priorTerms: priorTerms.length > 0 ? priorTerms : undefined,
                priorTermSpecs: specsComplete ? priorTermSpecs : undefined,
                finalTarget,
                temperatures: ladder, swapInterval, rungConcurrency: rc, alphabet: ext.alphabet,
                // DP-7: the coupling tempering axis (\secref{tkfdp-tempering}).
                sCoup, ladderCoup,
                adaptLadder,
                indelTemperFraction: (() => { const f = parseFloat(opts.indelTemperFraction); return Number.isFinite(f) ? Math.max(0, Math.min(1, f)) : 1; })(),
                adaptMoveWeights, moveWeightAdaptGain,
                // #175 — hands-free cold-chain ESS auto-stop (no-op unless --target-ess set).
                targetESS,
                essMetric: targetESS !== undefined ? essMetric : undefined,
                essCheckIntervalSamples: targetESS !== undefined ? diagnosticInterval : undefined,
                onColdEss: targetESS !== undefined && !quiet ? (s) => {
                    const tgt = s.essMetric === 'alignment' ? s.essAlignment
                        : s.essMetric === 'topology' ? s.essTopology
                            : s.essMetric === 'mixed' ? Math.min(s.essAlignment, s.essTopology) : s.essLL;
                    process.stderr.write(
                        `  [replica] iter ${s.iter}  cold ESS(${s.essMetric})=` +
                        `${Number.isFinite(tgt) ? tgt.toFixed(0) : 'n/a'} ` +
                        `(${s.postBurnIn}/${s.samples} post-burn-in, R̂=${Number.isFinite(s.rHatLL) ? s.rHatLL.toFixed(3) : 'n/a'})` +
                        `  target ${targetESS}\n`);
                } : undefined,
            };
            const rr = await runReplicaMCMC(initialHistory, replicaConfig);
            const cold = rr.coldResult;
            // Surface the cold rung's adapted move-mix via the same result field
            // the single-chain path uses, so the report block below prints it.
            result = { ...cold, finalHistory: rr.finalHistories[0],
                finalMoveWeights: rr.finalMoveWeights,
                stoppedReason: rr.coldEssStopped ? 'targetESS'
                    : cold.wallClockHit ? 'wallClock' : 'maxIter' } as any;
            if (!quiet && rr.coldEssStopped) process.stderr.write(
                `Replica: stopped early — cold chain reached target ESS(${essMetric})=${targetESS} ` +
                `at iteration ${cold.logLikelihoodThinned.length * thinning}\n`);
            if (!quiet) {
                const sw = rr.swapStats.map(s => `${s.i}↔${s.i + 1}:${s.proposed ? (100 * s.accepted / s.proposed).toFixed(0) : '0'}%`).join('  ');
                process.stderr.write(`Swap acceptance (adjacent pairs): ${sw}\n`);
                if (adaptLadder) {
                    process.stderr.write(`Adapted ladder: [${rr.finalTemperatures.map(t => t.toFixed(3)).join(', ')}]\n`);
                    const rsw = rr.recentSwapRates.map((r, i) => `${i}↔${i + 1}:${(100 * r).toFixed(0)}%`).join('  ');
                    process.stderr.write(`Swap acceptance (converged window): ${rsw}\n`);
                }
            }
        } else if (useAsdsf) {
            const setup = await buildAnalysisConfig(initialHistory, params, alphabet, opts, resolved, hooks);
            initialHistory = setup.initialHistory;
            const config = setup.config;
            // DEFAULT hands-free stop: K independent chains, stop on ASDSF
            // (topology) convergence.  See ts/multichain-mcmc.ts.
            if (!quiet) {
                process.stderr.write(
                    `Hands-free stop: ASDSF (topology) across ${numChains} independent chains, ` +
                    `target < ${asdsfThreshold} (single-chain ESS auto-stop is opt-in via --target-ess)\n`);
            }
            const mc = await runMultiChainMCMC(initialHistory, {
                ...config,
                numChains,
                asdsfThreshold,
                asdsfCheckEverySamples: diagnosticInterval,
                onAsdsf: !quiet ? (info) => process.stderr.write(
                    `  [autopilot] iter ${info.iter}/chain  ASDSF=${Number.isFinite(info.asdsf) ? info.asdsf.toFixed(4) : 'n/a'}  ` +
                    `(${info.samplesPerChain.join('/')} post-burn-in samples/chain)  ` +
                    `${info.converged ? 'CONVERGED' : `target <${asdsfThreshold}`}\n`) : undefined,
            });
            result = mc.primary;
            if (!quiet) {
                process.stderr.write(
                    `Multi-chain ASDSF: ${mc.numChains} chains × ${mc.iterationsPerChain} iters, ` +
                    `final ASDSF=${Number.isFinite(mc.asdsf) ? mc.asdsf.toFixed(4) : 'n/a'} ` +
                    `(threshold ${asdsfThreshold}) — ${mc.converged ? 'CONVERGED' : 'NOT converged'} (stop: ${mc.stoppedReason}); ` +
                    `pooled ${result.sampledHistories.length} post-burn-in samples for consensus\n`);
            }
        } else {
            // Run.  `runMCMC` may dispatch SMIDE Forward to WGSL on capable hosts
            // (Node + Dawn, or browser) and falls back to WASM otherwise.  The
            // single-chain path builds the target/config AND runs the chain inside the
            // extracted, fs-free core (ts/run-analysis.ts) — the Web-Worker entry point.
            result = await runSingleChainAnalysis(initialHistory, params, alphabet, opts, resolved, hooks);
        }
        const elapsed = Date.now() - startTime;

        // Auto burn-in: detect a stationarity cut on the thinned log-likelihood
        // trace (Geweke-based) and discard the pre-cut records from the trace
        // output + diagnostics.  Operates purely on the returned trace, so it
        // adds no runner coupling; `abCut` is a record index into the thinned
        // arrays (0 = keep everything).  Stacks on top of any fixed --burn-in.
        //
        // #39 — on --resume the cut is computed over the WHOLE combined trace (the checkpoint's
        // pre-checkpoint records ++ this segment's), so a checkpointed-then-resumed run cuts
        // exactly where one uninterrupted run would.  `abCutTotal` indexes the combined record
        // list; `abCut` stays an index into THIS segment's result arrays.
        const prevRecs = prevRecords ?? [];
        // The recorded iteration of each of this segment's thinned records (single-chain: the
        // hook saw them; replica/multi-chain: the legacy arithmetic).
        const segIters: number[] = newRecords.length === result.logLikelihoodThinned.length
            ? newRecords.map((r) => r.iter)
            : result.logLikelihoodThinned.map((_, i) => (i + 1) * thinning + burnIn);
        let abCut = 0;
        let abCutTotal = 0;
        if (autoBurn) {
            const allLL = [...prevRecs.map((r) => r.logL), ...result.logLikelihoodThinned];
            const ab = autoBurnIn(allLL);
            abCutTotal = Math.min(ab.burnIn, allLL.length);
            abCut = Math.max(0, abCutTotal - prevRecs.length);
            if (!quiet) {
                const allIters = [...prevRecs.map((r) => r.iter), ...segIters];
                const iterAtCut = allIters[abCutTotal] ?? ((abCutTotal + 1) * thinning + burnIn);
                process.stderr.write(
                    `Auto burn-in: discarding first ${abCutTotal} of ` +
                    `${allLL.length} thinned records ` +
                    `(post-cut chain starts at iteration ${iterAtCut}); ` +
                    `Geweke z=${ab.z.toFixed(3)}, stationary=${ab.stationary}` +
                    `${ab.stationary ? '' : ' (no stationary cut found — used 10% fallback)'}\n`
                );
            }
        }

        // Trace.  The single-chain path already streamed every thinned row
        // live via onThinnedSample (fs.writeSync — tailable during the run).
        // Two cases still need an end-of-run (re)write from the recorded arrays:
        //   - replica: the cold chain's records are only assembled at the end
        //     (no live hook — a per-rung hook would mix the ladder);
        //   - --auto-burn-in: the burn-in is detected post-hoc, so the live file
        //     holds ALL rows — rewrite it trimmed to the post-cut records to
        //     honour the flag's "cut the trace" contract.
        // Diagnostic fields (treeHeight, totalTreeLength, alignmentLength) are
        // computed at each thinned record; distance fields stay zero.
        if (traceFd !== null) {
            const needRewrite = opts.replica || abCutTotal > 0;
            if (needRewrite && !opts.replica) {
                // Single-chain auto-burn-in: rewrite from the recorded rows (prev ++ this segment),
                // keeping each row's TRUE iteration number.
                fs.closeSync(traceFd);
                const fd2 = fs.openSync(tracePath!, 'w');   // truncate + rewrite
                writeTraceHeader(fd2);
                const all = [...prevRecs, ...newRecords];
                for (let i = abCutTotal; i < all.length; i++) {
                    const r = all[i];
                    if (r.stats === undefined) continue;
                    writeTraceRow(fd2, r.iter, r.logL, r.stats[0], r.stats[1], r.stats[2], 0, 0, 0);
                }
                fs.closeSync(fd2);
            } else if (needRewrite) {
                fs.closeSync(traceFd);
                const fd2 = fs.openSync(tracePath!, 'w');   // truncate + rewrite
                writeTraceHeader(fd2);
                for (let i = abCut; i < result.sampledHistories.length; i++) {
                    const h = result.sampledHistories[i];
                    writeTraceRow(
                        fd2,
                        (i + 1) * thinning + burnIn,
                        result.logLikelihoodThinned[i],
                        treeHeight(h),
                        totalTreeLength(h),
                        totalAlignmentLength(h),
                        0, 0, 0,
                    );
                }
                fs.closeSync(fd2);
            } else {
                fs.closeSync(traceFd);
            }
        }

        // Write the posterior trace of sampled histories as multi-record
        // Stockholm (each historyToStockholm record already ends in `//`).
        // This is the input consumed by consensus-alignment / consensus-tree /
        // posterior-predictive.  Honours --burn-in / --auto-burn-in (abCut).
        if (samplesPath) {
            const recs: string[] = [];
            // #39 — on --resume, keep the pre-checkpoint records.  Under --auto-burn-in they come
            // from the checkpoint (the previous segment's file was itself cut, and the combined
            // cut may be earlier); otherwise the existing file's first K records, K = the number
            // of post-burn-in thinned iterations before the checkpoint (drops any rows written
            // after it, which this run regenerates).
            if (resumeStartIter !== undefined) {
                if (autoBurn) {
                    const kept = prevRecs.slice(abCutTotal);
                    const texts = kept.filter((r) => r.sto !== undefined).map((r) => r.sto!);
                    if (texts.length !== kept.length && !quiet) {
                        process.stderr.write(`Warning: the checkpoint holds no pre-checkpoint sample records (no --samples before the checkpoint?); ${samplesPath} holds only the resumed iterations.\n`);
                    }
                    recs.push(...texts);
                } else {
                    const k = resumeStartIter > burnIn
                        ? Math.floor(resumeStartIter / thinning) - Math.floor(burnIn / thinning) : 0;
                    const existing = fs.existsSync(samplesPath) ? splitStockholmRecords(fs.readFileSync(samplesPath, 'utf-8')) : [];
                    if (existing.length < k && !quiet) {
                        process.stderr.write(`Warning: ${samplesPath} holds ${existing.length} of the ${k} expected pre-checkpoint sample records; keeping what is there.\n`);
                    }
                    recs.push(...existing.slice(0, k));
                }
            }
            const haveLL = result.logLikelihoodThinned.length === result.sampledHistories.length;
            // Issue #46: each record also carries its draw's sampled model parameters
            // (`#=GF param.<slot> ...`, ts/postproc/sample-params.ts) so posterior-predictive can
            // simulate from the posterior draw rather than the fixed -m model; plus refusal markers
            // for an unsimulable plugin model / parameters sampled but not recorded.  A fixed-
            // parameter base-model run carries no such slot ⇒ its records are unchanged.
            const paramsSampled = sampleParamGFFields(result.finalExtra).length > 0;
            const haveExtras = result.sampledExtras?.length === result.sampledHistories.length;
            for (let i = abCut; i < result.sampledHistories.length; i++) {
                const extraGF = sampleRecordGF(haveLL ? result.logLikelihoodThinned[i] : undefined,
                    haveExtras ? result.sampledExtras![i] : undefined, paramsSampled);
                recs.push(writeStockholm(historyToStockholm(result.sampledHistories[i], ext.alphabet, '-', '*', extraGF)));
            }
            fs.writeFileSync(samplesPath, recs.join(''));
            if (!quiet) process.stderr.write(`Wrote ${recs.length} thinned samples to ${samplesPath}\n`);
        }

        // Trace-averaged OutputType→renderer reports (ts/output-renderers.ts + ts/plugin-reports.ts):
        // for every ACTIVE trace-rendering plugin (codon site-ω / per-site RASER / branch-site ω /
        // BDSIR / PhyDyn / growth coalescent), render its declared OutputType from the WHOLE post-
        // burn-in trace ({history, extra} at each thinned record — result.sampledExtras) and write
        // `<output>.<name>.<ext>`.  Registry-driven dispatch: a new plugin's report renders for free
        // once it contributes a ReportSource in plugin-reports.ts — no per-plugin CLI branch here.
        const reportOut = opts.output as string | undefined;
        if (reportOut && result.sampledExtras && result.sampledHistories.length > 0) {
            // Thread the exact BDMM type ORDERING the run used (explicit --bdmm-types or the sorted
            // observed set) so the ancestral-type report indexes P(type=i) consistently with the
            // sampled bdmm.Re / migration vectors.
            if (opts.bdmm && bdmmTypes.length > 0) (opts as { bdmmResolvedTypes?: string[] }).bdmmResolvedTypes = bdmmTypes;
            const { buildTraceReportSources } = await import('../plugin-reports');
            const { renderReport } = await import('../output-renderers');
            const reportSources = await buildTraceReportSources(opts, params, parseInt(opts.seed, 10), { bdmmTypes });
            if (reportSources.length > 0) {
                // #45 — never let a sidecar overwrite an input or another output.
                refusePathCollision(pathArgs.inputs, [...pathArgs.outputs, ...sidecarPathArgs(reportSources, reportOut)]);
                const traceSamples = [];
                for (let i = abCut; i < result.sampledHistories.length; i++) {
                    traceSamples.push({ history: result.sampledHistories[i], extra: result.sampledExtras[i] });
                }
                for (const src of reportSources) {
                    const rendered = renderReport(src, traceSamples);
                    if (!rendered) continue;   // OutputType with no registered renderer (skip cleanly)
                    const p = `${reportOut}.${src.name}.${rendered.ext}`;
                    fs.writeFileSync(p, rendered.content);
                    if (!quiet) process.stderr.write(`Wrote trace-averaged ${src.outputType} report (${src.label}) to ${p} (${traceSamples.length} samples)\n`);
                }
            }
        }

        // Self-contained HTML trace/diagnostics dashboard (task #26): one standalone
        // .html file (inline CSS/JS + data as a JSON blob; no network) visualising the
        // logL/logPosterior trace with the burn-in cut, ESS/R-hat tiles, per-parameter
        // trace + running-mean plots (from the thinned `sampledExtras`, recorded only
        // when this flag is set ⇒ DB-neutral), and per-move acceptance rates.  For a
        // replica run `result` is the cold (T=1) rung, summarised as such.
        if (cfg.traceDashboard) {
            const dashPath = cfg.traceDashboard;
            const thinnedIter: number[] = result.logLikelihoodThinned.map((_, i) => (i + 1) * thinning + burnIn);
            const moves: TraceDashboardData['moves'] = [];
            const moveLabels: [keyof typeof result.acceptanceCounts, string][] = [
                ['alignSubtree', 'Subtree realignment'],
                ['alignBranch', 'Branch realignment (Holmes-Bruno)'],
                ['alignNode', 'Node realignment (Redelings-Suchard)'],
                ['pruneGraftAlign', 'SPRA (prune-regraft+align)'],
                ['pruneGraft', 'SPR (prune-regraft)'],
                ['slideNode', 'SlideNode'],
                ['slideNodeAlign', 'SlideNodeAlign'],
                ['reattachMtm', 'SPRA+pendant (MTM)'],
                ['batchReattach', 'Batched reattachment (BMTR)'],
                ['timeValidSlideMtm', 'Time-valid slide (MTM)'],
                ['timeValidSlide', 'Time-valid slide'],
                ['nniAlign', 'NNIA (NNI+align)'],
                ['nni', 'NNI'],
                ['treeScale', 'Tree scaling'],
                ['branchSlide', 'Branch sliding'],
                ['sliceBranch', 'SliceBranch'],
            ];
            for (const [key, label] of moveLabels) {
                const st = result.acceptanceCounts[key];
                if (st && st.proposed > 0) moves.push({ name: label, accepted: st.accepted, proposed: st.proposed });
            }
            for (const [opKey, st] of (result.termOpAcceptanceCounts ?? new Map())) {
                if (st.proposed > 0) moves.push({ name: opKey, accepted: st.accepted, proposed: st.proposed });
            }
            // ESS summary over the post-(fixed+auto)-burn-in slice, using the same
            // helper the hands-free stop uses.
            let essSummary: TraceDashboardData['ess'];
            const postLL = result.logLikelihoodThinned.slice(abCut);
            if (postLL.length >= 8) {
                const s = traceStopESS(postLL, result.sampledHistories.slice(abCut), 'logL', { alsoComputeAlignment: true });
                essSummary = {
                    essLL: s.essLL, essAlignment: s.essAlignment, essTopology: s.essTopology,
                    rHatLL: s.rHatLL, postBurnIn: s.postBurnIn,
                };
            }
            // Per-parameter scalar traces (RealArray slots); requires recordSampledExtras,
            // gated on this flag above.  Absent (e.g. replica) ⇒ no param panels.
            const params = extractScalarParamSeries(result.sampledExtras);
            const data: TraceDashboardData = {
                title: [inputPath, modelPath].filter(Boolean).map((p) => path.basename(String(p))).join(' · ') || undefined,
                seed,
                iterations: result.logLikelihoods.length,
                thinning, fixedBurnIn: burnIn, abCut,
                abCutIter: (abCut + 1) * thinning + burnIn,
                stoppedReason: result.stoppedReason,
                replicaCold: !!opts.replica,
                logLikelihoods: result.logLikelihoods,
                logPriors: result.logPriors ?? [],
                thinnedIter,
                logLikelihoodThinned: result.logLikelihoodThinned,
                logPriorThinned: result.logPriorThinned ?? [],
                params, moves, ess: essSummary,
                generatedAt: new Date().toISOString(),
            };
            fs.writeFileSync(dashPath, renderTraceDashboardHTML(data));
            if (!quiet) process.stderr.write(`Wrote trace dashboard to ${dashPath}\n`);
        }

        const outputHistory = result.finalHistory;

        if (!quiet) {
            process.stderr.write(`Done in ${(elapsed / 1000).toFixed(1)}s\n`);
            // Surface which compute tier actually ran (WASM / GPU / TS).  If a WASM-eligible engine ran on
            // 'ts', the fast tier was unavailable — this is the visibility that would have exposed the tsx
            // WASM-load bug immediately.  (`⚠` is printed loudly by the loader; this is the per-run tally.)
            if (result.tierUsage) {
                const u = result.tierUsage;
                // Warn only if an engine ran ENTIRELY on TS (wasm never worked) — a few TS calls alongside
                // WASM are the minimal-envelope path (TS by design), not an acceleration failure.
                const allTs = (c: { wasm: number; ts: number; gpu: number }) => c.wasm === 0 && c.gpu === 0 && c.ts > 0;
                const stuck = allTs(u.forward) || allTs(u.felsenstein);
                process.stderr.write(`Compute tier used: ${summarizeTierUsage(u)}${stuck ? '  ⚠ an engine ran ENTIRELY on the SLOW TS reference (acceleration unavailable — rebuild WASM)' : ''}\n`);
            }
            const finalLL = result.logLikelihoods[result.logLikelihoods.length - 1];
            process.stderr.write(`Final log-likelihood: ${finalLL?.toFixed(4) ?? 'N/A'}\n`);
            if (result.stoppedReason === 'asdsf') {
                process.stderr.write(`Autopilot: stopped — chains reached ASDSF topology convergence (< ${asdsfThreshold}).\n`);
            } else if (result.stoppedReason === 'targetESS') {
                process.stderr.write(`Autopilot: stopped early — reached target ESS(${essMetric})=${targetESS} at iteration ${result.logLikelihoods.length}\n`);
            } else if (((result as { stoppedReason?: string }).stoppedReason) === 'wallClock'
                || result.stoppedReason === 'cancelled') {
                // The kernel owns no clock: the single-chain wall-clock cap now surfaces as
                // `'cancelled'` (the boundary `shouldStop` fired — see ts/run-controls.ts); the
                // replica/multichain paths still report the explicit `'wallClock'` reason.
                process.stderr.write(`Note: ${useAsdsf ? 'chains did NOT reach ASDSF convergence — ' : 'chain '}exited on wall-clock cap\n`);
            }
            if (result.lengthCapRejections > 0) {
                process.stderr.write(`Length-cap rejections: ${result.lengthCapRejections}\n`);
            }
        }

        // Print acceptance rates
        if (verbose || !quiet) {
            process.stderr.write('\nAcceptance rates:\n');
            const moveNames: [keyof typeof result.acceptanceCounts, string][] = [
                ['alignSubtree', 'Subtree realignment'],
                ['alignBranch', 'Branch realignment (Holmes-Bruno)'],
                ['alignNode', 'Node realignment (Redelings-Suchard)'],
                ['pruneGraftAlign', 'SPRA (prune-regraft+align)'],
                ['pruneGraft', 'SPR (prune-regraft)'],
                ['slideNode', 'SlideNode (local prune-graft)'],
                ['slideNodeAlign', 'SlideNodeAlign (local prune-graft+align)'],
                ['reattachMtm', 'SPRA+pendant resample (MTM)'],
                ['batchReattach', 'Batched multi-try reattachment (BMTR)'],
                ['timeValidSlideMtm', 'Time-valid subtree-slide (time-tree MTM)'],
                ['timeValidSlide', 'Time-valid subtree-slide (time-tree single-MH)'],
                ['nniAlign', 'NNIA (NNI+align)'],
                ['nni', 'NNI'],
                ['treeScale', 'Tree scaling'],
                ['branchSlide', 'Branch sliding'],
                ['sliceBranch', 'SliceBranch (slice branch length)'],
            ];
            // BAli-Phy-bar observability: combine acceptance with per-move wall,
            // ESJD (Σ Δlog-target²) and topology RF-jump, surfacing per-second
            // rates — RF/s is the per-move topology-mixing efficiency.
            const _wallMap = result.trace?.wallClockByMoveType ?? new Map();
            const _obsMap = result.moveObs ?? new Map();
            const _topoKeys = new Set(['pruneGraftAlign', 'pruneGraft', 'nniAlign', 'nni',
                'slideNode', 'slideNodeAlign',
                'reattachMtm', 'batchReattach', 'timeValidSlideMtm', 'timeValidSlide']);
            const moveProfile: Array<Record<string, number | string>> = [];
            for (const [key, label] of moveNames) {
                const stats = result.acceptanceCounts[key];
                if (!stats || stats.proposed === 0) continue;
                const w = _wallMap.get(key) ?? { sumMs: 0, count: 0 };
                const o = _obsMap.get(key) ?? { sumEsjd: 0, sumRfJump: 0, topoChanges: 0 };
                const sec = w.sumMs / 1000;
                const esjdPerSec = sec > 0 ? o.sumEsjd / sec : 0;
                const rfPerSec = sec > 0 ? o.sumRfJump / sec : 0;
                const rate = (100 * stats.accepted / stats.proposed).toFixed(1);
                process.stderr.write(
                    `  ${label.padEnd(30)} ${String(stats.accepted).padStart(6)} / ${String(stats.proposed).padStart(6)}  (${rate}%)` +
                    `  esjd/s=${esjdPerSec.toFixed(2)}` +
                    (_topoKeys.has(key) ? `  RF/s=${rfPerSec.toFixed(3)} (${o.topoChanges} topo-Δ)` : '') + '\n'
                );
                moveProfile.push({
                    type: key, proposed: stats.proposed, accepted: stats.accepted,
                    acceptRate: stats.accepted / stats.proposed, totalMs: w.sumMs,
                    acceptsPerSec: sec > 0 ? stats.accepted / sec : 0,
                    sumEsjd: o.sumEsjd, esjdPerSec, topoChanges: o.topoChanges,
                    sumRfJump: o.sumRfJump, rfJumpPerSec: rfPerSec,
                });
            }
            // Term-operator acceptance (the parameter-resampling moves — GTR
            // exch/freq log-Gaussian, indel κ/rate/r, +Γ α, +I p_inv) — surfaced so
            // their rates are visible (e.g. to watch/tune the GTR move acceptance).
            for (const [opKey, st] of (result.termOpAcceptanceCounts ?? new Map())) {
                if (st.proposed === 0) continue;
                const rate = (100 * st.accepted / st.proposed).toFixed(1);
                process.stderr.write(
                    `  ${opKey.padEnd(30)} ${String(st.accepted).padStart(6)} / ${String(st.proposed).padStart(6)}  (${rate}%)\n`,
                );
            }
            process.stderr.write('\n');
            if (opts.diagnosticsJson) {
                const _finalLL = result.logLikelihoods[result.logLikelihoods.length - 1];
                fs.writeFileSync(opts.diagnosticsJson, JSON.stringify({
                    samples: result.logLikelihoodThinned.length,
                    iterations: result.logLikelihoods.length,
                    finalLogLikelihood: Number.isFinite(_finalLL) ? _finalLL : null,
                    stopReason: result.stoppedReason,
                    moves: moveProfile,
                }, null, 2));
            }
            // #71: when auto-weighting ran, show how the kernel re-balanced its
            // proposal budget (initial → final, normalised to %).
            if (adaptMoveWeights && result.finalMoveWeights && result.finalMoveWeights.size > 0) {
                const fin = result.finalMoveWeights;
                const initSum = Array.from(fin.keys())
                    .reduce((s, k) => s + ((capturedMoveWeights! as Record<string, number>)[k] ?? 0), 0);
                const finSum = Array.from(fin.values()).reduce((s, w) => s + w, 0);
                process.stderr.write('Adapted move-mix weights (initial% → final%):\n');
                for (const [key, label] of moveNames) {
                    if (!fin.has(key)) continue;
                    const w0 = (capturedMoveWeights! as Record<string, number>)[key] ?? 0;
                    const pct0 = initSum > 0 ? (100 * w0 / initSum) : 0;
                    const pct1 = finSum > 0 ? (100 * fin.get(key)! / finSum) : 0;
                    process.stderr.write(
                        `  ${label.padEnd(30)} ${pct0.toFixed(1).padStart(5)}% → ${pct1.toFixed(1).padStart(5)}%\n`
                    );
                }
                process.stderr.write('\n');
            }
        }

        // Convergence diagnostics (verbose): single-chain R̂ + ESS on the
        // post-burn-in thinned log-likelihood trace.  R̂ is Vats–Knudson
        // (single-chain-capable); classical Gelman–Rubin is NaN for one chain.
        // ESS is in thinned-record units.
        if (verbose) {
            const post = result.logLikelihoodThinned.slice(abCut);
            if (post.length >= 8) {
                const c = convergenceReport({ logLikelihood: [post] }).logLikelihood;
                process.stderr.write('Convergence (log-likelihood, post-burn-in, record units):\n');
                process.stderr.write(`  samples            ${c.n}\n`);
                process.stderr.write(`  R-hat (Vats-Knudson) ${c.rHatVK.toFixed(4)}\n`);
                process.stderr.write(`  ESS (Geyer)        ${c.essGeyer.toFixed(1)}\n`);
                process.stderr.write(`  ESS (lugsail)      ${c.essLugsail.toFixed(1)}\n`);
                process.stderr.write(`  Geweke z           ${c.geweke.z.toFixed(3)} (stationary=${c.geweke.stationary})\n`);

                // Hands-free: structure-trace ESS (alignment + topology), top
                // per-parameter ESS, and the empirical decorrelation factor
                // (recommended thinning = stored-records / ESS).
                if (autoMode) {
                    const postHist = result.sampledHistories.slice(abCut);
                    let aESS = NaN;
                    if (postHist.length >= 8) {
                        aESS = alignmentTraceESS(postHist);
                        // Degeneracy-guarded: a frozen topology gives a constant
                        // RF trace whose raw ESS is N (looks "converged") — flag
                        // it instead of printing the artifact.
                        const tg = topologyTraceESSGuarded(postHist);
                        process.stderr.write(`  ESS (alignment)    ${aESS.toFixed(1)}\n`);
                        process.stderr.write(`  ESS (topology)     ${tg.frozen
                            ? `frozen — ${tg.distinct} topology visited (no accepted topology moves)`
                            : `${tg.ess.toFixed(1)}  (${tg.distinct} distinct topologies)`}\n`);
                        const pp = perParameterESS(postHist);
                        const ppSorted = [...pp.entries()].sort((a, b) => a[1] - b[1]).slice(0, 4);
                        if (ppSorted.length > 0) {
                            process.stderr.write(`  ESS (slowest params): ` +
                                ppSorted.map(([k, v]) => `${k}=${v.toFixed(0)}`).join(', ') + '\n');
                        }
                    }
                    // Recommended thinning on the metric the run targeted.
                    const useAln = essMetric === 'alignment' && Number.isFinite(aESS) && aESS > 0;
                    const essForThin = useAln ? aESS : Math.max(1, Math.min(c.essLugsail, c.essGeyer));
                    const recThin = Math.max(1, Math.ceil((thinning * post.length) / essForThin));
                    process.stderr.write(
                        `  recommended thinning ≈ ${recThin} iters/independent-sample ` +
                        `(current --thinning ${thinning}; ${useAln ? 'alignment' : 'logL'} decorrelation factor ` +
                        `${(post.length / essForThin).toFixed(1)}×)\n`);
                    process.stderr.write(
                        `  stop reason: ${result.stoppedReason}` +
                        `${result.stoppedReason === 'targetESS' ? ` (target ESS(${essMetric})=${targetESS})` : ''}\n`);
                }
                process.stderr.write('\n');
            } else {
                process.stderr.write(`Convergence: only ${post.length} post-burn-in records (need >=8 for diagnostics)\n\n`);
            }
        }

        // EvolBrew 0D: flush + close the trajectory JSONL (no-op when the flag is off).
        if (nnTrajLogger) {
            nnTrajLogger.close();
            if (!quiet) process.stderr.write(`Wrote ${nnTrajLogger.count()} attachment-selection trajectory rows to ${nnLogPath}\n`);
        }

        // Output Stockholm
        const outputStk = writeStockholm(historyToStockholm(outputHistory, ext.alphabet));
        if (outputPath) {
            fs.writeFileSync(outputPath, outputStk);
            if (!quiet) process.stderr.write(`Output written to ${outputPath}\n`);
        } else {
            process.stdout.write(outputStk);
        }

        // Release the GPU and request a clean Node exit.  Without this the
        // Dawn-Node binding's `AsyncRunner::ScheduleProcessEvents` keeps
        // re-arming itself on the event loop (visible in `sample` as a hot
        // `napi_create_function` spin) after the CLI's main work completes,
        // pegging a CPU core and preventing Node from exiting naturally.
        // When the parent of the child is a `spawnSync` with non-`inherit`
        // stdio (the default — and what `cli.test.ts` uses), the only way to
        // notice the child is finished is to actually exit; with no exit, the
        // test hangs indefinitely.  See `ts/webgpu/host.ts` for the related
        // UAF/teardown discussion.  `releaseHost()` destroys the device and
        // drops the retained Dawn instance/adapter references, letting the
        // AsyncRunner quiesce; setting `process.exitCode` and returning lets
        // the event loop drain naturally rather than racing teardown.
        releaseHost();
        process.exitCode = 0;
}

// ============================================================
// Subcommand: launch — re-execute a manifest.json from a prior
// `evolmoves mcmc --manifest` invocation.  Bit-identical chain
// output is the contract (deterministic RNG + same seed + same
// input files at the recorded absolute paths).
// ============================================================

program.command('launch')
    .description('Re-run a previous `evolmoves mcmc` invocation from its run-manifest JSON file (bit-identical)')
    .argument('<manifest>', 'Path to the manifest.json written by `evolmoves mcmc --manifest`')
    .action(async (manifestArg: string) => {
        const manifestPath = path.resolve(process.cwd(), manifestArg);
        let manifest: RunManifest;
        try {
            manifest = readManifest(manifestPath);
        } catch (e) {
            process.stderr.write(`Error: ${(e as Error).message}\n`);
            process.exit(1);
        }
        // INLINE-data support: a manifest built from data entered in the browser (EvolBrew) carries the
        // alignment / model / annotation content INLINE (`inputs.inputData` etc.) so it is self-contained.
        // Materialise each inline blob to a UNIQUE temp file and point the run at it — a manifest with
        // inline data then runs BYTE-IDENTICALLY to one whose `*AbsPath` points at a file with the same
        // content (the run reads file CONTENT, never the path).  The temp files are cleaned up in `finally`.
        const tmpFiles: string[] = [];
        let tmpSeq = 0;
        const materialise = (content: string, ext: string): string => {
            const p = path.join(
                os.tmpdir(),
                `evolmoves-launch-${process.pid}-${process.hrtime.bigint()}-${tmpSeq++}${ext}`,
            );
            fs.writeFileSync(p, content);
            tmpFiles.push(p);
            return p;
        };
        try {
            // Re-resolve input/output paths from the manifest's absolute
            // paths so the cwd at launch time doesn't matter.  The original
            // option object had relative paths (whatever the user typed);
            // we substitute the manifest's resolved absolutes — or, for inline
            // data, a freshly materialised temp file.
            const opts: Record<string, unknown> = {
                ...manifest.options,
                input: manifest.inputs.inputData !== undefined
                    ? materialise(manifest.inputs.inputData, '.stk')
                    : manifest.inputs.inputAbsPath,
                model: manifest.inputs.modelData !== undefined
                    ? materialise(manifest.inputs.modelData, '.json')
                    : manifest.inputs.modelAbsPath,
            };
            if (manifest.outputs.outputAbsPath !== null) opts.output = manifest.outputs.outputAbsPath;
            if (manifest.outputs.traceAbsPath !== null) opts.trace = manifest.outputs.traceAbsPath;
            // F1.6 — re-resolve per-leaf annotation sidecars to their recorded absolute paths, PLUS any
            // inline sidecars materialised to temp files.  Route EVERY sidecar (including the one that
            // came from `--dates`, recorded under feature 'sampling.date') through the generic
            // `--leaf-annotations feature=file` list, preserving order and any duplicate features.
            // Collapsing 'sampling.date' back onto the single `--dates` flag would drop a second file for
            // that feature (e.g. a run given BOTH `--dates f1` and `--leaf-annotations sampling.date=f2`),
            // so a faithful round-trip keeps them all as entries.
            const laEntries: string[] = [];
            for (const { feature, path: p } of manifest.inputs.leafAnnotationAbsPaths ?? []) {
                laEntries.push(`${feature}=${p}`);
            }
            for (const { feature, content } of manifest.inputs.leafAnnotationData ?? []) {
                laEntries.push(`${feature}=${materialise(content, '.tsv')}`);
            }
            if (laEntries.length > 0) opts.leafAnnotations = laEntries;
            // Do not re-write a manifest by default on launch (the original
            // one is already the source of truth).
            delete opts.manifest;
            await executeMcmcRun(opts);
        } finally {
            for (const p of tmpFiles) { try { fs.unlinkSync(p); } catch { /* best-effort cleanup */ } }
        }
    });

// ============================================================
// Subcommand: import — BEAST2 (or BEAST1-tutorial) XML → a runnable
// EvolMoves run-manifest + input/dates/trait sidecars.
//
// Wraps the browser-safe converter (`ts/io/beast-import.ts`,
// `beastToBuilderConfig`) — this subcommand does the fs I/O the library
// deliberately avoids.  It writes:
//   - manifest.json  — the RunManifest (via buildRunManifest; runnable with
//                       `evolmoves launch manifest.json`)
//   - input.sto      — the BEAST alignment as Stockholm (+ starting tree)
//   - dates.tsv      — tip dates (when the XML carries <date>/<trait date>)
//   - trait.tsv      — the discrete deme/location trait (for --masco etc.)
// and prints the converter's WARNINGS + UNSUPPORTED-construct list to stderr
// (never silently dropped).  Refuses cleanly if the imported analysis does
// not compose into a legal EvolMoves run.
// ============================================================
program.command('import')
    .description('Convert a BEAST2 (or BEAST1-tutorial) XML analysis into a runnable EvolMoves run-manifest + input/dates/trait sidecars')
    .argument('<xml>', 'Path to the BEAST XML file to import')
    .option('-o, --out <dir>', 'Output directory for the manifest + sidecars (default: <xml-basename>.evolmoves)')
    .option('-q, --quiet', 'Suppress the warnings / unsupported-construct report on stderr')
    // ★ W1-5: byte-reproducible output.  `--no-provenance` skips the three stamped fields
    // (`evolmovesVersion` / `gitSha` / `timestamp`) so each falls through to `buildRunManifest`'s own
    // default — the manifest becomes a pure function of its INPUTS.  Nothing reads those fields back
    // (`launch` reads only `options`/`inputs`/`outputs` on both tiers), so the run is unaffected.
    // The native CLI grew the identical flag in the same change: a golden fixture is certified by
    // byte-equality between the two tiers, and both of them stamp a wall clock.
    .option('--no-provenance', 'Omit the provenance stamp (timestamp, git revision, version) from manifest.json, so two imports of the same XML produce byte-identical output')
    .action(async (xmlArg: string, opts: { out?: string; quiet?: boolean; provenance?: boolean }) => {
        const xmlPath = path.resolve(process.cwd(), xmlArg);
        if (!fs.existsSync(xmlPath)) {
            process.stderr.write(`Error: BEAST XML not found: ${xmlPath}\n`);
            process.exit(1);
        }
        const xml = fs.readFileSync(xmlPath, 'utf8');

        // Dynamic imports (mirror the `mcmc` handler's lazy plugin-registry import) — keeps these
        // browser-safe modules out of the CLI's eager import closure.
        const { parseBeastXML } = await import('../io/beast-xml');
        const { beastToBuilderConfig } = await import('../io/beast-import');
        const { validateComposition, buildRunManifest } = await import('../evolbrew/manifest-builder');
        const { allPlugins } = await import('../plugin-registry-index');
        type BuilderConfigT = import('../evolbrew/manifest-builder').BuilderConfig;

        let conv: import('../io/beast-import').BeastBuilderConversion;
        try {
            conv = beastToBuilderConfig(parseBeastXML(xml));
        } catch (e) {
            process.stderr.write(`Error: failed to parse/convert the BEAST XML: ${(e as Error).message}\n`);
            process.exit(1);
            return;
        }

        // Refuse cleanly (no files written) if the alignment's dataType has no EvolMoves alphabet
        // mapping (issue #54 item 3): a `standard`/`binary` import used to exit 0 and write a manifest
        // that then failed at launch (the DNA default silently mis-read the user-defined states).
        const { isImportableBeastDataType } = await import('../io/beast-import');
        if (conv.config.inputData && !isImportableBeastDataType(conv.dataType)) {
            process.stderr.write(`Error: the BEAST alignment has dataType="${conv.dataType}", which EvolMoves cannot import `
                + 'automatically (supported: nucleotide, aminoacid, codon). Its user-defined states have no alphabet or '
                + 'substitution-model mapping, so no runnable manifest was written. Convert the alignment yourself and run '
                + '`evolmoves mcmc` with an explicit --alphabet and a matching substitution model (--subst-model or -m).\n');
            for (const u of conv.unsupported) process.stderr.write(`  unsupported: ${u.construct} — ${u.reason}\n`);
            process.exit(1);
            return;
        }

        const plugins = allPlugins();
        // Refuse cleanly (no files written) if the imported config does not compose legally.
        const gate = validateComposition(conv.config, plugins);
        if (!gate.ok) {
            process.stderr.write('Error: the imported BEAST analysis does not compose into a legal EvolMoves run:\n');
            for (const v of gate.violations) process.stderr.write(`  - [${v.code}] ${v.message}\n`);
            for (const u of conv.unsupported) process.stderr.write(`  unsupported: ${u.construct} — ${u.reason}\n`);
            process.exit(1);
            return;
        }

        // Output directory (default: <xml-basename>.evolmoves next to the cwd).
        const base = path.basename(xmlPath).replace(/\.xml$/i, '');
        const outDir = path.resolve(process.cwd(), opts.out ?? `${base}.evolmoves`);
        fs.mkdirSync(outDir, { recursive: true });

        // Work on a copy so we can repoint the inline data / sidecar option values at the files we write.
        const config: BuilderConfigT = { ...conv.config, optionValues: { ...(conv.config.optionValues ?? {}) } };
        const written: string[] = [];

        // (1) Alignment sidecar (Stockholm; `config.inputData` already IS Stockholm from the converter).
        //     Reference it by PATH (not inline) so "the manifest + sidecars" are the self-describing deliverable.
        if (config.inputData) {
            const inputPath = path.join(outDir, 'input.sto');
            fs.writeFileSync(inputPath, config.inputData);
            written.push(inputPath);
            config.inputPath = inputPath;
            delete config.inputData;
        } else {
            process.stderr.write('Warning: the XML had no alignment rows — the manifest carries no input sequences.\n');
        }

        // (2) Tip-date + discrete-trait sidecars, with the manifest option values repointed at them so the
        //     emitted manifest is runnable from any cwd.
        if (conv.datesTSV !== undefined) {
            const p = path.join(outDir, 'dates.tsv');
            fs.writeFileSync(p, conv.datesTSV);
            written.push(p);
            if (config.optionValues!.dates !== undefined) config.optionValues!.dates = p;
        }
        if (conv.traitTSV !== undefined) {
            const p = path.join(outDir, 'trait.tsv');
            fs.writeFileSync(p, conv.traitTSV);
            written.push(p);
            // The converter routes a deme/location trait to whichever of these the tree prior needs.
            for (const k of ['mascoDemeData', 'traitData', 'bdmmDemeData']) {
                if (config.optionValues![k] !== undefined) config.optionValues![k] = p;
            }
        }

        // (3) Build + write the manifest (stamped with the real version/sha/timestamp, like
        //     `mcmc --manifest`) — unless `--no-provenance`, which leaves all three unset so the
        //     builder's own defaults ('0.0.0' / null / '') apply.  Commander's `--no-x` convention
        //     means `opts.provenance` is `true` by default and `false` when the flag is passed.
        if (opts.provenance !== false) {
            config.evolmovesVersion = readEvolmovesVersion();
            config.gitSha = readGitSha();
            config.timestamp = new Date().toISOString();
        }
        let manifest;
        try {
            manifest = buildRunManifest(config, plugins);
        } catch (e) {
            process.stderr.write(`Error: failed to build the run manifest: ${(e as Error).message}\n`);
            process.exit(1);
            return;
        }
        const manifestPath = path.join(outDir, 'manifest.json');
        fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + '\n');
        written.push(manifestPath);

        // (4) Report: warnings + unsupported constructs (never silently dropped), then what was written.
        if (!opts.quiet) {
            for (const w of conv.warnings) process.stderr.write(`WARN: ${w}\n`);
            for (const u of conv.unsupported) process.stderr.write(`UNSUPPORTED: ${u.construct} — ${u.reason}\n`);
        }
        process.stderr.write(`\nWrote ${written.length} file(s) to ${outDir}:\n`);
        for (const p of written) process.stderr.write(`  ${path.relative(process.cwd(), p)}\n`);
        process.stderr.write(`\nRun it with:\n  evolmoves launch ${path.relative(process.cwd(), manifestPath)}\n`);
        // stdout carries the manifest path only — machine-consumable (a pipeline can capture it).
        process.stdout.write(manifestPath + '\n');
        process.exitCode = 0;
    });

// ============================================================
// Subcommand: init — FSA warm-start (Fitch + BioNJ + sequence
// annealing + distance-tuned τ) for unaligned sequences.
//
// Builds a complete History (tree + alignment + branch lengths)
// directly from unaligned or partially-prepared input.  Stages:
//   A) sequence annealing → MSA            (skipped if --msa or
//                                           input FASTA is aligned)
//   B) distances from MSA + τ optimisation (skipped if --newick)
//   C) BioNJ tree-build                    (skipped if --newick)
//   D) Fitch parsimony for internal nodes  (always runs)
// ============================================================

interface ParsedFasta {
    names: string[];
    seqs: string[];
}

function parseFasta(s: string): ParsedFasta {
    const names: string[] = [];
    const seqs: string[] = [];
    let cur = '';
    for (const raw of s.split(/\r?\n/)) {
        const line = raw.trim();
        if (line.length === 0) continue;
        if (line.startsWith('>')) {
            names.push(line.slice(1).trim().split(/\s+/)[0]);
            seqs.push('');
        } else if (names.length > 0) {
            seqs[seqs.length - 1] += line;
        }
    }
    return { names, seqs };
}

function isAligned(seqs: string[]): boolean {
    if (seqs.length < 2) return false;
    const L = seqs[0].length;
    return seqs.every(s => s.length === L) && seqs.some(s => s.includes('-'));
}

function encodeWithGaps(s: string, alphabet: Alphabet, gapChar: string, decodeChar?: (c: string) => number): {
    residues: number[]; colMap: number[];
} {
    const residues: number[] = [];
    const colMap: number[] = [];
    for (let k = 0; k < s.length; k++) {
        const c = s[k];
        if (decodeChar) {
            const idx = decodeChar(c);   // -1 gap; otherwise a base index (init collapses ambiguity)
            if (idx < 0) continue;
            residues.push(idx);
            colMap.push(k);
            continue;
        }
        if (c === gapChar || c === '.') continue;
        // Case-insensitive so conventionally-uppercase FASTA reads against the
        // project's lowercase alphabets (e.g. BAliBASE input to `init`).
        const idx = indexOfResidue(alphabet, c);
        if (idx < 0) throw new Error(`Symbol '${c}' not in alphabet ${alphabet.join('')}`);
        residues.push(idx);
        colMap.push(k);
    }
    return { residues, colMap };
}

/**
 * Codon-aware version of {@link encodeWithGaps} for the `init` warm-start.  A
 * codon row is tokenized into whole-codon COLUMNS ({@link tokenizeCodonRow}) —
 * `'TTT'` residue, `'---'` gap, `'***'` placeholder — then each residue codon is
 * decoded to a SymIndex against the codon alphabet.  `colMap` is in CODON-column
 * units (one entry per non-gap codon), so `presupMSA.nCols` counts codon columns
 * and the warm-start MSA is consistent with a codon-token `history.seqs`.
 */
function encodeCodonWithGaps(row: string, alphabet: Alphabet): {
    residues: number[]; colMap: number[];
} {
    const residues: number[] = [];
    const colMap: number[] = [];
    const tokens = tokenizeCodonRow(row);
    for (let col = 0; col < tokens.length; col++) {
        const tok = tokens[col];
        // Gap column ('---' etc.) or placeholder ('*'/'***') → no residue.
        if (isGapToken(tok)) continue;
        if (/^\*+$/.test(tok)) continue;
        const idx = indexOfResidue(alphabet, tok);
        if (idx < 0) throw new Error(`Codon token '${tok}' not in alphabet (61-codon sense set)`);
        residues.push(idx);
        colMap.push(col);
    }
    return { residues, colMap };
}

const initCommand = program.command('init')
    .description('Build an initial History from unaligned (or partially-prepared) sequences via the warm-start pipeline');
applyOptionSpecs(initCommand, 'init');
initCommand
    .action(async (opts) => {
        const quiet = !!opts.quiet;
        const strictInput = !!opts.strictInput;
        const inputPath = opts.input as string;
        const modelPath = opts.model as string;
        const outputPath = opts.output as string | undefined;
        const newickPath = opts.newick as string | undefined;

        if (!fs.existsSync(inputPath)) {
            process.stderr.write(`Error: Input FASTA not found: ${inputPath}\n`);
            process.exit(1);
        }
        if (!fs.existsSync(modelPath)) {
            process.stderr.write(`Error: Model file not found: ${modelPath}\n`);
            process.exit(1);
        }
        if (newickPath !== undefined && !fs.existsSync(newickPath)) {
            process.stderr.write(`Error: Newick file not found: ${newickPath}\n`);
            process.exit(1);
        }

        if (!quiet) process.stderr.write('Loading model...\n');
        const { params: tkfParams, alphabet } = loadModel(modelPath, fsFileResolver, (m) => process.stderr.write(m));
        const codonModel = isMultiCharAlphabet(alphabet);
        if (!quiet && codonModel) process.stderr.write(
            `Multi-character-token (codon) alphabet detected (${alphabet.length} tokens); ` +
            `warm-starting on codon-tokenized input.\n`);

        // Tolerant decoder for the warm-start: uppercase + gap normalisation
        // (handled in decodeResidue), and COLLAPSE any IUPAC degenerate / unknown
        // code to a representative base index so the FSA pipeline (which indexes
        // an A×A substitution matrix) never sees an out-of-range symbol.  The
        // collapse is GUIDE-ONLY: `initDecodeObserved` keeps the extended-alphabet
        // index, and the observed leaf symbols are restored before the warm start
        // is written (issue #41), so ambiguity codes reach the `mcmc` likelihood.
        const initExt = extendedObservedAlphabet(alphabet);
        const initMode: InputTolerance = strictInput ? 'strict' : 'lenient';
        const initDecodeObserved = (c: string): number =>
            c === '*' ? -1 : decodeResidue(c, initExt, initMode);   // '*' internal placeholder -> skip
        const initDecode = (c: string): number => {
            const idx = initDecodeObserved(c);
            if (idx < 0 || idx < initExt.baseSize) return idx;     // gap or base residue
            const bases = initExt.expansion.get(idx);              // degenerate/wildcard -> 1st base
            return bases && bases.length > 0 ? bases[0] : 0;
        };
        // Leaf i's observed (extended-alphabet) residues, parallel to `sequences`;
        // single-char alphabets only (the codon extension has no degenerate codes).
        const observedSeqs: number[][] = [];

        if (!quiet) process.stderr.write('Parsing input FASTA...\n');
        const fasta = parseFasta(fs.readFileSync(inputPath, 'utf-8'));
        if (fasta.names.length === 0) {
            process.stderr.write('Error: no sequences found in FASTA input\n');
            process.exit(1);
        }

        // Detect pre-aligned input: equal lengths + at least one gap.
        const aligned = isAligned(fasta.seqs);
        const sequences: number[][] = [];
        let presupMSA: { colAssignments: number[][]; nCols: number } | undefined;
        if (aligned) {
            if (!quiet) process.stderr.write('Input is pre-aligned — skipping sequence annealing (step A)\n');
            const colAssignments: number[][] = [];
            let nCols = 0;
            for (const s of fasta.seqs) {
                // Codon: tokenize into codon columns (nCols = codon columns);
                // single-char: per-character encode (nCols = characters).
                const { residues, colMap } = codonModel
                    ? encodeCodonWithGaps(s, alphabet)
                    : encodeWithGaps(s, alphabet, '-', initDecode);
                sequences.push(residues);
                colAssignments.push(colMap);
                if (!codonModel) observedSeqs.push(encodeWithGaps(s, alphabet, '-', initDecodeObserved).residues);
                const cols = codonModel ? Math.floor(s.length / 3) : s.length;
                if (cols > nCols) nCols = cols;
            }
            presupMSA = { colAssignments, nCols };
        } else {
            for (const s of fasta.seqs) {
                // Unaligned codon leaf: tokenize the whole ungapped nucleotide
                // stream into codon SymIndices (the FSA aligner takes number[][]).
                const { residues } = codonModel
                    ? encodeCodonWithGaps(s, alphabet)
                    : encodeWithGaps(s, alphabet, '-', initDecode);
                sequences.push(residues);
                if (!codonModel) observedSeqs.push(encodeWithGaps(s, alphabet, '-', initDecodeObserved).residues);
            }
        }

        // Build FSAModelParams.  The pipeline takes (lambda, mu, r) + a single
        // dense A×A Q + π, matching the per-pair FB convention.  Pull them from
        // the loaded RateMatrix's REPRESENTATIVE dense generator
        // (RateMatrix.getRepresentativeDense): for a single-class model this is
        // the model's Q; for a site-class mixture (LG+C10/C20/C60, a
        // BlockyRateMatrix) it is the class-weighted average Σ_c w_c Q_c with
        // class-marginal equilibrium — so the warm-start needs no mixture- or
        // alphabet-specific special-casing.  (Reading `tkfParams.sub.getMatrix()`
        // directly returned the full (C·A) block-diagonal matrix + a length-(C·A)
        // equilibrium, a size mismatch that crashed `init -m lg-c10.json`.)
        const reprQ = tkfParams.sub.getRepresentativeDense();
        const A = reprQ.getSize();
        const qMat = reprQ.getMatrix();
        const Qsub: number[][] = Array.from({ length: A }, (_, i) =>
            Array.from({ length: A }, (_, j) => qMat.get([i, j]) as number));
        const pi: number[] = reprQ.getEqmProbs();

        let presupTree: { tree: any; branchLength: any; nodeName: any } | undefined;
        if (newickPath !== undefined) {
            if (!quiet) process.stderr.write('Loading tree (skipping BioNJ)\n');
            const newick = fs.readFileSync(newickPath, 'utf-8');
            const parsed = (await import('../tree')).parseNewick(newick);
            // parseNewick numbers nodes in parse order; the pipeline needs the leaf
            // named fasta.names[i] to be node i (issue #38), so relabel by name.
            try {
                presupTree = relabelTreeToInputOrder(parsed, fasta.names);
            } catch (e) {
                process.stderr.write(`Error: --newick ${newickPath}: ${(e as Error).message}\n`);
                process.exit(1);
            }
        }

        const seed = parseInt(opts.seed, 10);
        const tauInit = parseFloat(opts.tauInit);
        const posteriorThreshold = parseFloat(opts.posteriorThreshold);
        const gapFactor = parseFloat(opts.gapFactor);
        const newtonIters = parseInt(opts.newtonIters, 10);
        const pairStrategy = opts.pairStrategy as 'full' | 'erdos_renyi' | 'auto';
        const aligner = opts.aligner as 'fsa' | 'viterbi-sl' | 'profile-nj';
        if (!['fsa', 'viterbi-sl', 'profile-nj'].includes(aligner)) {
            process.stderr.write(`Error: --aligner must be one of fsa | viterbi-sl | profile-nj (got '${aligner}')\n`);
            process.exit(1);
        }
        const topKFactor = opts.topKFactor !== undefined ? parseFloat(opts.topKFactor) : undefined;
        const matchProbThreshold = opts.matchProbThreshold !== undefined ? parseFloat(opts.matchProbThreshold) : undefined;

        if (!quiet) {
            const stages: string[] = [];
            if (!presupMSA) stages.push('A (annealing)');
            if (!presupTree) stages.push('B+C (distances+BioNJ)');
            stages.push('D (Fitch)');
            process.stderr.write(`Running FSA pipeline: ${stages.join(', ')} (${fasta.names.length} sequences)\n`);
        }

        // Use a deterministic seeded RNG so --seed is reproducible.
        const { mersenneTwisterRNG } = await import('../rng');
        const rng = mersenneTwisterRNG(seed);

        const startTime = Date.now();
        const result = initialAlignmentPipelineAuto({
            sequences,
            names: fasta.names,
            params: {
                lambda: tkfParams.indel.lambda,
                mu: tkfParams.indel.mu,
                r: tkfParams.indel.r,
                Qsub, pi,
            },
            msa: presupMSA,
            tree: presupTree,
            tauInit,
            posteriorThreshold,
            nNewtonIters: newtonIters,
            pairStrategy,
            aligner,
            gapFactor,
            topKFactor,
            matchProbThreshold,
            rng,
        });
        const elapsed = Date.now() - startTime;

        if (!quiet) {
            process.stderr.write(`Done in ${(elapsed / 1000).toFixed(2)}s. ` +
                `Tree has ${result.history.tree.size} branches; ` +
                `MSA has ${result.msa.length} columns\n`);
        }

        // Restore the observed leaf symbols (same positions, so the inferred
        // homology is unchanged) and render against the extended alphabet, whose
        // base prefix equals `alphabet` — degenerate codes follow the base
        // alphabet's case so a lowercase model writes e.g. `mxlda`, not `mXlda`.
        let outHistory = result.history;
        let outAlphabet: Alphabet = alphabet;
        if (!codonModel && observedSeqs.some(seq => seq.some(idx => idx >= initExt.baseSize))) {
            const seqs = new Map(result.history.seqs);
            observedSeqs.forEach((seq, si) => seqs.set(si, seq));
            outHistory = { ...result.history, seqs };
            const lowerBase = alphabet.every(c => c === c.toLowerCase());
            outAlphabet = initExt.alphabet.map((c, i) =>
                i >= initExt.baseSize && lowerBase ? c.toLowerCase() : c);
        }
        const stk = historyToStockholm(outHistory, outAlphabet);
        if (outputPath) {
            fs.writeFileSync(outputPath, stk);
            if (!quiet) process.stderr.write(`Output written to ${outputPath}\n`);
        } else {
            process.stdout.write(stk);
        }

        releaseHost();
        process.exitCode = 0;
    });

// ============================================================
// Subcommand: consensus-alignment — F4.2 posterior MSA consensus
//
// Reads a multi-record Stockholm trace (one `# STOCKHOLM 1.0` block
// per posterior sample, separated by `//`), extracts each sample's
// MSA, runs either MEA (longest weighted path through the column DAG)
// or MAP (highest log-product), and writes a FASTA consensus plus a
// per-column reliability TSV side-car (BAli-Phy convention).
// ============================================================

const consensusAlignmentCommand = program.command('consensus-alignment')
    .description('Build a consensus alignment from a posterior trace of histories via the Herman et al. 2015 column-DAG MEA decoder (F4.2)');
applyOptionSpecs(consensusAlignmentCommand, 'consensus-alignment');
consensusAlignmentCommand
    .action((opts) => {
        const quiet = !!opts.quiet;
        const inputPath = opts.input as string;
        const modelPath = opts.model as string;
        const outputPrefix = (opts.output as string | undefined);
        if (!fs.existsSync(inputPath)) {
            process.stderr.write(`Error: Input trace not found: ${inputPath}\n`);
            process.exit(1);
        }
        if (!fs.existsSync(modelPath)) {
            process.stderr.write(`Error: Model file not found: ${modelPath}\n`);
            process.exit(1);
        }
        const { alphabet } = loadModel(modelPath, fsFileResolver, (m) => process.stderr.write(m));
        const traceText = fs.readFileSync(inputPath, 'utf-8');
        // Split on `//` (end-of-record marker in Stockholm).
        const records = traceText.split(/^\/\/\s*$/m).map(r => r.trim()).filter(r => r.length > 0);
        if (records.length === 0) {
            process.stderr.write('Error: no Stockholm records found in input\n');
            process.exit(1);
        }
        if (!quiet) process.stderr.write(`Loaded ${records.length} posterior samples\n`);
        // Extract one MSA per record.
        const sampleMSAs = records.map(r => {
            const stkPlusFooter = r + '\n//\n';
            const { history } = parseStockholmLenient(stkPlusFooter, alphabet);
            return { history, msa: BuildMSA(history) };
        });
        // The consensus is over the LEAF (observed) sequences only — internal
        // ancestral sequences are resampled and share no common residue set.
        // Residues are matched across samples by leaf NAME, not node index:
        // parseNewick numbers leaves by their order in each record's tree
        // string, so the same leaf gets different indices in different samples.
        // Relabel every sampled column to a canonical per-name leaf id (index
        // into the sorted leaf-name list) before MEA decoding.
        const firstHistory = sampleMSAs[0].history;
        const leafNodesOf = (h: History): Set<number> => {
            const deg = new Map<number, number>();
            for (const bk of h.tree) {
                const [u, v] = parseBranch(bk);
                deg.set(u, (deg.get(u) ?? 0) + 1);
                deg.set(v, (deg.get(v) ?? 0) + 1);
            }
            return new Set(Array.from(GetTreeNodes(h.tree)).filter(n => (deg.get(n) ?? 0) <= 1));
        };
        const leafNames = Array.from(leafNodesOf(firstHistory))
            .map(n => firstHistory.nodeName.nodeToName.get(n) ?? `Node${n}`)
            .sort();
        const canonId = new Map<string, number>();
        leafNames.forEach((nm, i) => canonId.set(nm, i));
        // Residue sequence per canonical leaf id (taken from the first sample;
        // identical across samples since the leaves are the observed input).
        const seqOfCanon: (ReturnType<typeof firstHistory.seqs.get>)[] = leafNames.map(() => undefined);
        for (const n of leafNodesOf(firstHistory)) {
            const nm = firstHistory.nodeName.nodeToName.get(n);
            if (nm !== undefined && canonId.has(nm)) seqOfCanon[canonId.get(nm)!] = firstHistory.seqs.get(n);
        }
        const relabelToCanon = (s: { history: History; msa: ReturnType<typeof BuildMSA> }) => {
            const node2canon = new Map<number, number>();
            for (const n of leafNodesOf(s.history)) {
                const nm = s.history.nodeName.nodeToName.get(n);
                if (nm !== undefined && canonId.has(nm)) node2canon.set(n, canonId.get(nm)!);
            }
            return s.msa.map(c => {
                const lc = new Map<number, number>();
                for (const [n, p] of c.entries()) {
                    const cid = node2canon.get(n);
                    if (cid !== undefined) lc.set(cid, p);
                }
                return lc;
            }).filter(c => c.size > 0);
        };
        const msas = sampleMSAs.map(relabelToCanon);
        const method = (opts.method as string) === 'fsa' ? 'fsa' : 'mea';
        let consensus: ConsensusResult;
        if (method === 'fsa') {
            // FSA sequence-annealing on the trace-implied pairwise marginals.
            const seqLengths = Array.from({ length: leafNames.length }, (_, cid) => seqOfCanon[cid]?.length ?? 0);
            consensus = fsaConsensusFromTrace(msas, seqLengths, {
                gapFactor: opts.gapFactor as number | undefined,
                matchProbThreshold: opts.matchProbThreshold as number | undefined,
            });
            if (!quiet) {
                process.stderr.write(`Consensus (FSA-on-trace): ${consensus.consensus.length} columns over ${leafNames.length} leaves\n`);
            }
        } else {
            const objective: MEAObjective = opts.objective === 'sps' ? 'sps' : 'tcs';
            consensus = decodeMEA(msas, objective);
            if (!quiet) {
                process.stderr.write(`Consensus: ${consensus.consensus.length} columns over ${leafNames.length} leaves, MEA score = ${consensus.meaScore.toFixed(4)}\n`);
            }
        }
        // Render the consensus MSA as FASTA rows (one per leaf, by canonical id).
        const rows: { name: string; sequence: string }[] = [];
        for (let cid = 0; cid < leafNames.length; cid++) {
            const seqIdx = seqOfCanon[cid];
            let seq = '';
            for (const col of consensus.consensus) {
                const p = col.get(cid);
                if (p !== undefined && seqIdx && p < seqIdx.length) {
                    seq += alphabet[seqIdx[p]];
                } else {
                    seq += '-';
                }
            }
            rows.push({ name: leafNames[cid], sequence: seq });
        }
        const { fasta, tsv } = renderBaliPhyMAP({
            rows, reliabilities: consensus.columnReliabilities,
        });
        if (outputPrefix) {
            fs.writeFileSync(`${outputPrefix}.fasta`, fasta);
            fs.writeFileSync(`${outputPrefix}.reliabilities.tsv`, tsv);
            if (!quiet) process.stderr.write(`Wrote ${outputPrefix}.fasta and ${outputPrefix}.reliabilities.tsv\n`);
        } else {
            // Stream FASTA to stdout; TSV to stderr (so they're separable).
            process.stdout.write(fasta);
            if (!quiet) process.stderr.write('\n--- per-column reliabilities ---\n' + tsv);
        }
        process.exitCode = 0;
    });

const consensusTreeCommand = program.command('consensus-tree')
    .description('Build the maximum-clade-credibility tree (per-branch posterior support) from a posterior trace of histories');
applyOptionSpecs(consensusTreeCommand, 'consensus-tree');
consensusTreeCommand
    .action((opts) => {
        const quiet = !!opts.quiet;
        const inputPath = opts.input as string;
        const modelPath = opts.model as string;
        const outputPrefix = opts.output as string | undefined;
        if (!fs.existsSync(inputPath)) {
            process.stderr.write(`Error: Input trace not found: ${inputPath}\n`);
            process.exit(1);
        }
        if (!fs.existsSync(modelPath)) {
            process.stderr.write(`Error: Model file not found: ${modelPath}\n`);
            process.exit(1);
        }
        const { alphabet } = loadModel(modelPath, fsFileResolver, (m) => process.stderr.write(m));
        const traceText = fs.readFileSync(inputPath, 'utf-8');
        // Split on `//` (end-of-record marker in Stockholm), as consensus-alignment does.
        const records = traceText.split(/^\/\/\s*$/m).map(r => r.trim()).filter(r => r.length > 0);
        if (records.length === 0) {
            process.stderr.write('Error: no Stockholm records found in input\n');
            process.exit(1);
        }
        if (!quiet) process.stderr.write(`Loaded ${records.length} posterior samples\n`);
        const histories = records.map(r => parseStockholmLenient(r + '\n//\n', alphabet).history);
        const result = maxCladeCredibilityTree(histories);
        if (!quiet) {
            process.stderr.write(`MCC tree: clade-credibility ${result.score.toFixed(4)}, ${result.bestCladeStats.size} internal clades\n`);
        }
        const nexus = renderTreeAnnotatorNexus({
            trees: [{ newick: result.rootedNewick }],
            title: `MCC tree from ${records.length} posterior samples (clade-credibility ${result.score.toFixed(4)})`,
        });
        const tsv = cladeSupportTSV(result);
        if (outputPrefix) {
            fs.writeFileSync(`${outputPrefix}.nex`, nexus);
            fs.writeFileSync(`${outputPrefix}.nwk`, result.rootedNewick + '\n');
            fs.writeFileSync(`${outputPrefix}.clades.tsv`, tsv);
            if (!quiet) process.stderr.write(`Wrote ${outputPrefix}.nex, ${outputPrefix}.nwk, ${outputPrefix}.clades.tsv\n`);
        } else {
            // MCC Newick to stdout; support TSV to stderr (so they're separable).
            process.stdout.write(result.rootedNewick + '\n');
            if (!quiet) process.stderr.write('\n--- per-clade support ---\n' + tsv);
        }
        process.exitCode = 0;
    });

// ============================================================
// Subcommand: score-msa — alignment accuracy vs a reference
//
// Computes the BAliBASE / qscore sum-of-pairs (SPS) and total-column
// (TCS) scores of a test alignment against a reference alignment,
// mapping rows by taxon name and restricting to common taxa.  Accepts
// FASTA or Stockholm for either file (so it scores both the warm-start
// `init -o warmstart.stk` and the `consensus-alignment -o cons` FASTA
// against a hand-curated reference).  Reports recall (SPS), precision
// (modeler), and the per-column score (TCS).  See ts/msa-score.ts.
// ============================================================

const scoreMsaCommand = program.command('score-msa')
    .description('Score a test alignment against a reference: SPS (sum-of-pairs recall), precision, and TCS (total-column score). Accepts FASTA or Stockholm.');
applyOptionSpecs(scoreMsaCommand, 'score-msa');
scoreMsaCommand
    .action((opts) => {
        const quiet = !!opts.quiet;
        const testPath = opts.test as string;
        const refPath = opts.reference as string;
        for (const [label, p] of [['Test', testPath], ['Reference', refPath]] as const) {
            if (!fs.existsSync(p)) {
                process.stderr.write(`Error: ${label} alignment not found: ${p}\n`);
                process.exit(1);
            }
        }
        const testRows = parseGappedMSA(fs.readFileSync(testPath, 'utf-8'));
        const refRows = parseGappedMSA(fs.readFileSync(refPath, 'utf-8'));
        if (testRows.size === 0) {
            process.stderr.write(`Error: no sequences parsed from test alignment: ${testPath}\n`);
            process.exit(1);
        }
        if (refRows.size === 0) {
            process.stderr.write(`Error: no sequences parsed from reference alignment: ${refPath}\n`);
            process.exit(1);
        }
        const coreBlocksOnly = !!opts.coreBlocks;
        let score: ReturnType<typeof scoreMSA>;
        try {
            score = scoreMSA(testRows, refRows, { coreBlocksOnly });
        } catch (e) {
            process.stderr.write(`Error: ${e instanceof Error ? e.message : String(e)}\n`);
            process.exit(1);
            return;
        }
        if (score.commonTaxa.length === 0) {
            process.stderr.write('Error: the test and reference alignments share no taxon names; nothing to score.\n');
            process.exit(1);
        }
        const fmt = (x: number) => Number.isFinite(x) ? x.toFixed(4) : 'n/a';
        if (opts.tsv) {
            process.stdout.write([
                fmt(score.sps), fmt(score.precision), fmt(score.tcs),
                score.refPairs, score.testPairs, score.sharedPairs,
                score.refCols, score.matchedCols, score.commonTaxa.length,
            ].join('\t') + '\n');
        } else {
            if (!quiet && (score.testOnlyTaxa.length > 0 || score.refOnlyTaxa.length > 0)) {
                process.stderr.write(
                    `Scoring ${score.commonTaxa.length} common taxa` +
                    (score.testOnlyTaxa.length ? `; ${score.testOnlyTaxa.length} test-only (ignored): ${score.testOnlyTaxa.join(', ')}` : '') +
                    (score.refOnlyTaxa.length ? `; ${score.refOnlyTaxa.length} reference-only (ignored): ${score.refOnlyTaxa.join(', ')}` : '') +
                    '\n');
            }
            process.stdout.write(
                (coreBlocksOnly ? `scope:                      BAliBASE core blocks only (upper-case reference residues)\n` : '') +
                `SPS (sum-of-pairs recall):  ${fmt(score.sps)}   (${score.sharedPairs}/${score.refPairs} reference residue-pairs recovered)\n` +
                `precision (modeler):        ${fmt(score.precision)}   (${score.sharedPairs}/${score.testPairs} test residue-pairs correct)\n` +
                `TCS (total-column score):   ${fmt(score.tcs)}   (${score.matchedCols}/${score.refCols} reference columns recovered)\n` +
                `common taxa scored:         ${score.commonTaxa.length}\n`);
        }
        process.exitCode = 0;
    });

// ============================================================
// Subcommand: posterior-predictive — F4.3
//
// Reads (1) an "observed" Stockholm file with the truth/data and
// (2) a posterior trace (multi-record Stockholm).  Draws K samples
// from the trace, simulates a new dataset from each via the existing
// forward TKF92 simulator, computes summary statistics on the
// simulated histories, and reports two-sided Bayesian p-values plus
// posterior medians and 95% CIs.
// ============================================================

const posteriorPredictiveCommand = program.command('posterior-predictive')
    .description('Posterior-predictive check: simulate forward from posterior samples, compare summary statistics (F4.3)');
applyOptionSpecs(posteriorPredictiveCommand, 'posterior-predictive');
posteriorPredictiveCommand
    .action((opts) => {
        const quiet = !!opts.quiet;
        const observedPath = opts.observed as string;
        const posteriorPath = opts.posterior as string;
        const modelPath = opts.model as string;
        const outPrefix = opts.output as string | undefined;
        const seed = parseInt(opts.seed, 10);
        const Karg = parseInt(opts.numSamples, 10);
        const maxLen = parseInt(opts.maxLeafLength, 10);
        for (const [p, label] of [[observedPath, 'observed'], [posteriorPath, 'posterior'], [modelPath, 'model']] as const) {
            if (!fs.existsSync(p)) {
                process.stderr.write(`Error: ${label} file not found: ${p}\n`);
                process.exit(1);
            }
        }
        const { params, alphabet } = loadModel(modelPath, fsFileResolver, (m) => process.stderr.write(m));
        const { history: observed } = parseStockholmLenient(fs.readFileSync(observedPath, 'utf-8'), alphabet);
        const traceText = fs.readFileSync(posteriorPath, 'utf-8');
        const records = traceText.split(/^\/\/\s*$/m).map(r => r.trim()).filter(r => r.length > 0);
        if (records.length === 0) {
            process.stderr.write('Error: no Stockholm records in posterior trace\n');
            process.exit(1);
        }
        const histories = records.map(r =>
            parseStockholmLenient(r + '\n//\n', alphabet).history,
        );
        const K = Karg > 0 ? Math.min(Karg, histories.length) : histories.length;
        const subset = histories.slice(0, K);
        // Issue #46: simulate each replicate from ITS posterior draw's model parameters (the
        // `#=GF param.<slot>` lines the mcmc --samples writer records), folded onto the -m base
        // model via the same extra→params resolution the sampler uses.  Refuse a trace we cannot
        // honour rather than silently substituting the fixed -m model.
        const paramsPerSample: TKF92Params[] = [];
        let nWithParams = 0;
        for (let i = 0; i < K; i++) {
            let parsed: ReturnType<typeof parseSampleParamGF>;
            try { parsed = parseSampleParamGF(records[i]); } catch (e) {
                process.stderr.write(`Error: posterior sample ${i + 1}: ${(e as Error).message}\n`);
                process.exit(1);
            }
            if (parsed.unsimulable !== undefined) {
                process.stderr.write(`Error: the posterior trace was produced with a model the forward simulator cannot reproduce (${parsed.unsimulable}); posterior-predictive supports the base TKF92 model with sampled indel rates, GTR, site-class mixture, +G and +I only.\n`);
                process.exit(1);
            }
            if (parsed.unrecorded) {
                process.stderr.write(`Error: posterior sample ${i + 1} was drawn with sampled model parameters, but their values were not recorded in the trace; re-run mcmc with --samples as a single-chain run.\n`);
                process.exit(1);
            }
            if (parsed.extra.size > 0) nWithParams++;
            try {
                paramsPerSample.push(parsed.extra.size > 0 ? tkf92ParamsFromState(parsed.extra, params) : params);
            } catch (e) {
                process.stderr.write(`Error: posterior sample ${i + 1}: cannot rebuild model parameters: ${(e as Error).message}\n`);
                process.exit(1);
            }
        }
        if (nWithParams > 0 && nWithParams < K) {
            process.stderr.write(`Error: only ${nWithParams} of ${K} posterior samples carry sampled model parameters; the trace is inconsistent.\n`);
            process.exit(1);
        }
        if (!quiet) {
            process.stderr.write(`Running posterior-predictive on ${K} samples (rng seed=${seed})\n`);
            process.stderr.write(nWithParams > 0
                ? 'Using each sample\'s recorded model parameters (-m supplies the base model).\n'
                : 'No sampled model parameters in the trace; using the -m model for every sample.\n');
        }
        const summary = posteriorPredictiveCheck({
            observed, posteriorHistories: subset,
            paramsPerSample,
            rng: mersenneTwisterRNG(seed),
            maxSeqLength: maxLen,
        });
        const tsv = renderPosteriorPredictiveTSV(summary);
        if (outPrefix) {
            fs.writeFileSync(`${outPrefix}.tsv`, tsv);
            fs.writeFileSync(`${outPrefix}.html`, renderPosteriorPredictiveHTML(summary));
            if (!quiet) process.stderr.write(`Wrote ${outPrefix}.tsv and ${outPrefix}.html\n`);
        } else {
            process.stdout.write(tsv);
        }
        process.exitCode = 0;
    });

// ============================================================
// Subcommand: marginal-likelihood — F4.4 stepping-stone (Xie 2011)
//
// Estimates log p(D) for the TKF92 model on a given alignment +
// tree input, by running K+1 power-posterior MCMC chains over the
// Beta(α, 1.0) quantile ladder β_k = (k/K)^{1/α} and applying the
// stepping-stone product (`ts/posterior/stepping-stone.ts`).
// Reports log-ML + bootstrap SE.  Use case: Bayes-factor model
// comparison (e.g. GTR vs HKY85 once F2.1 ships).
// ============================================================

const marginalLikelihoodCommand = program.command('marginal-likelihood')
    .description('Estimate log p(D) via Xie 2011 stepping-stone marginal-likelihood (F4.4)');
applyOptionSpecs(marginalLikelihoodCommand, 'marginal-likelihood');
marginalLikelihoodCommand
    .action(async (opts) => {
        const inputPath = opts.input as string;
        const modelPath = opts.model as string;
        const K = parseInt(opts.rungs, 10);
        const alpha = parseFloat(opts.alpha);
        const numIterationsPerRung = parseInt(opts.numIterPerRung, 10);
        const burnInPerRung = parseInt(opts.burnInPerRung, 10);
        const seed = parseInt(opts.seed, 10);
        const bootstrapReplicates = parseInt(opts.bootstrapReplicates, 10);
        const priorRate = parseFloat(opts.priorRate);
        const bandWidth = opts.bandWidth === 'Infinity' ? Infinity : parseInt(opts.bandWidth, 10);
        const expansionProb = parseFloat(opts.expansionProb);
        const scaleBound = parseFloat(opts.scaleBound);
        const wantJson = !!opts.json;
        const quiet = !!opts.quiet;

        if (!fs.existsSync(inputPath)) {
            process.stderr.write(`Error: Input file not found: ${inputPath}\n`);
            process.exit(1);
        }
        if (!fs.existsSync(modelPath)) {
            process.stderr.write(`Error: Model file not found: ${modelPath}\n`);
            process.exit(1);
        }
        if (!(K >= 1)) {
            process.stderr.write(`Error: -K must be >= 1\n`);
            process.exit(1);
        }
        if (!(numIterationsPerRung > 0)) {
            process.stderr.write(`Error: --num-iter-per-rung must be > 0\n`);
            process.exit(1);
        }

        const { exponentialBranchLengthPrior } = await import('../priors');
        const { runSteppingStone } = await import('../posterior/stepping-stone');

        if (!quiet) process.stderr.write('Loading model and parsing input...\n');
        const { params, alphabet } = loadModel(modelPath, fsFileResolver, (m) => process.stderr.write(m));
        const stkContent = fs.readFileSync(inputPath, 'utf-8');
        const { history: initialHistory } = parseStockholmLenient(stkContent, alphabet);

        if (!quiet) {
            process.stderr.write(
                `Running stepping-stone with K=${K} rungs, α=${alpha}, ` +
                `${numIterationsPerRung} iter/rung (post burn-in ${burnInPerRung}), ` +
                `seed=${seed}.\n`,
            );
        }

        const t0 = Date.now();
        const res = await runSteppingStone(initialHistory, {
            seed,            // placeholder — runSteppingStone overrides per-rung
            numIterations: 0, // placeholder — overridden per-rung
            params,
            moveWeights: {
                alignSubtree: parseFloat(opts.weightAlign),
                pruneGraftAlign: parseFloat(opts.weightSpra),
                pruneGraft: parseFloat(opts.weightSpr),
                treeScale: parseFloat(opts.weightScale),
                branchSlide: parseFloat(opts.weightSlide),
                sliceBranch: parseFloat(opts.weightSliceBranch),
                slideNode: parseFloat(opts.weightSlideNode),
                slideNodeAlign: parseFloat(opts.weightSlideNodeAlign),
                reattachMtm: parseFloat(opts.weightSpraPendantMtm),
                batchReattach: parseFloat(opts.weightBatchReattach),
                timeValidSlideMtm: parseFloat(opts.weightTimevalidSlideMtm),
                timeValidSlide: parseFloat(opts.weightTimevalidSlide),
            },
            slideReach: parseFloat(opts.slideReach),
            slideDecay: parseFloat(opts.slideDecay),
            sliceWidth: parseFloat(opts.sliceWidth),
            sliceSteps: parseInt(opts.sliceSteps, 10),
            pendantTries: parseInt(opts.pendantTries, 10),
            pendantSigma: parseFloat(opts.pendantSigma),
            // F2.10 minimal-envelope features — DEFAULT-ON (2026-07-10), toggled off by --no-... flags.
            realignOnlyWhenNecessary: opts.realignOnlyWhenNecessary,
            minimalRealignEnvelope: opts.minimalRealignEnvelope,
            reattachAttach: opts.reattachAttach === 'uniform' ? 'uniform' : 'likelihood',
            reattachAttachBeta: parseFloat(opts.reattachAttachBeta),
            // BMTR (\secref{batchreattach}) tunables; reach 0 ⇒ ∞ (whole tree).
            bmtrCandidates: parseInt(opts.bmtrCandidates, 10),
            bmtrExternal: opts.bmtrExternal === 'uniform' ? 'uniform' : 'carried',
            bmtrRealign: !opts.bmtrNoRealign,
            bmtrReach: parseInt(opts.bmtrReach, 10) > 0 ? parseInt(opts.bmtrReach, 10) : Infinity,
            subtreeExpansionProb: expansionProb,
            bandWidth,
            logScaleBound: scaleBound,
            priorTerms: [exponentialBranchLengthPrior(priorRate)],
        }, {
            K, alpha,
            numIterationsPerRung,
            burnInPerRung,
            rngSeedBase: seed,
            bootstrapReplicates,
            bootstrapSeed: seed + 0x12345,
        });
        const elapsedSec = (Date.now() - t0) / 1000;

        if (wantJson) {
            process.stdout.write(JSON.stringify({
                logMarginalLikelihood: res.logMarginalLikelihood,
                logSE: res.logSE,
                K, alpha,
                numIterationsPerRung, burnInPerRung,
                seed, priorRate, bootstrapReplicates,
                elapsedSec,
                perRungAcceptanceTotals: res.perRungResults.map(r => {
                    const a = r.acceptanceCounts;
                    let acc = 0, prop = 0;
                    for (const counts of Object.values(a)) {
                        acc += counts.accepted;
                        prop += counts.proposed;
                    }
                    return { accepted: acc, proposed: prop };
                }),
                logIncrements: res.logIncrements,
                betas: res.betas,
            }, null, 2) + '\n');
        } else {
            process.stdout.write(`log p(D) = ${res.logMarginalLikelihood.toFixed(4)}`);
            if (Number.isFinite(res.logSE)) {
                process.stdout.write(` ± ${res.logSE.toFixed(4)} (bootstrap SE, ${bootstrapReplicates} replicates)`);
            }
            process.stdout.write('\n');
            if (!quiet) {
                process.stderr.write(`Elapsed: ${elapsedSec.toFixed(1)}s\n`);
            }
        }

        releaseHost();
        process.exitCode = 0;
    });

// ============================================================
// Subcommand: model-finder — F2.7 ModelFinder-style model-selection sweep
//
// For a FIXED alignment, fit a menu of substitution models × rate
// schemes on a shared BioNJ guide tree and rank them by an information
// criterion (AIC / AICc / BIC), à la IQ-TREE ModelFinder / jModelTest.
// A selection UTILITY, not a sampler.  Prints the ranked table + winner
// and can emit the winner as a JSON model hint.
// ============================================================

const modelFinderCommand = program.command('model-finder')
    .description('Rank a menu of substitution models + rate schemes for a fixed alignment by AIC/AICc/BIC (F2.7)');
applyOptionSpecs(modelFinderCommand, 'model-finder');
modelFinderCommand
    .action(async (opts) => {
        const quiet = !!opts.quiet;
        const inputPath = opts.input as string;
        if (!fs.existsSync(inputPath)) {
            process.stderr.write(`Error: alignment not found: ${inputPath}\n`);
            process.exit(1);
        }
        const {
            modelFinder, renderModelFinderTable, winnerModelHint,
            modelFinderPartitioned, renderPartitionedModelFinder, partitionedWinnerModelHint,
        } = await import('../model-finder');
        const rows = parseGappedMSA(fs.readFileSync(inputPath, 'utf-8'));
        if (rows.size < 3) {
            process.stderr.write(`Error: need at least 3 sequences to fit a tree (got ${rows.size}).\n`);
            process.exit(1);
        }
        const ic = (opts.ic as 'aic' | 'aicc' | 'bic') ?? 'bic';
        const models = opts.models
            ? String(opts.models).split(',').map((s: string) => s.trim()).filter(Boolean)
            : undefined;
        // Rate schemes: accept 'base'|'none' as the no-suffix model.
        const schemes = opts.schemes
            ? String(opts.schemes).split(',').map((s: string) => {
                const t = s.trim();
                return (t === 'base' || t === 'none' || t === '-') ? '' : t;
            })
            : undefined;
        const seqType = opts.seqType as ('nucleotide' | 'amino-acid' | undefined);
        const gammaCategories = opts.gammaCategories !== undefined
            ? parseInt(String(opts.gammaCategories), 10) : undefined;
        const sweepOpts = { ic, models, rateSchemes: schemes, seqType, gammaCategories };
        const partitionSpec = opts.partition ? String(opts.partition) : undefined;

        if (partitionSpec) {
            // ---- Per-partition selection (F2.7 per-partition increment) ----
            if (!quiet) process.stderr.write(`Fitting model menu PER partition on ${rows.size} sequences (this can take a while)...\n`);
            let pres;
            try {
                pres = modelFinderPartitioned(rows, partitionSpec, sweepOpts);
            } catch (e) {
                process.stderr.write(`Error: ${e instanceof Error ? e.message : String(e)}\n`);
                process.exit(1);
                return;
            }
            if (opts.tsv) {
                const icName = pres.ic.toUpperCase();
                process.stdout.write(['partition', 'rank', 'model', 'k', 'lnL', icName, `d${icName}`].join('\t') + '\n');
                for (const part of pres.partitions) {
                    part.result.ranked.forEach((f, i) => {
                        process.stdout.write([
                            part.name, i + 1, f.name, f.k, f.logL.toFixed(3), f.ic.toFixed(3), f.deltaIC.toFixed(3),
                        ].join('\t') + '\n');
                    });
                }
            } else {
                process.stdout.write(renderPartitionedModelFinder(pres));
            }
            if (opts.emitModel) {
                fs.writeFileSync(String(opts.emitModel), JSON.stringify(partitionedWinnerModelHint(pres), null, 2) + '\n');
                if (!quiet) process.stderr.write(`Per-partition winner hints written to ${opts.emitModel}\n`);
            }
            process.exitCode = 0;
            return;
        }

        if (!quiet) process.stderr.write(`Fitting model menu on ${rows.size} sequences (this can take a while)...\n`);
        let res;
        try {
            res = modelFinder(rows, sweepOpts);
        } catch (e) {
            process.stderr.write(`Error: ${e instanceof Error ? e.message : String(e)}\n`);
            process.exit(1);
            return;
        }

        if (opts.tsv) {
            const icName = res.ic.toUpperCase();
            process.stdout.write(['rank', 'model', 'k', 'lnL', icName, `d${icName}`].join('\t') + '\n');
            res.ranked.forEach((f, i) => {
                process.stdout.write([
                    i + 1, f.name, f.k, f.logL.toFixed(3), f.ic.toFixed(3), f.deltaIC.toFixed(3),
                ].join('\t') + '\n');
            });
        } else {
            process.stdout.write(renderModelFinderTable(res));
        }

        if (opts.emitModel) {
            fs.writeFileSync(String(opts.emitModel), JSON.stringify(winnerModelHint(res), null, 2) + '\n');
            if (!quiet) process.stderr.write(`Winner hint written to ${opts.emitModel}\n`);
        }
        process.exitCode = 0;
    });

const calibrateWeightsCommand = program.command('calibrate-weights')
    .description('Tune a fixed move-class weighting by topology mixing (topology trace-ESS), from reference alignments or model simulation');
applyOptionSpecs(calibrateWeightsCommand, 'calibrate-weights');
calibrateWeightsCommand
    .action(async (opts) => {
        const quiet = !!opts.quiet;
        const cfg = parseOptions(opts, 'calibrate-weights') as Record<string, unknown>;
        const log = (m: string) => { if (!quiet) process.stderr.write(m); };
        setGpuPolicy('neither');   // many short CPU chains; topology ESS is wall-clock-free

        // Model: -m JSON, else a built-in model for --alphabet (protein ⇒ LG).
        let params, alphabet;
        try {
            if (cfg.model) {
                ({ params, alphabet } = loadModel(String(cfg.model), fsFileResolver, log));
            } else {
                ({ params, alphabet } = buildModellessParams(String(cfg.alphabet ?? 'protein')));
            }
        } catch (e) {
            process.stderr.write(`Error building model: ${e instanceof Error ? e.message : String(e)}\n`);
            process.exit(1); return;
        }

        const { calibrateWeights, referenceFixture, simulatedFixtureSet, calibratedWeightsArtifact } = await import('../calibrate-weights');
        const fixtures: CalibFixture[] = [];

        // Reference alignments (comma-separated) and/or simulated fixtures.
        const inputList = cfg.input ? String(cfg.input).split(',').map(s => s.trim()).filter(Boolean) : [];
        for (const path of inputList) {
            if (!fs.existsSync(path)) { process.stderr.write(`Error: alignment not found: ${path}\n`); process.exit(1); return; }
            const rows = parseGappedMSA(fs.readFileSync(path, 'utf-8'));
            if (rows.size < 3) { process.stderr.write(`Error: ${path} has < 3 sequences.\n`); process.exit(1); return; }
            try { fixtures.push(referenceFixture(path.replace(/^.*\//, ''), rows, params, alphabet)); }
            catch (e) { process.stderr.write(`Error building fixture from ${path}: ${e instanceof Error ? e.message : String(e)}\n`); process.exit(1); return; }
        }
        if (cfg.simulate) {
            const leafCounts = String(cfg.simLeaves ?? '8,12').split(',').map(s => parseInt(s.trim(), 10)).filter(n => n >= 3);
            log(`Simulating ${leafCounts.length}×${cfg.simFixtures ?? 1} fixture(s) from the model (leaf counts ${leafCounts.join(',')})...\n`);
            fixtures.push(...simulatedFixtureSet(params, alphabet, {
                leafCounts, perCount: Number(cfg.simFixtures ?? 1),
                seed: Number(cfg.seed ?? 20260712), branchScale: Number(cfg.simBranchScale ?? 0.4),
            }));
        }
        if (fixtures.length === 0) {
            process.stderr.write('Error: no fixtures — pass --input <msa>[,<msa>...] and/or --simulate.\n');
            process.exit(1); return;
        }

        const grid = String(cfg.grid ?? '1,1.5,2,3,4,6').split(',').map(s => parseFloat(s.trim())).filter(x => Number.isFinite(x) && x > 0);
        const iterations = Number(cfg.iterations ?? 20000);
        const reps = Number(cfg.reps ?? 3);
        log(`Calibrating topology weight over grid [${grid.join(', ')}] on ${fixtures.length} fixture(s), ${iterations} iters × ${reps} reps (objective: topology trace-ESS)...\n`);

        let res;
        try {
            res = await calibrateWeights(fixtures, { topologyGrid: grid, iterations, reps, seed: Number(cfg.seed ?? 20260712), log });
        } catch (e) {
            process.stderr.write(`Error during calibration: ${e instanceof Error ? e.message : String(e)}\n`);
            process.exit(1); return;
        }

        // Report (stdout): the objective is topoESS; esjd/accept are diagnostics.
        process.stdout.write('\nC_topology   topoESS   (esjd)   accept%   frozen%\n');
        for (const p of res.ranked) {
            process.stdout.write(
                `${p.topologyWeight.toFixed(2).padStart(9)}   ${p.topoESS.toFixed(1).padStart(6)}   ${p.topoESJD.toFixed(3).padStart(6)}   ${(p.topoAccept * 100).toFixed(1).padStart(6)}   ${(p.frozenFrac * 100).toFixed(0).padStart(6)}\n`);
        }
        process.stdout.write(`\nBest: C_topology = ${res.best.topologyWeight} (topology trace-ESS ${res.best.topoESS.toFixed(1)})\n`);
        if (res.optimumAtEdge) process.stdout.write('WARNING: optimum at the grid edge — widen --grid to confirm the peak.\n');

        if (cfg.emitWeights) {
            fs.writeFileSync(String(cfg.emitWeights), JSON.stringify(calibratedWeightsArtifact(res), null, 2) + '\n');
            log(`Calibrated weights written to ${cfg.emitWeights} (load with: mcmc --weights ${cfg.emitWeights})\n`);
        }
        process.exitCode = 0;
    });

// #159: only parse argv when this file IS the entry script, NOT when imported
// (e.g. by the drift-guard test, which enumerates `program`'s options).  Keyed on
// `process.argv[1]` (the run script) rather than an env var, so it stays correct
// for a CLI subprocess SPAWNED by a test (which inherits JEST_WORKER_ID but runs
// `tsx ts/cli/evolmoves.ts …`, so argv[1] is this file).
const _entry = process.argv[1] ?? '';
if (/[\\/]evolmoves\.(ts|js|mjs|cjs)$/.test(_entry) || _entry.endsWith('evolmoves')) {
    program.parse(process.argv);
}
