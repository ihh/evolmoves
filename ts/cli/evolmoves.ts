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

import { Util } from '../mathutil';
import { Command } from 'commander';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import { execSync } from 'child_process';
import { Alphabet, indexOfResidue, parseAlphabet, ALPHABET_PRESETS } from '../sequence';
import { tokenizeCodonRow, codonAlphabet } from '../substmodels/codon';
import { alphabetKind, autoPickProposalModel, proposalModelByName, proposalModelRegistry } from '../proposal-models';
import { History, parseStockholm, historyToStockholm, isValidHistory, suppressDegree2Nodes } from '../history';
import { extendedObservedAlphabet, decodeResidue, InputTolerance, ExtendedAlphabet } from '../iupac';
import { TKF92Params, TKF92IndelParams, tkf92ParamsFromState } from '../tkf';
import { DenseRateMatrix, BlockyRateMatrix, denseRateMatrixFromJSON, blockyRateMatrixFromJSON, alphabetFromModelJSON } from '../submat';
import { MCMCMoveWeights } from '../mcmc-runner';
import { runMCMC, MCMCConfig, buildTargetConfig,
    MODE1_TOPOLOGY_MOVES, MODE1_BRANCH_LENGTH_MOVES, MODE2_NATIVE_TOPOLOGY_MOVES, ALIGNMENT_MOVES } from '../mcmc-runner';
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
} from '../diagnostics';
import { releaseHost } from '../webgpu/host';
import { setGpuPolicy } from '../gpu-policy';
import { initialAlignmentPipelineAuto } from '../wasm/fsa-wasm';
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
import {
    detectFormat as detectInputFormat, stockholmHasTree, splitCombinedFastaNewick,
    historyFromTreelessInput, type DataFormat, type WarmInitModelParams,
} from '../io/warm-init-input';
import { parseGappedMSA, scoreMSA } from '../msa-score';
import {
    posteriorPredictiveCheck, renderPosteriorPredictiveTSV,
    renderPosteriorPredictiveHTML,
} from '../postproc/posterior-predictive';
import { mersenneTwisterRNG, seededRNG } from '../rng';
import { buildRaserPerSiteConfig, raserPerSiteNuPosterior, accumulateRaserShiftReport, SITE_NU_CLASS_SLOT } from '../substmodels/raser-persite';
import { CommandName, optionSpecsFor, parseOptions } from '../options-spec';

// ============================================================
// Model loading
// ============================================================

interface ModelJSON {
    /** Single-character-token STRING (legacy: DNA/protein) or an ARRAY of
     *  (possibly multi-char) token strings (F2.3 codon models — prefix-code
     *  checked by {@link alphabetFromModelJSON}). */
    alphabet: string | string[];
    insrate?: number;
    delrate?: number;
    insextprob?: number;
    delextprob?: number;
    subrate?: Record<string, Record<string, number>>;
    submat?: Record<string, Record<string, number>>;
    rootprob?: Record<string, number>;
    /** Empirical profile-mixture (e.g. LG+C10/C20/C60): each component shares
     *  the alphabet but carries its own subrate, rootprob, and weight.  Loaded
     *  via `blockyRateMatrixFromJSON` into a block-diagonal `BlockyRateMatrix`. */
    mixture?: Array<{
        weight: number;
        subrate: Record<string, Record<string, number>>;
        rootprob?: Record<string, number>;
    }>;
}

export function loadModel(modelPath: string, fileResolver: FileResolver = fsFileResolver): { params: TKF92Params; alphabet: Alphabet } {
    const raw = fileResolver(modelPath);
    const json: ModelJSON = JSON.parse(raw);

    // Alphabet: string (single-char tokens, byte-identical legacy path) or an
    // array of multi-char tokens (F2.3 codons; prefix-code validated).
    const alphabet: Alphabet = alphabetFromModelJSON(json.alphabet);
    // Profile-mixture models (LG+CK) load as a block-diagonal BlockyRateMatrix;
    // single-component models as a DenseRateMatrix.
    let sub = json.mixture ? blockyRateMatrixFromJSON(json) : denseRateMatrixFromJSON(json);

    // #163: interpret an empirical single-matrix input in the unit-rate convention
    // (\secref{paramprior}) — branch lengths are then expected-substitutions-per-site
    // and GTR seeding (\secref{subparam}) reproduces the matrix exactly.  No-op
    // (bit-identical) for an already-unit-rate matrix like LG (|rate−1| ≈ 2e-16);
    // only a genuinely non-unit-rate user matrix is rescaled, with a note.  (Mixture
    // inputs keep their per-block scale for now — see follow-up.)
    if (sub instanceof DenseRateMatrix) {
        const M = sub.getMatrix(), pi = sub.getEqmProbs(), k = pi.length;
        let rate = 0;
        for (let i = 0; i < k; i++) rate -= pi[i] * (M.get([i, i]) as number);
        if (Number.isFinite(rate) && rate > 0 && Math.abs(rate - 1) > 1e-9) {
            const norm = new DenseRateMatrix(sub.getAlphabetMapping(), pi);
            for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
                if (i !== j) norm.setRate(i, j, (M.get([i, j]) as number) / rate);
            }
            norm.setNegativeDiagonal();
            sub = norm;
            process.stderr.write(
                `Note: input substitution matrix had expected rate ${rate.toFixed(4)} ≠ 1; ` +
                `rescaled to unit rate so branch lengths are expected-substitutions-per-site (#163).\n`,
            );
        }
    }

    const lambda = json.insrate ?? 0.01;
    let mu = json.delrate ?? lambda * 1.1;
    const r = json.insextprob ?? json.delextprob ?? 0.5;

    // TKF92 requires lambda < mu (strict inequality for finite-length sequences)
    if (lambda >= mu) {
        mu = lambda * 1.1;
        process.stderr.write(
            `Warning: insrate (${json.insrate}) >= delrate (${json.delrate}); ` +
            `adjusted delrate to ${mu.toFixed(6)} (TKF92 requires lambda < mu)\n`
        );
    }

    const indel: TKF92IndelParams = { lambda, mu, r };
    return { params: { sub, indel }, alphabet };
}

/** Resolve an `--alphabet` spec to an Alphabet: a preset name (dna/rna/protein/codon) or a custom set
 *  parsed by the shared {@link parseAlphabet} (plain chars, or comma-separated tokens). */
function resolveAlphabet(spec: string): Alphabet {
    const s = spec.trim().toLowerCase();
    if (s === 'codon' || s === 'codons') return codonAlphabet();
    if (ALPHABET_PRESETS[s]) return parseAlphabet(ALPHABET_PRESETS[s]);
    return parseAlphabet(spec);
}

/** Guess a single-character alphabet (dna | rna | protein) from a Stockholm alignment's residues, for
 *  the no-`-m`, no-`--alphabet` case. Any amino-acid-only letter ⇒ protein; U-without-T ⇒ rna; else dna.
 *  (Codon/token alphabets can't be told from DNA by residue set, so they need an explicit --alphabet.) */
function detectAlphabet(stkContent: string): string {
    const letters = new Set<string>();
    for (const line of stkContent.split(/\r?\n/)) {
        if (!line || line.startsWith('#') || line.startsWith('//')) continue;
        const m = line.match(/^\S+\s+(.+)$/);   // "name   SEQ"
        if (!m) continue;
        for (const c of m[1].toUpperCase()) if (c >= 'A' && c <= 'Z') letters.add(c);
    }
    if ('DEFHIKLMPQRSVWY'.split('').some((c) => letters.has(c))) return 'protein';
    if (letters.has('U') && !letters.has('T')) return 'rna';
    return 'dna';
}

/** Build model parameters WITHOUT a -m file: the alphabet from `--alphabet`, the substitution matrix
 *  from a built-in proposal-ready model (auto-picked by alphabet, or `--subst-model`), and default
 *  TKF92 indel rates.  The substitution matrix is a CONSTANT proposal Q (uniform equilibrium for the
 *  parametric models); v1 does not yet re-fit equilibrium from the data (see warm-init / Phase 4b+). */
function buildModellessParams(alphabetSpec: string, substModel?: string): { params: TKF92Params; alphabet: Alphabet } {
    const alphabet = resolveAlphabet(alphabetSpec);
    const kind = alphabetKind(alphabet);
    const known = proposalModelRegistry.map((m) => m.name).join(', ');
    const model = substModel ? proposalModelByName(substModel) : autoPickProposalModel(kind);
    if (substModel && !model) {
        throw new Error(`--subst-model '${substModel}' is not a known built-in model. Available: ${known}.`);
    }
    if (!model) {
        throw new Error(`No built-in substitution model for --alphabet '${alphabetSpec}' (kind '${kind}'). Pass -m <model.json>, or --subst-model <one of: ${known}>.`);
    }
    const uniform = new Array(alphabet.length).fill(1 / alphabet.length);
    const sub = model.buildProposalQ({ alphabet, observedFreqs: uniform });
    const indel: TKF92IndelParams = { lambda: 0.01, mu: 0.011, r: 0.5 };
    return { params: { sub, indel }, alphabet };
}

/**
 * True iff the model alphabet is a multi-character-token (F2.3 codon) alphabet —
 * i.e. at least one alphabet token spans more than one character.  The kernel is
 * alphabet-agnostic (integer SymIndex sequences), so a codon model runs through
 * the same moves/likelihood as a protein model; only the input PARSE and the
 * output WRITE need the per-column codon tokenizer, which the CLI wires when this
 * is true.  (An earlier `assertSingleCharAlphabet` guard blocked codon models at
 * the `mcmc`/`init` entry points; it was removed once the token-aware parse +
 * output round-trip landed.)
 */
function isMultiCharAlphabet(alphabet: Alphabet): boolean {
    return alphabet.some(tok => tok.length !== 1);
}

/**
 * Build the extended observed alphabet + tolerant decoder for an input
 * (ts/iupac.ts), plus (for a multi-char codon alphabet) the per-column
 * `tokenizeRow` splitter.  Use `ext.alphabet` everywhere the base alphabet was
 * passed to parsers / writers so degenerate/wildcard codes get valid indices and
 * round-trip on output; pass `decodeChar` (+ `tokenizeRow`) to `parseStockholm`.
 *
 * SINGLE-CHAR path (protein/DNA): `decodeChar` decodes one CHARACTER (lowercase
 * inserts uppercase, IUPAC degenerate codes → multi-one-hot wildcards, unknowns →
 * wildcard in lenient mode / throw in strict); `tokenizeRow` is undefined so
 * parseMSA falls back to one-char-per-column (byte-identical legacy behaviour).
 *
 * MULTI-CHAR path (codons): `tokenizeRow` = {@link tokenizeCodonRow} splits a row
 * into whole-codon columns (`'TTT'`, a `'---'` gap column, a `'***'` placeholder
 * column).  `decodeChar` then decodes one whole TOKEN: an all-gap-char token
 * (e.g. `'---'`) → -1 (gap) — this fixes the footgun where the default
 * per-character `decodeResidue` would compare a 3-char token against a 1-char gap
 * char and never see the gap; otherwise the codon token is looked up in the
 * extended (codon) alphabet, with `'?'` as the lenient wildcard.
 */
function tolerantInput(baseAlph: Alphabet, strict: boolean): {
    ext: ExtendedAlphabet; decodeChar: (c: string) => number;
    tokenizeRow?: (row: string) => string[];
} {
    const ext = extendedObservedAlphabet(baseAlph);
    const mode: InputTolerance = strict ? 'strict' : 'lenient';
    if (!isMultiCharAlphabet(baseAlph)) {
        return { ext, decodeChar: (c: string) => decodeResidue(c, ext, mode) };
    }
    // Codon (multi-char-token) path: decode a whole per-column TOKEN.
    const GAP_CHARS = new Set(['-', '.', '~']);
    const decodeToken = (tok: string): number => {
        // A gap column is a run of gap characters (e.g. '---'); map to -1 so
        // parseMSA drops it from the ungapped sequence but still lays a column.
        if (tok.length > 0 && [...tok].every(ch => GAP_CHARS.has(ch))) return -1;
        // Otherwise a residue codon (or the synthetic '?' wildcard): index it in
        // the extended alphabet.  decodeResidue's single-char gap short-circuit
        // never fires for a >1-char codon token, so this is the codon lookup.
        return decodeResidue(tok, ext, mode);
    };
    return { ext, decodeChar: decodeToken, tokenizeRow: (row: string) => tokenizeCodonRow(row) };
}

/** Lenient tolerant `parseStockholm` for read-only consumers of sample traces
 *  (consensus / posterior-predictive / launch): a trace written by `mcmc` may
 *  carry IUPAC degenerate residues, so parse against the extended alphabet with
 *  the lenient decoder rather than silently dropping those rows. */
function parseStockholmLenient(content: string, baseAlph: Alphabet): ReturnType<typeof parseStockholm> {
    const { ext, decodeChar } = tolerantInput(baseAlph, false);
    return parseStockholm(content, ext.alphabet, '-', decodeChar);
}

/**
 * After parsing, count IUPAC degenerate / wildcard leaf observations (symbol
 * index >= baseSize) and note them.  All three Felsenstein tiers (TS, WASM,
 * WGSL) decode them to multi-one-hot leaves via the shared `buildObservationMap`
 * observation table, so this is purely informational.
 */
function noteDegenerate(history: History, ext: ExtendedAlphabet, quiet: boolean): number {
    let n = 0;
    for (const seq of history.seqs.values())
        for (const s of seq) if (s >= ext.baseSize) n++;
    if (n > 0 && !quiet) process.stderr.write(
        `Tolerant input: ${n} IUPAC degenerate/wildcard residue(s) decoded to multi-one-hot leaf observations.\n`);
    return n;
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
    return parsed as RunManifest;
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
function applyOptionSpecs(cmd: Command, command: CommandName): Command {
    for (const s of optionSpecsFor(command)) {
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
    nnLogTrajectories?: string;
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
    adaptWeights: boolean; adaptWeightsInterval: number; adaptWeightsGain: number;
    adaptObjective: 'esjd' | 'mixed';
    slideReach: number; slideDecay: number; sliceWidth: number; sliceSteps: number;
    pendantTries: number; pendantRate: number;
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
        noteDegenerate(history, ext, quiet);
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
        // Mode-b's per-family alignment block scores ONLY the local terms (no
        // operator-stripped global override is added — that Seam-1 composition is
        // Mode-a only), so a factor-override plugin would have its block silently
        // score base TKF92 while the global sweep scores the override — a wrong
        // joint target.  Refuse override sharing under --shared-tree.
        if (sharedTerms.some((t) => (t.likelihoodFactorOverrides?.size ?? 0) > 0)) {
            return refuse(
                '--families --shared-tree does not yet support the factor-override plugins ' +
                '(MixFrag / MixDom / TKF-DP); the shared-tree per-family block does not score under the ' +
                'shared override (Seam-1 composition is Mode-a only).  Drop --shared-tree (run shared-parameters / separate trees) or the override plugin.');
        }
        let collection;
        try { ({ collection } = buildSharedTreeCollection(families)); }
        catch (e) { return refuse((e as Error).message); }
        const d = buildMultiFamilyDefault(families, sharedTerms, params, undefined, overrideGlobalSlots);   // param-sharing linkage + terms
        const topoMoves = Math.max(0, parseInt(String(opts.sharedTopologyMoves ?? '0'), 10) || 0);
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
    const result = await runMultiFamilyMCMC(d.collection, famConfig, { linkage: d.linkage });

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
        // Parse options.  `parseOptions` does the per-option scalar coercion
        // (kind/choices-driven, web-readiness §8); cross-option derivations and
        // single-option clamps stay here (§8.3).  `cfg` reproduces the previous
        // inline parseInt / parseFloat / enum-fallback / `!!` exactly.
        const cfg = parseOptions(opts) as unknown as McmcOptions;
        // Compute backend (opt-in GPU). Default OFF ⇒ CPU/WASM (f64): bit-exact + reproducible, so a run is a
        // wasm-f64 (verifiable) ledger chain. --gpu selects WebGPU/WGSL (f32): faster on large alignments but
        // NOT bit-reproducible ⇒ a gpu-f32 (statistical) chain. The backend honestly determines the tier.
        const useGpu = !!opts.gpu;
        setGpuPolicy(useGpu ? 'both' : 'neither');
        if (!opts.quiet) process.stderr.write(useGpu
            ? 'Compute backend: GPU (WebGPU/WGSL f32) — faster on large data, NOT bit-reproducible → ledger tier gpu-f32.\n'
            : 'Compute backend: CPU/WASM (f64) — bit-exact & reproducible → ledger tier wasm-f64.\n');
        if (useGpu && opts.ledgerTier === 'wasm-f64') process.stderr.write('Note: --gpu output is not bit-exact; its ledger tier is gpu-f32 regardless of --ledger-tier.\n');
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
        if (opts.masco) {
            if (opts.replica) { process.stderr.write('Error: --masco is single-chain only (not --replica).\n'); process.exit(1); }
            if (opts.traitCtmc) { process.stderr.write('Error: --masco is not combinable with --trait-ctmc — the trait-CTMC likelihood factor does not yet compose with the time-tree. Supply demes via --masco-deme-data instead.\n'); process.exit(1); }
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
        if (iterations <= 0) {
            process.stderr.write(`Error: --iterations must be positive\n`);
            process.exit(1);
        }
        if (thinning <= 0) {
            process.stderr.write(`Error: --thinning must be positive\n`);
            process.exit(1);
        }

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
                opts,
                { inputAbsPath, modelAbsPath, ...(leafAnnotationAbsPaths.length > 0 ? { leafAnnotationAbsPaths } : {}) },
                { outputAbsPath, traceAbsPath },
            );
            if (!quiet) process.stderr.write(`Wrote run manifest to ${manifestPath}\n`);
        }

        // Load model (from -m), or build a modelless default (alphabet + built-in substitution model +
        // default indel rates) when only --alphabet is given.
        if (!quiet) process.stderr.write(modelPath ? 'Loading model...\n' : 'Building model from alphabet + built-in substitution model...\n');
        let params: TKF92Params, alphabet: Alphabet;
        try {
            if (modelPath) {
                ({ params, alphabet } = loadModel(modelPath, fileResolver));
            } else {
                let spec = (opts.alphabet as string | undefined) || undefined;
                if (!spec) {
                    spec = detectAlphabet(fileResolver(inputPath));
                    if (!quiet) process.stderr.write(`Auto-detected alphabet: ${spec}\n`);
                }
                ({ params, alphabet } = buildModellessParams(spec, opts.substModel as string | undefined));
            }
        } catch (e) {
            process.stderr.write(`Error: ${(e as Error).message}\n`);
            process.exit(1);
        }
        if (!quiet && isMultiCharAlphabet(alphabet)) process.stderr.write(
            `Multi-character-token (codon) alphabet detected (${alphabet.length} tokens); ` +
            `parsing input with the per-column codon tokenizer.\n`);

        // #145B: optional pluggable final target.  The chain PROPOSES with -m
        // (cheap) but ACCEPTS against this substitution model (substitution-only
        // swap; indel terms stay -m's).  Lets a cheap LG-proposal chain sample a
        // mixture (e.g. LG+C10) posterior without paying the mixture Forward in
        // the proposal — the accept rescores only changed columns (column memo).
        let finalTarget: MCMCConfig['finalTarget'];
        if (opts.finalTarget) {
            const ftModel = loadModel(opts.finalTarget, fileResolver);
            if (ftModel.alphabet.join('') !== alphabet.join('')) {
                process.stderr.write(`Error: --final-target alphabet '${ftModel.alphabet.join('')}' must match -m alphabet '${alphabet.join('')}'.\n`);
                process.exit(1);
            }
            const { makeSubstitutionSwapTarget } = await import('../substitution-swap-target');
            const label = path.basename(opts.finalTarget).replace(/\.json$/i, '');
            finalTarget = makeSubstitutionSwapTarget(ftModel.params.sub, label);
            if (!quiet) process.stderr.write(
                `Final target: substitution rescored under '${label}'; proposal + indel terms from '${modelPath ? path.basename(modelPath) : `built-in (${opts.alphabet})`}'.\n`);
        }

        if (!quiet) process.stderr.write('Parsing input alignment...\n');
        const stkContent = fileResolver(inputPath);
        // Tree-less input is accepted (like the web app): a Stockholm alignment with a `#=GF NH` tree
        // takes the standard parse; a tree-less Stockholm or an aligned FASTA warm-initialises a BioNJ
        // starting tree from the alignment-implied distances (the same warm-start `evolmoves init` /
        // the web app use), seeded with THIS run's model params.
        const inputFormat = detectInputFormat(stkContent);
        // `ext`/`decodeChar` are also consumed downstream (output writing, degenerate reporting), so build
        // the tolerant decoder unconditionally here regardless of which parse branch runs.
        const { ext, decodeChar, tokenizeRow } = tolerantInput(alphabet, strictInput);
        let initialHistory: History;
        if (inputFormat === 'stockholm' && stockholmHasTree(stkContent)) {
            ({ history: initialHistory } = parseStockholm(stkContent, ext.alphabet, '-', decodeChar, tokenizeRow));
            noteDegenerate(initialHistory, ext, quiet);
        } else if (inputFormat === 'stockholm' || inputFormat === 'fasta') {
            // No tree in the input — build a BioNJ starting tree from the alignment.
            let body = stkContent;
            const format: DataFormat = inputFormat;
            if (inputFormat === 'fasta') {
                const split = splitCombinedFastaNewick(stkContent);
                body = split.fasta;
                if (split.newick && !quiet) process.stderr.write(
                    'Note: an embedded Newick tree was found but is ignored here — a BioNJ starting tree is ' +
                    'built instead. Use `evolmoves init --newick <tree>` to seed a specific tree.\n');
            }
            // Seed the BioNJ distance step with this run's model params (indel rates + representative Q/π).
            const reprQ = params.sub.getRepresentativeDense();
            const A = reprQ.getSize();
            const qMat = reprQ.getMatrix();
            const warmModel: WarmInitModelParams = {
                lambda: params.indel.lambda, mu: params.indel.mu, r: params.indel.r,
                Qsub: Array.from({ length: A }, (_, i) =>
                    Array.from({ length: A }, (_, j) => qMat.get([i, j]) as number)),
                pi: reprQ.getEqmProbs(),
            };
            let res: { history: History } | { needs: 'tree' };
            try {
                res = historyFromTreelessInput(body, format, alphabet, warmModel);
            } catch (e) {
                process.stderr.write(`Error: could not parse the tree-less alignment: ${(e as Error).message}\n`);
                process.exit(1);
            }
            if ('needs' in res) {
                process.stderr.write(
                    'Error: the input sequences are not aligned (unequal lengths), so a starting tree cannot ' +
                    'be built directly. Align them first, or run `evolmoves init -i <sequences.fa> -m ' +
                    '<model.json>` to build an initial alignment + tree via the warm-start (FSA) pipeline, ' +
                    'then run `mcmc` on its output.\n');
                process.exit(1);
            }
            if (!quiet) process.stderr.write('No tree in input — warm-initialising a BioNJ starting tree.\n');
            initialHistory = res.history;
        } else {
            process.stderr.write(
                `Error: unrecognised input format for '${inputPath}'. Provide a Stockholm alignment ` +
                '(optionally with a #=GF NH tree) or an aligned FASTA. A bare Newick tree needs a companion ' +
                'alignment; unaligned sequences need `evolmoves init` first.\n');
            process.exit(1);
        }

        // Mode-1 un-rooting: merge out the bifurcating (degree-2) root so topology
        // moves operate on the unrooted tree — NNI reaches the edge it otherwise hides,
        // and root-slides vanish.  Done HERE (before prior terms + time-tree setup) so
        // terms/config/roots are all built against the suppressed history (suppressing
        // later, e.g. inside runMCMC, would leave caller-built terms referencing the
        // removed root).  Mode-2 (--time-tree) keeps its meaningful dated root.
        if (!opts.timeTree) {
            const before = GetTreeNodes(initialHistory.tree).size;
            initialHistory = suppressDegree2Nodes(initialHistory);
            const removed = before - GetTreeNodes(initialHistory.tree).size;
            if (!quiet && removed > 0) {
                process.stderr.write(`Un-rooted (untimed) tree: merged out ${removed} degree-2 node(s) → unrooted (degree-3) topology.\n`);
            }
        }

        if (!isValidHistory(initialHistory)) {
            process.stderr.write('Warning: Input history failed validation\n');
        }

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
            // --masco is self-contained: it loads its own deme TSV.  (We do NOT reuse a
            // --trait-ctmc-supplied annotation, because running the trait-CTMC likelihood factor
            // alongside Mode-2 is a separate, currently-unsupported combination — the trait factor
            // reads a rate slot the Mode-2 resumeExtra path does not initialize, trait-ctmc.ts:269.)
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

        // Input summary (model-independent).  The initial log-likelihood + the
        // "Running …" line are printed AFTER the sampling terms are assembled (#164),
        // so the reported LL is for the FOLDED model the chain actually runs (base
        // params + the terms' initial sampled state), not the raw base model.
        if (!quiet) {
            const nNodes = GetTreeNodes(initialHistory.tree).size;
            const nBranches = initialHistory.tree.size;
            process.stderr.write(`Input: ${nNodes} nodes, ${nBranches} branches\n`);
        }

        // Set up trace file (synchronous fd; written live during the run via
        // the runner's onThinnedSample hook, see below).
        let traceFd: number | null = null;
        if (tracePath) {
            traceFd = fs.openSync(tracePath, 'w');
            writeTraceHeader(traceFd);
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
        const resolved: AnalysisResolvedInputs = { finalTarget, mascoDemes, bdmmTypes, mixfragContent, sampleMixfragContent };
        // Captured via onSetup so the post-run adapted-move-mix report can show initial → final %.
        let capturedMoveWeights: MCMCMoveWeights | undefined;
        const hooks: AnalysisHooks = {
            log: (m) => process.stderr.write(m),
            fail: (): never => process.exit(1),
            onSetup: (s) => { capturedMoveWeights = s.moveWeights; },
            onThinnedSample: (traceFd !== null && !opts.replica)
                ? (h: History, ll: number, _lp: number, it: number) =>
                    writeTraceRow(traceFd!, it + 1, ll, treeHeight(h), totalTreeLength(h), totalAlignmentLength(h), 0, 0, 0)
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
                subtreeExpansionProb: expansionProb, bandWidth, thinning, burnIn,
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
        let abCut = 0;
        if (autoBurn) {
            const ab = autoBurnIn(result.logLikelihoodThinned);
            abCut = Math.min(ab.burnIn, result.logLikelihoodThinned.length);
            if (!quiet) {
                const iterAtCut = (abCut + 1) * thinning + burnIn;
                process.stderr.write(
                    `Auto burn-in: discarding first ${abCut} of ` +
                    `${result.logLikelihoodThinned.length} thinned records ` +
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
            const needRewrite = opts.replica || abCut > 0;
            if (needRewrite) {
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
            const haveLL = result.logLikelihoodThinned.length === result.sampledHistories.length;
            for (let i = abCut; i < result.sampledHistories.length; i++) {
                const extraGF: Array<[string, string]> = haveLL
                    ? [['logL', result.logLikelihoodThinned[i].toString()]]
                    : [];
                recs.push(historyToStockholm(result.sampledHistories[i], ext.alphabet, '-', '*', extraGF));
            }
            fs.writeFileSync(samplesPath, recs.join(''));
            if (!quiet) process.stderr.write(`Wrote ${recs.length} thinned samples to ${samplesPath}\n`);
        }

        // Per-site RASER report (\secref{raserpersite}): the per-site ν̄ / P(ν>0) empirical-Bayes
        // site posterior (weight-based, deterministic) + the shift-branch report, from the FINAL
        // state.  Trace-averaged rendering through the shared OutputType→renderer plumbing is the
        // EvolBrew follow-on (codon-site-ω is in the same state — neither yet writes from the trace).
        if (opts.sampleRaserPersite && result.finalExtra.has(SITE_NU_CLASS_SLOT)) {
            const rpNuGrid = opts.raserPersiteNuGrid ? String(opts.raserPersiteNuGrid).split(',').map((x: string) => parseFloat(x.trim())) : undefined;
            const rpCfg = buildRaserPerSiteConfig(params, {
                gammaK: parseInt(opts.raserClasses, 10), gammaAlpha: parseFloat(opts.raserAlpha),
                nuGrid: rpNuGrid, gridSize: parseInt(opts.raserPersiteGrid, 10), dirichletConc: parseFloat(opts.raserPersiteConc),
            });
            const rpPost = raserPerSiteNuPosterior(rpCfg, result.finalHistory, result.finalExtra);
            const rpShift = accumulateRaserShiftReport(rpCfg, [{ history: result.finalHistory, extra: result.finalExtra }], mersenneTwisterRNG(parseInt(opts.seed, 10) + 777), 16);
            const rpKeys = [...rpPost.nuMean.keys()];
            let rpShifting = 0; for (const p of rpPost.pShifting.values()) if (p > 0.5) rpShifting += 1;
            if (!quiet) process.stderr.write(`RASER per-site (\\secref{raserpersite}): ${rpShifting}/${rpKeys.length} site(s) with P(ν>0) > 0.5 (candidate rate-shifting); per-site ν̄ + shift-branch report from the final state.\n`);
            const rpOut = opts.output as string | undefined;
            if (rpOut) {
                const rpLines = ['site\tnu_mean\tp_shifting\tmax_branch_shift'];
                rpKeys.forEach((k, i) => {
                    const bs = rpShift.perBranch.get(k); let mx = 0; if (bs) for (const p of bs.values()) mx = Math.max(mx, p);
                    rpLines.push(`${i}\t${(rpPost.nuMean.get(k) ?? 0).toFixed(4)}\t${(rpPost.pShifting.get(k) ?? 0).toFixed(4)}\t${mx.toFixed(4)}`);
                });
                fs.writeFileSync(`${rpOut}.raser-persite.tsv`, rpLines.join('\n') + '\n');
                if (!quiet) process.stderr.write(`Wrote per-site RASER report to ${rpOut}.raser-persite.tsv\n`);
            }
        }

        const outputHistory = result.finalHistory;

        if (!quiet) {
            process.stderr.write(`Done in ${(elapsed / 1000).toFixed(1)}s\n`);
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
        const outputStk = historyToStockholm(outputHistory, ext.alphabet);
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
        if ([...tok].every(ch => ch === '-' || ch === '.' || ch === '~')) continue;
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
        const { params: tkfParams, alphabet } = loadModel(modelPath);
        const codonModel = isMultiCharAlphabet(alphabet);
        if (!quiet && codonModel) process.stderr.write(
            `Multi-character-token (codon) alphabet detected (${alphabet.length} tokens); ` +
            `warm-starting on codon-tokenized input.\n`);

        // Tolerant decoder for the warm-start: uppercase + gap normalisation
        // (handled in decodeResidue), and COLLAPSE any IUPAC degenerate / unknown
        // code to a representative base index so the FSA pipeline (which indexes
        // an A×A substitution matrix) never sees an out-of-range symbol.  Run
        // `mcmc` on the original alignment for ambiguity-aware likelihood.
        const initExt = extendedObservedAlphabet(alphabet);
        const initMode: InputTolerance = strictInput ? 'strict' : 'lenient';
        const initDecode = (c: string): number => {
            if (c === '*') return -1;                              // internal placeholder -> skip
            const idx = decodeResidue(c, initExt, initMode);
            if (idx < 0 || idx < initExt.baseSize) return idx;     // gap or base residue
            const bases = initExt.expansion.get(idx);              // degenerate/wildcard -> 1st base
            return bases && bases.length > 0 ? bases[0] : 0;
        };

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
            const { tree, branchLengths, nodeNames } = (await import('../tree')).parseNewick(newick);
            const nodeToName = new Map<number, string>();
            const nameToNode = new Map<string, number>();
            nodeNames.forEach((nm, idx) => {
                nodeToName.set(idx, nm);
                nameToNode.set(nm, idx);
            });
            presupTree = {
                tree,
                branchLength: branchLengths,
                nodeName: { nodeToName, nameToNode },
            };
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

        const stk = historyToStockholm(result.history, alphabet);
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
        const { alphabet } = loadModel(modelPath);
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
        const { alphabet } = loadModel(modelPath);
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
        const { params, alphabet } = loadModel(modelPath);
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
        if (!quiet) process.stderr.write(`Running posterior-predictive on ${K} samples (rng seed=${seed})\n`);
        const summary = posteriorPredictiveCheck({
            observed, posteriorHistories: subset,
            paramsPerSample: params,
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
        const { params, alphabet } = loadModel(modelPath);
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
            pendantRate: parseFloat(opts.pendantRate),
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

// #159: only parse argv when this file IS the entry script, NOT when imported
// (e.g. by the drift-guard test, which enumerates `program`'s options).  Keyed on
// `process.argv[1]` (the run script) rather than an env var, so it stays correct
// for a CLI subprocess SPAWNED by a test (which inherits JEST_WORKER_ID but runs
// `tsx ts/cli/evolmoves.ts …`, so argv[1] is this file).
const _entry = process.argv[1] ?? '';
if (/[\\/]evolmoves\.(ts|js|mjs|cjs)$/.test(_entry) || _entry.endsWith('evolmoves')) {
    program.parse(process.argv);
}
