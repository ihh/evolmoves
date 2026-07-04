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

import { Command } from 'commander';
import * as fs from 'fs';
import * as path from 'path';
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
import { GetTreeNodes, parseBranch, BranchKey } from '../tree';
import {
    treeHeight, totalTreeLength, totalAlignmentLength,
    autoBurnIn, convergenceReport,
    alignmentTraceESS, topologyTraceESSGuarded, perParameterESS,
} from '../diagnostics';
import { releaseHost } from '../webgpu/host';
import { initialAlignmentPipelineAuto } from '../wasm/fsa-wasm';
import { decodeMEA, ConsensusResult, MEAObjective } from '../consensus';
import { fsaConsensusFromTrace } from '../fsa-consensus';
import { maxCladeCredibilityTree, cladeSupportTSV } from '../tree-consensus';
import { BuildMSA } from '../history';
import { uniformAdmissibleProposeEnvCoords, uniformAdmissibleLogEnvCoordsProposalProb } from '../envelope';
import { registerTraitAnnotationKinds } from '../phylogeo/trait-ctmc';
import { loadLeafAnnotationsTSV, mergeLeafAnnotations, validateLeafAnnotations, registerLeafAnnotationKind, LEAF_ANNOTATION_SPECS, leafAnnotationsFromStockholmGS, leafAnnotationsFromNewickMetadata, coerceRegisteredAnnotations } from '../leaf-annotations';
import { parseNewickWithMetadata } from '../io/newick-meta';
import { renderBaliPhyMAP, renderTreeAnnotatorNexus } from '../io/writers';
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

function loadModel(modelPath: string): { params: TKF92Params; alphabet: Alphabet } {
    const raw = fs.readFileSync(modelPath, 'utf-8');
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
        inputAbsPath: string;
        /** Absolute path to the -m model file, or null when the run used --alphabet + a built-in model. */
        modelAbsPath: string | null;
        /** F1.6 — resolved absolute paths of the per-leaf annotation
         *  sidecar TSVs (`--leaf-annotations feature=file`, plus a
         *  synthetic `sampling.date` entry for `--dates`), so `launch`
         *  reproduces the annotations from a different cwd.  Omitted when
         *  no annotation sidecar was supplied (older manifests + the
         *  no-annotation common case stay unchanged). */
        leafAnnotationAbsPaths?: { feature: string; path: string }[];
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

export function readManifest(manifestPath: string): RunManifest {
    if (!fs.existsSync(manifestPath)) {
        throw new Error(`Manifest not found: ${manifestPath}`);
    }
    const raw = fs.readFileSync(manifestPath, 'utf-8');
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
        const content = fs.readFileSync(famPath, 'utf-8');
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
                ...ALIGNMENT_MOVES, ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES, 'sliceBranch',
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
                process.stderr.write(`--sample-tkfdp (fixed-alignment): DISABLED alignment/topology move(s) [${requested.join(', ')}] — TKF-DP samples the partition + coupling, not the alignment or topology. Branch-length scaling (treeScale/branchSlide) stays; opt into topology with --weight-tkfdp-topology.\n`);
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
                ...ALIGNMENT_MOVES, ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES, 'sliceBranch',
            ];
            const requested = dynfieldDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of dynfieldDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                process.stderr.write(`--sample-dynfield (fixed-alignment): DISABLED alignment/topology move(s) [${requested.join(', ')}] — dynfield samples the partition + site-classes + field parameters, not the alignment or topology. Branch-length scaling (treeScale/branchSlide) stays.\n`);
            }
        }

        if (opts.sampleCat) {
            // CAT (CAT-Poisson DP site-profile mixture, \secref{cat}) is FIXED-ALIGNMENT in
            // this CLI version (the column-changing repair is a later increment): the DP
            // partition/profiles are keyed by column, so disable every move that changes the
            // alignment columns or the topology.  Same canonical disabled set + kept
            // branch-length-scaling rationale as --sample-tkfdp / --sample-dynfield above.
            const catDisabled: (keyof MCMCMoveWeights)[] = [
                ...ALIGNMENT_MOVES, ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES, 'sliceBranch',
            ];
            const requested = catDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of catDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                process.stderr.write(`--sample-cat (fixed-alignment): DISABLED alignment/topology move(s) [${requested.join(', ')}] — CAT samples the per-column class partition + per-class profiles + α, not the alignment or topology. Branch-length scaling (treeScale/branchSlide) stays.\n`);
            }
        }

        if (opts.sampleSiteOmega) {
            // Codon site-ω (\secref{codonsiteomega}) is FIXED-ALIGNMENT (the per-column ω-class
            // partition is keyed by column): disable alignment/topology moves — same canonical
            // disabled set + kept branch-length-scaling rationale as --sample-cat above.
            const siteOmegaDisabled: (keyof MCMCMoveWeights)[] = [
                ...ALIGNMENT_MOVES, ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES, 'sliceBranch',
            ];
            const requested = siteOmegaDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of siteOmegaDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                process.stderr.write(`--sample-site-omega (fixed-alignment): DISABLED alignment/topology move(s) [${requested.join(', ')}] — the per-site ω-class mixture is column-keyed. Branch-length scaling stays.\n`);
            }
        }

        if (opts.sampleRaserPersite) {
            // Per-site RASER (\secref{raserpersite}) is FIXED-ALIGNMENT (the per-column ν-class
            // partition site.nuClass is keyed by column) — UNLIKE the global-ν v1 (--sample-raser),
            // which has no column latent and co-samples the alignment freely.  Same canonical
            // disabled set + kept branch-length-scaling as --sample-site-omega / --sample-cat.
            const raserPersiteDisabled: (keyof MCMCMoveWeights)[] = [
                ...ALIGNMENT_MOVES, ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES, 'sliceBranch',
            ];
            const requested = raserPersiteDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of raserPersiteDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                process.stderr.write(`--sample-raser-persite (fixed-alignment): DISABLED alignment/topology move(s) [${requested.join(', ')}] — the per-site ν-class mixture is column-keyed. Branch-length scaling stays.\n`);
            }
        }

        if (opts.branchSiteOmega) {
            // Branch-SITE ω (\secref{branchsite}, Yang-Nielsen model A) is BOTH column-keyed (the
            // per-site 4-class partition) AND branch-keyed (the foreground clade's branch set): so
            // it is FIXED-ALIGNMENT (column partition) AND FIXED-TOPOLOGY (foreground branch set) —
            // the union of the --sample-site-omega and --branch-omega disabled sets.  Branch-length
            // scaling stays.
            const branchSiteDisabled: (keyof MCMCMoveWeights)[] = [
                ...ALIGNMENT_MOVES, ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES, 'sliceBranch',
            ];
            const requested = branchSiteDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of branchSiteDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                process.stderr.write(`--branch-site-omega (fixed-alignment + fixed-topology): DISABLED alignment/topology move(s) [${requested.join(', ')}] — the per-site ω-class mixture is column-keyed and the foreground clade is topology-keyed. Branch-length scaling stays.\n`);
            }
        }

        if (opts.branchOmega) {
            // Branch-site ω (\secref{branchmodel}) is FIXED-TOPOLOGY (the foreground clade's branch
            // set — the κ branch→class map — is derived from the topology + node ids): disable
            // TOPOLOGY moves only.  UNLIKE the per-column mixtures, alignment moves are FINE (κ is
            // branch-keyed, not column-keyed), as are branch-length moves.
            const branchOmegaDisabled: (keyof MCMCMoveWeights)[] = [
                ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES,
            ];
            const requested = branchOmegaDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of branchOmegaDisabled) moveWeights[k] = 0;
            if (requested.length > 0 && !quiet) {
                process.stderr.write(`--branch-omega (fixed-topology): DISABLED topology move(s) [${requested.join(', ')}] — the foreground clade's branch set is topology-keyed. Alignment + branch-length moves stay.\n`);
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
                process.stderr.write(`Note: --mixdom is fixed-topology in v1; disabling topology move(s) ${requested.join(', ')} (set weight 0). The alignment + within-gap ordering ψ are still co-sampled.\n`);
            }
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
                ({ params, alphabet } = loadModel(modelPath));
            } else {
                let spec = (opts.alphabet as string | undefined) || undefined;
                if (!spec) {
                    spec = detectAlphabet(fs.readFileSync(inputPath, 'utf-8'));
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
        // F2.9: the ancestral-sequence Gibbs term registered by --summed-out-msa, pushed
        // onto priorTerms once the array exists (it must be built AFTER initialHistory is
        // parsed + Mode-1-unrooted; the finalTarget is set here so the mutual-exclusivity
        // guards above still apply).
        // eslint-disable-next-line @typescript-eslint/no-explicit-any -- LogTargetTerm, kept loose like priorTerms
        let summedOutAncestralTerm: any;
        if (opts.finalTarget) {
            const ftModel = loadModel(opts.finalTarget);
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
                process.stderr.write('Error: --summed-out-msa installs a factor-owning summed-out target, so it is mutually exclusive with --final-target\n');
                process.exit(1);
            }
            // (substitution + indel factor single-ownership enforced centrally by
            // checkFactorExclusivity, ts/factor-registry.ts.)
            const alignAux = String(opts.alignAux ?? 'tkf92');
            if (alignAux !== 'uniform' && alignAux !== 'tkf92') {
                process.stderr.write(`Error: --align-aux must be 'uniform' or 'tkf92', got '${alignAux}'\n`);
                process.exit(1);
            }
            const soModel = String(opts.summedOutModel ?? 'fixed-pairhmm');
            const { fixedPairHMMAncestralTarget, tkf92IdentityAncestralTarget } = await import('../summed-out-examples');
            if (soModel === 'tkf92-identity') {
                // P_seq = P(seqs)_tkf92 — provably reproduces the base-TKF92 chain (the identity golden).
                summedOutAncestralTerm = tkf92IdentityAncestralTarget(params, { alignAux: alignAux as ('uniform' | 'tkf92') });
            } else if (soModel === 'fixed-pairhmm') {
                // P_seq = a fixed, time-independent, non-TKF92 pair HMM (the example demonstrator).
                summedOutAncestralTerm = fixedPairHMMAncestralTarget(params, params.sub.getEqmProbs(), { alignAux: alignAux as ('uniform' | 'tkf92') });
            } else {
                process.stderr.write(`Error: --summed-out-model must be 'fixed-pairhmm' or 'tkf92-identity', got '${soModel}'\n`);
                process.exit(1);
            }
            // Move-pool restriction.  The term's realignDecoupledFactors activates the
            // onHistoryProposed reconcile on the ALIGNMENT moves (which keeps the ancestral slot
            // length-valid + carries the rjMCMC density) but also trips the runner's reattachMTM
            // DB guard on the TOPOLOGY moves — so disable MODE1/MODE2 topology moves (a
            // topology-aware ancestral reconcile through reattachMTM is future work).  KEEP: the
            // alignment moves (fire the reconcile), treeScale/branchSlide/sliceBranch (change
            // branch lengths, not columns), and the resampleAncestral MH op.
            const summedOutDisabled: (keyof MCMCMoveWeights)[] = [
                ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES,
            ];
            const soDisabled = summedOutDisabled.filter((k) => (moveWeights[k] ?? 0) > 0);
            for (const k of summedOutDisabled) moveWeights[k] = 0;
            if (!quiet) process.stderr.write(
                `Registered summed-out-MSA target (P_seq='${soModel}', Service-A '${alignAux}' alignment auxiliary). ` +
                `Samples π(H,anc) ∝ P_seq(seqs)·P(align|seqs); ancestral residues resampled by an MH ` +
                `independence sampler and reconciled on alignment moves.` +
                (soDisabled.length > 0 ? ` Disabled topology moves [${soDisabled.join(', ')}] ` +
                    `(realignDecoupledFactors trips the reattachMTM DB guard; alignment + branch-length + ` +
                    `ancestral moves remain).` : '') + '\n');
        }

        if (!quiet) process.stderr.write('Parsing input alignment...\n');
        const stkContent = fs.readFileSync(inputPath, 'utf-8');
        const { ext, decodeChar, tokenizeRow } = tolerantInput(alphabet, strictInput);
        let { history: initialHistory } = parseStockholm(stkContent, ext.alphabet, '-', decodeChar, tokenizeRow);
        noteDegenerate(initialHistory, ext, quiet);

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
                const byLeaf = loadLeafAnnotationsTSV(file, feature, nameToNode);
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
            const byLeaf = loadLeafAnnotationsTSV(opts.traitData, traitKind, initialHistory.nodeName!.nameToNode);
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
            const byLeaf = loadLeafAnnotationsTSV(opts.mascoDemeData, kind, initialHistory.nodeName!.nameToNode) as Map<number, string>;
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
            const byLeaf = loadLeafAnnotationsTSV(opts.bdmmDemeData, kind, initialHistory.nodeName!.nameToNode) as Map<number, string>;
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
            const { gtrParamsFromRateMatrix } = await import('../substmodels/gtr');
            const exchW = parseFloat(opts.weightGtrExch);
            const gtrOpts = {
                init: gtrParamsFromRateMatrix(params.sub),
                blockSize: parseInt(opts.gtrBlockSize, 10),
                exchWeight: exchW,
                freqWeight: parseFloat(opts.weightGtrFreq),
                normalize: opts.gtrNormalize !== false,
            };
            pushTerm({ type: 'gtrBlockGibbs', opts: gtrOpts });
            if (!quiet) process.stderr.write(`Registered GTR substitution prior (Holmes-Rubin block-Gibbs \\secref{subparamgibbs}; seeded from model, freq weight ${opts.weightGtrFreq}, exch weight ${exchW}${exchW > 0 ? `, block size ${opts.gtrBlockSize}` : ' (exch fixed)'}${opts.gtrNormalize !== false ? ', unit-rate normalized' : ', UN-normalized (--no-gtr-normalize)'}).\n`);
        }
        if (opts.gamma) {
            const K = parseInt(opts.gamma, 10);
            const gammaOpts = { K, alphaOpWeight: parseFloat(opts.weightGammaAlpha) };
            pushTerm({ type: 'gammaIidRateMixture', opts: gammaOpts });
            if (!quiet) process.stderr.write(`Registered +Γ IID rate mixture (K=${K} categories).\n`);
        }
        if (opts.invariable) {
            const invOpts = { pInvOpWeight: parseFloat(opts.weightInvariablePinv) };
            pushTerm({ type: 'invariableSites', opts: invOpts });
            if (!quiet) process.stderr.write(`Registered +I invariable-sites class.\n`);
        }
        if (opts.sampleIndel) {
            const priorMean = opts.indelRatePriorMean ? parseFloat(opts.indelRatePriorMean) : params.indel.lambda;
            if (!(priorMean > 0)) {
                process.stderr.write(`Error: --indel-rate-prior-mean must be > 0\n`);
                process.exit(1);
            }
            const indelOpts = {
                lambdaPriorRate: 1 / priorMean,
                init: { lambda: params.indel.lambda, mu: params.indel.mu, r: params.indel.r },
                kappaWeight: parseFloat(opts.weightIndelKappa),
                rateWeight: parseFloat(opts.weightIndelRate),
                rWeight: parseFloat(opts.weightIndelR),
            };
            pushTerm({ type: 'indelRates', opts: indelOpts });
            if (!quiet) process.stderr.write(`Registered indel-parameter resampling (λ,μ,r); Exp(λ) prior mean ${priorMean.toFixed(4)}.\n`);
        }
        if (opts.mixfrag) {
            const { MIXFRAG_F2_PFAM } = await import('../substmodels/mixfrag');
            let mixture = MIXFRAG_F2_PFAM;
            let src = 'bundled trained F=2 Pfam';
            if (typeof opts.mixfrag === 'string') {
                const raw = JSON.parse(fs.readFileSync(opts.mixfrag, 'utf-8'));
                if (!Array.isArray(raw.exts) || !Array.isArray(raw.weights)) {
                    process.stderr.write(`Error: --mixfrag file ${opts.mixfrag} must contain numeric "exts" and "weights" arrays\n`);
                    process.exit(1);
                }
                mixture = { exts: raw.exts.map(Number), weights: raw.weights.map(Number) };
                src = opts.mixfrag;
            }
            const mixfragOpts = { mixture };
            try {
                pushTerm({ type: 'mixfrag', opts: mixfragOpts });
            } catch (e) {
                process.stderr.write(`Error: invalid MixFrag mixture: ${(e as Error).message}\n`);
                process.exit(1);
            }
            if (!quiet) process.stderr.write(`Registered MixFrag indel target (F=${mixture.exts.length}, ${src}); λ,μ ${opts.sampleIndel ? 'resampled via --sample-indel (TKF92 priors; r-slide auto-disabled)' : 'HELD FIXED at the model (add --sample-indel to resample them under their TKF92 priors)'}, proposals stay TKF92.\n`);
        }
        if (opts.sampleMixfrag) {
            if (opts.mixfrag) {
                process.stderr.write('Error: use either --mixfrag (fixed mixture) or --sample-mixfrag (resampled), not both\n');
                process.exit(1);
            }
            const { MIXFRAG_F2_PFAM } = await import('../substmodels/mixfrag');
            let mixture = MIXFRAG_F2_PFAM;
            let src = 'bundled trained F=2 Pfam';
            if (typeof opts.sampleMixfrag === 'string') {
                const raw = JSON.parse(fs.readFileSync(opts.sampleMixfrag, 'utf-8'));
                if (!Array.isArray(raw.exts) || !Array.isArray(raw.weights)) {
                    process.stderr.write(`Error: --sample-mixfrag file ${opts.sampleMixfrag} must contain numeric "exts" and "weights" arrays\n`);
                    process.exit(1);
                }
                mixture = { exts: raw.exts.map(Number), weights: raw.weights.map(Number) };
                src = opts.sampleMixfrag;
            }
            try {
                pushTerm({ type: 'mixfragSampling', opts: { mixture } });
            } catch (e) {
                process.stderr.write(`Error: invalid MixFrag mixture: ${(e as Error).message}\n`);
                process.exit(1);
            }
            if (!quiet) process.stderr.write(`Registered MixFrag mixture SAMPLING (F=${mixture.exts.length}, start ${src}); resampling {r_f,w_f}; λ,μ ${opts.sampleIndel ? 'resampled via --sample-indel (TKF92 priors; r-slide auto-disabled)' : 'HELD FIXED at the model (add --sample-indel to resample them under their TKF92 priors)'}, proposals stay TKF92.\n`);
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
                process.stderr.write('Error: --sample-cmixture requires a profile-mixture substitution model (e.g. -m lg-c10.json); the loaded model is not a class mixture\n');
                process.exit(1);
            }
            const { mixtureParamsFromRateMatrix } = await import('../substmodels/cmixture');
            const exchW = parseFloat(opts.weightCmixtureExch);
            const cmixOpts = {
                init: mixtureParamsFromRateMatrix(params.sub),
                weightWeights: parseFloat(opts.weightCmixtureWeights),
                weightProfiles: parseFloat(opts.weightCmixtureProfiles),
                weightExch: exchW,
                normalize: opts.cmixtureNormalize !== false,
            };
            pushTerm({ type: 'cMixtureBlockGibbs', opts: cmixOpts });
            if (!quiet) process.stderr.write(`Registered C-mixture substitution sampling (Holmes-Rubin block-Gibbs \\secref{subparamgibbsmix}; ${params.sub.getNumClasses()} classes seeded from model, weights weight ${opts.weightCmixtureWeights}, profiles weight ${opts.weightCmixtureProfiles}, exch weight ${exchW}${exchW > 0 ? '' : ' (exch fixed)'}${opts.cmixtureNormalize !== false ? ', unit-rate normalized' : ', UN-normalized (--no-cmixture-normalize)'}).\n`);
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
                process.stderr.write(`Error: --sample-gy-omega requires a 61-codon substitution model (e.g. -m ecm-rest.json); the loaded model has ${codonFreqs.length} states.\n`);
                process.exit(1);
            }
            pushTerm({ type: 'goldmanYangKaKs', opts: {
                codonFreqs,
                sampleKappa: !!opts.sampleGyKappa,
                omegaWeight: parseFloat(opts.weightGyOmega),
                kappaWeight: parseFloat(opts.weightGyKappa),
            } });
            if (!quiet) process.stderr.write(`Registered Goldman-Yang M0 codon Ka/Ks sampling (dN/dS ω${opts.sampleGyKappa ? ' + ts/tv κ' : ', κ fixed at 2'}; GY94 Q from the 61-codon model equilibrium, unit-rate normalized; multiplicative RW Metropolis, ω weight ${opts.weightGyOmega}${opts.sampleGyKappa ? `, κ weight ${opts.weightGyKappa}` : ''}).\n`);
        }
        if (opts.sampleSiteOmega) {
            // Codon site-ω selection mixture (\secref{codonsiteomega}): a per-column ω-class over
            // a FIXED grid of GY94 matrices (the FUBAR/M8 lineage) — positive-selection detection.
            // Owns the substitution factor (single-ownership enforced centrally, ts/factor-registry.ts).
            const codonFreqs = params.sub.getEqmProbs();
            if (codonFreqs.length !== 61) {
                process.stderr.write(`Error: --sample-site-omega requires a 61-codon substitution model (e.g. -m ecm-rest.json); the loaded model has ${codonFreqs.length} states.\n`);
                process.exit(1);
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
            if (!quiet) process.stderr.write(`Registered codon site-ω selection mixture (\\secref{codonsiteomega}; ${G}-cell ω-grid${omegaGrid ? ` [${omegaGrid.join(',')}]` : ''}, GY94 Q per cell, Dirichlet(${opts.siteOmegaConc}) weights via conjugate Gibbs + per-site reassignment Gibbs; per-site P(ω>1) reported; FIXED alignment).\n`);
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
            if (!quiet) process.stderr.write(`Registered RASER covarion / SSRV (\\secref{raser}; global switching rate ν sampled${opts.sampleRaserAlpha ? ' + Γ shape α' : `, Γ shape α fixed at ${opts.raserAlpha}`}, m=${opts.raserClasses} rate classes; compound m·A Felsenstein; ν=0 ⇒ +Γ, m=1 ⇒ base; heterotachy across lineages).\n`);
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
            if (!quiet) process.stderr.write(`Registered RASER per-site rate shifts (\\secref{raserpersite}; ${G}-cell ν-grid${nuGrid ? ` [${nuGrid.join(',')}]` : ' [0 + geometric]'}, m=${opts.raserClasses} rate classes, Dirichlet(${opts.raserPersiteConc}) weights via conjugate Gibbs + per-site reassignment Gibbs; per-site P(ν>0) + shift-branch report; FIXED alignment).\n`);
        }
        if (opts.branchOmega) {
            // Branch-site ω (\secref{branchmodel}, F2.12 worked example): the PAML two-ratio branch
            // model — a foreground clade under its own dN/dS ω vs a background ω.  Per-BRANCH GY94
            // generator dispatch (Route-A prefels splice), NOT a per-column mixture.  Owns the
            // substitution factor (single-ownership enforced centrally, ts/factor-registry.ts).
            const codonFreqs = params.sub.getEqmProbs();
            if (codonFreqs.length !== 61) {
                process.stderr.write(`Error: --branch-omega requires a 61-codon substitution model (e.g. -m ecm-rest.json); the loaded model has ${codonFreqs.length} states.\n`);
                process.exit(1);
            }
            const foregroundTaxa = String(opts.branchOmega).split(',').map((x: string) => x.trim()).filter((x: string) => x.length > 0);
            if (foregroundTaxa.length === 0) { process.stderr.write('Error: --branch-omega needs at least one foreground taxon name.\n'); process.exit(1); }
            const mode = (String(opts.branchOmegaMode) === 'clade') ? 'clade' : 'stem';
            pushTerm({ type: 'branchOmega', opts: {
                codonFreqs,
                foregroundTaxa,
                mode,
                kappa: parseFloat(opts.branchOmegaKappa),
                initialOmegas: [0.4, 1.0],
                omegaWeight: parseFloat(opts.weightBranchOmega),
            } });
            if (!quiet) process.stderr.write(`Registered branch-site ω (\\secref{branchmodel}; foreground [${foregroundTaxa.join(',')}] (${mode}) under ω_fg vs background ω_bg, GY94 per-branch dispatch, κ=${opts.branchOmegaKappa}; multiplicative RW slides; positive selection on the lineage if ω_fg>1; FIXED topology).\n`);
        }
        if (opts.branchSiteOmega) {
            // Branch-SITE ω (\secref{branchsite}, Yang-Nielsen 2002 branch-site model A): a 4-class
            // site×branch dN/dS mixture — a foreground clade can carry sites under positive selection
            // (ω2 ≥ 1) while the background stays purifying (ω0) or neutral.  Per-site Gibbs
            // reassignment + conjugate Dirichlet weights + ω0/ω2 RW slides; per-site empirical-Bayes
            // P(positive).  Owns the substitution factor (single-ownership enforced centrally).
            const codonFreqs = params.sub.getEqmProbs();
            if (codonFreqs.length !== 61) {
                process.stderr.write(`Error: --branch-site-omega requires a 61-codon substitution model (e.g. -m ecm-rest.json); the loaded model has ${codonFreqs.length} states.\n`);
                process.exit(1);
            }
            const foregroundTaxa = String(opts.branchSiteOmega).split(',').map((x: string) => x.trim()).filter((x: string) => x.length > 0);
            if (foregroundTaxa.length === 0) { process.stderr.write('Error: --branch-site-omega needs at least one foreground taxon name.\n'); process.exit(1); }
            const mode = (String(opts.branchSiteOmegaMode) === 'clade') ? 'clade' : 'stem';
            const omegaWeight = parseFloat(opts.weightBranchSiteOmega);
            pushTerm({ type: 'branchSiteOmega', opts: {
                codonFreqs,
                foregroundTaxa,
                mode,
                kappa: parseFloat(opts.branchSiteOmegaKappa),
                omega0Weight: omegaWeight,
                omega2Weight: omegaWeight,
            } });
            if (!quiet) process.stderr.write(`Registered branch-SITE ω (\\secref{branchsite}, Yang-Nielsen model A; foreground [${foregroundTaxa.join(',')}] (${mode}), 4-class site×branch mixture, κ=${opts.branchSiteOmegaKappa}; per-site reassignment + conjugate weight Gibbs + ω0/ω2 RW slides; per-site P(positive-selection); ω2≥1; FIXED alignment + topology).\n`);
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
                process.stderr.write('Error: use either --mixdom (fixed parameters) or --sample-mixdom (resampled), not both\n');
                process.exit(1);
            }
            // (substitution + indel factor single-ownership enforced centrally, ts/factor-registry.ts.)
            const { MIXDOM_D3F1_ALPHABET } = await import('../io/mixdom-d3f1');
            // The d3f1 per-domain rate matrices are indexed by the PAML residue ORDER
            // (ARNDCQEGHILKMFPSTWYV); a History residue's integer index — not its
            // character — drives the substitution lookup, so the model alphabet only
            // has to agree in ORDER (case is a parsing concern, e.g. lg.json is
            // lowercase but the same PAML order).
            if (alphabet.join('').toUpperCase() !== MIXDOM_D3F1_ALPHABET) {
                process.stderr.write(`Error: --mixdom requires the 20-amino-acid PAML residue order '${MIXDOM_D3F1_ALPHABET}' (the bundled d3f1 model's index order); the loaded -m model alphabet is '${alphabet.join('')}'.\n`);
                process.exit(1);
            }
            if (opts.sampleMixdom) {
                pushTerm({ type: 'mixdomTrain', opts: {} });
                if (!quiet) process.stderr.write(`Registered MixDom parameter training (\\secref{mixdomtrain}; bundled d3f1 model seed, owns substitution+indel factors; resamples per-domain π/exchangeabilities (HR block-Gibbs) + per-domain λ,μ slides + top-level ν Dirichlet + κ_main Beta, with priors; within-gap ordering ψ co-sampled). The -m substitution matrix is OVERRIDDEN by d3f1's per-domain profiles.\n`);
            } else {
                pushTerm({ type: 'mixdom', opts: {} });
                if (!quiet) process.stderr.write(`Registered MixDom generalised Phylo-HMM (\\secref{mixdom}; bundled d3f1 model, owns substitution+indel factors; within-gap ordering ψ co-sampled via resampleOrdering). The -m substitution matrix is OVERRIDDEN by d3f1's per-domain profiles.\n`);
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
                process.stderr.write('Error: --sample-tkfdp requires a profile-mixture substitution model (e.g. -m lg-c10.json); the loaded model is not a class mixture\n');
                process.exit(1);
            }
            const kDp = params.sub.getRepresentativeDense().getSize();
            // Seed the shared Potts H (K_H=1) from the bundled trained K_c8 default
            // when the alphabet is the 20 amino acids (PAML order, matching the asset);
            // else start at zeros (the factorable-null point).
            let initH: number[][] | undefined;
            if (kDp === 20) {
                const { getDefaultPottsModel } = await import('../io/potts-model');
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
                process.stderr.write(`Note: --tkfdp-anneal-rungs ${tkfdpOpts.annealRungs} enables the DB-validated DP-6b annealed column-changing repair (EXPERIMENTAL; perf-unoptimized).\n`);
            }
            pushTerm({ type: 'columnCRPCap2', opts: tkfdpOpts });
            if (!quiet) process.stderr.write(`Registered cap-2 TKF-DP coevolution (\\secref{tkfdp}; ${params.sub.getNumClasses()} site classes, k=${kDp}, Potts ${initH ? 'seeded from bundled K_c8 default' : 'zero-init'}, σ_H ${opts.tkfdpSigmaH}, reassign weight ${opts.weightTkfdpReassign} subsample ${opts.tkfdpReassignSubsample}, Potts-slide weight ${opts.weightTkfdpPotts}, α_z ${opts.tkfdpAlphaz}${sampleAlphaZ ? ` SAMPLED (weight ${opts.weightTkfdpAlphaz})` : ' fixed'}; ${opts.tkfdpRealign ? `S-1 PINNED REALIGN on (alignBranch weight ${opts.weightBranch})` : 'FIXED ALIGNMENT'}).\n`);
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
            if (!(KcDyn >= 1)) { process.stderr.write('Error: --dynfield-classes must be a positive integer\n'); process.exit(1); }
            if (!(LDyn >= 1)) { process.stderr.write('Error: --dynfield-fields must be a positive integer\n'); process.exit(1); }
            const rhoChainDyn = parseFloat(opts.dynfieldRhoChain);
            if (!(rhoChainDyn > 0)) { process.stderr.write('Error: --dynfield-rho-chain must be > 0\n'); process.exit(1); }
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
            if (!quiet) process.stderr.write(`Registered cap>2 dynfield latent-field coevolution (\\secref{tkfdp-dynfield}; K_c=${KcDyn} site classes, L=${LDyn} fields, A=${A}, piField seeded from -m equilibrium, ρ_chain ${rhoChainDyn}, α_z ${opts.dynfieldAlphaz}; reassign weight ${dynOpts.reassignWeight} subsample ${dynOpts.reassignSubsample}, site-class weight ${dynOpts.siteClassWeight}; field-param moves piClass/piArch/ρ/ρ_chain weights ${dynOpts.piClassWeight}/${dynOpts.piFieldWeight}/${dynOpts.rhoWeight}/${dynOpts.rhoChainWeight}${rateAxes}${smNote}; FIXED ALIGNMENT).\n`);
        }
        if (opts.sampleCat) {
            // CAT-Poisson DP site-profile mixture (\secref{cat}): the term owns the
            // substitution-felsenstein factor (each column is scored under its assigned
            // class's F81 Q), so it conflicts with every other substitution-model sampler.
            // FIXED ALIGNMENT (the align/topo moves were zeroed above).
            // (substitution-factor single-ownership enforced centrally, ts/factor-registry.ts;
            // CAT composes with --mixfrag — it owns only the substitution factor.)
            const catOpts = {
                alphaZ: parseFloat(opts.catAlpha),
                auxClasses: parseInt(opts.catAuxClasses, 10),
                reassignWeight: parseFloat(opts.weightCatReassign),
                profileWeight: parseFloat(opts.weightCatProfile),
                alphaWeight: parseFloat(opts.weightCatAlpha),
            };
            pushTerm({ type: 'catPoisson', opts: catOpts });
            if (!quiet) process.stderr.write(`Registered CAT-Poisson DP site-profile mixture (\\secref{cat}; A=${params.sub.getRepresentativeDense().getSize()}, start = 1 class at the -m equilibrium, α ${catOpts.alphaZ}${catOpts.alphaWeight > 0 ? ' SAMPLED' : ' fixed'}, Neal Alg-8 m=${catOpts.auxClasses}; reassign weight ${catOpts.reassignWeight}, profile weight ${catOpts.profileWeight}; FIXED ALIGNMENT).\n`);
        }
        // Announce any plugin-imposed move-weight overrides on already-registered
        // moves (e.g. MixFrag zeroing the inert indel-r move under --sample-indel).
        {
            const { collectMoveWeightOverrides } = await import('../priors');
            const mwo = collectMoveWeightOverrides(priorTerms);
            if (mwo && !quiet) {
                const opNames = new Set(priorTerms.flatMap((t) => (t.operators ?? []).map((o: { name: string }) => o.name)));
                for (const [opName, w] of mwo) {
                    if (opNames.has(opName)) {
                        process.stderr.write(`Plugin override: move '${opName}' weight → ${w} (a target-likelihood plugin made it inert).\n`);
                    }
                }
            }
        }
        if (opts.blPriorRate !== undefined) {
            const rate = parseFloat(opts.blPriorRate);
            if (!(rate > 0)) {
                process.stderr.write(`Error: --bl-prior-rate must be > 0\n`);
                process.exit(1);
            }
            pushTerm({ type: 'exponentialBranchLength', rate });
            if (!quiet) process.stderr.write(`Registered Exp(${rate}) per-branch length prior.\n`);
        }
        if (opts.tabulateTimeGrid) {
            const parts = String(opts.tabulateTimeGrid).split(':');
            if (parts.length !== 3) {
                process.stderr.write(`Error: --tabulate-time-grid expects "cMin:ratio:K" (e.g. 1e-4:1.414:30)\n`);
                process.exit(1);
            }
            const cMin = parseFloat(parts[0]);
            const ratio = parseFloat(parts[1]);
            const K = parseInt(parts[2], 10);
            const tabOpts = { cMin, ratio, K, mode: 'piecewise-constant' as const };
            pushTerm({ type: 'tabulatedLikelihood', opts: tabOpts });
            if (!quiet) process.stderr.write(`Registered F5.10 tabulated likelihood (cMin=${cMin}, ratio=${ratio}, K=${K} grid points, piecewise-constant).\n`);
        }
        if (opts.traitCtmc) {
            // F3.6(a) — the Lemey trait CTMC factor (annotations already loaded + attached above).
            const states = String(opts.traitCtmc).split(',').map((s) => s.trim()).filter((s) => s.length > 0);
            if (states.length < 2) { process.stderr.write(`Error: --trait-ctmc needs ≥2 comma-separated states\n`); process.exit(1); }
            pushTerm({ type: 'traitCTMC', opts: { states, annotationKind: opts.traitKind ?? 'phylogeography.deme', bssvs: !!opts.traitBssvs } });
            if (!quiet) process.stderr.write(`Registered Lemey trait CTMC factor (states [${states.join(',')}]${opts.traitBssvs ? ', BSSVS on' : ''}; tempered axis 'trait').\n`);
        }

        // F3 Mode-2 (time-tree): derive node times × per-branch clock rates from the
        // warm-start tree (exact, likelihood-preserving — B = ρ·duration), register the
        // coalescent × UCLN prior + the time/rate move operators, and hand the chain the
        // Mode-2 extra-state.  This is what lets `--weight-timevalid-slide-mtm` run.
        let resumeExtra: Map<string, any> | undefined;
        if (opts.timeTree) {
            if (opts.replica) { process.stderr.write('Error: --time-tree is single-chain only (not --replica)\n'); process.exit(1); }
            const { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, deriveBranchLengths } = await import('../tree-state');
            const { constantCoalescentTermFixedNe, coalescentIntervals } = await import('../timetree/coalescent');
            const { uclnClockTerm, strictClockTerm } = await import('../timetree/clocks');
            const { timeTreeMovesTerm, timeTreeRateMovesTerm } = await import('../timetree/moves');
            const { makeBranchKey, Children, degree } = await import('../tree');
            const tree = initialHistory.tree;
            const nodes = [...GetTreeNodes(tree)];
            let root = nodes.find(n => degree(n, tree) === 2);
            if (root === undefined) root = nodes.filter(n => degree(n, tree) >= 3).sort((a, b) => a - b)[0];
            if (root === undefined) { process.stderr.write('Error: --time-tree needs an internal node (tree too small)\n'); process.exit(1); }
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
                        process.stderr.write(`Error: --dates supplied but leaf '${nm}' has no sampling date.\n`); process.exit(1);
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
            if (tipDated && !quiet) process.stderr.write(`Time-tree: tip-dated — ${sampleDates!.size} leaves seeded from sampling dates (serial coalescent, \\secref{coalescent}); most-recent tip at age 0, oldest at ${Math.max(...nodes.filter(n => degree(n, tree) <= 1).map(leafAge)).toFixed(4)}.\n`);
            // Per-branch clock rate ρ = B / duration (exact: deriveBranchLengths(extra) reproduces B).
            const clockRates = new Map<BranchKey, number>();
            const logr: number[] = [];
            for (const bk of tree) {
                const [a, b] = parseBranch(bk);
                const [p, c] = (nodeTimes.get(a)! > nodeTimes.get(b)!) ? [a, b] : [b, a];
                const dur = nodeTimes.get(p)! - nodeTimes.get(c)!;
                const rho = dur > 0 ? initialHistory.branchLength.get(bk)! / dur : 1;
                clockRates.set(bk, rho > 0 ? rho : 1e-6);
                logr.push(Math.log(clockRates.get(bk)!));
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
                const shared = Math.exp(M);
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
            const genealogyPrior = activeTreePrior
                ? await activeTreePrior.build(opts, { mascoDemes, bdmmTypes })
                : constantCoalescentTermFixedNe(Ne);
            priorTerms.push(
                genealogyPrior,
                opts.strictClock ? strictClockTerm({ logMean: M, logSd: sigma }) : uclnClockTerm({ logMean: M, logSd: sigma }),
                timeTreeMovesTerm({ logScaleBound: 0.5 }),
                timeTreeRateMovesTerm({ logScaleBound: 0.5, strict: !!opts.strictClock }),
            );
            // F3.3 monophyly constraints + node-age calibrations (\secref{nodecalibration}).
            if (opts.constraint || opts.calibrate) {
                const { monophylyConstraintTerm, firstNonConformingClade } = await import('../timetree/monophyly');
                const { nodeAgeCalibrationTerm } = await import('../timetree/calibration');
                type Fam = import('../timetree/calibration').CalibrationFamily;
                const conformClades: { name?: string; taxa: string[] }[] = [];
                // --constraint "A,B,C|D,E" : monophyly clade(s).
                if (opts.constraint) {
                    for (const grp of String(opts.constraint).split('|').map((s: string) => s.trim()).filter(Boolean)) {
                        const taxa = grp.split(',').map((s: string) => s.trim()).filter(Boolean);
                        if (taxa.length < 2) { process.stderr.write(`Error: --constraint clade '${grp}' needs ≥2 taxa\n`); process.exit(1); }
                        priorTerms.push(monophylyConstraintTerm({ clades: [{ name: grp, taxa }] }));
                        conformClades.push({ name: grp, taxa });
                    }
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
                            default: process.stderr.write(`Error: --calibrate '${spec}': unknown family '${famName}' (lognormal|exponential|gamma|uniform|normal)\n`); process.exit(1); return;
                        }
                        const needed = famName === 'exponential' || famName === 'uniform' ? 1 : 2;
                        if (p.length < needed || p.slice(0, needed).some((x) => !Number.isFinite(x)) || !Number.isFinite(offset)) {
                            process.stderr.write(`Error: --calibrate '${spec}': family '${famName}' needs ${needed} finite parameter(s) (and a finite offset)\n`); process.exit(1);
                        }
                        priorTerms.push(nodeAgeCalibrationTerm({ taxa, offset, family }));
                        conformClades.push({ name: spec, taxa });   // a calibration implies monophyly of its taxa
                    }
                }
                const bad = firstNonConformingClade(conformClades, initialHistory, root);
                if (bad !== null) {
                    process.stderr.write(`Error: the initial tree does not make constrained/calibrated clade '${bad}' monophyletic; supply a conforming starting tree.\n`); process.exit(1);
                }
                if (!quiet) process.stderr.write(`Time-tree: ${conformClades.length} monophyly/calibration clade(s) registered (\\secref{nodecalibration}; initial tree conforms).\n`);
            }
            if (!quiet) process.stderr.write(opts.masco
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
                process.stderr.write(`Time-tree: DISABLED the untimed-tree topology/branch-length moves [${disabledTopo.join(', ')}] — they corrupt or are ignored by the time-tree state (topology moves don't re-key clockRates; branch-length moves are overridden by node-age×rate derivation). Use the time-valid slides (--weight-timevalid-slide / --weight-timevalid-slide-mtm) for topology and the time/rate-axis moves for lengths under the time-tree.\n`);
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
            if (resumeExtra !== undefined) {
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
                process.stderr.write(`Initial log-likelihood: ${initialLL.toFixed(4)}${folded}\n`);
                process.stderr.write(`Running ${iterations} MCMC iterations (seed=${seed}, thinning=${thinning})...\n`);
            }
        }

        // EvolBrew 0D: open the trajectory logger (single-chain only — guarded above).
        // A pure JSONL sink filled from the reattach move's already-computed logits; the
        // config wires its `onProposal` + `logTrajectory` below and closes it at teardown.
        const nnTrajLogger: TrajectoryLogger | undefined =
            nnLogPath ? makeTrajectoryLogger(nnLogPath) : undefined;

        // Build async MCMC config
        const config: MCMCConfig = {
            seed,
            numIterations: iterations,
            params,
            moveWeights,
            slideReach: cfg.slideReach,
            slideDecay: cfg.slideDecay,
            sliceWidth: cfg.sliceWidth,
            sliceSteps: cfg.sliceSteps,
            pendantTries: cfg.pendantTries,
            pendantRate: cfg.pendantRate,
            reattachAttach: cfg.reattachAttach,
            reattachAttachBeta: cfg.reattachAttachBeta,
            // EvolBrew 0D: capture the reattach attachment-selection trajectory into
            // MoveOutcome.reattachTrace and stream it to JSONL via onProposal.  Only the
            // likelihood-weighted policy fills the trace; off ⇒ both undefined ⇒ bit-identical.
            logTrajectory: nnTrajLogger ? true : undefined,
            onProposal: nnTrajLogger ? nnTrajLogger.onProposal : undefined,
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
            logScaleBound: scaleBound,
            forwardMemoryBudget,
            maxWallClockSeconds: maxSeconds,
            priorTerms: priorTerms.length > 0 ? priorTerms : undefined,
            finalTarget,
            resumeExtra,
            // Live trace: write + fsync each thinned row as it is sampled, so the
            // file is tailable while the chain runs.  Single-chain only; the
            // replica path batch-writes the cold chain's trace at the end (a
            // per-rung onThinnedSample would mix the ladder).
            onThinnedSample: (traceFd !== null && !opts.replica)
                ? (h: History, ll: number, _lp: number, it: number) =>
                    writeTraceRow(traceFd!, it + 1, ll, treeHeight(h), totalTreeLength(h), totalAlignmentLength(h), 0, 0, 0)
                : undefined,
            // Hands-free: ESS-targeted auto-stop + live mixing diagnostics.
            targetESS: targetESS,
            essMetric: autoMode ? essMetric : undefined,
            essCheckIntervalSamples: autoMode ? diagnosticInterval : undefined,
            onDiagnostic: autoMode && !quiet ? (s) => {
                const tgt = s.essMetric === 'alignment' ? s.essAlignment
                    : s.essMetric === 'topology' ? s.essTopology
                    : s.essMetric === 'mixed' ? Math.min(s.essAlignment, s.essTopology) : s.essLL;
                process.stderr.write(
                    `  [autopilot] iter ${s.iter}  samples ${s.samples} ` +
                    `(${s.postBurnIn} post-burn-in)  ` +
                    `ESS(${s.essMetric})=${Number.isFinite(tgt) ? tgt.toFixed(0) : 'n/a'} ` +
                    `[logL=${s.essLL.toFixed(0)}, aln=${Number.isFinite(s.essAlignment) ? s.essAlignment.toFixed(0) : 'n/a'}, topo=${Number.isFinite(s.essTopology) ? s.essTopology.toFixed(0) : 'n/a'}]  ` +
                    `R̂=${Number.isFinite(s.rHatLL) ? s.rHatLL.toFixed(3) : 'n/a'}` +
                    `${targetESS !== undefined ? `  target ${targetESS}` : ''}\n`
                );
            } : undefined,
        };

        // F2.8 Inc 5b: multi-family mode.  Run the primary input PLUS the
        // --families Stockholm files as a COLLECTION sharing common substitution
        // + indel parameters, each sampling its OWN tree + alignment
        // (\secref{linkage}).  Returns its own per-family output; bypasses the
        // single-history dispatch + reporting below.
        if (opts.families && opts.families.length > 0) {
            await runFamiliesMode(opts, config, initialHistory, priorTerms, params, ext, decodeChar, quiet, outputPath);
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
            // Replica exchange: geometric temperature ladder 1 = T_0 < … < T_{K-1} = hotTemp.
            // The cold (T=1) chain's thinned trace is the posterior sample.  Rungs run
            // concurrently (rungConcurrency=K) unless priorTerms (function-valued) are set,
            // which can't cross the worker boundary → fall back to serial.
            const K = Math.max(1, parseInt(opts.rungs, 10) || 4);
            const hot = parseFloat(opts.hotTemp) || 4;
            const ladder = Array.from({ length: K }, (_, k) => (K === 1 ? 1 : Math.pow(hot, k / (K - 1))));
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
            // (Node + Dawn, or browser) and falls back to WASM otherwise.
            result = await runMCMC(initialHistory, config);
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
            } else if (result.wallClockHit) {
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
                'reattachMtm', 'timeValidSlideMtm', 'timeValidSlide']);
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
                    .reduce((s, k) => s + ((moveWeights as Record<string, number>)[k] ?? 0), 0);
                const finSum = Array.from(fin.values()).reduce((s, w) => s + w, 0);
                process.stderr.write('Adapted move-mix weights (initial% → final%):\n');
                for (const [key, label] of moveNames) {
                    if (!fin.has(key)) continue;
                    const w0 = (moveWeights as Record<string, number>)[key] ?? 0;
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
        // Re-resolve input/output paths from the manifest's absolute
        // paths so the cwd at launch time doesn't matter.  The original
        // option object had relative paths (whatever the user typed);
        // we substitute the manifest's resolved absolutes.
        const opts: Record<string, unknown> = {
            ...manifest.options,
            input: manifest.inputs.inputAbsPath,
            model: manifest.inputs.modelAbsPath,
        };
        if (manifest.outputs.outputAbsPath !== null) opts.output = manifest.outputs.outputAbsPath;
        if (manifest.outputs.traceAbsPath !== null) opts.trace = manifest.outputs.traceAbsPath;
        // F1.6 — re-resolve per-leaf annotation sidecars to their recorded absolute paths.  Route
        // EVERY recorded sidecar (including the one that came from `--dates`, recorded under feature
        // 'sampling.date') through the generic `--leaf-annotations feature=file` list, preserving
        // order and any duplicate features.  Collapsing 'sampling.date' back onto the single `--dates`
        // flag would drop a second file for that feature (e.g. a run given BOTH `--dates f1` and
        // `--leaf-annotations sampling.date=f2`), so a faithful round-trip keeps them all as entries.
        const laAbs = manifest.inputs.leafAnnotationAbsPaths;
        if (laAbs && laAbs.length > 0) {
            opts.leafAnnotations = laAbs.map(({ feature, path: p }) => `${feature}=${p}`);
        }
        // Do not re-write a manifest by default on launch (the original
        // one is already the source of truth).
        delete opts.manifest;
        await executeMcmcRun(opts);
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
