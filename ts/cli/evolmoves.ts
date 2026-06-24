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
import { Alphabet, indexOfResidue } from '../sequence';
import { History, parseStockholm, historyToStockholm, isValidHistory, suppressDegree2Nodes } from '../history';
import { extendedObservedAlphabet, decodeResidue, InputTolerance, ExtendedAlphabet } from '../iupac';
import { TKF92Params, TKF92IndelParams, tkf92ParamsFromState } from '../tkf';
import { DenseRateMatrix, denseRateMatrixFromJSON, blockyRateMatrixFromJSON } from '../submat';
import { MCMCMoveWeights } from '../mcmc-runner';
import { runMCMC, MCMCConfig, buildTargetConfig } from '../mcmc-runner';
import { runReplicaMCMC, ReplicaMCMCAsyncConfig } from '../replica-mcmc';
import { LogTargetTermSpec } from '../term-codec';
import { runMultiChainMCMC } from '../multichain-mcmc';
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
import { renderBaliPhyMAP, renderTreeAnnotatorNexus } from '../io/writers';
import { parseGappedMSA, scoreMSA } from '../msa-score';
import {
    posteriorPredictiveCheck, renderPosteriorPredictiveTSV,
    renderPosteriorPredictiveHTML,
} from '../postproc/posterior-predictive';
import { mersenneTwisterRNG, seededRNG } from '../rng';

// ============================================================
// Model loading
// ============================================================

interface ModelJSON {
    alphabet: string;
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

    const alphabet: Alphabet = json.alphabet.split('');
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

/**
 * Build the extended observed alphabet + tolerant per-character decoder for an
 * input (ts/iupac.ts).  Use `ext.alphabet` everywhere the base alphabet was
 * passed to parsers / writers so IUPAC degenerate codes get valid indices and
 * round-trip on output; pass `decodeChar` to `parseStockholm` so lowercase
 * inserts uppercase, degenerate codes decode to multi-one-hot wildcards, and
 * unknowns map to a wildcard (lenient) or throw (strict).
 */
function tolerantInput(baseAlph: Alphabet, strict: boolean): {
    ext: ExtendedAlphabet; decodeChar: (c: string) => number;
} {
    const ext = extendedObservedAlphabet(baseAlph);
    const mode: InputTolerance = strict ? 'strict' : 'lenient';
    return { ext, decodeChar: (c: string) => decodeResidue(c, ext, mode) };
}

/** Lenient tolerant `parseStockholm` for read-only consumers of sample traces
 *  (consensus / posterior-predictive / rerun): a trace written by `mcmc` may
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
// passes `--manifest <file>`; consumed by `evolmoves rerun`.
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
     *  only — `rerun` does not use it. */
    timestamp: string;
    /** Name of the subcommand that wrote the manifest. */
    command: 'mcmc';
    /** The parsed CLI option object exactly as commander produced it.
     *  All values are JSON-safe (numbers, strings, booleans).  Loaded
     *  verbatim into `rerun`'s dispatch — paths re-resolved through
     *  `inputs`/`outputs` so the manifest stays relocatable when run
     *  from a different cwd. */
    options: Record<string, unknown>;
    /** Resolved absolute paths to input files at write time. */
    inputs: {
        inputAbsPath: string;
        modelAbsPath: string;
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

/** #159: the camelCase option attribute-names registered on the `mcmc` command
 *  (plus any program-level globals) — the single source of truth for "what a
 *  manifest may contain".  Because `rerun` replays `manifest.options` through the
 *  SAME `executeMcmcRun` handler as `mcmc`, a flag is automatically valid in both
 *  the moment it is registered; this set lets {@link readManifest} REJECT a key
 *  the CLI doesn't understand (a renamed/removed option, or a hand-authored
 *  typo), instead of commander silently applying the default.  Computed at call
 *  time — `program` is fully built by the time a manifest is ever read. */
export function validMcmcOptionKeys(): Set<string> {
    const keys = new Set<string>();
    for (const o of program.options) keys.add(o.attributeName());
    const cmd = program.commands.find((c) => c.name() === 'mcmc');
    if (cmd) for (const o of cmd.options) keys.add(o.attributeName());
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

export const program = new Command();

program
    .name('evolmoves')
    .description('MCMC sampler for joint phylogenetic alignment and tree estimation under the TKF92 indel model')
    .version('1.0.0');

program.command('mcmc', { isDefault: true })
    .description('Run an MCMC chain on a pre-aligned Stockholm input (the default action)')

    .requiredOption('-i, --input <file>', 'Input Stockholm alignment file (with #=GF NH tree)')
    .requiredOption('-m, --model <file>', 'Model parameters JSON file (alphabet, subrate, insrate, delrate, insextprob). Used for BOTH the proposal and the accept/reject target unless --final-target is given.')
    .option('--final-target <file>', 'Pluggable final-target model JSON (#145B): the chain PROPOSES with -m (cheap) but ACCEPTS against this substitution model (e.g. an LG+C10/C20/C60 mixture). Substitution-only — the indel terms stay -m\'s; the per-column substitution likelihood is rescored under this model (column-memoised). Lets a cheap LG-proposal chain sample a mixture posterior without paying the O(L²·C·A) mixture Forward in the proposal. Indel params come from -m, so match -m\'s indel to this model\'s for a clean comparison.')

    // Output
    .option('-o, --output <file>', 'Output Stockholm file for final history (default: stdout)')
    .option('--trace <file>', 'Write per-iteration trace to TSV file')
    .option('--samples <file>', 'Write thinned post-burn-in sampled histories as a multi-record Stockholm trace (the posterior trace consumed by consensus-alignment / consensus-tree / posterior-predictive)')
    .option('--manifest <file>', 'Write a JSON run-manifest (CLI options + git SHA + tool version) suitable for `evolmoves rerun`')
    .option('--diagnostics-json <file>', 'Write a machine-readable per-move observability profile (acceptance + wall + ESJD + topology RF-jump per move type, with per-second rates) for the BAli-Phy-bar benchmark harness')

    // MCMC parameters
    .option('-n, --iterations <n>', 'Number of MCMC iterations', '1000')
    .option('--max-seconds <s>', 'Wall-clock cap in seconds; the chain stops early once exceeded (default: runner default of 1800)')
    .option('-s, --seed <n>', 'Random seed', '42')
    .option('-t, --thinning <n>', 'Record trace every N iterations', '10')
    .option('-b, --burn-in <n>', 'Discard first N iterations as burn-in (output uses post-burn-in state)', '0')
    .option('--auto-burn-in', 'Auto-detect burn-in from the log-likelihood trace (Geweke-based) and discard it from trace output + diagnostics (applied on top of any fixed --burn-in)')

    // Hands-free ("autopilot") mode
    .option('--auto', 'Hands-free mode: enables --auto-burn-in, prints live mixing diagnostics, and a full mixing report at the end. By DEFAULT it auto-stops on TOPOLOGY convergence — ASDSF across --chains independent chains < --asdsf (a single chain cannot certify the tree converged; see doc/findings/balibase-5method-10x-2026-06-14.md). Pass --target-ess to switch to the older single-chain alignment/logL-ESS stop instead.')
    .option('--chains <K>', 'Hands-free ASDSF stop: number of INDEPENDENT chains (different seeds) whose split-frequency agreement is the convergence signal (>=2).', '2')
    .option('--asdsf <thresh>', 'Hands-free ASDSF stop: stop once the Average Standard Deviation of Split Frequencies across chains drops below this (MrBayes: 0.01 good, 0.05 acceptable).', '0.01')
    .option('--target-ess <N>', 'Switch hands-free to the single-chain ESS stop: stop once the post-burn-in ESS (see --ess-metric) reaches N (upper-bounded by -n / --max-seconds). Implies --auto. NOTE: a single chain cannot certify topology convergence — prefer the default ASDSF stop for tree-sensitive work.')
    .option('--ess-metric <metric>', 'For the --target-ess single-chain stop: "alignment" (alignment-trace ESS), "topology" (RF-distance tree-trace ESS — the right signal when the goal is sampling TREES, since alignment ESS saturates first), "mixed" (min of the two over whichever actually varies — robust when one is frozen: a strong-mode topology or an ungapped alignment), or "logL". Default alignment.', 'alignment')
    .option('--diagnostic-interval <samples>', 'Cadence (in recorded samples per chain) of live diagnostics + the convergence check in --auto mode', '50')
    // Replica exchange (parallel tempering) — better mixing on rugged alignment/topology posteriors
    .option('--replica', 'Use replica exchange: run a temperature ladder with periodic swaps; the cold (T=1) chain is the posterior trace. Pass --target-ess to auto-stop once the cold chain reaches that ESS (per --ess-metric, checked after each swap block); otherwise runs the full -n / --max-seconds budget. Rungs run concurrently across worker threads when no priorTerms are set.')
    .option('--rungs <K>', 'Replica exchange: number of temperature rungs (cold T=1 .. hot)', '4')
    .option('--hot-temp <T>', 'Replica exchange: hottest-rung temperature; ladder is geometric from 1 to T', '4')
    .option('--swap-interval <n>', 'Replica exchange: MCMC iterations between adjacent-pair swap attempts', '10')
    .option('--rung-concurrency <n>', 'Replica exchange: rungs to run concurrently across worker threads (default 1 = serial; >1 needs the tsx loader and no priorTerms)', '1')
    .option('--adapt-ladder', 'Replica exchange: adaptively re-space the interior temperatures during the run to equalise adjacent-pair swap acceptance (endpoints T=1 and the hot rung stay fixed; serial rungs only). The cold-chain samples stay valid throughout.')
    .option('--indel-temper-fraction <f>', 'Replica exchange: temper the indel/length likelihood by only this fraction of the substitution tempering — hot-rung indel temperature is 1+(T-1)·f. f=1 (default) tempers indels fully (can cause hot-rung length runaway on protein); f=0 tempers substitution only (recommended for hard protein families); ~0.3 is a good moderate value. The cold (T=1) rung is unaffected, so the posterior is unchanged.', '1')

    // Input tolerance
    .option('--strict-input', 'Reject sequences containing unknown characters instead of decoding them as wildcards. Default (lenient): uppercase, decode IUPAC degenerate codes (R/Y/N, B/Z/X) to multi-one-hot wildcards, and map any unrecognized character to a full wildcard.')

    // Move weights
    .option('--weight-align <w>', 'Weight for subtree realignment moves', '5')
    .option('--weight-branch <w>', 'Weight for single-branch (Holmes-Bruno) realignment moves', '3')
    .option('--weight-node <w>', 'Weight for node-centred (Redelings-Suchard 3-branch) realignment moves', '3')
    .option('--weight-spra <w>', 'Weight for subtree prune-regraft with alignment (SPRA) moves', '1')
    .option('--weight-spr <w>', 'Weight for subtree prune-regraft (SPR) moves', '1')
    .option('--weight-nnia <w>', 'Weight for NNI-with-realignment (NNIA) moves — local topology + localized realign; the topology-mixing fix at scale (BAli-Phy mechanism)', '2')
    .option('--weight-nni <w>', 'Weight for NNI (topology-only) moves', '2')
    .option('--weight-scale <w>', 'Weight for tree-scaling moves', '2')
    .option('--weight-slide <w>', 'Weight for branch-sliding moves', '3')
    .option('--weight-slice-branch <w>', 'Weight for SliceBranch moves — Gibbs slice-sample one branch length in log-space. Default 0 (off)', '0')
    .option('--weight-slide-node <w>', 'Weight for SlideNode moves — local (distance-weighted) fixed-MSA prune-graft, single MH. Default 0 (off)', '0')
    .option('--weight-slide-node-align <w>', 'Weight for SlideNodeAlign moves — local realign prune-graft-align, single MH. Default 0 (off)', '0')
    .option('--weight-spra-pendant-mtm <w>', 'Weight for reattachMtm moves — single-target SPRA that RESAMPLES the pendant length via a K-try MTM over (offset, pendant) pairs (#103). Default 0 (off)', '0')
    .option('--pendant-tries <K>', 'Number of (offset, pendant) MTM trials for reattachMtm', '4')
    .option('--pendant-rate <r>', 'Rate of the fixed Exp pendant proposal for reattachMtm (a run constant); 0 = auto (1/mean-initial-branch-length)', '0')
    .option('--reattach-attach <mode>', 'Attachment-edge selection for the global prune-regraft moves SPRA/SPR/reattachMtm: "likelihood" (default — the bali-phy-style proposal: draw the edge ∝ exp(β·carried-substitution-logSub); lifts per-attempt topology acceptance on divergent families) | "uniform" (pick the target edge uniformly). NNI/NNIA (symmetric) and SlideNode (distance-weighted) keep their own policies. Hastings-corrected, DB-exact either way.', 'likelihood')
    .option('--reattach-attach-beta <b>', 'Inverse-temperature β for --reattach-attach likelihood (sharper selection as β grows; validated range ≤0.3). Hastings-corrected, so DB-exact for any β.', '0.1')
    .option('--weight-timevalid-slide-mtm <w>', 'Weight for the time-valid subtree-slide MTM — gibbsSPR-in-Mode-2 over time-valid attachment edges, exploiting the relaxed-clock reattachment freedom (#111). REQUIRES a Mode-2 (time-tree) chain with a UCLN clock term. Default 0 (off)', '0')
    .option('--weight-timevalid-slide <w>', 'Weight for the SINGLE-TRY time-valid subtree-slide — one realignment DP at one drawn edge, single-MH accept (bali-phy-shaped; lengths optimised by the cheap time/rate moves). REQUIRES --time-tree. Default 0 (off)', '0')    .option('--slide-reach <d>', 'SlideNode-family graph-distance reach for the local candidate set (Infinity = whole tree). Default Infinity', 'Infinity')
    .option('--slide-decay <r>', 'SlideNode/SlideNodeAlign distance decay per extra edge (1 = uniform within reach)', '1')
    .option('--slice-width <w>', 'Slice initial width (SliceBranch / sliced variants)', '1')
    .option('--slice-steps <m>', 'Slice step-out cap (SliceBranch / sliced variants)', '10')
    .option('--adapt-weights', 'Auto-tune the move-mix weights during the run: periodically re-weight the built-in moves toward those producing the largest expected squared jump in log-target (ESJD), via diminishing adaptation (stays ergodic, no freeze). Only moves with a positive --weight-* are adapted; an ergodicity floor keeps each ≥10% of its equal share. Works with or without --replica.')
    .option('--adapt-weights-interval <n>', 'Iterations between move-weight re-tunings (with --adapt-weights)', '200')
    .option('--adapt-weights-gain <g>', 'Initial diminishing-adaptation gain for move-weight re-tuning (with --adapt-weights)', '0.4')
    .option('--adapt-objective <obj>', 'With --adapt-weights: "esjd" (default — re-weight toward the largest squared jump in log-target, which is alignment-dominated and starves topology moves) or "mixed" (share-balance alignment-ESJD and topology RF-jump² so the tree movers keep a fair share — the right objective when sampling TREES matters; robust if alignment OR topology is frozen).', 'esjd')

    // Algorithm parameters
    .option('--expansion-prob <p>', 'Subtree expansion probability for SampleSubtree', '0.5')
    .option('--band-width <k>', 'Band width for alignment envelopes (Infinity for full)', 'Infinity')
    .option('--scale-bound <a>', 'Log-scaling factor bound A for tree-scaling move', '0.1')
    .option('--forward-memory-budget <cells>', 'Cap SMIDE Forward memory: subrectangles above this envelope-cell count use linear-space strips instead of the full Lx*Ly matrix (Infinity = full matrix)', 'Infinity')

    // Sampling-term flags (F2.1 GTR / F2.4 +Γ / +I / F5.10 tabulated likelihood / Exp BL prior).
    // Each flag registers a LogTargetTerm + its operators when set; the chain's
    // M-H sampler picks them up via Stage 2B's term-operator scheduling.
    .option('--gtr', 'Sample GTR substitution parameters via the data-informed Holmes-Rubin block-Gibbs moves (\\secref{subparamgibbs}; F2.1). Frequencies sampled by default (--weight-gtr-freq, default 1); exchangeabilities OFF by default (--weight-gtr-exch, default 0 — weakly identified for protein). Seeded from the model. Conflicts with nothing; replaces the retired log-Gaussian simplex moves.')
    .option('--no-gtr-normalize', 'With --gtr: DISABLE unit-rate Q normalization (for experiments). Normalization is ON by default (#163): Q is rescaled to unit expected substitution rate (−Σπ_i Q_ii=1) so branch lengths are expected-substitutions-per-site (MrBayes/BEAST convention) and seeding from the model reproduces it exactly.')
    .option('--gamma <K>', 'Register +Γ IID rate mixture with K rate categories (F2.4; Yang 1994 median method)')
    .option('--invariable', 'Register +I (invariable-sites) class (F2.4)')
    .option('--bl-prior-rate <rate>', 'Register iid Exp(rate) per-branch length prior')
    .option('--time-tree', 'Mode-2 (time-tree): reparameterize branch lengths as node-time × per-branch clock-rate; enables the time-valid subtree-slide MTM + time/rate moves. Adds a constant-size coalescent (Ne) + UCLN relaxed-clock prior; node times/rates are derived from the warm-start tree (exact, likelihood-preserving). Single-chain only.')
    .option('--coalescent-ne <Ne>', 'Mode-2 coalescent effective size Ne (default: coalescent MLE of the warm-start node times)')
    .option('--clock-sd <sigma>', 'Mode-2 UCLN clock log-sd (default: fit to the warm-start per-branch rates, floored at 0.25)')
    .option('--clock-mean <M>', 'Mode-2 UCLN clock log-mean (default: fit to the warm-start per-branch rates)')
    .option('--tabulate-time-grid <spec>',
        'Register the F5.10 tabulated-likelihood approximator: spec is "cMin:ratio:K" (e.g. 1e-4:1.414:30). ' +
        'Tabulates both exp(Q·t) AND α/β/γ(t) on the shared geometric grid; piecewise-constant lookup. ' +
        'Combined with cross-eval caching (v2), gives cache hits on iterations where branch lengths stay in the same cells.')
    .option('--weight-gtr-exch <w>', 'With --gtr: selection weight of the Holmes-Rubin exchangeability block-Gibbs move. Default 0 (exch fixed at the model — weakly identified for protein); set >0 to sample exchangeabilities.', '0')
    .option('--weight-gtr-freq <w>', 'With --gtr: selection weight of the Holmes-Rubin frequency (Dirichlet-from-occupancy) block-Gibbs move.', '1')
    .option('--gtr-block-size <K>', 'With --gtr and a positive --weight-gtr-exch: initial exchangeability block size (adapts toward the throughput optimum during burn-in)', '8')
    .option('--weight-gamma-alpha <w>', 'Selection weight of the +Γ alphaSlide operator', '1')
    .option('--weight-invariable-pinv <w>', 'Selection weight of the +I pInvSlide operator', '1')
    .option('--sample-indel', 'Resample the TKF92 indel parameters (λ, μ, r) under the priors of \\secref{indelparam}: three Metropolis moves — ratio (κ=λ/μ, holding μ), overall rate (scale λ,μ together preserving κ), and fragment-extension r. Starts from the model\'s configured (λ,μ,r).')
    .option('--weight-indel-kappa <w>', 'Selection weight of the indel ratio (κ=λ/μ) resampling move (with --sample-indel)', '1')
    .option('--weight-indel-rate <w>', 'Selection weight of the indel overall-rate (joint λ,μ scale) move (with --sample-indel)', '1')
    .option('--weight-indel-r <w>', 'Selection weight of the indel fragment-extension (r) move (with --sample-indel)', '1')
    .option('--indel-rate-prior-mean <m>', 'Mean of the Exp prior on λ for --sample-indel (rate h = 1/mean). Default = the model\'s configured λ.')
    .option('--mixfrag [file]', 'Use the MixFrag fragment-mixture indel model (LaTeX Appendix \\secref{mixfrag}) as the indel TARGET factor instead of TKF92: each fragment draws a categorical "fragtype" with its own geometric extension r_f and weight w_f. No argument ⇒ the bundled trained F=2 Pfam mixture (a short- and a long-fragment class); a JSON file {"exts":[...],"weights":[...]} ⇒ that mixture. Keeps the chain\'s own λ,μ; proposals stay TKF92 (valid M-H).')

    // Display
    .option('-q, --quiet', 'Suppress progress output')
    .option('-v, --verbose', 'Print acceptance rates and diagnostics after run')

    .action(executeMcmcRun);

// eslint-disable-next-line @typescript-eslint/no-explicit-any -- commander
// hands back the parsed-options object as `any`; downstream parseInt /
// parseFloat enforce field-by-field validity.  Tightening to a typed
// shape would require 40-line `as string` casts at every use site for no
// runtime benefit.
async function executeMcmcRun(opts: any): Promise<void> {
        // Parse options
        const inputPath = opts.input as string;
        const modelPath = opts.model as string;
        const outputPath = opts.output as string | undefined;
        const tracePath = opts.trace as string | undefined;
        const samplesPath = opts.samples as string | undefined;
        const maxSeconds = opts.maxSeconds !== undefined ? parseFloat(opts.maxSeconds) : undefined;
        const manifestPath = opts.manifest as string | undefined;
        const iterations = parseInt(opts.iterations, 10);
        const seed = parseInt(opts.seed, 10);
        const thinning = parseInt(opts.thinning, 10);
        const burnIn = parseInt(opts.burnIn, 10);
        const quiet = !!opts.quiet;
        // Hands-free ("autopilot") mode.  --target-ess implies --auto; --auto
        // implies --auto-burn-in + the live/final mixing report.
        const targetESS = opts.targetEss !== undefined ? parseFloat(opts.targetEss) : undefined;
        const autoMode = !!opts.auto || targetESS !== undefined;
        const essMetric: 'logL' | 'alignment' | 'topology' | 'mixed' =
            opts.essMetric === 'logL' ? 'logL' : opts.essMetric === 'topology' ? 'topology'
                : opts.essMetric === 'mixed' ? 'mixed' : 'alignment';
        const diagnosticInterval = Math.max(8, parseInt(opts.diagnosticInterval, 10) || 50);
        // Hands-free DEFAULT stop = multi-chain ASDSF (topology convergence).
        // Single-chain ESS stop is opt-in via --target-ess; --replica is its own
        // path.  A single chain cannot certify topology convergence, so ASDSF is
        // the default for bare --auto.
        const useAsdsf = autoMode && !opts.replica && targetESS === undefined;
        const numChains = Math.max(2, parseInt(opts.chains, 10) || 2);
        const asdsfThreshold = parseFloat(opts.asdsf);
        const verbose = !!opts.verbose || autoMode;
        // The ASDSF path applies per-chain burn-in internally before pooling, so
        // skip the downstream Geweke auto-burn-in (it would re-cut a pooled,
        // multi-chain trace nonsensically).
        const autoBurn = (!!opts.autoBurnIn || autoMode) && !useAsdsf;
        const strictInput = !!opts.strictInput;

        const moveWeights: MCMCMoveWeights = {
            alignSubtree: parseFloat(opts.weightAlign),
            alignBranch: parseFloat(opts.weightBranch),
            alignNode: parseFloat(opts.weightNode),
            pruneGraftAlign: parseFloat(opts.weightSpra),
            pruneGraft: parseFloat(opts.weightSpr),
            nniAlign: parseFloat(opts.weightNnia),
            nni: parseFloat(opts.weightNni),
            treeScale: parseFloat(opts.weightScale),
            branchSlide: parseFloat(opts.weightSlide),
            sliceBranch: parseFloat(opts.weightSliceBranch),
            slideNode: parseFloat(opts.weightSlideNode),
            slideNodeAlign: parseFloat(opts.weightSlideNodeAlign),
            reattachMtm: parseFloat(opts.weightSpraPendantMtm),
            timeValidSlideMtm: parseFloat(opts.weightTimevalidSlideMtm),
            timeValidSlide: parseFloat(opts.weightTimevalidSlide),
        };

        const expansionProb = parseFloat(opts.expansionProb);
        const bandWidth = opts.bandWidth === 'Infinity' ? Infinity : parseInt(opts.bandWidth, 10);
        const scaleBound = parseFloat(opts.scaleBound);
        const forwardMemoryBudget = opts.forwardMemoryBudget === 'Infinity'
            ? Infinity : parseInt(opts.forwardMemoryBudget, 10);
        // #71 — auto-adjusting kernel (move-mix) weights.
        const adaptMoveWeights = !!opts.adaptWeights;
        const moveWeightAdaptInterval = parseInt(opts.adaptWeightsInterval, 10);
        const moveWeightAdaptGain = parseFloat(opts.adaptWeightsGain);
        const moveWeightAdaptObjective: 'esjd' | 'mixed' = opts.adaptObjective === 'mixed' ? 'mixed' : 'esjd';

        // Validate
        if (!fs.existsSync(inputPath)) {
            process.stderr.write(`Error: Input file not found: ${inputPath}\n`);
            process.exit(1);
        }
        if (!fs.existsSync(modelPath)) {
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
            const modelAbsPath = path.resolve(process.cwd(), modelPath);
            const outputAbsPath = outputPath ? path.resolve(process.cwd(), outputPath) : null;
            const traceAbsPath = tracePath ? path.resolve(process.cwd(), tracePath) : null;
            writeManifest(
                path.resolve(process.cwd(), manifestPath),
                opts,
                { inputAbsPath, modelAbsPath },
                { outputAbsPath, traceAbsPath },
            );
            if (!quiet) process.stderr.write(`Wrote run manifest to ${manifestPath}\n`);
        }

        // Load model and input
        if (!quiet) process.stderr.write('Loading model...\n');
        const { params, alphabet } = loadModel(modelPath);

        // #145B: optional pluggable final target.  The chain PROPOSES with -m
        // (cheap) but ACCEPTS against this substitution model (substitution-only
        // swap; indel terms stay -m's).  Lets a cheap LG-proposal chain sample a
        // mixture (e.g. LG+C10) posterior without paying the mixture Forward in
        // the proposal — the accept rescores only changed columns (column memo).
        let finalTarget: MCMCConfig['finalTarget'];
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
                `Final target: substitution rescored under '${label}'; proposal + indel terms from '${path.basename(modelPath)}'.\n`);
        }

        if (!quiet) process.stderr.write('Parsing input alignment...\n');
        const stkContent = fs.readFileSync(inputPath, 'utf-8');
        const { ext, decodeChar } = tolerantInput(alphabet, strictInput);
        let { history: initialHistory } = parseStockholm(stkContent, ext.alphabet, '-', decodeChar);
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
                process.stderr.write(`Un-rooted Mode-1 tree: merged out ${removed} degree-2 node(s) → unrooted (degree-3) topology.\n`);
            }
        }

        if (!isValidHistory(initialHistory)) {
            process.stderr.write('Warning: Input history failed validation\n');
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
        // Phase 1 (doc/plans/worker-term-serialization.md): plain-data specs parallel
        // to `priorTerms`, built from the SAME opts object so the two never drift.
        // They let the replica ladder run parameter sampling on the CONCURRENT path
        // (the worker rebuilds the live terms via buildTerm).  Time-tree terms have
        // no spec — but Mode-2 is single-chain only, so they never need one.
        const priorTermSpecs: LogTargetTermSpec[] = [];
        if (opts.gtr) {
            // GTR substitution sampling = the data-informed Holmes-Rubin block-Gibbs
            // moves (\secref{subparamgibbs}).  SEED exch/freq from the model's
            // substitution matrix (e.g. LG), so the chain starts at the model and
            // samples AROUND it.  Frequencies are sampled by default (weight 1);
            // exchangeabilities default to weight 0 (weakly identified for protein —
            // see ts/experiments/diag-hr-essbench.ts) — opt in with --weight-gtr-exch.
            const { gtrBlockGibbsPrior } = await import('../substmodels/gtr-blockgibbs');
            const { gtrParamsFromRateMatrix } = await import('../substmodels/gtr');
            const exchW = parseFloat(opts.weightGtrExch);
            const gtrOpts = {
                init: gtrParamsFromRateMatrix(params.sub),
                blockSize: parseInt(opts.gtrBlockSize, 10),
                exchWeight: exchW,
                freqWeight: parseFloat(opts.weightGtrFreq),
                normalize: opts.gtrNormalize !== false,
            };
            priorTerms.push(gtrBlockGibbsPrior(params, gtrOpts));
            priorTermSpecs.push({ type: 'gtrBlockGibbs', opts: gtrOpts });
            if (!quiet) process.stderr.write(`Registered GTR substitution prior (Holmes-Rubin block-Gibbs \\secref{subparamgibbs}; seeded from model, freq weight ${opts.weightGtrFreq}, exch weight ${exchW}${exchW > 0 ? `, block size ${opts.gtrBlockSize}` : ' (exch fixed)'}${opts.gtrNormalize !== false ? ', unit-rate normalized' : ', UN-normalized (--no-gtr-normalize)'}).\n`);
        }
        if (opts.gamma) {
            const K = parseInt(opts.gamma, 10);
            const { gammaIidRateMixture } = await import('../substmodels/gamma');
            const gammaOpts = { K, alphaOpWeight: parseFloat(opts.weightGammaAlpha) };
            priorTerms.push(gammaIidRateMixture(gammaOpts));
            priorTermSpecs.push({ type: 'gammaIidRateMixture', opts: gammaOpts });
            if (!quiet) process.stderr.write(`Registered +Γ IID rate mixture (K=${K} categories).\n`);
        }
        if (opts.invariable) {
            const { invariableSitesPrior } = await import('../substmodels/invariable');
            const invOpts = { pInvOpWeight: parseFloat(opts.weightInvariablePinv) };
            priorTerms.push(invariableSitesPrior(invOpts));
            priorTermSpecs.push({ type: 'invariableSites', opts: invOpts });
            if (!quiet) process.stderr.write(`Registered +I invariable-sites class.\n`);
        }
        if (opts.sampleIndel) {
            const { indelRatesPrior } = await import('../substmodels/indel-rates');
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
            priorTerms.push(indelRatesPrior(indelOpts));
            priorTermSpecs.push({ type: 'indelRates', opts: indelOpts });
            if (!quiet) process.stderr.write(`Registered indel-parameter resampling (λ,μ,r); Exp(λ) prior mean ${priorMean.toFixed(4)}.\n`);
        }
        if (opts.mixfrag) {
            const { mixfragIndelTarget, MIXFRAG_F2_PFAM } = await import('../substmodels/mixfrag');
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
                priorTerms.push(mixfragIndelTarget(mixfragOpts));
            } catch (e) {
                process.stderr.write(`Error: invalid MixFrag mixture: ${(e as Error).message}\n`);
                process.exit(1);
            }
            priorTermSpecs.push({ type: 'mixfrag', opts: mixfragOpts });
            if (!quiet) process.stderr.write(`Registered MixFrag indel target (F=${mixture.exts.length}, ${src}); λ,μ from model, proposals stay TKF92.\n`);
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
            const { exponentialBranchLengthPrior } = await import('../priors');
            priorTerms.push(exponentialBranchLengthPrior(rate));
            priorTermSpecs.push({ type: 'exponentialBranchLength', rate });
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
            const { tabulatedLikelihoodApproximator } = await import('../substmodels/tabulated-likelihood');
            const tabOpts = { cMin, ratio, K, mode: 'piecewise-constant' as const };
            priorTerms.push(tabulatedLikelihoodApproximator(tabOpts));
            priorTermSpecs.push({ type: 'tabulatedLikelihood', opts: tabOpts });
            if (!quiet) process.stderr.write(`Registered F5.10 tabulated likelihood (cMin=${cMin}, ratio=${ratio}, K=${K} grid points, piecewise-constant).\n`);
        }

        // F3 Mode-2 (time-tree): derive node times × per-branch clock rates from the
        // warm-start tree (exact, likelihood-preserving — B = ρ·duration), register the
        // coalescent × UCLN prior + the time/rate move operators, and hand the chain the
        // Mode-2 extra-state.  This is what lets `--weight-timevalid-slide-mtm` run.
        let resumeExtra: Map<string, any> | undefined;
        if (opts.timeTree) {
            if (opts.replica) { process.stderr.write('Error: --time-tree is single-chain only (not --replica)\n'); process.exit(1); }
            const { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } = await import('../tree-state');
            const { constantCoalescentTermFixedNe, coalescentIntervals } = await import('../timetree/coalescent');
            const { uclnClockTerm } = await import('../timetree/clocks');
            const { timeTreeMovesTerm, timeTreeRateMovesTerm } = await import('../timetree/moves');
            const { makeBranchKey, Children, degree } = await import('../tree');
            const tree = initialHistory.tree;
            const nodes = [...GetTreeNodes(tree)];
            let root = nodes.find(n => degree(n, tree) === 2);
            if (root === undefined) root = nodes.filter(n => degree(n, tree) >= 3).sort((a, b) => a - b)[0];
            if (root === undefined) { process.stderr.write('Error: --time-tree needs an internal node (tree too small)\n'); process.exit(1); }
            // Node times by depth-from-leaves: t_n = max_c (t_c + B(n,c)) ⇒ t_parent > t_child everywhere.
            const nodeTimes = new Map<number, number>();
            const visit = (n: number): number => {
                const kids = Children(n, tree, root!);
                if (kids.length === 0) { nodeTimes.set(n, 0); return 0; }
                let t = 0;
                for (const c of kids) t = Math.max(t, visit(c) + initialHistory.branchLength.get(makeBranchKey(n, c))!);
                nodeTimes.set(n, t); return t;
            };
            visit(root);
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
            resumeExtra = new Map<string, any>([
                ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
                ['tree.clockRates', clockRatesStateSlot(clockRates)],
                ['tree.root', rootStateSlot(root)],
            ]);
            const { N, S } = coalescentIntervals(tree, nodeTimes);
            const Ne = opts.coalescentNe !== undefined ? parseFloat(opts.coalescentNe) : Math.max(1e-3, S / Math.max(1, N - 1));
            priorTerms.push(
                constantCoalescentTermFixedNe(Ne),
                uclnClockTerm({ logMean: M, logSd: sigma }),
                timeTreeMovesTerm({ logScaleBound: 0.5 }),
                timeTreeRateMovesTerm({ logScaleBound: 0.5 }),
            );
            if (!quiet) process.stderr.write(`Mode-2 (time-tree): rooted at node ${root}, Ne=${Ne.toFixed(4)} (coalescent MLE), UCLN(logMean=${M.toFixed(3)}, logSd=${sigma.toFixed(3)}); coalescent×UCLN prior + time/rate moves registered.\n`);
            // Mode-2 footgun guard: the Mode-1 topology moves re-topologize the tree
            // but do NOT re-key the clockRates slot, silently corrupting the Mode-2
            // extra (clockRates ↔ tree mismatch → a later deriveBranchLengths throws).
            // Mode-2 has its own topology movers (the time-valid slides), so disable
            // the Mode-1 ones here.  See memory mode2-mode1-topology-move-corruption.
            const mode1TopoMoves: (keyof MCMCMoveWeights)[] = [
                'pruneGraftAlign', 'pruneGraft', 'nniAlign', 'nni',
                'slideNode', 'slideNodeAlign', 'reattachMtm',
            ];
            const disabledTopo = mode1TopoMoves.filter(mk => (moveWeights[mk] ?? 0) > 0);
            for (const mk of disabledTopo) moveWeights[mk] = 0;
            if (disabledTopo.length > 0) {
                process.stderr.write(`Mode-2 (time-tree): DISABLED Mode-1 topology moves [${disabledTopo.join(', ')}] — they corrupt the clock-rate state in Mode-2 (they re-topologize without re-keying clockRates). Use the time-valid slides (--weight-timevalid-slide / --weight-timevalid-slide-mtm) for topology in Mode-2.\n`);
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
                process.stderr.write(`Initial log-likelihood: ${initialLL.toFixed(4)}${folded}\n`);
                process.stderr.write(`Running ${iterations} MCMC iterations (seed=${seed}, thinning=${thinning})...\n`);
            }
        }

        // Build async MCMC config
        const config: MCMCConfig = {
            seed,
            numIterations: iterations,
            params,
            moveWeights,
            slideReach: parseFloat(opts.slideReach),
            slideDecay: parseFloat(opts.slideDecay),
            sliceWidth: parseFloat(opts.sliceWidth),
            sliceSteps: parseInt(opts.sliceSteps, 10),
            pendantTries: parseInt(opts.pendantTries, 10),
            pendantRate: parseFloat(opts.pendantRate),
            reattachAttach: opts.reattachAttach === 'uniform' ? 'uniform' : 'likelihood',
            reattachAttachBeta: parseFloat(opts.reattachAttachBeta),
            adaptMoveWeights,
            moveWeightAdaptObjective,
            moveWeightAdaptInterval,
            moveWeightAdaptGain,
            subtreeExpansionProb: expansionProb,
            bandWidth,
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
            const rcReq = Math.max(1, parseInt(opts.rungConcurrency, 10) || 1);
            // adaptLadder + adaptMoveWeights both need serial rungs (the worker
            // pool bakes per-position temps + one fixed move-mix and relabels on
            // swap, so neither per-position adaptation can ride along).
            // Phase 1 (doc/plans/worker-term-serialization.md): priorTerms now run on
            // the CONCURRENT path IF every term carries a matching spec (the worker
            // rebuilds them).  finalTarget is still serial-only (Phase 3); adaptLadder
            // / adaptMoveWeights need serial (per-position state can't ride the pool).
            const specsComplete = priorTerms.length > 0 && priorTermSpecs.length === priorTerms.length;
            const rc = (adaptLadder || adaptMoveWeights) ? 1
                : finalTarget ? 1
                : (priorTerms.length > 0 && !specsComplete) ? 1
                : rcReq;
            if (!quiet) {
                const forcedSerialReason = adaptLadder ? 'adaptLadder'
                    : adaptMoveWeights ? 'adaptWeights'
                    : finalTarget ? 'finalTarget set'
                    : (priorTerms.length > 0 && !specsComplete) ? 'priorTerms without specs'
                    : '';
                process.stderr.write(
                    `Replica exchange: ${K} rungs, ladder [${ladder.map(t => t.toFixed(2)).join(', ')}], ` +
                    `swap every ${swapInterval} iters, rungConcurrency=${rc}` +
                    `${rc === 1 && rcReq > 1 && forcedSerialReason ? ` (forced serial — ${forcedSerialReason})` : ''}` +
                    `${adaptLadder ? ', adaptive spacing ON' : ''}` +
                    `${adaptMoveWeights ? ', adaptive weights ON (per rung, per swap-block)' : ''}\n`);
                if (targetESS !== undefined) process.stderr.write(
                    `Replica ESS auto-stop: stop when the cold (T=1) chain reaches ESS(${essMetric})=${targetESS} ` +
                    `(checked after each swap block; still capped by -n / --max-seconds)\n`);
            }
            const replicaConfig: ReplicaMCMCAsyncConfig = {
                seed, numIterations: iterations, params, moveWeights,
                subtreeExpansionProb: expansionProb, bandWidth, thinning, burnIn,
                logScaleBound: scaleBound, forwardMemoryBudget, maxWallClockSeconds: maxSeconds,
                priorTerms: priorTerms.length > 0 ? priorTerms : undefined,
                priorTermSpecs: specsComplete ? priorTermSpecs : undefined,
                finalTarget,
                temperatures: ladder, swapInterval, rungConcurrency: rc, alphabet: ext.alphabet,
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
                ['timeValidSlideMtm', 'Time-valid subtree-slide (Mode-2 MTM)'],
                ['timeValidSlide', 'Time-valid subtree-slide (Mode-2 single-MH)'],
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
// Subcommand: rerun — re-execute a manifest.json from a prior
// `evolmoves mcmc --manifest` invocation.  Bit-identical chain
// output is the contract (deterministic RNG + same seed + same
// input files at the recorded absolute paths).
// ============================================================

program.command('rerun')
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
        // paths so the cwd at rerun time doesn't matter.  The original
        // option object had relative paths (whatever the user typed);
        // we substitute the manifest's resolved absolutes.
        const opts: Record<string, unknown> = {
            ...manifest.options,
            input: manifest.inputs.inputAbsPath,
            model: manifest.inputs.modelAbsPath,
        };
        if (manifest.outputs.outputAbsPath !== null) opts.output = manifest.outputs.outputAbsPath;
        if (manifest.outputs.traceAbsPath !== null) opts.trace = manifest.outputs.traceAbsPath;
        // Do not re-write a manifest by default on rerun (the original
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

program.command('init')
    .description('Build an initial History from unaligned (or partially-prepared) sequences via the warm-start pipeline')
    .requiredOption('-i, --input <fasta>', 'Input FASTA file (unaligned or pre-aligned; gaps detected automatically)')
    .requiredOption('-m, --model <file>', 'Model parameters JSON file (alphabet + TKF92 + sub matrix)')
    .option('-o, --output <file>', 'Output Stockholm file with #=GF NH tree (default: stdout)')
    .option('--newick <file>', 'Optional Newick tree; if given, skip BioNJ and go from step B to D directly')
    .option('-s, --seed <n>', 'Random seed for AMAP pair selection', '42')
    .option('--tau-init <tau>', 'Initial τ for per-pair Newton-Raphson distance fit', '1.0')
    .option('--posterior-threshold <eps>', 'Sparse-match-posterior reporting threshold', '0.01')
    .option('--gap-factor <g>', 'Gap factor for sequence annealing (larger ⇒ more conservative; lower ⇒ more merges)', '1.0')
    .option('--top-k-factor <k>', 'Keep top ceil(k·L·lnL) match posteriors per pair instead of a fixed --posterior-threshold (adaptive; rescues near-diagonal warm-starts on divergent/deep families). Pair with --gap-factor 0.', undefined)
    .option('--match-prob-threshold <p>', 'Min match posterior for an annealer merge candidate (default 0.01; set 0 with --top-k-factor)', undefined)
    .option('--newton-iters <n>', 'Number of Newton-Raphson iterations per pair', '5')
    .option('--pair-strategy <s>', 'Pair selection strategy: full | erdos_renyi | auto', 'auto')
    .option('--aligner <a>', 'Warm-start aligner for the MSA step: viterbi-sl (Viterbi + single-linkage; highest initial likelihood, default) | fsa (consistency-annealing; the only WASM-accelerated option) | profile-nj (profile neighbour-joining; cleanest MSA, slowest). See doc/findings/warmstart-alternatives.md.', 'viterbi-sl')
    .option('--strict-input', 'Reject unknown characters instead of tidying them. Default (lenient): uppercase, treat -/./~ as gaps, and collapse IUPAC degenerate / unknown codes to a representative base for the warm-start (run `mcmc` on the original alignment for ambiguity-aware likelihood).')
    .option('-q, --quiet', 'Suppress progress output')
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
                const { residues, colMap } = encodeWithGaps(s, alphabet, '-', initDecode);
                sequences.push(residues);
                colAssignments.push(colMap);
                if (s.length > nCols) nCols = s.length;
            }
            presupMSA = { colAssignments, nCols };
        } else {
            for (const s of fasta.seqs) {
                const { residues } = encodeWithGaps(s, alphabet, '-', initDecode);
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

program.command('consensus-alignment')
    .description('Build a consensus alignment from a posterior trace of histories via the Herman et al. 2015 column-DAG MEA decoder (F4.2)')
    .requiredOption('-i, --input <stk>', 'Multi-record Stockholm trace file')
    .requiredOption('-m, --model <file>', 'Model JSON (for alphabet)')
    .option('-o, --output <prefix>', 'Output file prefix (writes <prefix>.fasta + <prefix>.reliabilities.tsv)')
    .option('--objective <mode>', 'MEA objective: "tcs" (expected total-column score, default) or "sps" (expected sum-of-pairs: each column weighted by its #ungapped-row pairs r(r-1)/2, favouring dense columns)', 'tcs')
    .option('--method <m>', 'Consensus method: "mea" (column-DAG MEA decoder, default) or "fsa" (FSA sequence-annealing on the trace-implied pairwise residue-alignment marginals)', 'mea')
    .option('--gap-factor <x>', 'FSA method only: AMAP gap/TGF factor (1.0 = AMA-accuracy default; higher = fewer gaps)', parseFloat)
    .option('--match-prob-threshold <x>', 'FSA method only: minimum trace marginal for a residue pair to be a merge candidate (default 0.01)', parseFloat)
    .option('-q, --quiet', 'Suppress progress output')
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

program.command('consensus-tree')
    .description('Build the maximum-clade-credibility tree (per-branch posterior support) from a posterior trace of histories')
    .requiredOption('-i, --input <stk>', 'Multi-record Stockholm trace file')
    .requiredOption('-m, --model <file>', 'Model JSON (for alphabet)')
    .option('-o, --output <prefix>', 'Output prefix (writes <prefix>.nex + <prefix>.nwk + <prefix>.clades.tsv)')
    .option('-q, --quiet', 'Suppress progress output')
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

program.command('score-msa')
    .description('Score a test alignment against a reference: SPS (sum-of-pairs recall), precision, and TCS (total-column score). Accepts FASTA or Stockholm.')
    .requiredOption('-t, --test <msa>', 'Test alignment (FASTA or Stockholm)')
    .requiredOption('-r, --reference <msa>', 'Reference alignment (FASTA or Stockholm)')
    .option('--tsv', 'Emit a single tab-separated line (sps, precision, tcs, refPairs, testPairs, sharedPairs, refCols, matchedCols, nCommon) instead of the human-readable report')
    .option('--core-blocks', 'Restrict scoring to BAliBASE core blocks: only reference residues whose character is upper-case (the reliable columns) are counted')
    .option('-q, --quiet', 'Suppress the taxon-overlap warnings')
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

program.command('posterior-predictive')
    .description('Posterior-predictive check: simulate forward from posterior samples, compare summary statistics (F4.3)')
    .requiredOption('--observed <stk>', 'Observed (truth) history in Stockholm format')
    .requiredOption('--posterior <stk>', 'Posterior trace (multi-record Stockholm)')
    .requiredOption('-m, --model <file>', 'Model JSON for simulator (TKF92 + sub matrix)')
    .option('-o, --output <prefix>', 'Output prefix (writes <prefix>.tsv + <prefix>.html); default: stdout TSV only')
    .option('-K, --num-samples <K>', 'Number of posterior samples to use (default: all)', '0')
    .option('-s, --seed <n>', 'RNG seed for the simulator', '42')
    .option('--max-leaf-length <L>', 'Reject-resample if any simulated leaf exceeds this length', '500')
    .option('-q, --quiet', 'Suppress progress output')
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

program.command('marginal-likelihood')
    .description('Estimate log p(D) via Xie 2011 stepping-stone marginal-likelihood (F4.4)')
    .requiredOption('-i, --input <file>', 'Input Stockholm alignment file')
    .requiredOption('-m, --model <file>', 'Model parameters JSON file')
    .option('-K, --rungs <K>', 'Number of stepping-stone increments (ladder has K+1 points)', '50')
    .option('--alpha <a>', 'Beta(α, 1.0) ladder shape (denser near β=0; smaller α → denser)', '0.3')
    .option('--num-iter-per-rung <n>', 'MCMC iterations PER RUNG (post-burnIn)', '500')
    .option('--burn-in-per-rung <n>', 'Burn-in iterations discarded BEFORE the sample window', '200')
    .option('-s, --seed <n>', 'Random seed (per-rung seed is seed + k * 1000003)', '20260610')
    .option('--bootstrap-replicates <n>', 'Bootstrap replicates for SE (0 to skip)', '200')
    .option('--prior-rate <rate>', 'Rate for the iid Exp(rate) per-branch prior (REQUIRED proper for β=0)', '1.0')
    // Move weights (kept simple — the chains target the power posterior,
    // not the posterior, so default weights are tuned to mix the prior
    // contribution as well as the data contribution; identical to mcmc).
    .option('--weight-align <w>', 'Weight for subtree realignment moves', '5')
    .option('--weight-spra <w>', 'Weight for SPRA moves', '1')
    .option('--weight-spr <w>', 'Weight for SPR moves', '1')
    .option('--weight-scale <w>', 'Weight for tree-scaling moves', '2')
    .option('--weight-slide <w>', 'Weight for branch-sliding moves', '3')
    .option('--weight-slice-branch <w>', 'Weight for SliceBranch moves — Gibbs slice-sample one branch length in log-space. Default 0 (off)', '0')
    .option('--weight-slide-node <w>', 'Weight for SlideNode moves — local (distance-weighted) fixed-MSA prune-graft, single MH. Default 0 (off)', '0')
    .option('--weight-slide-node-align <w>', 'Weight for SlideNodeAlign moves — local realign prune-graft-align, single MH. Default 0 (off)', '0')
    .option('--weight-spra-pendant-mtm <w>', 'Weight for reattachMtm moves — single-target SPRA that RESAMPLES the pendant length via a K-try MTM over (offset, pendant) pairs (#103). Default 0 (off)', '0')
    .option('--pendant-tries <K>', 'Number of (offset, pendant) MTM trials for reattachMtm', '4')
    .option('--pendant-rate <r>', 'Rate of the fixed Exp pendant proposal for reattachMtm (a run constant); 0 = auto (1/mean-initial-branch-length)', '0')
    .option('--reattach-attach <mode>', 'Attachment-edge selection for the global prune-regraft moves SPRA/SPR/reattachMtm: "likelihood" (default — the bali-phy-style proposal: draw the edge ∝ exp(β·carried-substitution-logSub); lifts per-attempt topology acceptance on divergent families) | "uniform" (pick the target edge uniformly). NNI/NNIA (symmetric) and SlideNode (distance-weighted) keep their own policies. Hastings-corrected, DB-exact either way.', 'likelihood')
    .option('--reattach-attach-beta <b>', 'Inverse-temperature β for --reattach-attach likelihood (sharper selection as β grows; validated range ≤0.3). Hastings-corrected, so DB-exact for any β.', '0.1')
    .option('--weight-timevalid-slide-mtm <w>', 'Weight for the time-valid subtree-slide MTM — gibbsSPR-in-Mode-2 over time-valid attachment edges, exploiting the relaxed-clock reattachment freedom (#111). REQUIRES a Mode-2 (time-tree) chain with a UCLN clock term. Default 0 (off)', '0')
    .option('--weight-timevalid-slide <w>', 'Weight for the SINGLE-TRY time-valid subtree-slide — one realignment DP at one drawn edge, single-MH accept (bali-phy-shaped; lengths optimised by the cheap time/rate moves). REQUIRES --time-tree. Default 0 (off)', '0')    .option('--slide-reach <d>', 'SlideNode-family graph-distance reach for the local candidate set (Infinity = whole tree). Default Infinity', 'Infinity')
    .option('--slide-decay <r>', 'SlideNode/SlideNodeAlign distance decay per extra edge (1 = uniform within reach)', '1')
    .option('--slice-width <w>', 'Slice initial width (SliceBranch / sliced variants)', '1')
    .option('--slice-steps <m>', 'Slice step-out cap (SliceBranch / sliced variants)', '10')
    .option('--band-width <k>', 'Band width for alignment envelopes (Infinity = full)', 'Infinity')
    .option('--expansion-prob <p>', 'Subtree expansion probability for SampleSubtree', '0.5')
    .option('--scale-bound <a>', 'Log-scaling factor bound A for tree-scaling move', '0.1')
    .option('--json', 'Output result as JSON instead of human-readable text')
    .option('-q, --quiet', 'Suppress progress output (per-rung dots)')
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
