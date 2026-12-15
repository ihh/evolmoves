/**
 * build-run — the host-agnostic, browser-safe INPUT ASSEMBLY for an `evolmoves mcmc`
 * run (increment S2.3b; `doc/plans/compatibility-by-default.md` §3(e),
 * `doc/archive/evolbrew-agentic-interface.md` §1 Layer 1).
 *
 * {@link buildRunFromConfig} is the CLI-side counterpart of the browser worker's
 * `web/src/sampler-inputs.ts:resolveRunInputs`: it turns the parsed run options
 * plus an injected {@link FileResolver} into the in-memory objects a chain runs
 * from — `{ initialHistory, params, alphabet, … }` — WITHOUT touching the disk
 * itself.  It was MECHANICALLY MOVED (cut, not rewritten) out of the CLI's
 * `mcmc` action body: the same model loading, `--final-target` swap-target
 * assembly, input parse (Stockholm-with-tree OR BioNJ warm-start on a tree-less
 * alignment), Mode-1 degree-2 root suppression, and validation, in the same
 * order, so a CLI run is byte-identical before/after the extraction.
 *
 * SCOPE (this increment): the CORE model+history assembly — the exact subset the
 * browser worker also needs.  The OPTIONAL, node-flavoured feature glue that the
 * browser worker does NOT use (per-leaf annotation / deme / trait-CTMC / MASCO /
 * BDMM sidecar loading, which self-registers annotation kinds via
 * `phylogeo/trait-ctmc`) stays in the CLI wrapper, running on the returned
 * `initialHistory`.  See `executeMcmcRun` in `ts/cli/evolmoves.ts`.  The config
 * assembly + run (already extracted, browser-safe) is `ts/run-analysis.ts`
 * (`buildAnalysisConfig` / `runSingleChainAnalysis`); `buildRunFromConfig` ∘
 * `buildAnalysisConfig` is the full run assembly.
 *
 * BROWSER-SAFETY CONTRACT:
 *   - ZERO eager node builtins.  The only `fs` in the static import closure is the
 *     sanctioned {@link FileResolver} seam (`io/file-resolver`, which Vite
 *     externalizes); every input read goes through the injected resolver.
 *   - `process` is never referenced directly: stderr goes through `hooks.log` and
 *     option-validation aborts go through `hooks.fail` (the CLI wires these to
 *     `process.stderr.write` + `process.exit(1)`; a browser host can throw).
 *   - `phylogeo/trait-ctmc` (browser-excluded) is NOT reached from here — its deme
 *     loading stays in the CLI wrapper.
 */

import { Alphabet, parseAlphabet, ALPHABET_PRESETS, alphabetTokenWidth, tokenizeFixedWidth } from '../sequence';
import { codonAlphabet } from '../substmodels/codon';
import { isGapToken, isGapChar } from '../gap-config';
import { alphabetKind, autoPickProposalModel, proposalModelByName, proposalModelRegistry } from '../proposal-models';
import { History, parseStockholm, isValidHistory, suppressDegree2Nodes, GetPairwiseAlignmentMap } from '../history';
import { parseMSA } from '../msa';
import { extendedObservedAlphabet, decodeResidue, InputTolerance, ExtendedAlphabet } from '../iupac';
import { TKF92Params, TKF92IndelParams } from '../tkf';
import { DenseRateMatrix, denseRateMatrixFromJSON, blockyRateMatrixFromJSON, alphabetFromModelJSON } from '../submat';
import { GetTreeNodes, degree } from '../tree';
import {
    detectFormat as detectInputFormat, stockholmHasTree, splitCombinedFastaNewick,
    historyFromTreelessInput, alignmentRows, type DataFormat, type WarmInitModelParams,
} from '../io/warm-init-input';
import { FileResolver, fsFileResolver } from '../io/file-resolver';
import { classifyResidues } from '../alphabet-detect';
import { assertNewickSafeTaxonNames } from '../io/taxon-names';
import { parseOptions } from '../options-spec';
import { ingestGapsAsMissingActive } from '../factor-registry';
// mcmc-runner statically imports `fs`; pull the finalTarget TYPE only (erased).
import type { MCMCConfig } from '../mcmc-runner';

/**
 * F1.7 Electric Monk (fixed-alignment profile) precondition: a TRUE rectangular fixed MSA — every
 * row (including gaps) the same length.  Under gaps-as-missing every gap is kept as a wildcard
 * residue, so a rectangular alignment yields equal-length sequences on every node; a ragged input
 * would silently misalign the columns.  (`validateComposition` is a config-time gate with no access
 * to the alignment DATA, so this DATA precondition is enforced here at ingest, with a clear error.)
 */
function assertRectangularFixedAlignment(h: History): void {
    let expected: number | undefined;
    for (const seq of h.seqs.values()) {
        if (expected === undefined) expected = seq.length;
        else if (seq.length !== expected) {
            throw new Error(
                `Fixed-alignment mode requires a rectangular alignment — every row the ` +
                `same length — but the input rows differ in length (${expected} vs ${seq.length}). ` +
                `Provide a fixed MSA with all rows (including gaps) equal length, or drop --electric-monk ` +
                `to co-sample the alignment.`);
        }
    }
}

/**
 * Issue #54 item 8: true when NO leaf row of the input carries a single residue (every leaf row is
 * empty or all gap characters).  Such an input has nothing to align or infer from — the run used to
 * succeed and write an empty, prior-only history (a star tree with branch lengths ~5 and no columns).
 * Rows are the RAW input rows, so the check is independent of the gaps-as-missing decoder.  Only rows
 * named as leaves of `h` are considered (a joint-history Stockholm also carries internal-node
 * placeholder rows); if no row matches a leaf name the check abstains (returns false).
 *
 * An INDIVIDUAL empty/all-gap row is deliberately NOT refused: a zero-length sequence is a legitimate
 * TKF92 observation (e.g. a taxon that deleted the whole aligned region), and the resulting history
 * is valid.
 */
export function inputHasNoResidues(rows: { name: string; row: string }[], h: History): boolean {
    const leafNames = new Set<string>();
    for (const node of GetTreeNodes(h.tree)) {
        if (degree(node, h.tree) <= 1) {
            const name = h.nodeName.nodeToName.get(node);
            if (name !== undefined) leafNames.add(name);
        }
    }
    const leafRows = rows.filter(r => leafNames.has(r.name));
    if (leafRows.length === 0) {
        // No raw row matched (e.g. every FASTA record had no sequence line at all): fall back to the
        // parsed leaf sequences — refuse only if there are leaves and every one is empty.
        const leafSeqLens: number[] = [];
        for (const [node, seq] of h.seqs) if (leafNames.has(h.nodeName.nodeToName.get(node) ?? '')) leafSeqLens.push(seq.length);
        return leafSeqLens.length > 0 && leafSeqLens.every(n => n === 0);
    }
    return leafRows.every(r => Array.from(r.row).every(c => isGapChar(c) || /\s/.test(c)));
}

/** In a fixed MSA each column spans the entire tree, including unobserved internal
 * nodes. Leaf-only inputs do not carry the internal placeholder rows needed by the
 * joint-history parser to connect homologous columns. Rebuild that connectivity
 * from the gap-as-missing leaf coordinates, without inventing internal observations. */
function fixedAlignmentHistory(h: History): History {
    const nodes = [...GetTreeNodes(h.tree)];
    for (const node of nodes) {
        if (degree(node, h.tree) === 1 && !h.seqs.has(node)) {
            throw new Error(`Fixed-alignment mode requires an observed row for leaf '${h.nodeName.nodeToName.get(node) ?? node}'.`);
        }
    }
    assertRectangularFixedAlignment(h);
    const width = h.seqs.values().next().value?.length ?? 0;
    const msa = Array.from({ length: width }, (_, col) => new Map(nodes.map(node => [node, col])));
    return {
        ...h,
        pairwise: GetPairwiseAlignmentMap(msa, h.tree),
        seqLen: new Map(nodes.map(node => [node, width])),
    };
}

/** The input rows of the history's LEAVES (degree 1), keyed by taxon name — the immutable
 *  fixed alignment that output must reproduce (see {@link restoreFixedLeafRows}). */
function leafInputRows(h: History, rows: { name: string; row: string }[]): Map<string, string> {
    const out = new Map<string, string>();
    for (const { name, row } of rows) {
        const node = h.nodeName.nameToNode.get(name);
        if (node !== undefined && degree(node, h.tree) === 1) out.set(name, row);
    }
    return out;
}

/**
 * Fixed-alignment output fix-up: replace each LEAF row of a Stockholm record (as written by
 * `historyToStockholm`, one `name row` line per node) with that taxon's original input row.
 * Under gaps-as-missing ingest a fixed gap is stored as a wildcard observation, which the generic
 * writer cannot tell apart from a genuine ambiguity code and would print as a residue (`X`/`N`);
 * the leaf alignment is immutable in this profile, so the input row IS the correct output.
 * Tree, internal-node rows and `#=` markup are untouched.  A row whose width differs from the
 * input (which the fixed profile never produces) is left as written.
 */
export function restoreFixedLeafRows(stk: string, fixedLeafRows: ReadonlyMap<string, string>): string {
    return stk.split('\n').map((line) => {
        if (line === '' || line.startsWith('#') || line.startsWith('//')) return line;
        const sp = line.indexOf(' ');
        if (sp <= 0) return line;
        const input = fixedLeafRows.get(line.slice(0, sp));
        return input !== undefined && input.length === line.length - sp - 1
            ? `${line.slice(0, sp)} ${input}` : line;
    }).join('\n');
}

/** Host sinks for the assembly: stderr writer + option-validation abort.  Both
 *  optional (defaults: no-op log, throwing fail) so a browser caller can omit
 *  them.  The CLI wires `{ log: process.stderr.write, fail: () => process.exit(1) }`. */
export interface BuildRunHooks {
    log?: (msg: string) => void;
    fail?: () => never;
}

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

/** Browser-safe basename (drops any `/` or `\` directory prefix) — avoids a static
 *  `import * as path`.  Matches `path.basename` for the label use here. */
function baseName(p: string): string {
    const i = Math.max(p.lastIndexOf('/'), p.lastIndexOf('\\'));
    return i >= 0 ? p.slice(i + 1) : p;
}

export function loadModel(
    modelPath: string,
    fileResolver: FileResolver = fsFileResolver,
    log: (msg: string) => void = () => {},
): { params: TKF92Params; alphabet: Alphabet } {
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
            log(
                `Note: input substitution matrix had expected rate ${rate.toFixed(4)} ≠ 1; ` +
                `rescaled to unit rate so branch lengths are expected-substitutions-per-site (#163).\n`,
            );
        }
    }

    const lambda = json.insrate ?? 0.01;
    const mu = json.delrate ?? lambda * DEFAULT_MU_RATIO;
    const r = json.insextprob ?? json.delextprob ?? 0.5;

    // The support lambda < mu is the condition for the TKF equilibrium length distribution to be
    // proper (\secref{paramprior}).  A model file that SUPPLIES delrate <= insrate therefore
    // specifies no target distribution, and is REFUSED rather than rewritten to lambda*1.1 --
    // rewriting it would silently run a DIFFERENT model than the file declares.
    if (lambda >= mu) {
        throw new Error(indelDomainRefusal(lambda, mu));
    }

    const indel: TKF92IndelParams = { lambda, mu, r };
    return { params: { sub, indel }, alphabet };
}

/** The ratio an ABSENT `delrate` defaults to.
 *
 *  NOT a repair constant: a model file that DOES supply `delrate <= insrate` is refused by
 *  {@link indelDomainRefusal}, never rewritten.  This is only the default for a field nobody gave. */
export const DEFAULT_MU_RATIO = 1.1;

/** The `lambda >= mu` refusal message, shared with the Rust port's `io::indel_domain_refusal`
 *  so both tiers refuse an improper indel domain in the same words.
 *
 *  `\secref{paramprior}`: `insrate < delrate` is the condition for the TKF equilibrium length
 *  distribution to be proper; at `insrate >= delrate` the length law is improper, so the
 *  configuration specifies no target distribution. */
export function indelDomainRefusal(lambda: number, mu: number): string {
    return `model file: insrate (${lambda}) >= delrate (${mu}).  The TKF equilibrium length `
        + `distribution is improper at insrate >= delrate, so this model specifies no target `
        + `distribution; it is refused rather than silently adjusted.  Set delrate > insrate.`;
}

/** Resolve an `--alphabet` spec to an Alphabet: a preset name (dna/rna/protein/codon) or a custom set
 *  parsed by the shared {@link parseAlphabet} (plain chars, or comma-separated tokens). */
export function resolveAlphabet(spec: string): Alphabet {
    const s = spec.trim().toLowerCase();
    if (s === 'codon' || s === 'codons') return codonAlphabet();
    if (ALPHABET_PRESETS[s]) return parseAlphabet(ALPHABET_PRESETS[s]);
    return parseAlphabet(spec);
}

/** Guess a single-character alphabet (dna | rna | protein) from a Stockholm (or aligned FASTA)
 *  alignment's residues, for the no-`-m`, no-`--alphabet` case, via the shared {@link classifyResidues}
 *  rule (nucleotide iff every residue is `ACGTU`/IUPAC-nucleotide and ≥75% are `ACGTUN`; `U` without
 *  `T` ⇒ rna).  An alignment with no residue letters defaults to dna.  (Codon/token alphabets can't be
 *  told from DNA by residue set, so they need an explicit --alphabet.) */
export function detectAlphabet(stkContent: string): string {
    const rows: string[] = [];
    const isFasta = detectInputFormat(stkContent) === 'fasta';
    for (const raw of stkContent.split(/\r?\n/)) {
        const line = raw.trim();
        if (!line) continue;
        if (isFasta) {
            if (line.startsWith('>') || line.startsWith('(')) continue;   // header / pasted Newick
            rows.push(line);
            continue;
        }
        if (line.startsWith('#') || line.startsWith('//')) continue;
        const m = line.match(/^\S+\s+(.+)$/);   // "name   SEQ"
        if (m) rows.push(m[1]);
    }
    return classifyResidues(rows) ?? 'dna';
}

/** Build model parameters WITHOUT a -m file: the alphabet from `--alphabet`, the substitution matrix
 *  from a built-in proposal-ready model (auto-picked by alphabet, or `--subst-model`), and default
 *  TKF92 indel rates.  The substitution matrix is a CONSTANT proposal Q (uniform equilibrium for the
 *  parametric models); v1 does not yet re-fit equilibrium from the data (see warm-init / Phase 4b+). */
export function buildModellessParams(alphabetSpec: string, substModel?: string): { params: TKF92Params; alphabet: Alphabet } {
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
 * is true.
 */
export function isMultiCharAlphabet(alphabet: Alphabet): boolean {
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
 * MULTI-CHAR path (codons = N=3, any fixed-width alphabet = N=k): `tokenizeRow` =
 * {@link tokenizeFixedWidth} at the alphabet's token width splits a row into
 * whole-token columns (`'TTT'`, a `'---'` gap column, a `'***'` placeholder
 * column) and rejects a column mixing gap + non-gap characters.  `decodeChar`
 * then decodes one whole TOKEN: an all-gap-char token (e.g. `'---'`, via the
 * central {@link isGapToken}) → -1 (gap) — this fixes the footgun where the
 * default per-character `decodeResidue` would compare a 3-char token against a
 * 1-char gap char and never see the gap; otherwise the token is looked up in the
 * extended alphabet, with `'?'` as the lenient wildcard.
 */
export function tolerantInput(baseAlph: Alphabet, strict: boolean, gapsAsMissing = false): {
    ext: ExtendedAlphabet; decodeChar: (c: string) => number;
    tokenizeRow?: (row: string) => string[];
} {
    const ext = extendedObservedAlphabet(baseAlph);
    const mode: InputTolerance = strict ? 'strict' : 'lenient';
    if (!isMultiCharAlphabet(baseAlph)) {
        return { ext, decodeChar: (c: string) => decodeResidue(c, ext, mode, gapsAsMissing) };
    }
    // Multi-char-token (codon = N=3, any fixed-width alphabet = N=k) path: decode
    // a whole per-column TOKEN.  The general fixed-width tokenizer takes N from
    // the alphabet (not hardcoded 3) and rejects a mixed gap/non-gap column; gap
    // tests route through the central gap-config.
    const width = alphabetTokenWidth(baseAlph);
    const decodeToken = (tok: string): number => {
        // A gap column is a run of gap characters (e.g. '---'); normally map to -1
        // so parseMSA drops it from the ungapped sequence but still lays a column.
        // F1.7 BEAST fast mode (gapsAsMissing): map it to the synthetic '?' codon
        // wildcard index (all-ones observation = missing data) so the leaf is
        // present in every column (gap-free/rectangular alignment).
        if (isGapToken(tok)) return gapsAsMissing ? ext.wildcardIndex : -1;
        // Otherwise a residue token (or the synthetic '?' wildcard): index it in
        // the extended alphabet.  decodeResidue's single-char gap short-circuit
        // never fires for a >1-char token, so this is the token lookup.
        return decodeResidue(tok, ext, mode, gapsAsMissing);
    };
    return { ext, decodeChar: decodeToken, tokenizeRow: (row: string) => tokenizeFixedWidth(row, width) };
}

/**
 * After parsing, count IUPAC degenerate / wildcard leaf observations (symbol
 * index >= baseSize) and note them.  All three Felsenstein tiers (TS, WASM,
 * WGSL) decode them to multi-one-hot leaves via the shared `buildObservationMap`
 * observation table, so this is purely informational.
 */
export function noteDegenerate(history: History, ext: ExtendedAlphabet, quiet: boolean, log: (msg: string) => void = () => {}): number {
    let n = 0;
    for (const seq of history.seqs.values())
        for (const s of seq) if (s >= ext.baseSize) n++;
    if (n > 0 && !quiet) log(
        `Tolerant input: ${n} IUPAC degenerate/wildcard residue(s) decoded to multi-one-hot leaf observations.\n`);
    return n;
}

// ============================================================
// Run input assembly
// ============================================================

/** The runnable in-memory inputs {@link buildRunFromConfig} produces from the
 *  parsed options + a {@link FileResolver}.  Feeds
 *  `ts/run-analysis.ts:buildAnalysisConfig` (the browser-safe config assembly) —
 *  together they are the full "everything up to `runMCMC`" run assembly. */
export interface BuiltRunInputs {
    /** Parsed + degree-2-suppressed (Mode-1) initial evolutionary history.  The
     *  CLI's optional per-leaf annotation / deme feature glue mutates this
     *  further (adding `leafAnnotations`) before the run. */
    initialHistory: History;
    /** Substitution + indel parameters (from `-m`, or built from `--alphabet`). */
    params: TKF92Params;
    /** The model alphabet (possibly a multi-char codon token set). */
    alphabet: Alphabet;
    /** Extended observed alphabet (degenerate/wildcard codes) for parse + output. */
    ext: ExtendedAlphabet;
    /** Tolerant per-token decoder used for the parse (and any later re-parse). */
    decodeChar: (c: string) => number;
    /** Per-column codon splitter (multi-char alphabets only; else undefined). */
    tokenizeRow?: (row: string) => string[];
    /** Raw input text (Stockholm/FASTA) — the CLI's `#=GS`/`--dates` leaf-annotation
     *  glue re-reads embedded annotations from it. */
    stkContent: string;
    /** `--final-target` substitution-only swap target, or undefined. */
    finalTarget?: MCMCConfig['finalTarget'];
    /** Fixed-alignment (gaps-as-missing, e.g. `--electric-monk`) runs only: each leaf's ORIGINAL
     *  input row (gaps included) keyed by taxon name.  Internally those gaps are wildcard
     *  observations, which the generic Stockholm writer would print as residues (`X`/`N`), so the
     *  CLI restores these rows on output via {@link restoreFixedLeafRows}. */
    fixedLeafRows?: Map<string, string>;
}

/**
 * Assemble the runnable in-memory inputs for a single `evolmoves mcmc` run from
 * the raw commander options + an injected {@link FileResolver}: load the model
 * (or build a modelless default), build the `--final-target` swap target, parse
 * the input into an `initialHistory` (Stockholm-with-tree, or a BioNJ warm-start
 * on a tree-less alignment), suppress the Mode-1 degree-2 root, and validate.
 *
 * Every filesystem read goes through `fileResolver` (Node default: `fsFileResolver`;
 * a browser host injects a `mapFileResolver` over its upload map).  Progress /
 * warning lines go through `hooks.log`; option-validation aborts through
 * `hooks.fail` (the CLI wires these to stderr / `process.exit`).
 *
 * NOTE: `opts` is consumed AS-IS — the caller is responsible for the cross-option
 * derivations that mutate it (e.g. the tree-prior / strict-clock / calibration
 * `--time-tree` implications) BEFORE this is called, exactly as the CLI does.
 */
export async function buildRunFromConfig(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- raw commander opts, mirrors the CLI handler + buildAnalysisConfig
    opts: any,
    fileResolver: FileResolver = fsFileResolver,
    hooks?: BuildRunHooks,
): Promise<BuiltRunInputs> {
    const log = hooks?.log ?? (() => {});
    const fail: () => never = hooks?.fail ?? (() => { throw new Error('buildRunFromConfig: aborted (option validation failed).'); });

    const cfg = parseOptions(opts) as unknown as { input: string; model: string; quiet: boolean; strictInput: boolean };
    const inputPath = cfg.input;
    const modelPath = cfg.model;
    const quiet = cfg.quiet;
    const strictInput = cfg.strictInput;

    // Load model (from -m), or build a modelless default (alphabet + built-in substitution model +
    // default indel rates) when only --alphabet is given.
    if (!quiet) log(modelPath ? 'Loading model...\n' : 'Building model from alphabet + built-in substitution model...\n');
    let params: TKF92Params, alphabet: Alphabet;
    try {
        if (modelPath) {
            ({ params, alphabet } = loadModel(modelPath, fileResolver, log));
        } else {
            let spec = (opts.alphabet as string | undefined) || undefined;
            if (!spec) {
                spec = detectAlphabet(fileResolver(inputPath));
                if (!quiet) log(`Auto-detected alphabet: ${spec}\n`);
            }
            ({ params, alphabet } = buildModellessParams(spec, opts.substModel as string | undefined));
        }
    } catch (e) {
        log(`Error: ${(e as Error).message}\n`);
        return fail();
    }
    if (!quiet && isMultiCharAlphabet(alphabet)) log(
        `Multi-character-token (codon) alphabet detected (${alphabet.length} tokens); ` +
        `parsing input with the per-column codon tokenizer.\n`);

    // #145B: optional pluggable final target.  The chain PROPOSES with -m
    // (cheap) but ACCEPTS against this substitution model (substitution-only
    // swap; indel terms stay -m's).  Lets a cheap LG-proposal chain sample a
    // mixture (e.g. LG+C10) posterior without paying the mixture Forward in
    // the proposal — the accept rescores only changed columns (column memo).
    let finalTarget: MCMCConfig['finalTarget'];
    if (opts.finalTarget) {
        const ftModel = loadModel(opts.finalTarget, fileResolver, log);
        if (ftModel.alphabet.join('') !== alphabet.join('')) {
            log(`Error: --final-target alphabet '${ftModel.alphabet.join('')}' must match -m alphabet '${alphabet.join('')}'.\n`);
            return fail();
        }
        const { makeSubstitutionSwapTarget } = await import('../substitution-swap-target');
        const label = baseName(opts.finalTarget).replace(/\.json$/i, '');
        finalTarget = makeSubstitutionSwapTarget(ftModel.params.sub, label);
        if (!quiet) log(
            `Final target: substitution rescored under '${label}'; proposal + indel terms from '${modelPath ? baseName(modelPath) : `built-in (${opts.alphabet})`}'.\n`);
    }

    if (!quiet) log('Parsing input alignment...\n');
    const stkContent = fileResolver(inputPath);
    // Tree-less input is accepted (like the web app): a Stockholm alignment with a `#=GF NH` tree
    // takes the standard parse; a tree-less Stockholm or an aligned FASTA warm-initialises a BioNJ
    // starting tree from the alignment-implied distances (the same warm-start `evolmoves init` /
    // the web app use), seeded with THIS run's model params.
    const inputFormat = detectInputFormat(stkContent);
    // `ext`/`decodeChar` are also consumed downstream (output writing, degenerate reporting), so build
    // the tolerant decoder unconditionally here regardless of which parse branch runs.
    // F1.7 Electric Monk (fixed-alignment profile): ingest gaps as MISSING DATA (all-ones
    // wildcard leaf observations) rather than absences, so the fixed alignment is gap-free
    // and the Felsenstein peel spans the whole tree at every column.  Driven by the active
    // plugin's declarative `PluginDescriptor.ingestGapsAsMissing` (alias-aware: `--beast-mode`).
    const gapsAsMissing = ingestGapsAsMissingActive(opts);
    const { ext, decodeChar, tokenizeRow } = tolerantInput(alphabet, strictInput, gapsAsMissing);
    let initialHistory: History;
    let fixedLeafRows: Map<string, string> | undefined;
    if (inputFormat === 'stockholm' || inputFormat === 'fasta') {
        // Taxon identifiers are written into Newick trees (samples, final output, manifests); a name
        // containing Newick syntax would be re-read as tree structure, so reject it up front.
        try {
            assertNewickSafeTaxonNames(alignmentRows(
                inputFormat === 'fasta' ? splitCombinedFastaNewick(stkContent).fasta : stkContent, inputFormat,
            ).map((r) => r.name));
        } catch (e) {
            log(`Error: ${(e as Error).message}\n`);
            return fail();
        }
    }
    if (inputFormat === 'stockholm' && stockholmHasTree(stkContent)) {
        ({ history: initialHistory } = parseStockholm(stkContent, ext.alphabet, '-', decodeChar, tokenizeRow));
        if (gapsAsMissing) {
            initialHistory = fixedAlignmentHistory(initialHistory);
            fixedLeafRows = leafInputRows(initialHistory, alignmentRows(stkContent, 'stockholm'));
        }
        noteDegenerate(initialHistory, ext, quiet, log);
    } else if (inputFormat === 'stockholm' || inputFormat === 'fasta') {
        // No tree in the input — build a BioNJ starting tree from the alignment.
        let body = stkContent;
        const format: DataFormat = inputFormat;
        if (inputFormat === 'fasta') {
            const split = splitCombinedFastaNewick(stkContent);
            body = split.fasta;
            if (split.newick && !quiet) log(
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
            log(`Error: could not parse the tree-less alignment: ${(e as Error).message}\n`);
            return fail();
        }
        if ('needs' in res) {
            log(
                'Error: the input sequences are not aligned (unequal lengths), so a starting tree cannot ' +
                'be built directly. Align them first, or run `evolmoves init -i <sequences.fa> -m ' +
                '<model.json>` to build an initial alignment + tree via the warm-start (FSA) pipeline, ' +
                'then run `mcmc` on its output.\n');
            return fail();
        }
        if (!quiet) log('No tree in input — warm-initialising a BioNJ starting tree.\n');
        initialHistory = res.history;
        if (gapsAsMissing) {
            // BioNJ estimates the guide tree using biological (ungapped) sequences.
            // For the fixed target, re-read the ORIGINAL columns with the tolerant
            // missing-data decoder; gap coordinates cannot be recovered from seqs.
            const inputRows = alignmentRows(body, format);
            const nodeRows = new Map(inputRows.map(({ name, row }) =>
                [initialHistory.nodeName.nameToNode.get(name)!, row]));
            const { seqs } = parseMSA(nodeRows, ext.alphabet, '-', decodeChar, tokenizeRow);
            initialHistory = fixedAlignmentHistory({ ...initialHistory, seqs });
            fixedLeafRows = leafInputRows(initialHistory, inputRows);
            noteDegenerate(initialHistory, ext, quiet, log);
        }
    } else {
        log(
            `Error: unrecognised input format for '${inputPath}'. Provide a Stockholm alignment ` +
            '(optionally with a #=GF NH tree) or an aligned FASTA. A bare Newick tree needs a companion ' +
            'alignment; unaligned sequences need `evolmoves init` first.\n');
        return fail();
    }

    // Issue #54 item 8: refuse an input whose leaf rows carry no residues at all (every row empty or
    // all gaps) — there is nothing to align or infer, and the run would write an empty history.
    {
        const rawRows = inputFormat === 'fasta'
            ? alignmentRows(splitCombinedFastaNewick(stkContent).fasta, 'fasta')
            : alignmentRows(stkContent, 'stockholm');
        if (inputHasNoResidues(rawRows, initialHistory)) {
            log(`Error: the input alignment '${inputPath}' contains no residues — every sequence is empty or ` +
                'all gaps — so there is nothing to align or infer. Provide sequences with at least one residue.\n');
            return fail();
        }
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
            log(`Un-rooted (untimed) tree: merged out ${removed} degree-2 node(s) → unrooted (degree-3) topology.\n`);
        }
    }

    // B6 (Ian 2026-10-17): reject a MULTIFURCATING starting tree (any node of degree > 3) cleanly —
    // on BOTH tiers — instead of silently mangling it (TS used to run the chain and drop leaves; the
    // Rust engine panicked in the reattachMtm K-trial).  This is the RUN-INGEST point (after Mode-1
    // un-rooting): a user's MCMC starting tree must be binary.  Leaves are degree 1; a rooted (Mode-2)
    // binary tree has one degree-2 root; every valid internal node is degree 3.  Degree-2 suppression
    // only REMOVES degree-2 nodes (never raises a node above 3), so this is mode-independent.  Placed
    // HERE, not in the shared `parseTreeAndMSA`, because high-degree hubs are LEGITIMATE in internal
    // contexts (the carried-CLV T′ root, BMTR contracted trees, peel test fixtures) that call the parser
    // directly — only the run's starting tree is constrained to binary.
    for (const n of GetTreeNodes(initialHistory.tree)) {
        const d = degree(n, initialHistory.tree);
        if (d > 3) {
            const nm = initialHistory.nodeName?.nodeToName.get(n) ?? n;
            throw new Error(`input tree is not binary: node '${nm}' has degree ${d} > 3 (multifurcations are not supported)`);
        }
    }

    if (!isValidHistory(initialHistory)) {
        log('Warning: Input history failed validation\n');
    }

    return { initialHistory, params, alphabet, ext, decodeChar, tokenizeRow, stkContent, finalTarget, fixedLeafRows };
}
