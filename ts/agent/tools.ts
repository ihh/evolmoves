/**
 * agent/tools — the HOST-AGNOSTIC, browser-safe capability API for an EvolMoves agent
 * (MCP increment 1; `doc/archive/evolbrew-agentic-interface.md` §3 Layer 0/1, §4 tool surface).
 *
 * This is Layer 1 of the two-layer agentic interface.  It is what BOTH hosts call:
 *   - Host A — the MCP stdio server (`ts/mcp/server.ts`, Node-only), and
 *   - Host B — a future in-browser agent (reuses this module directly).
 *
 * It is a THIN projection over ALREADY-SHIPPED functions — it reimplements no model logic:
 *   - `allPlugins()`            (`ts/plugin-registry-index.ts`)  — the model catalogue,
 *   - `validateComposition()`   (`ts/evolbrew/manifest-builder.ts`) — the legality gate,
 *   - `assertComposition()` / `buildRunManifest()` (same) — the manifest builder,
 *   - `exclusiveGroupsOf()` / `pluginServesAlphabet()` (`ts/plugin-registry.ts`) — composition predicates.
 *
 * BROWSER-SAFETY CONTRACT: ZERO eager node builtins.  Its whole static-import closure
 * (plugin-registry-index, manifest-builder, options-spec, plugin-registry) is pure declarations —
 * no `fs`/`path`/`os`, no `@modelcontextprotocol/sdk`.  It is re-exported from `ts/browser.ts`
 * (the node-free barrel) so a Vite build can tree-shake it.  The MCP SDK import lives ONLY in
 * Layer 2 (`ts/mcp/server.ts`), which is NOT in the browser barrel.
 *
 * ─────────────────────────────────────────────────────────────────────────────────────────────
 * SAFETY RAIL (§6/§10):
 * The read/build tools here are READ-ONLY or PURE-BUILD (they compose a `manifest.json` object in
 * memory).  Increment 2 adds the RUN-LIFECYCLE tools (`launch`/`get_diagnostics`/`stop`/
 * `summarize_results`), which DO start/observe/stop an in-process MCMC run.  Per §6/§10, LAUNCH is
 * AUTONOMOUS — a local run is the user's OWN compute, so the agent may start/stop it without a human
 * gate.  The hard human gate is reserved for LEDGER POSTING (publishing a result to the shared
 * crowdsourcing ledger) — and there are NO ledger tools on this surface.  The run-lifecycle tools
 * execute through an INJECTED {@link RunHost} (Node-only `NodeRunHost`; a browser could inject its
 * worker host); when no host is wired they report "run-lifecycle not available on this host".
 * ─────────────────────────────────────────────────────────────────────────────────────────────
 */

import {
    PluginDescriptor, PluginCategory, OutputType, ParameterDescriptor,
    exclusiveGroupsOf, pluginServesAlphabet,
} from '../plugin-registry';
import { allPlugins } from '../plugin-registry-index';
import {
    BuilderConfig, CompositionViolation, RunManifest,
    validateComposition, buildRunManifest,
} from '../evolbrew/manifest-builder';
import { UnsupportedConstruct } from '../io/beast-import';
import { beastToBuilderConfig } from '../io/beast-import';
import { parseBeastXML } from '../io/beast-xml';

/** A JSON-Schema fragment (kept structurally loose — v1 tool schemas are hand-small projections). */
export type JSONSchema = Record<string, unknown>;

/** One MCP-shaped tool descriptor: `{name, description, inputSchema}` where `inputSchema` is JSON
 *  Schema (the serialization an MCP `tools/list` needs, projected from the registry where natural). */
export interface AgentToolDescriptor {
    name: string;
    description: string;
    inputSchema: JSONSchema;
}

// ============================================================================================
// Tool 1 — list_models
// ============================================================================================

/** The presets the alphabet-filter accepts (matches `--alphabet` presets + `pluginServesAlphabet`). */
export type AlphabetPreset = 'dna' | 'rna' | 'protein' | 'codon';

export interface ListModelsFilter {
    /** Restrict to a plugin `category` (tree-prior / substitution / indel / clock / …). */
    category?: PluginCategory;
    /** Restrict to plugins whose model is DEFINED for this alphabet (via `pluginServesAlphabet`). */
    alphabet?: AlphabetPreset;
    /** Free-text goal: a case-insensitive substring matched over name/displayName/description/doc/
     *  category/outputs — a lightweight relevance filter the agent uses to narrow the catalogue. */
    goal?: string;
}

/** The compact per-plugin summary `list_models` returns (the agent reads these to shortlist, then
 *  calls `describe_model` for the rich per-option detail). */
export interface ModelSummary {
    name: string;
    displayName: string;
    category: PluginCategory;
    description: string;
    alphabetKinds?: string[];
    outputs?: OutputType[];
}

function summarize(p: PluginDescriptor): ModelSummary {
    const s: ModelSummary = {
        name: p.name, displayName: p.displayName, category: p.category, description: p.description,
    };
    if (p.alphabetKinds) s.alphabetKinds = p.alphabetKinds;
    if (p.outputs) s.outputs = p.outputs;
    return s;
}

/**
 * Enumerate the model catalogue, optionally filtered by `category`, `alphabet`, and/or a free-text
 * `goal`.  Backed by `allPlugins()` (the SINGLE registry the CLI/UI also read); ordering is the
 * registry's own (tree priors → factors → compositional terms, each by display priority).
 */
export function listModels(filter: ListModelsFilter = {}): ModelSummary[] {
    const { category, alphabet, goal } = filter;
    const needle = goal?.trim().toLowerCase();
    return allPlugins()
        .filter((p) => {
            if (category && p.category !== category) return false;
            // pluginServesAlphabet errs toward COMPATIBLE for a plugin with no alphabetKinds.
            if (alphabet && !pluginServesAlphabet(p, alphabet)) return false;
            if (needle) {
                const hay = [
                    p.name, p.displayName, p.description, p.doc ?? '', p.category,
                    ...(p.outputs ?? []),
                ].join(' ').toLowerCase();
                if (!hay.includes(needle)) return false;
            }
            return true;
        })
        .map(summarize);
}

// ============================================================================================
// Tool 2 — describe_model
// ============================================================================================

/** The full descriptor PROJECTION `describe_model` returns — the rich per-option detail (params
 *  with their statistical `semanticType`, composition predicates, required inputs, outputs, docs).
 *  This is where the heavy typing lives, so `build_run`'s input schema can stay permissive. */
export interface ModelDescription {
    name: string;
    displayName: string;
    category: PluginCategory;
    description: string;
    /** Self-documentation Markdown + hyperlinked citations (from the descriptor's `doc`). */
    doc?: string;
    /** Sampled parameters, each with its statistical `semanticType` (rate/probability/simplex/…). */
    parameters: ParameterDescriptor[];
    /** The FULL set of exclusive groups this plugin occupies (via `exclusiveGroupsOf` — includes
     *  factor-ownership-implied groups), i.e. one active plugin allowed per group. */
    exclusiveGroups: string[];
    /** Cross-category `conflictsWith` declarations (beyond shared exclusive groups). */
    conflictsWith?: string[];
    /** An exclusive group that MUST have an active occupant for this plugin to be valid
     *  (e.g. a molecular clock requires an active `tree-prior`). */
    requiresGroup?: string;
    /** SHARED top-level inputs this plugin requires (e.g. serial tree priors need `dates`). */
    requiresInput?: string[];
    /** Inline annotation alternatives, keyed by required shared input. */
    inputLeafAnnotations?: Record<string, string>;
    /** This plugin's OWN required sub-form options (e.g. BDMM/MASCO need a deme-data file). */
    requiredOptionKeys?: string[];
    /** Per-leaf annotation features this plugin needs (e.g. phylogeography deme labels). */
    requiresLeafAnnotations?: string[];
    /** The alphabet kinds the model is defined for; absent ⇒ any alphabet. */
    alphabetKinds?: string[];
    /** Whether selecting this plugin implies a dated time-tree (`--time-tree`). */
    impliesTimeTree?: boolean;
    /** The inference-artifact types this plugin produces. */
    outputs?: OutputType[];
    /** Per-output meanings for THIS model (falls back to the generic table when omitted). */
    outputDocs?: Partial<Record<OutputType, string>>;
    /** The `OPTION_SPECS` keys this plugin owns (its sub-form option knobs). */
    optionKeys?: string[];
    /** Experimental / reference / not-yet-general seam. */
    experimental?: boolean;
}

/** Look up a plugin descriptor by `name` (throws on an unknown name — a caller/logic bug). */
function pluginByName(name: string): PluginDescriptor {
    const p = allPlugins().find((x) => x.name === name);
    if (!p) throw new Error(`agent/tools: unknown model '${name}' (not in the plugin registry).`);
    return p;
}

/**
 * The full descriptor projection for one model — the rich detail the agent reasons over to CHOOSE
 * and to know what a model needs/produces.  Throws on an unknown `name`.  Backed by the
 * `PluginDescriptor` + the composition predicates (`exclusiveGroupsOf`).
 */
export function describeModel(name: string): ModelDescription {
    const p = pluginByName(name);
    const d: ModelDescription = {
        name: p.name,
        displayName: p.displayName,
        category: p.category,
        description: p.description,
        parameters: p.parameters ?? [],
        exclusiveGroups: exclusiveGroupsOf(p),
    };
    if (p.doc !== undefined) d.doc = p.doc;
    if (p.conflictsWith) d.conflictsWith = p.conflictsWith;
    if (p.requiresGroup) d.requiresGroup = p.requiresGroup;
    if (p.requiresInput) d.requiresInput = p.requiresInput;
    if (p.inputLeafAnnotations) d.inputLeafAnnotations = p.inputLeafAnnotations;
    if (p.requiredOptionKeys) d.requiredOptionKeys = p.requiredOptionKeys;
    if (p.requiresLeafAnnotations) d.requiresLeafAnnotations = p.requiresLeafAnnotations;
    if (p.alphabetKinds) d.alphabetKinds = p.alphabetKinds;
    if (p.impliesTimeTree !== undefined) d.impliesTimeTree = p.impliesTimeTree;
    if (p.outputs) d.outputs = p.outputs;
    if (p.outputDocs) d.outputDocs = p.outputDocs;
    if (p.optionKeys) d.optionKeys = p.optionKeys;
    if (p.experimental !== undefined) d.experimental = p.experimental;
    return d;
}

// ============================================================================================
// Tool 3 — check_composition
// ============================================================================================

export interface CheckCompositionInput {
    /** Selected plugin `name`s (tree-prior/factor radios + compositional checkboxes). */
    activePlugins: string[];
    /** Raw form values keyed by `OPTION_SPECS` key — needed to evaluate `requiresInput` (M10) /
     *  `requiredOptionKeys` (M8) violations (e.g. serial tree priors need `dates`). */
    optionValues?: Record<string, string | boolean | undefined>;
    /** Preset alphabet, so the M9 alphabet-mismatch check can fire (codon GY94 on protein data). */
    alphabet?: AlphabetPreset;
}

export interface CheckCompositionResult {
    ok: boolean;
    violations: CompositionViolation[];
}

/**
 * The legality gate over a selection + option values — the SAME `validateComposition` the builder,
 * CLI, and BEAST importer funnel through.  Never throws for a legality problem (that is
 * `{ok:false, violations}`); throws only on a genuinely unknown plugin name.
 */
export function checkComposition(input: CheckCompositionInput): CheckCompositionResult {
    const config: BuilderConfig = {
        activePlugins: input.activePlugins,
        optionValues: input.optionValues,
        alphabet: input.alphabet,
    };
    return validateComposition(config, allPlugins());
}

// ============================================================================================
// Tool 4 — build_run
// ============================================================================================

/** `build_run` result: a legal config yields `{ok:true, manifest}`; an illegal one yields
 *  `{ok:false, violations}` (the composition gate) rather than throwing. */
export type BuildRunResult =
    | { ok: true; manifest: RunManifest }
    | { ok: false; violations: CompositionViolation[] };

/**
 * Build a runnable `manifest.json` from an agent-authored {@link BuilderConfig}.  Runs the
 * composition gate FIRST: on a violation it returns `{ok:false, violations}` (does NOT throw);
 * otherwise it builds via the shipped `buildRunManifest` and returns `{ok:true, manifest}`.
 *
 * SAFETY: this only ASSEMBLES the manifest object — it does not launch or persist anything.  The
 * caller (or a human, per the §6 rail) decides whether to run it.
 */
export function buildRun(config: BuilderConfig): BuildRunResult {
    const plugins = allPlugins();
    const gate = validateComposition(config, plugins);
    if (!gate.ok) return { ok: false, violations: gate.violations };
    // Legal per the composition gate — build the manifest.  (buildRunManifest re-asserts the same
    // gate internally, then may still throw for a genuinely incomplete config — e.g. a value-flag
    // plugin with no value, or no input alignment — which is a malformed request, surfaced to the host.)
    const manifest = buildRunManifest(config, plugins);
    return { ok: true, manifest };
}

// ============================================================================================
// Tool 9 — import_beast
// ============================================================================================

/** `import_beast` result: the projected {@link BuilderConfig} (ready for `check_composition`/`build_run`)
 *  plus the importer's warnings + surfaced unsupported constructs (never silently dropped). */
export interface ImportBeastResult {
    config: BuilderConfig;
    warnings: string[];
    unsupported: UnsupportedConstruct[];
    /** TSV (leaf<TAB>date) when the XML carries tip dates; else undefined. */
    datesTSV?: string;
    /** TSV (leaf<TAB>value) for a deme/discrete trait, when present. */
    traitTSV?: string;
    /** The trait's name (`location`, `deme`, …), when a trait TSV is emitted. */
    traitName?: string;
}

/**
 * Parse a BEAST2 (or BEAST1-tutorial) XML string and PROJECT it onto a runnable {@link BuilderConfig}
 * (the model selections + option values + inline Stockholm alignment).  The returned `config` funnels
 * through the SAME gate as every other host — feed it to `check_composition` / `build_run`.  Unsupported
 * BEAST constructs are RETURNED (in `unsupported`), never silently dropped.  Browser-safe: `beast-xml`
 * is a pure regex parser and `beast-import` pulls only browser-safe modules, so `import_beast` stays in
 * the node-free barrel alongside the other read/build tools.
 */
export function importBeast(xml: string): ImportBeastResult {
    const conv = beastToBuilderConfig(parseBeastXML(xml));
    const out: ImportBeastResult = {
        config: conv.config,
        warnings: conv.warnings,
        unsupported: conv.unsupported,
    };
    if (conv.datesTSV !== undefined) out.datesTSV = conv.datesTSV;
    if (conv.traitTSV !== undefined) out.traitTSV = conv.traitTSV;
    if (conv.traitName !== undefined) out.traitName = conv.traitName;
    return out;
}

// ============================================================================================
// Run lifecycle — the pluggable RunHost (increment 2)
// ============================================================================================

/** The lifecycle state of a launched run. */
export type RunStatus = 'running' | 'done' | 'cancelled' | 'error';

/** A non-blocking snapshot of a run's progress + mixing, returned by `get_diagnostics`. */
export interface RunDiagnostics {
    runId: string;
    status: RunStatus;
    /** Iterations committed so far (≤ `totalIters`). */
    iter: number;
    /** The configured iteration budget (`--iterations`). */
    totalIters: number;
    /** Overall move acceptance rate over the run so far, in [0,1]. */
    acceptRate: number;
    /** Effective sample size of the log-likelihood trace (present once enough thinned samples exist). */
    ess?: number;
    /** Average standard deviation of split frequencies (multi-chain only; absent for a single chain). */
    asdsf?: number;
    /** Failure message when `status === 'error'`. */
    error?: string;
}

/** One inference artifact produced by `summarize` (beyond the consensus tree + alignment). */
export interface RunOutputArtifact {
    /** A stable artifact tag (`'alignment'` / `'tree'` / a plugin `OutputType`). */
    type: string;
    /** A suggested filename (e.g. `consensus.fasta`). */
    name: string;
    /** The artifact's text content. */
    content: string;
}

/** The consensus + artifacts a finished run yields, returned by `summarize_results`. */
export interface RunSummary {
    runId: string;
    /** Iterations actually run. */
    iterations: number;
    /** Number of thinned post-burn-in samples the consensus was decoded from. */
    samples: number;
    /** Log-likelihood at the end of the chain. */
    finalLogL: number;
    /** Maximum-clade-credibility consensus tree, rooted Newick (with clade annotations). */
    consensusNewick: string;
    /** MEA (maximum-expected-accuracy) consensus alignment, as FASTA text. */
    consensusAlignment: string;
    /** Additional per-output artifacts (the consensus tree + alignment, plus any plugin outputs). */
    artifacts: RunOutputArtifact[];
}

/**
 * A pluggable in-process run executor.  The capability layer stays browser-safe (this is an
 * interface only — no node builtins, no run execution here); a concrete host is INJECTED into
 * {@link callAgentTool} (Node-only `ts/mcp/run-host.ts:NodeRunHost`, or a browser worker host).
 * Launch/stop are autonomous (a local run is the user's own compute — see the safety rail above).
 */
export interface RunHost {
    /** Start a run from a builder config; returns immediately with the new run's id (never blocks). */
    launch(config: BuilderConfig): Promise<{ runId: string }>;
    /** A non-blocking snapshot of the run's progress + mixing. */
    getDiagnostics(runId: string): RunDiagnostics;
    /** Cooperatively cancel the run (it ends with `status === 'cancelled'`, its partial trace kept). */
    stop(runId: string): void;
    /** Decode the consensus tree + alignment + artifacts.  THROWS if the run has not finished. */
    summarize(runId: string): RunSummary;
}

/** The optional module-level default host (a host may register itself once instead of threading it
 *  through every {@link callAgentTool} call).  An explicit `host` argument still takes precedence. */
let defaultRunHost: RunHost | undefined;

/** Register the default {@link RunHost} used by the run-lifecycle tools when no explicit host is passed. */
export function setRunHost(host: RunHost | undefined): void {
    defaultRunHost = host;
}

/** Resolve the host to dispatch a run-lifecycle tool to, or throw a clear "not available" error. */
function requireHost(name: string, host: RunHost | undefined): RunHost {
    const h = host ?? defaultRunHost;
    if (!h) throw new Error(`agent/tools: run-lifecycle not available on this host (no RunHost wired for '${name}').`);
    return h;
}

// ============================================================================================
// Tool descriptors (the MCP `tools/list` surface) + the host-agnostic dispatcher
// ============================================================================================

/** The distinct plugin categories present in the registry — the `list_models` category enum
 *  (projected from the registry, per §3 Layer 0, so it never drifts). */
function categoryEnum(): PluginCategory[] {
    return [...new Set(allPlugins().map((p) => p.category))];
}

const ALPHABET_ENUM: AlphabetPreset[] = ['dna', 'rna', 'protein', 'codon'];

/** The BuilderConfig JSON-Schema (shared by `build_run` and `launch`): a permissive object — the
 *  rich per-option typing is surfaced via `describe_model` + enforced by validateComposition. */
const BUILDER_CONFIG_SCHEMA: JSONSchema = {
    type: 'object',
    additionalProperties: true,
    properties: {
        activePlugins: { type: 'array', items: { type: 'string' }, description: 'Selected plugin names.' },
        optionValues: { type: 'object', additionalProperties: true, description: 'Raw option values keyed by OPTION_SPECS key (strings/booleans).' },
        inputPath: { type: 'string', description: 'Path to the input Stockholm alignment (or use inputData for inline content).' },
        inputData: { type: 'string', description: 'Inline Stockholm alignment content (self-contained manifest).' },
        modelPath: { type: 'string', description: 'Path to a model JSON file (or use alphabet for a built-in model).' },
        modelData: { type: 'string', description: 'Inline model JSON content.' },
        alphabet: { type: 'string', description: 'Alphabet preset/spec when no model file is given (dna/rna/protein/codon or a custom set).' },
        substModel: { type: 'string', description: 'Built-in substitution model to force with alphabet.' },
        outputPath: { type: 'string', description: 'Output alignment path.' },
        tracePath: { type: 'string', description: 'Trace TSV output path.' },
    },
};

/** The `{ runId }` input schema shared by the observe/stop/summarize tools. */
const RUN_ID_SCHEMA: JSONSchema = {
    type: 'object',
    additionalProperties: false,
    required: ['runId'],
    properties: { runId: { type: 'string', description: 'The run id returned by launch.' } },
};

/**
 * The tool descriptors (JSON Schema input, projected from the registry where natural).  The read/build
 * tools (`list_models`/`describe_model`/`check_composition`/`build_run`/`import_beast`) need no host; the
 * four run-lifecycle tools (`launch`/`get_diagnostics`/`stop`/`summarize_results`) dispatch to an
 * injected {@link RunHost}.
 */
export function agentTools(): AgentToolDescriptor[] {
    return [
        {
            name: 'list_models',
            description:
                'Enumerate the EvolMoves model catalogue (tree priors, substitution/indel factors, ' +
                'clocks, and freely-composable terms) with descriptions, citations, and output types. ' +
                'Optionally filter by category, alphabet, or a free-text goal.',
            inputSchema: {
                type: 'object',
                additionalProperties: false,
                properties: {
                    category: { type: 'string', enum: categoryEnum(), description: 'Restrict to one plugin category.' },
                    alphabet: { type: 'string', enum: ALPHABET_ENUM, description: 'Restrict to models defined for this alphabet (dna/rna/protein/codon).' },
                    goal: { type: 'string', description: 'Free-text goal; case-insensitive substring match over name/description/doc/outputs.' },
                },
            },
        },
        {
            name: 'describe_model',
            description:
                'Full descriptor for one model: sampled parameters (with statistical types), ' +
                'composition constraints (exclusive groups, conflictsWith, requiresGroup), required ' +
                'inputs/annotations, output artifacts, and self-documentation with citations.',
            inputSchema: {
                type: 'object',
                additionalProperties: false,
                required: ['name'],
                properties: {
                    name: { type: 'string', description: 'The plugin `name` (as returned by list_models).' },
                },
            },
        },
        {
            name: 'check_composition',
            description:
                'Validate a set of selected models (and their option values) for legality: exclusive-group ' +
                'clashes, declared conflicts, required groups, alphabet mismatches, and missing required ' +
                'inputs/options. Returns { ok, violations } — it never launches anything.',
            inputSchema: {
                type: 'object',
                additionalProperties: false,
                required: ['activePlugins'],
                properties: {
                    activePlugins: { type: 'array', items: { type: 'string' }, description: 'Selected plugin names.' },
                    optionValues: { type: 'object', additionalProperties: true, description: 'Raw option values keyed by option key (needed for required-input/option checks).' },
                    alphabet: { type: 'string', enum: ALPHABET_ENUM, description: 'Preset alphabet, so the alphabet-mismatch check can fire.' },
                },
            },
        },
        {
            name: 'build_run',
            description:
                'Assemble a runnable manifest.json from a BuilderConfig (selected plugins + option values + ' +
                'input/model). Validates composition first: returns { ok:false, violations } on an illegal ' +
                'selection, else { ok:true, manifest }. Builds only — it does NOT launch the run.',
            inputSchema: BUILDER_CONFIG_SCHEMA,
        },
        {
            name: 'import_beast',
            description:
                'Convert a BEAST2 (or BEAST1-tutorial) XML into a runnable BuilderConfig: maps the tree ' +
                'prior, substitution/site model, clock, and calibrations onto EvolMoves plugins + option ' +
                'values, embedding the alignment inline. Returns { config, warnings, unsupported } — the ' +
                'config feeds straight into check_composition / build_run. Unsupported BEAST constructs are ' +
                'reported, never silently dropped. Builds only; it does NOT launch anything.',
            inputSchema: {
                type: 'object',
                additionalProperties: false,
                required: ['xml'],
                properties: {
                    xml: { type: 'string', description: 'The BEAST XML document text.' },
                },
            },
        },
        {
            name: 'launch',
            description:
                'Start an in-process MCMC run from a BuilderConfig (same shape as build_run). Validates ' +
                'composition, builds the run inputs + config, and kicks off the chain WITHOUT blocking — ' +
                'returns { runId } immediately. A local run is your own compute, so this needs no confirmation ' +
                '(only posting a result to the shared ledger is human-gated). Poll get_diagnostics for progress.',
            inputSchema: BUILDER_CONFIG_SCHEMA,
        },
        {
            name: 'get_diagnostics',
            description:
                'A non-blocking snapshot of a launched run: { status (running/done/cancelled/error), iter, ' +
                'totalIters, acceptRate, ess?, asdsf?, error? }. ess (log-likelihood ESS) appears once enough ' +
                'thinned samples exist; asdsf is multi-chain only. Never blocks the chain.',
            inputSchema: RUN_ID_SCHEMA,
        },
        {
            name: 'stop',
            description:
                'Cooperatively cancel a running chain. It halts within a few iterations and ends with ' +
                "status 'cancelled', its partial trace preserved (so summarize_results still works).",
            inputSchema: RUN_ID_SCHEMA,
        },
        {
            name: 'summarize_results',
            description:
                'Decode a FINISHED run into its consensus: the maximum-clade-credibility tree (Newick), the ' +
                'MEA consensus alignment (FASTA), and per-output artifacts. Throws if the run is still running.',
            inputSchema: RUN_ID_SCHEMA,
        },
    ];
}

/** The tool descriptors, evaluated once (the registry is static). */
export const AGENT_TOOLS: AgentToolDescriptor[] = agentTools();

/**
 * The SINGLE host-agnostic dispatcher: map a tool `name` + parsed `args` to its Layer-1 function
 * and return the plain-object result.  BOTH hosts (the MCP server; a future browser agent) call
 * this — the MCP server only adds the transport + the JSON-in/JSON-out envelope.  The read/build
 * tools are pure; the run-lifecycle tools (`launch`/`get_diagnostics`/`stop`/`summarize_results`)
 * dispatch to `host` (or the registered {@link setRunHost} default), and report a clear error when
 * no host is wired.  Async so `launch` can await the host.  Throws on an unknown tool name (or an
 * unknown model / a not-finished run); the MCP layer turns a throw into an `isError` tool result.
 */
export async function callAgentTool(
    name: string,
    args: Record<string, unknown> = {},
    host?: RunHost,
): Promise<unknown> {
    switch (name) {
        case 'list_models':
            return listModels(args as ListModelsFilter);
        case 'describe_model':
            return describeModel(String((args as { name?: unknown }).name ?? ''));
        case 'check_composition':
            return checkComposition(args as unknown as CheckCompositionInput);
        case 'build_run':
            return buildRun(args as unknown as BuilderConfig);
        case 'import_beast':
            return importBeast(String((args as { xml?: unknown }).xml ?? ''));
        case 'launch':
            return requireHost(name, host).launch(args as unknown as BuilderConfig);
        case 'get_diagnostics':
            return requireHost(name, host).getDiagnostics(String((args as { runId?: unknown }).runId ?? ''));
        case 'stop': {
            const runId = String((args as { runId?: unknown }).runId ?? '');
            requireHost(name, host).stop(runId);
            return { ok: true, runId };
        }
        case 'summarize_results':
            return requireHost(name, host).summarize(String((args as { runId?: unknown }).runId ?? ''));
        default:
            throw new Error(`agent/tools: unknown tool '${name}'.`);
    }
}
