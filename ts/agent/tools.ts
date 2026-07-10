/**
 * agent/tools — the HOST-AGNOSTIC, browser-safe capability API for an EvolMoves agent
 * (MCP increment 1; `doc/plans/evolbrew-agentic-interface.md` §3 Layer 0/1, §4 tool surface).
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
 * SAFETY RAIL (§6/§10 — encode it NOW, even though the write tools are DEFERRED):
 * every tool here is READ-ONLY or PURE-BUILD (it composes a `manifest.json` object in memory; it
 * does NOT launch a run, mutate a live chain, or write to the crowdsourcing ledger).  Any FUTURE
 * ledger-write or run-launch tool (increment 2: `launch`/`stop`/`apply_edit`, and any ledger post)
 * MUST be HUMAN-GATED — the agent PROPOSES a config/edit and a human CONFIRMS before it executes.
 * No autonomous side effect is permitted through this surface.  Increment 2 inherits this rule.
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
// Tool descriptors (the MCP `tools/list` surface) + the host-agnostic dispatcher
// ============================================================================================

/** The distinct plugin categories present in the registry — the `list_models` category enum
 *  (projected from the registry, per §3 Layer 0, so it never drifts). */
function categoryEnum(): PluginCategory[] {
    return [...new Set(allPlugins().map((p) => p.category))];
}

const ALPHABET_ENUM: AlphabetPreset[] = ['dna', 'rna', 'protein', 'codon'];

/**
 * The four v1 tool descriptors (JSON Schema input, projected from the registry where natural).
 * DEFERRED (NOT in v1 — see `ts/mcp/server.ts` TODO): `launch`/`stop`/`get_diagnostics`/
 * `summarize_results` (need the CLI-run host — increment 2) and `import_beast` (needs
 * `beastToBuilderConfig` — a separate track).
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
                'selection, else { ok:true, manifest }. Builds only — it does NOT launch the run (human-gated).',
            inputSchema: {
                type: 'object',
                additionalProperties: true,   // permissive: the rich per-option typing is surfaced via describe_model + enforced by validateComposition/buildRunManifest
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
            },
        },
    ];
}

/** The tool descriptors, evaluated once (the registry is static). */
export const AGENT_TOOLS: AgentToolDescriptor[] = agentTools();

/**
 * The SINGLE host-agnostic dispatcher: map a tool `name` + parsed `args` to its Layer-1 function
 * and return the plain-object result.  BOTH hosts (the MCP server; a future browser agent) call
 * this — the MCP server only adds the transport + the JSON-in/JSON-out envelope.  Throws on an
 * unknown tool name or (for describe_model) an unknown model name; the MCP layer turns a throw into
 * an `isError` tool result.
 */
export function callAgentTool(name: string, args: Record<string, unknown> = {}): unknown {
    switch (name) {
        case 'list_models':
            return listModels(args as ListModelsFilter);
        case 'describe_model':
            return describeModel(String((args as { name?: unknown }).name ?? ''));
        case 'check_composition':
            return checkComposition(args as unknown as CheckCompositionInput);
        case 'build_run':
            return buildRun(args as unknown as BuilderConfig);
        default:
            throw new Error(`agent/tools: unknown tool '${name}'.`);
    }
}
