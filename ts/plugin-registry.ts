/**
 * Plugin registry — the `PluginDescriptor` that lets a plugin declare its CLI integration AND
 * (optionally) its EvolBrew UI + export metadata in one place, so adding a plugin is one
 * descriptor rather than edits scattered across the CLI, the options spec, and the mutual-
 * exclusion lists.  Aligned with `doc/plans/evolbrew-dashboard.md` §"Plugin discovery": the
 * same descriptors drive the CLI here and the future EvolBrew dashboard (no per-plugin UI code).
 *
 * See `doc/plans/plugin-registry.md` for the design + migration plan, and
 * `doc/plans/evolbrew-execution-plan.md` §0C for the `registry.json` export this feeds.
 */

// Type-only import: `LogTargetTermSpecType` is a pure string-union alias (erased at compile time),
// so this does NOT pull term-codec's heavy factory closure into a browser bundle.  It gives
// `PluginDescriptor.specType` a compile-time-checked link to the serialisation tag a plugin emits.
import type { LogTargetTermSpecType } from './term-codec';

/**
 * Registry schema version — bumped when the SHAPE of `registry.json` (the emitted descriptor set)
 * changes in a way a consumer must notice.  The frontend refuses a NEWER registry-schema than it
 * knows (per execution-plan §0C step 5).  Distinct from `manifestVersion` (the run-config format)
 * and from each plugin's own `version` (its parameter/operator semantics).
 */
export const REGISTRY_SCHEMA_VERSION = 1;

/** A plugin's broad kind (drives which EvolBrew panel and which exclusive group it joins). */
export type PluginCategory =
    | 'tree-prior' | 'substitution' | 'indel' | 'clock' | 'phylogeography' | 'site-rate'
    | 'constraint';   // monophyly / node-age calibration — bind the tree, own no likelihood factor

/** A sampled parameter's STATISTICAL type — richer than the storage `StateSlot` kind; drives the
 *  trace log + the priors/posteriors panel. */
export interface ParameterDescriptor {
    name: string;                    // canonical slot name
    semanticType: 'real' | 'positive-real' | 'rate' | 'probability' | 'simplex' | 'matrix' | 'count';
    displayName: string;
    description: string;
    defaultValue?: unknown;
}

/**
 * The inference-ARTIFACT types — a CLOSED, curated enum.  Each maps to ONE canonical file format
 * and ONE default renderer in the core (the type↔format↔renderer table); a plugin picks from the
 * menu, it never names a widget or invents a type.  Declaring output TYPES (not visualisations) is
 * what lets a handful of renderers cover the whole roadmap, and keeps a "file format" (a concrete,
 * testable contract) as the unit rather than a "visualisation modality".
 */
export type OutputType =
    // structural artifacts (the model's shared state)
    | 'timed-tree'         // Newick/Nexus + node dates              → tree viewer   (core already emits)
    | 'alignment'          // Stockholm/FASTA                        → MSA viewer    (core already emits)
    // the systematic {site, node} × {label, quantity} annotation grid (a value per site / per
    // node-or-branch, discrete label or quantitative real):
    | 'site-label'         // per-site DISCRETE: CAT/MixDom mixture class, discrete site annotation → alignment track
    | 'site-quantity'      // per-site QUANTITATIVE: Rate4Site rate, per-site ω, selection posterior → alignment track
    | 'node-label'         // per-node/branch DISCRETE: ancestral state, deme/geography, RASER shift-branch → annotated tree
    | 'node-quantity'      // per-node/branch QUANTITATIVE: per-branch rate/ω, LBI → annotated tree (Nexus [&key=…])
    // other axes
    | 'trajectory'         // per-TIME quantity: R_e(t), N_e(t), prevalence I(t) → skyline plot (a (time,value,hpd) TSV)
    | 'coupling-matrix'    // per-PAIR: site×site / class couplings   → heatmap        (TKF-DP, dynfield)
    | 'scalar-posterior';  // a GLOBAL sampled scalar/vector          → histogram + trace

/** One row of the type↔format↔renderer table — the closed mapping each {@link OutputType} obeys. */
export interface OutputTypeRow {
    format: string;      // the canonical file format the core emits
    renderer: string;    // the default EvolBrew renderer for it
    description: string;  // what the artifact means
}

/**
 * The canonical {@link OutputType} → (format, renderer, meaning) table — the SINGLE source the CLI,
 * the trace exporter and EvolBrew share, emitted into `registry.json` as `outputTypeTable`.  A
 * plugin's `outputs` are keys into this table; a handful of renderers cover the whole roadmap.
 */
export const OUTPUT_TYPE_TABLE: Record<OutputType, OutputTypeRow> = {
    'timed-tree':       { format: 'Newick/Nexus + node dates', renderer: 'tree-viewer',      description: 'The sampled time-tree (topology + node ages).' },
    'alignment':        { format: 'Stockholm/FASTA',           renderer: 'msa-viewer',       description: 'The sampled multiple sequence alignment.' },
    'site-label':       { format: 'per-column TSV (discrete)', renderer: 'alignment-track',  description: 'A discrete label per alignment column (mixture class, site annotation).' },
    'site-quantity':    { format: 'per-column TSV (real)',     renderer: 'alignment-track',  description: 'A quantitative value per alignment column (per-site ω, rate, selection posterior).' },
    'node-label':       { format: 'Nexus [&key=…] (discrete)', renderer: 'annotated-tree',   description: 'A discrete label per node/branch (ancestral state, deme, shift-branch).' },
    'node-quantity':    { format: 'Nexus [&key=…] (real)',     renderer: 'annotated-tree',   description: 'A quantitative value per node/branch (per-branch rate/ω, LBI).' },
    'trajectory':       { format: '(time, value, hpd) TSV',    renderer: 'skyline-plot',     description: 'A quantity through time (R_e(t), N_e(t), prevalence I(t)).' },
    'coupling-matrix':  { format: 'pairwise matrix TSV',       renderer: 'heatmap',          description: 'A per-pair coupling (site×site / class×class).' },
    'scalar-posterior': { format: 'trace TSV',                 renderer: 'histogram+trace',  description: 'A global sampled scalar/vector (histogram + trace).' },
};

/**
 * The plugin descriptor.  The CLI-integration fields are required; the EvolBrew / export fields
 * (`parameters`, `outputs`, `operators`, `requiresLeafAnnotations`) are OPTIONAL and filled lazily
 * per plugin (the CLI ignores them; the trace exporter + EvolBrew consume them).
 */
export interface PluginDescriptor {
    name: string;                    // stable id, e.g. 'bdsky-tree-prior'
    displayName: string;             // shown in EvolBrew
    category: PluginCategory;
    description: string;             // user-facing one-liner
    // --- CLI integration ---
    flagKey: string;                 // the boolean opts key that selects it ('bdsky', 'sampleCat', …)
    cliFlag?: string;                // the user-facing flag ('--bdsky') — for error messages
    exclusiveGroup?: string;         // 'tree-prior' | 'substitution-factor' — at most one active per group
    /** Additional exclusive groups this plugin belongs to, BEYOND the ones implied by its
     *  `exclusiveGroup` + factor ownership (`ownsSubstitution`→'substitution-factor', etc.).  A plugin
     *  may span several (MASCO owns the tree prior AND is a phylogeography model → ['phylogeography'];
     *  clock models → ['clock']).  Two plugins CONFLICT iff `exclusiveGroupsOf` sets intersect — the
     *  single generic rule the UI + manifest-builder both enforce (no per-category custom logic). */
    exclusiveGroups?: string[];
    impliesTimeTree?: boolean;
    /** Non-exclusive: EvolBrew renders it as a CHECKBOX (compose freely) rather than a radio.
     *  A plugin is exclusive (radio, one-per-group) iff it has an `exclusiveGroup`; `compositional`
     *  is the explicit opposite tag for the freely-composable terms (+Γ, +I, clocks, calibration…). */
    compositional?: boolean;
    // --- EvolBrew UI + export (optional; fill lazily) ---
    /** The `LogTargetTermSpec['type']` this plugin serialises to — the descriptor↔codec bridge that
     *  lets EvolBrew emit a runnable manifest term.  Optional: calibration / monophyly have no codec
     *  (Mode-2 single-chain, reconstructed from CLI flags, never crossing a worker boundary). */
    specType?: LogTargetTermSpecType;
    /** Per-plugin semver (its parameter/operator/output semantics).  Recorded in the manifest's
     *  `pluginVersions` map so a rerun can warn on a drift.  Defaults to '1.0.0' at emit time. */
    version?: string;
    /** The `OPTION_SPECS` keys (camelCase `opts` attributes) this plugin OWNS — its sub-options in the
     *  config form (priors, per-plugin weights, grid sizes).  Binds the flat option registry to the
     *  panel without an `owningPlugin` tag on every `OPTION_SPECS` row (execution-plan §0C decision #6). */
    optionKeys?: string[];
    /** The subset of this plugin's `--weight-*` optionKeys that are PROPOSAL / mixing moves rather than
     *  parameter-sampling toggles (e.g. archetype split-merge, topology co-sampling).  Must be ⊆
     *  `optionKeys`.  The UI renders these in the "Sampler — proposals" pane and EXCLUDES them from
     *  "Parameters — what to sample" (a move explores the chain; it does not add a sampled parameter). */
    proposalMoveKeys?: string[];
    /** Structure/sampling split: for a model that has BOTH a fixed and a "sample its parameters"
     *  variant (MixFrag/MixFrag-sampled, MixDom/MixDom-sampled), this fixed descriptor names the
     *  boolean opts key that switches it into sampled mode.  EvolBrew renders the two as ONE model
     *  with a "sample its parameters" toggle: the manifest-builder emits `sampledFlagKey` when the
     *  toggle is on, else the fixed `flagKey`. */
    sampledFlagKey?: string;
    /** A short label for that toggle, e.g. "fragtype parameters (extension, weights)". */
    sampledParamsLabel?: string;
    /** Marks this descriptor as the SAMPLED sibling of `variantOf` — folded into that model's
     *  toggle, so EvolBrew hides it from the model radios (it stays in the registry for the CLI). */
    variantOf?: string;
    /** Display priority (higher = more important = sorts nearer the top of its panel list).  Roughly
     *  the roadmap ordering; set centrally in `plugin-registry-index.ts`.  Unset ⇒ 0 (bottom). */
    priority?: number;
    /** Self-documentation: a short Markdown blurb shown (small print) when the plugin is selected —
     *  what it does + a hyperlinked citation, e.g. `[Yule (1925)](https://doi.org/…)`.  Supports
     *  `[text](url)` links + `*em*` / `**strong**`. */
    doc?: string;
    parameters?: ParameterDescriptor[];
    outputs?: OutputType[];
    /** Per-plugin description of what EACH of its outputs MEANS for this specific model (e.g. RASER's
     *  `node-label` = "the branches on which a site's rate shifts").  Shown in the Selected-model panel;
     *  falls back to the generic {@link OUTPUT_TYPE_TABLE} description when a plugin omits an output. */
    outputDocs?: Partial<Record<OutputType, string>>;
    operators?: { name: string; defaultWeight: number }[];
    requiresLeafAnnotations?: string[];
}

/**
 * The full set of exclusive groups a plugin belongs to — the single source of truth for conflicts.
 * A plugin's groups are the union of: its `exclusiveGroup`, any extra `exclusiveGroups`, and the
 * groups IMPLIED by factor ownership (owning the substitution factor ⇒ 'substitution-factor';
 * owning the indel factor ⇒ 'indel-factor'; so MixDom, which owns both, conflicts with any
 * substitution OR indel factor — e.g. MixFrag). Two plugins CONFLICT iff their group sets intersect.
 * This is the ONE rule the UI selection model and the manifest-builder both use — no per-category logic.
 */
export function exclusiveGroupsOf(d: PluginDescriptor): string[] {
    const g = new Set<string>();
    if (d.exclusiveGroup) g.add(d.exclusiveGroup);
    for (const x of d.exclusiveGroups ?? []) g.add(x);
    const owns = d as { ownsSubstitution?: boolean; ownsIndel?: boolean };
    if (owns.ownsSubstitution) g.add('substitution-factor');
    if (owns.ownsIndel) g.add('indel-factor');
    return [...g];
}

/** Whether two plugins conflict (share any exclusive group). */
export function pluginsConflict(a: PluginDescriptor, b: PluginDescriptor): boolean {
    const gb = new Set(exclusiveGroupsOf(b));
    return exclusiveGroupsOf(a).some((x) => gb.has(x));
}
