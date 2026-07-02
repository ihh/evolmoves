/**
 * Plugin registry — the `PluginDescriptor` that lets a plugin declare its CLI integration AND
 * (optionally) its EvolPlans UI + export metadata in one place, so adding a plugin is one
 * descriptor rather than edits scattered across the CLI, the options spec, and the mutual-
 * exclusion lists.  Aligned with `doc/plans/evolplans-dashboard.md` §"Plugin discovery": the
 * same descriptors drive the CLI here and the future EvolPlans dashboard (no per-plugin UI code).
 *
 * See `doc/plans/plugin-registry.md` for the design + migration plan.
 */

/** A plugin's broad kind (drives which EvolPlans panel and which exclusive group it joins). */
export type PluginCategory =
    | 'tree-prior' | 'substitution' | 'indel' | 'clock' | 'phylogeography' | 'site-rate';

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

/**
 * The plugin descriptor.  The CLI-integration fields are required; the EvolPlans / export fields
 * (`parameters`, `outputs`, `operators`, `requiresLeafAnnotations`) are OPTIONAL and filled lazily
 * per plugin (the CLI ignores them; the trace exporter + EvolPlans consume them).
 */
export interface PluginDescriptor {
    name: string;                    // stable id, e.g. 'bdsky-tree-prior'
    displayName: string;             // shown in EvolPlans
    category: PluginCategory;
    description: string;             // user-facing one-liner
    // --- CLI integration ---
    flagKey: string;                 // the boolean opts key that selects it ('bdsky', 'sampleCat', …)
    cliFlag?: string;                // the user-facing flag ('--bdsky') — for error messages
    exclusiveGroup?: string;         // 'tree-prior' | 'substitution-factor' — at most one active per group
    impliesTimeTree?: boolean;
    // --- EvolPlans UI + export (optional; fill lazily) ---
    parameters?: ParameterDescriptor[];
    outputs?: OutputType[];
    operators?: { name: string; defaultWeight: number }[];
    requiresLeafAnnotations?: string[];
}
