/**
 * Plugin registry — the `PluginDescriptor` that lets a plugin declare its CLI integration AND
 * (optionally) its EvolBrew UI + export metadata in one place, so adding a plugin is one
 * descriptor rather than edits scattered across the CLI, the options spec, and the mutual-
 * exclusion lists.  Aligned with `doc/archive/evolbrew-dashboard.md` §"Plugin discovery": the
 * same descriptors drive the CLI here and the future EvolBrew dashboard (no per-plugin UI code).
 *
 * See `doc/plans/plugin-registry.md` for the design + migration plan, and
 * `doc/archive/evolbrew-execution-plan.md` §0C for the `registry.json` export this feeds.
 */

// Type-only import: `LogTargetTermSpecType` is a pure string-union alias (erased at compile time),
// so this does NOT pull term-codec's heavy factory closure into a browser bundle.  It gives
// `PluginDescriptor.specType` a compile-time-checked link to the serialisation tag a plugin emits.
import type { LogTargetTermSpecType } from './term-codec';
// Type-only import: `MoveType` is a pure string-union of the builtin move-type names (erased at
// compile time), so this does NOT pull the heavy `mcmc-runner` closure into a browser bundle.  It
// gives `PluginDescriptor.disablesMoves` a compile-time-checked link to the runner's move names.
import type { MoveType } from './mcmc-runner';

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
    /** (M14) A human-friendly name for the UI — the raw enum token is jargon to a biologist. */
    label: string;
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
    'timed-tree':       { label: 'Dated tree',              format: 'Newick/Nexus + node dates', renderer: 'tree-viewer',      description: 'The sampled time-tree (topology + node ages).' },
    'alignment':        { label: 'Alignment',              format: 'Stockholm/FASTA',           renderer: 'msa-viewer',       description: 'The sampled multiple sequence alignment.' },
    'site-label':       { label: 'Per-site label',         format: 'per-column TSV (discrete)', renderer: 'alignment-track',  description: 'A discrete label per alignment column (mixture class, site annotation).' },
    'site-quantity':    { label: 'Per-site value',         format: 'per-column TSV (real)',     renderer: 'alignment-track',  description: 'A quantitative value per alignment column (per-site ω, rate, selection posterior).' },
    'node-label':       { label: 'Per-branch label',       format: 'Nexus [&key=…] (discrete)', renderer: 'annotated-tree',   description: 'A discrete label per node/branch (ancestral state, deme, shift-branch).' },
    'node-quantity':    { label: 'Per-node value',         format: 'Nexus [&key=…] (real)',     renderer: 'annotated-tree',   description: 'A quantitative value per node/branch (per-branch rate/ω, LBI).' },
    'trajectory':       { label: 'Time trajectory',        format: '(time, value, hpd) TSV',    renderer: 'skyline-plot',     description: 'A quantity through time (R_e(t), N_e(t), prevalence I(t)).' },
    'coupling-matrix':  { label: 'Column-coupling matrix', format: 'pairwise matrix TSV',       renderer: 'heatmap',          description: 'A per-pair coupling (site×site / class×class).' },
    'scalar-posterior': { label: 'Posterior estimate',     format: 'trace TSV',                 renderer: 'histogram+trace',  description: 'A global sampled scalar/vector (histogram + trace).' },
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
    /** OPTIONAL content hash of this plugin's code, surfaced into the ledger's
     *  `CodeProvenance.plugins[].hash` (see `ts/ledger/plugin-provenance.ts`).  MOST built-ins leave
     *  this unset — they are already covered by the top-level kernel `code.hash`/`version`; a descriptor
     *  sets it only when its plugin code is versioned/hashed independently of the kernel. */
    provenanceHash?: string;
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

    // --- EvolBrew review-fix mechanisms (M1-M8; all optional, back-compatible) ---
    // See `doc/archive/evolbrew-review-mechanisms.md`.  These are consumed NOW by the manifest-builder
    // (M1 ownership emission, M2 conflict validation, M8 required-option validation) and by the CLI's
    // conflict check; the UI-only ones (M3/M4/M5/M7) are DATA the Phase-2 dashboard reads.
    /** (M2) Plugins this one is mutually exclusive with, BEYOND shared exclusive-group / factor
     *  ownership — e.g. the site-class mixture conflicts with +Γ / +I even though those carry no
     *  group.  The ONE declarative source `pluginsConflict` (UI + builder) and the CLI's opts-level
     *  check both read.  Treated SYMMETRICALLY: A↔B conflict if EITHER lists the other. */
    conflictsWith?: string[];
    /** (M3) Cross-group wayfinding / active-state notes: for each `group` (a {@link PluginCategory}
     *  panel), the copy to show — `whenActive` when this plugin is selected elsewhere ("X is selected
     *  under Y"), `always` as a standing hint ("X lives under Y").  Rendered by the Phase-2 UI. */
    groupNotes?: { group: string; whenActive?: string; always?: string }[];
    /** (M4) A sampleable quantity gated by a master boolean: maps a `--weight-*` optionKey to the
     *  boolean opts key that must ALSO be on for it to take effect (e.g. Goldman-Yang κ:
     *  `{ weightGyKappa: 'sampleGyKappa' }` — the weight alone does nothing).  The UI toggles both. */
    optionMasters?: Record<string, string>;
    /** (M5) This plugin is only valid when some OTHER plugin in the named exclusive group is active
     *  (e.g. a clock `requiresGroup: 'tree-prior'` — a molecular clock needs an active dated tree
     *  prior).  The UI drops this plugin when its required group empties. */
    requiresGroup?: string;
    /** (M7) The plugin ALWAYS samples something intrinsically (its DP Gibbs sweeps are always-on), so
     *  the "nothing will be sampled" warning must be suppressed and its inferred outputs never greyed
     *  even when no explicit `--weight-*` / promote toggle is on (dynfield, tkfdp). */
    intrinsicSampling?: boolean;
    /** (M8) Option keys that MUST have a value when this plugin is active — a required SEPARATE option
     *  beyond the selecting `flagKey` (e.g. BDMM/MASCO need a `--*-deme-data` file).  The builder
     *  validates them (a clear build-error); the UI error-styles the empty inputs. */
    requiredOptionKeys?: string[];

    // --- EvolBrew naive-user-QA mechanisms (M9-M11; declarative field + one generic consumer) ---
    /** (M9) The alphabet kinds this plugin's model is DEFINED for; unset ⇒ any alphabet.  The single
     *  generic consumer {@link pluginServesAlphabet} decides visibility (panels hide a plugin whose
     *  alphabet the data can't be) and validity (the builder rejects a selected plugin that doesn't
     *  serve the resolved alphabet) — NO per-plugin `if (kind === 'codon')` anywhere.  e.g. the GY94
     *  codon factors set `['codon']`. */
    alphabetKinds?: AlphaKind[];
    /** (M10) SHARED top-level inputs (not this plugin's own sub-form options — those are M8's
     *  `requiredOptionKeys`) that MUST be provided when this plugin is active, keyed by the builder
     *  option name, e.g. serial/dated tree priors need `['dates']`.  One generic consumer surfaces +
     *  error-styles the shared input in Files and the builder validates it — NO tree-prior name list. */
    requiresInput?: string[];
    /** Optional alternative to a required input: option key → inline leaf-annotation feature.
     *  Nonblank `BuilderConfig.leafAnnotationData` content for the feature satisfies that input.
     *  For example, `{ dates: 'sampling.date' }` lets a dated prior accept pasted dates. */
    inputLeafAnnotations?: Record<string, string>;
    /** Tree-shape compatibility constraint: when `true`, this plugin's density is only defined on a
     *  ROOTED-BINARY tree (every internal node has exactly two children) — e.g. the pairwise structured
     *  coalescents (MASCO / SEIR-PhyDyn) and BDMM, which walk the tree with a per-node `Children()`
     *  message-passing recursion.  The framework enforces it: (L1) it root-normalises the warm-start
     *  (BioNJ returns an UNROOTED binary tree whose designated "root" is a degree-3 node — a proper
     *  binary root is inserted before the first density eval); (L2) each density clean-rejects a
     *  non-binary node with −∞ rather than throwing; (L3) arity-breaking moves are disabled for such
     *  priors.  Arity-tolerant interval/age-based priors (the plain coalescent, Yule, birth-death,
     *  BDSKY/…) leave it unset and are byte-unchanged. */
    requiresBinaryTree?: boolean;
    /** Declarative move-disable (the Electric Monk fixed-alignment profile pattern, the sibling of
     *  {@link requiresBinaryTree}): when this plugin is active the runner ZEROES the weight of every
     *  listed builtin move.  Electric Monk declares the re-aligning + realigning-topology moves (the
     *  effect-derived canonical set `ELECTRIC_MONK_DISABLED_MOVES` in `ts/mcmc-runner.ts`), keeping the
     *  non-realigning topology + branch-length + substitution-parameter moves.  Consumed generically in
     *  `ts/run-analysis.ts` (no per-plugin `if` — the declarative-field-plus-one-generic-consumer shape).
     *  Unset ⇒ no moves disabled (byte-unchanged). */
    disablesMoves?: MoveType[];
    /** Declarative ingest directive (the Electric Monk fixed-alignment profile pattern): when this
     *  plugin is active, GAPS in the input alignment are ingested as MISSING DATA (a fully-ambiguous
     *  wildcard leaf, summed out to likelihood 1) rather than as absences / indel events, so the fixed
     *  alignment is gap-free / rectangular and the Felsenstein peel spans the whole tree at every column.
     *  Realised by `ts/iupac.ts` `decodeResidue(...,gapsAsMissing)`, consumed generically in
     *  `ts/evolbrew/build-run.ts` (`tolerantInput(...,gapsAsMissing)`).  Precondition: all alphabet tokens
     *  are the same character length (single-char or fixed-width codons).  Unset ⇒ gaps are absences
     *  (the statistical-alignment path; byte-unchanged). */
    ingestGapsAsMissing?: boolean;
    /** (M11) A developer / reference / not-yet-general seam (e.g. the summed-out ancestral target).  The
     *  generic consumer renders every `experimental` plugin behind ONE "Advanced / experimental"
     *  disclosure with a standing caution — NO per-plugin special-case. */
    experimental?: boolean;
}

/** The alphabet kinds a substitution model can be defined over (M9).  A LOCAL structural union (not
 *  exported — `proposal-models` owns the public `AlphabetKind`; this avoids a re-export name clash while
 *  staying assignable from it). */
type AlphaKind = 'dna' | 'rna' | 'protein' | 'codon' | 'other';

/**
 * (M9) The ONE generic rule for alphabet-vs-plugin compatibility — used by BOTH the panels (hide an
 * incompatible factor) and the manifest-builder (reject one).  A plugin with no `alphabetKinds` serves
 * every alphabet.  When the alphabet is not yet known (`undefined` — a model file or auto-detect, which
 * could resolve to anything), err toward COMPATIBLE so a valid choice is never hidden; the builder
 * still catches a genuine mismatch once the alphabet resolves.
 */
export function pluginServesAlphabet(d: PluginDescriptor, alphaKind: AlphaKind | undefined): boolean {
    if (!d.alphabetKinds || alphaKind === undefined) return true;
    return d.alphabetKinds.includes(alphaKind);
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

/**
 * (M2) Whether two DISTINCT plugins are DECLARED mutually exclusive via `conflictsWith`, treated
 * symmetrically — A↔B conflict if EITHER lists the other.  This is the cross-category conflict source
 * (beyond shared exclusive groups) the UI's selection model, the builder's `validateSelection`, and
 * the CLI's opts-level check all read.  (e.g. the site-class mixture vs +Γ / +I.)
 */
export function pluginsDeclaredConflict(a: PluginDescriptor, b: PluginDescriptor): boolean {
    if (a.name === b.name) return false;
    return !!(a.conflictsWith?.includes(b.name) || b.conflictsWith?.includes(a.name));
}

/** Whether two plugins conflict — they share an exclusive group OR are declared `conflictsWith`. */
export function pluginsConflict(a: PluginDescriptor, b: PluginDescriptor): boolean {
    if (pluginsDeclaredConflict(a, b)) return true;
    const gb = new Set(exclusiveGroupsOf(b));
    return exclusiveGroupsOf(a).some((x) => gb.has(x));
}

/**
 * (M2) For the CLI (opts-level): the first pair of ACTIVE plugins (their `flagKey` truthy in `opts`)
 * declared mutually exclusive via `conflictsWith`.  Same-exclusive-group conflicts (two substitution
 * factors, two tree priors) are caught by `checkFactorExclusivity` / `selectTreePrior`; this covers
 * the cross-category `conflictsWith` cases (e.g. `--sample-cmixture` vs `--gamma` / `--invariable`).
 * Pure (no exit): the caller decides how to surface it.
 */
export function findDeclaredOptsConflict(
    opts: Record<string, unknown>,
    plugins: PluginDescriptor[],
): [PluginDescriptor, PluginDescriptor] | null {
    const active = plugins.filter((p) => p.conflictsWith && opts[p.flagKey]);
    for (const a of active) {
        for (const name of a.conflictsWith ?? []) {
            const b = plugins.find((p) => p.name === name);
            if (b && opts[b.flagKey]) return [a, b];
        }
    }
    return null;
}
