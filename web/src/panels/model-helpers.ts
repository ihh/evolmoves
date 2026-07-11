/**
 * model-helpers — the pure (React-free) selection/model logic shared across the EvolBrew panels.
 *
 * Everything here is a pure function or a const map derived from `registry.json` + the MCMC option
 * specs.  It carries NO React state: the single source of truth (the `selected` set + `optValues`)
 * lives in `useModelSelection`; the panels import these helpers to LABEL and GROUP that state.
 */
import { MCMC_OPTION_SPECS } from '../../../ts/evolbrew/manifest-builder';
import { exclusiveGroupsOf } from '../../../ts/plugin-registry';
import { proposalModelRegistry } from '../../../ts/proposal-models';
import { moveRegistry, GLOBAL_POLICIES, visibleGlobalPolicies, type GlobalPolicy } from '../../../ts/moves/move-registry';
import type { MoveDescriptor, MoveCompatContext, MoveClass, GlobalPolicyKey } from '../../../ts/moves/move-descriptor';
import type { OptionSpec } from '../../../ts/options-spec';
import type { PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';

export const SPEC_BY_KEY = new Map<string, OptionSpec>(MCMC_OPTION_SPECS.map((s) => [s.key, s]));

// ---------------------------------------------------------------------------
// MCMC moves — the registry-driven view of the built-in state-space moves.  The Sampler panel renders
// the move list FROM `moveRegistry` (one `MoveDescriptor` per move) so a new kernel move surfaces in the
// UI with no hand-edited list; the descriptor also carries `gpuKernel` (the GPU affordance) and `compat`
// (the grey-out rules).  A move whose `weightKey` has no MCMC option spec (e.g. the full-envelope
// realign variants, not CLI-exposed) can't be driven from the browser and is silently omitted.
// ---------------------------------------------------------------------------

/** A move descriptor paired with its bound move-weight option spec (guaranteed present). */
export interface RunnableMove { d: MoveDescriptor; spec: OptionSpec; }

/** A named bucket of moves for the panel, split into the default-on primary set and an advanced set. */
export interface MoveGroup { title: string; note: string; primary: RunnableMove[]; advanced: RunnableMove[]; }

/** The moves that CAN be driven from the browser: those whose `weightKey` resolves to an MCMC option
 *  spec (so a weight can actually be written into the manifest).  Preserves registry insertion order. */
export function runnableMoves(): RunnableMove[] {
    return Object.values(moveRegistry)
        .map((d) => ({ d, spec: SPEC_BY_KEY.get(d.weightKey) }))
        .filter((m): m is RunnableMove => !!m.spec);
}

/** Group the runnable moves into the two panel buckets — alignment-changing moves vs tree/branch-length
 *  moves — derived from each descriptor's `samples` effect classes (no hand-maintained key list).  Within
 *  each bucket the default-on moves are `primary`, the rest `advanced` (the collapsed "more movers"). */
export function groupedMoves(): MoveGroup[] {
    const moves = runnableMoves();
    const split = (arr: RunnableMove[]) => ({
        primary: arr.filter((m) => m.d.defaultOn),
        advanced: arr.filter((m) => !m.d.defaultOn),
    });
    const align = moves.filter((m) => m.d.samples.includes('alignment'));
    const tree = moves.filter((m) => !m.d.samples.includes('alignment'));
    return [
        { title: 'Alignment moves', note: 'Propose new alignments. SPRA and NNIA also rearrange the tree while realigning.', ...split(align) },
        { title: 'Tree & branch-length moves', note: 'Change topology, overall scale, and branch lengths (alignment held fixed).', ...split(tree) },
    ];
}

// ---------------------------------------------------------------------------
// Class×move product weights — the "Goals" tier (sampler-intent-redesign §2/§4).  The user steers a small
// strip of interpretable CLASS-effort levers (`C_class`) + a set of intent PRESETS that set them; the
// within-class mix `m_i` (the individual move weights) is an expert/adaptive concern.  Each lever binds a
// `--class-weight-*` option (no default ⇒ absent ⇒ C_class = 1 ⇒ byte-identical to today).
// ---------------------------------------------------------------------------

/** One class-effort lever: an {@link MoveClass} + its bound `--class-weight-*` option key + a plain label. */
export interface ClassEffortLever { cls: MoveClass; key: string; label: string; }

/** The class-effort strip shown as "Goals" — the four kinds a user meaningfully re-balances.  (The niche
 *  `ordering`/`partition` classes have no lever; they stay at C=1.) */
export const CLASS_EFFORT_STRIP: ClassEffortLever[] = [
    { cls: 'alignment', key: 'classWeightAlignment', label: 'Alignment' },
    { cls: 'topology', key: 'classWeightTopology', label: 'Topology' },
    { cls: 'branchLength', key: 'classWeightBranchLength', label: 'Branch lengths' },
    { cls: 'param', key: 'classWeightParam', label: 'Parameters' },
];

/** An intent PRESET — a named goal that SETS the class-effort levers.  Presets are UI sugar: they resolve
 *  to concrete `C_class` values written into the manifest (a preset is NOT itself a binding option).  A
 *  class absent from `classWeights` resolves to 1 (the lever is cleared). */
export interface SamplerPreset { name: string; label: string; description: string; classWeights: Partial<Record<MoveClass, number>>; }

/** The intent presets (proposal §2 "intent presets, not numbers").  "Balanced" clears every lever (all
 *  C_class = 1) ⇒ the byte-identical default; the others emphasise one kind of exploration. */
export const SAMPLER_PRESETS: SamplerPreset[] = [
    { name: 'balanced', label: 'Balanced', description: 'Equal effort across move kinds (the default).', classWeights: {} },
    { name: 'hard-topology', label: 'Hard topology', description: 'Spend more effort searching tree topologies.', classWeights: { topology: 3 } },
    { name: 'fixed-tree-align', label: 'Fixed tree — sample alignment', description: 'Concentrate effort on the alignment; barely move the tree.', classWeights: { alignment: 3, topology: 0.25, branchLength: 0.5 } },
    { name: 'refine-params', label: 'Refine parameters', description: 'Emphasise model-parameter mixing (substitution / indel / phylodynamic scalars).', classWeights: { param: 3 } },
];

/** The effective C_class for one lever from the current optValues (absent / blank / non-numeric ⇒ 1). */
export function classWeightValue(optValues: OptValues, key: string): number {
    const v = optValues[key];
    if (v === undefined || v === '' || typeof v === 'boolean') return 1;
    const n = parseFloat(String(v));
    return Number.isFinite(n) ? n : 1;
}

/** Apply an intent preset: write each lever to its concrete `C_class` (clearing a lever the preset omits,
 *  so it resolves to 1).  "Balanced" clears them all ⇒ the manifest carries no `--class-weight-*` ⇒
 *  byte-identical.  This is the sole "preset → concrete C_class in the manifest" resolution. */
export function applySamplerPreset(preset: SamplerPreset, setOpt: SetOpt): void {
    for (const lever of CLASS_EFFORT_STRIP) {
        const v = preset.classWeights[lever.cls];
        setOpt(lever.key, v === undefined ? undefined : String(v));
    }
}

/** The preset whose resolved levers match the current optValues, else `'custom'` (the user hand-tuned a
 *  lever).  Used to highlight the active preset chip. */
export function activeSamplerPresetName(optValues: OptValues): string {
    for (const preset of SAMPLER_PRESETS) {
        const match = CLASS_EFFORT_STRIP.every((lever) => {
            const want = preset.classWeights[lever.cls] ?? 1;
            return classWeightValue(optValues, lever.key) === want;
        });
        if (match) return preset.name;
    }
    return 'custom';
}

// ---------------------------------------------------------------------------
// Global (cross-move) policies — the shared "Sampler tuning" area (sampler-intent-redesign §3).  A policy
// control surfaces IFF some ACTIVE move depends on it (derived from `MoveDescriptor.policyDeps`, the same
// descriptor-derived logic that drives compat grey-out) — obscure knobs appear only when consumed.
// ---------------------------------------------------------------------------

export { GLOBAL_POLICIES };
export type { GlobalPolicy, GlobalPolicyKey };

/** The global policies to surface for the current selection: the union over ACTIVE moves of the policies
 *  each depends on, honouring each dep's `activeWhen` against the (global) optValues bag.  Returned as
 *  full {@link GlobalPolicy} descriptors in the registry's stable order. */
export function activeGlobalPolicies(activeMoveNames: Iterable<string>, optValues: OptValues): GlobalPolicy[] {
    const keys = visibleGlobalPolicies(activeMoveNames, () => optValues as Record<string, unknown>);
    return keys.map((k) => GLOBAL_POLICIES[k]);
}

/** Best-effort {@link MoveCompatContext} for the browser launcher, derived from the current selection:
 *  the tree parameterisation (dated time-tree iff an active plugin implies it or `--time-tree` is set),
 *  the active plugin flagKeys, and which moves are currently enabled (weight > 0).  The launcher is
 *  single-chain and co-samples the tree+alignment (it exposes no fix-alignment / fix-topology toggle),
 *  so those flags are false; the alphabet / dated-tip / deme fields are unused by any move compat rule
 *  and left at benign placeholders. */
export function deriveMoveCompatContext(sel: ModelSelection): MoveCompatContext {
    const activePlugins = new Set<string>();
    let timeTree = false;
    for (const name of sel.selected) {
        const d = sel.descByName.get(name);
        if (!d) continue;
        if (d.flagKey) activePlugins.add(d.flagKey);
        if (d.impliesTimeTree) timeTree = true;
    }
    const tt = sel.optValues['timeTree'];
    if (tt === true || (typeof tt === 'string' && tt !== '' && tt !== 'false')) timeTree = true;
    const activeMoves = new Set<string>(runnableMoves().filter((m) => sel.isSampled(m.d.weightKey)).map((m) => m.d.name));
    return {
        mode: timeTree ? 'dated-time-tree' : 'free-branch-lengths',
        activePlugins, activeMoves,
        fixedTopology: false, fixedAlignment: false,
        alphabet: 'dna', hasDatedTips: false, demeCount: 0, chainType: 'single',
    };
}

/** Evaluate a move's `compat` rules against a context: which fired at each severity.  `disabled` is true
 *  iff an `illegal` rule fired (the UI greys it out + zeroes its weight; the CLI would reject it). */
export function moveCompatState(d: MoveDescriptor, ctx: MoveCompatContext): { disabled: boolean; illegalReasons: string[]; advisories: string[] } {
    const fired = d.compat.filter((r) => r.when(ctx));
    const illegalReasons = fired.filter((r) => r.severity === 'illegal').map((r) => r.reason);
    const advisories = fired.filter((r) => r.severity !== 'illegal').map((r) => r.reason);
    return { disabled: illegalReasons.length > 0, illegalReasons, advisories };
}

/** The move-weight string written when a move is toggled ON — its own positive default weight, else 1. */
export function moveOnWeight(d: MoveDescriptor): string {
    return d.defaultWeight > 0 ? String(d.defaultWeight) : '1';
}

/** The BMTR sub-option keys surfaced in the panel when the move is enabled (a curated, small subset of
 *  the full knob set): trial-set size and the external proposal (the realign toggle is rendered
 *  separately as an inverted `bmtrNoRealign` checkbox). */
export const BMTR_SUBOPTION_KEYS = ['bmtrCandidates', 'bmtrExternal'] as const;

export type OptValues = Record<string, string | boolean | undefined>;

/** A mutator for a single option value (the `optValues` codec the panels write through). */
export type SetOpt = (key: string, value: string | boolean | undefined) => void;

/** A model quantity the chain can SAMPLE (one MCMC move), derived from a plugin's `--weight-*` option.
 *  Sampling it ⇔ its move weight > 0.  These are the ACTUAL sampled coordinates (e.g. TKF92 samples
 *  κ=λ/μ + overall rate + r, not λ and μ independently), so they are the honest toggle set. */
export interface SampledQuantity { key: string; label: string; spec: OptionSpec; defaultOn: boolean; }

/** A concise label for a sampled quantity, parsed from its (consistently-phrased) weight-flag help,
 *  e.g. "Selection weight of the indel ratio (κ=λ/μ) resampling move" → "indel ratio (κ=λ/μ)". */
export function quantityLabel(spec: OptionSpec): string {
    let s = spec.help
        .replace(/^With\s+(?:--[\w-]+\s*)+:\s*/i, '')                              // "With --bdsir --bdsir-sample-n:"
        .replace(/^(the\s+)?(selection\s+weight|move\s+weight|weight)\s+(?:of|for)\s+(the\s+|each\s+)?/i, '')
        .replace(/^(Holmes-Rubin|conjugate|uniformization-Dirichlet|pooled-Gamma|block|per-column)\s+/i, '') // leading move-type qualifier
        .replace(/\s+(resampling\s+moves?|RW\s+moves?|block\s+moves?|[\w-]*[Ss]lides?|[\w-]*[Gg]ibbs|moves?|draws?|sweeps?|operators?|hyperparameter\s+moves?)\b.*$/i, '')
        // drop a trailing IMPLEMENTATION parenthetical (Dirichlet/Gamma/Gibbs…) but keep a QUANTITY one (κ=λ/μ, dN/dS)
        .replace(/\s*\([^)]*(?:Dirichlet|Gamma|occupancy|uniformization|pooled|sub-simplex|class-mass|Metropolis|Gibbs|slice|conjugate)[^)]*\)\s*$/i, '')
        .replace(/\.?\s*Default\b.*$/i, '')
        .replace(/\s*\(with[^)]*\)\s*$/i, '')
        .trim();
    if (!s) s = spec.cliFlag.replace(/^--weight-/, '').replace(/[-<>]+/g, ' ').trim();
    const c0 = s.charAt(0);
    return c0 >= 'a' && c0 <= 'z' ? c0.toUpperCase() + s.slice(1) : s;   // don't upper-case a Greek/symbol initial
}

/** The sampled quantities a plugin owns — its `--weight-*` option keys (a weight > 0 ⇒ that quantity
 *  is inferred).  Chain-level move weights (align/topology) are NOT plugin option keys, so excluded. */
export function sampledQuantities(d: PluginDescriptor): SampledQuantity[] {
    const proposalKeys = new Set(d.proposalMoveKeys ?? []);   // these live in the Sampler pane, not here
    const specs = (d.optionKeys ?? [])
        .filter((k) => /^weight[A-Z]/.test(k) && !proposalKeys.has(k))
        .map((k) => SPEC_BY_KEY.get(k))
        .filter((s): s is OptionSpec => !!s);
    // With exactly one sampled quantity AND one declared parameter, the mapping is unambiguous — use
    // the parameter's curated displayName (e.g. "Γ shape α") over the help-parsed label.
    const single = specs.length === 1 && d.parameters?.length === 1 ? d.parameters[0].displayName : null;
    return specs.map((spec) => ({
        key: spec.key,
        label: single ?? quantityLabel(spec),
        spec,
        defaultOn: parseFloat(spec.default ?? '0') > 0,
    }));
}

/** The move-weight string for a quantity when toggled ON — its own positive default, else 1. */
export function onWeight(q: SampledQuantity): string {
    return parseFloat(q.spec.default ?? '0') > 0 ? (q.spec.default as string) : '1';
}

/** A plugin's PROPOSAL / mixing-move toggles (its `proposalMoveKeys`) — a weight > 0 enables the move.
 *  Rendered in "Sampler — proposals" (they tune HOW the chain explores), not in "Parameters". */
export function proposalControls(d: PluginDescriptor): SampleControl[] {
    return (d.proposalMoveKeys ?? [])
        .map((k) => SPEC_BY_KEY.get(k))
        .filter((s): s is OptionSpec => !!s)
        .map((spec) => ({
            key: spec.key, label: quantityLabel(spec), title: spec.help,
            on: parseFloat(spec.default ?? '0') > 0 ? (spec.default as string) : '1', off: '0',
        }));
}

/** A single "sample this" checkbox for a model: either the MASTER toggle of a fixed/sampled model
 *  (flips --mixfrag ↔ --sample-mixfrag) or a per-quantity move-weight toggle.  `on`/`off` are the
 *  option values written when checked / unchecked.  (M4) `master` — when set, a SEPARATE boolean opts
 *  key that must ALSO be on for the weight to take effect (e.g. Goldman-Yang κ: the weight alone does
 *  nothing until `sampleGyKappa` is set); the control writes both and reflects the master. */
export interface SampleControl { key: string; label: string; title?: string; on: string | boolean; off: string | boolean | undefined; master?: string; }

export function sampleControls(d: PluginDescriptor): SampleControl[] {
    const controls: SampleControl[] = [];
    if (d.sampledFlagKey) {
        controls.push({
            key: d.sampledFlagKey,
            label: `Sample ${d.sampledParamsLabel ?? 'its parameters'}`,
            title: `Co-sample ${d.displayName}'s parameters (otherwise held fixed).`,
            on: true, off: undefined,
        });
    }
    for (const q of sampledQuantities(d)) {
        controls.push({ key: q.key, label: q.label, title: q.spec.help, on: onWeight(q), off: '0', master: d.optionMasters?.[q.key] });
    }
    return controls;
}

/** (M4) Apply a sample-control toggle: write the weight/flag value, AND — for a master-gated quantity
 *  — the master boolean (`true` on / `undefined` off), so a κ toggle actually enables κ sampling. */
export function applySampleControlToggle(c: SampleControl, checked: boolean, setOpt: SetOpt): void {
    setOpt(c.key, checked ? c.on : c.off);
    if (c.master) setOpt(c.master, checked ? true : undefined);
}

/** (M4) Whether a sample-control reads as ON.  A master-gated control reflects its MASTER boolean —
 *  its weight may default > 0 yet do nothing until the master is set — so the checkbox tracks the master. */
export function isControlChecked(c: SampleControl, isSampled: (key: string) => boolean): boolean {
    return isSampled(c.master ?? c.key);
}

/** The option controls to render for a selected plugin: its VALUE flagKey first (e.g.
 *  `--branch-site-omega <taxa>` carries the plugin's required input, so it MUST be offered — without
 *  it the manifest can't be built), then its bound `optionKeys` (deduped). */
export function pluginOptionSpecs(d: PluginDescriptor): OptionSpec[] {
    const keys: string[] = [];
    const flagSpec = SPEC_BY_KEY.get(d.flagKey);
    if (flagSpec && flagSpec.kind !== 'boolean') keys.push(d.flagKey);
    // `--weight-*` keys are the SAMPLING toggles — they live in the Parameters panel, not here (the
    // config sub-options are the structural settings: priors, grid sizes, data files).
    for (const k of d.optionKeys ?? []) if (!/^weight[A-Z]/.test(k) && !keys.includes(k)) keys.push(k);
    return keys.map((k) => SPEC_BY_KEY.get(k)).filter((s): s is OptionSpec => !!s);
}

/** The substitution-factor plugins that a base model PROMOTES to (not shown in the factor radio; reached
 *  via the "Sample the substitution model's parameters" control in the Parameters pane).  DERIVED from
 *  the proposal-model registry's `promote.targetPlugin` values — one source of truth, not a hard-coded list. */
export const PROMOTE_TARGETS: string[] = [
    ...new Set(proposalModelRegistry.flatMap((m) => (m.promote ? [m.promote.targetPlugin] : []))),
];

/** (M5) A pure invariant pass: drop any selected plugin whose `requiresGroup` has no OTHER active member
 *  in that exclusive group (e.g. a molecular clock requires an active dated tree prior).  Run after every
 *  selection change so removing a MASCO/BDMM tree prior from OUTSIDE Trees also clears the now-orphaned
 *  clock.  Iterates to a fixpoint (a drop can cascade). */
export function enforceRequirements(selected: Set<string>, descByName: Map<string, PluginDescriptor>): Set<string> {
    const groupsOf = (n: string) => { const d = descByName.get(n); return d ? exclusiveGroupsOf(d) : []; };
    let next = selected;
    for (;;) {
        const orphan = [...next].find((n) => {
            const req = descByName.get(n)?.requiresGroup;
            return req !== undefined && ![...next].some((o) => o !== n && groupsOf(o).includes(req));
        });
        if (orphan === undefined) return next;
        next = new Set(next);
        next.delete(orphan);
    }
}

/** (M8) The option keys that MUST carry a value when this plugin is active: its declared
 *  `requiredOptionKeys` PLUS its selecting flagKey when that flag takes a REQUIRED argument
 *  (`--branch-omega <taxa>`, not an optional `[file]` or a plain boolean).  The UI error-styles these
 *  inputs when empty; the builder validates them. */
export function requiredOptionKeysOf(d: PluginDescriptor): Set<string> {
    const req = new Set<string>(d.requiredOptionKeys ?? []);
    const flagSpec = SPEC_BY_KEY.get(d.flagKey);
    if (flagSpec && flagSpec.kind !== 'boolean' && !flagSpec.cliFlag.includes('[')) req.add(d.flagKey);
    return req;
}

/** The compositional categories, in the order they appear as panels.
 *  NOTE: the 'clock' and 'tree-prior' compositional categories are NOT listed here — they fold
 *  into the bespoke Trees panel (molecular clock + exponential branch-length prior), which owns
 *  the ucln-clock / strict-clock / exponential-branch-length plugins directly.  The 'indel'
 *  category is likewise absent: the base-TKF92 indel is co-sampled via the "TKF92 (base indel)"
 *  group in "Parameters — what to sample" (mirroring the substitution "(base)" group), NOT a
 *  separate compositional panel.  Its sole member — the 'indel-rates' descriptor (--sample-indel)
 *  — still drives the SAME sampleIndel/weightIndel* options via the CLI/manifest path. */
export const COMPOSITIONAL_ORDER: { category: string; title: string }[] = [
    { category: 'site-rate', title: 'Site-rate variation' },
    { category: 'phylogeography', title: 'Phylogeography' },
    { category: 'constraint', title: 'Constraints & calibrations' },
];

/** The substitution-factor plugins, grouped under alphabet sub-headers in the "Substitution model"
 *  radio (mirrors `TREE_PRIOR_SUBGROUPS`).  A hardcoded UI grouping (NOT a descriptor field): each
 *  bucket lists `groups.substFactors` names; any factor not listed falls into a trailing "Other"
 *  bucket (future-proofing).  Members render in the descriptor's priority order, not this list's. */
export const SUBST_FACTOR_SUBGROUPS: { title: string; names: string[] }[] = [
    // 61-codon models (dN/dS selection) — require a codon model (e.g. -m ecm-rest.json).
    { title: 'Codon models', names: ['codon-site-omega', 'branch-omega', 'branch-site-omega'] },
    // Nucleotide / protein / general-alphabet models.
    { title: 'Any alphabet (nucleotide / protein / general)', names: ['cat', 'c-mixture', 'mixdom', 'raser', 'raser-persite', 'tkfdp', 'dynfield'] },
];

/** Human-readable label overrides for value-flag plugin inputs whose raw CLI flag is opaque (keyed
 *  by OptionSpec key).  Passed to `OptionField`; absent keys fall through to its derived flag-label. */
export const OPTION_LABELS: Record<string, string> = {
    branchOmega: 'Foreground taxa (comma-separated)',
    branchSiteOmega: 'Foreground taxa (comma-separated)',
    traitCtmc: 'Trait states (comma-separated, e.g. us,uk,china)',
    mascoDemeData: 'Per-leaf types (TSV: leaf<TAB>deme/host/variant)',
    bdmmDemeData: 'Per-leaf types (TSV: leaf<TAB>deme/host/variant)',
    blPriorRate: 'Prior rate (Exp)',
    // MixFrag's `[file]` is OPTIONAL (no argument ⇒ the bundled trained mixture).
    mixfrag: 'Custom fragment-mixture JSON (optional)',
    sampleMixfrag: 'Custom fragment-mixture JSON (optional)',
};

/** A human label for a plugin option input: an explicit OPTION_LABELS override, else DERIVED from the
 *  cliFlag — drop the `<arg>`/`[arg]` placeholder, the plugin's own flag prefix (`--masco` from
 *  `--masco-ne`), and leading dashes, then title-case — so inputs read "Ne", "Mig prior", "Clock mean"
 *  instead of the raw `--masco-ne` flag.  `flagPrefix` is the owning plugin's cliFlag (its callers know it). */
export function humanizeOptionLabel(spec: OptionSpec, flagPrefix?: string): string {
    if (OPTION_LABELS[spec.key]) return OPTION_LABELS[spec.key];
    let f = spec.cliFlag.replace(/,?\s*<.*?>|,?\s*\[.*?\]/g, '').trim();
    // (M15) a combined short+long flag ("-n, --iterations") — drop the leading "-x, " short-flag token so
    // the long flag drives the label (generic: any single short alias immediately before a `--long` flag).
    f = f.replace(/^-[^-\s,]+,\s*(?=--)/, '');
    if (flagPrefix && f.startsWith(flagPrefix + '-')) f = f.slice(flagPrefix.length + 1);
    f = f.replace(/^-+/, '');
    if (!f) return spec.cliFlag;
    return f.split('-').map((w, i) => (i === 0 ? w.charAt(0).toUpperCase() + w.slice(1) : w)).join(' ');
}

/** The three sampled coordinates of the base TKF92 indel model (driven as raw `--weight-indel-*`
 *  options, NOT via the 'indel-rates' plugin selection).  Titles come from each spec's `help`. */
export const INDEL_BASE_TOGGLES: { key: string; label: string }[] = [
    { key: 'weightIndelKappa', label: 'indel ratio κ = λ/μ' },
    { key: 'weightIndelRate', label: 'overall indel rate' },
    { key: 'weightIndelR', label: 'fragment length r' },
];

/** The dated tree priors, grouped under sub-headers in the bespoke Trees panel.  A hardcoded UI
 *  grouping (NOT a descriptor field): each bucket lists `groups.treePriors` names; any registry
 *  tree prior not listed here falls into a trailing "Other" bucket (future-proofing).  Members are
 *  rendered in the descriptor's priority order, not this list's order. */
export const TREE_PRIOR_SUBGROUPS: { title: string; names: string[] }[] = [
    // Grouped by principle: neutral coalescent demography vs speciation/diversification vs epidemic
    // phylodynamics vs structured (multi-deme / multi-type) phylogeography.
    { title: 'Coalescent (population genetics)', names: ['constant-coalescent', 'growth-coalescent-exp-tree-prior', 'growth-coalescent-logistic-tree-prior'] },
    { title: 'Speciation / diversification', names: ['yule-tree-prior', 'birth-death-tree-prior'] },
    { title: 'Phylodynamics', names: ['fbd-tree-prior', 'bdsky-tree-prior', 'bdsir-tree-prior', 'phydyn-tree-prior'] },
    { title: 'Structured (phylogeography)', names: ['masco-tree-prior', 'bdmm-tree-prior'] },
];
