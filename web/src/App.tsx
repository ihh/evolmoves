/**
 * EvolBrew v1 — the BEAUti-faithful static config builder.
 *
 * Renders every panel from `registry.json` + the MCMC option specs (no per-plugin UI code), collects
 * the user's model choices, and emits a `manifest.json` that runs unchanged via `evolmoves launch`
 * (the §4 UI→kernel contract).  All the model logic lives in the kernel's browser-safe
 * `manifest-builder` (imported directly — same language, no interop shim).
 */
import { useEffect, useMemo, useState, type ReactNode, type CSSProperties } from 'react';
import { loadRegistry, RegistryFile, PluginDescriptor } from './registry';
import { loadLogo, pickRandom, POT_FILE, LogoManifest, PhylopicEntry } from './logo';
import { OptionField } from './components/OptionField';
import {
    buildRunManifest,
    MCMC_OPTION_SPECS,
    BuilderConfig,
} from '../../ts/evolbrew/manifest-builder';
import type { OptionSpec } from '../../ts/options-spec';
import { alphabetKind, autoPickProposalModel, proposalModelByName, proposalModelRegistry, type AlphabetKind } from '../../ts/proposal-models';
import { parseAlphabet } from '../../ts/sequence';
import { exclusiveGroupsOf } from '../../ts/plugin-registry';

const SPEC_BY_KEY = new Map<string, OptionSpec>(MCMC_OPTION_SPECS.map((s) => [s.key, s]));

type OptValues = Record<string, string | boolean | undefined>;

/** A model quantity the chain can SAMPLE (one MCMC move), derived from a plugin's `--weight-*` option.
 *  Sampling it ⇔ its move weight > 0.  These are the ACTUAL sampled coordinates (e.g. TKF92 samples
 *  κ=λ/μ + overall rate + r, not λ and μ independently), so they are the honest toggle set. */
interface SampledQuantity { key: string; label: string; spec: OptionSpec; defaultOn: boolean; }

/** A concise label for a sampled quantity, parsed from its (consistently-phrased) weight-flag help,
 *  e.g. "Selection weight of the indel ratio (κ=λ/μ) resampling move" → "indel ratio (κ=λ/μ)". */
function quantityLabel(spec: OptionSpec): string {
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
function sampledQuantities(d: PluginDescriptor): SampledQuantity[] {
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
function onWeight(q: SampledQuantity): string {
    return parseFloat(q.spec.default ?? '0') > 0 ? (q.spec.default as string) : '1';
}

/** A plugin's PROPOSAL / mixing-move toggles (its `proposalMoveKeys`) — a weight > 0 enables the move.
 *  Rendered in "Sampler — proposals" (they tune HOW the chain explores), not in "Parameters". */
function proposalControls(d: PluginDescriptor): SampleControl[] {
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
 *  option values written when checked / unchecked. */
interface SampleControl { key: string; label: string; title?: string; on: string | boolean; off: string | boolean | undefined; }
function sampleControls(d: PluginDescriptor): SampleControl[] {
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
        controls.push({ key: q.key, label: q.label, title: q.spec.help, on: onWeight(q), off: '0' });
    }
    return controls;
}

/** The compositional categories, in the order they appear as panels. */
/** The substitution-factor plugins that a base model PROMOTES to (not shown in the factor radio; reached
 *  via the "Sample the substitution model's parameters" control in the Parameters pane). */
const PROMOTE_TARGETS = ['gtr', 'goldman-yang'];

/** Which panel a radio exclusive-group is shown in — for the "selected elsewhere" cross-panel note. */
const RADIO_PANEL_LABEL: Record<string, string> = {
    'tree-prior': 'Trees',
    'substitution-factor': 'Substitution model',
    'indel-factor': 'Indel model',
};

const COMPOSITIONAL_ORDER: { category: string; title: string }[] = [
    { category: 'site-rate', title: 'Site-rate variation' },
    { category: 'phylogeography', title: 'Phylogeography' },
    { category: 'constraint', title: 'Constraints & calibrations' },
    // NOTE: the 'clock' and 'tree-prior' compositional categories are NOT listed here — they fold
    // into the bespoke Trees panel (molecular clock + exponential branch-length prior), which owns
    // the ucln-clock / strict-clock / exponential-branch-length plugins directly.  The 'indel'
    // category is likewise absent: the base-TKF92 indel is co-sampled via the "TKF92 (base indel)"
    // group in "Parameters — what to sample" (mirroring the substitution "(base)" group), NOT a
    // separate compositional panel.  Its sole member — the 'indel-rates' descriptor (--sample-indel)
    // — still drives the SAME sampleIndel/weightIndel* options via the CLI/manifest path.
];

/** The substitution-factor plugins, grouped under alphabet sub-headers in the "Substitution model"
 *  radio (mirrors `TREE_PRIOR_SUBGROUPS`).  A hardcoded UI grouping (NOT a descriptor field): each
 *  bucket lists `groups.substFactors` names; any factor not listed falls into a trailing "Other"
 *  bucket (future-proofing).  Members render in the descriptor's priority order, not this list's. */
const SUBST_FACTOR_SUBGROUPS: { title: string; names: string[] }[] = [
    // 61-codon models (dN/dS selection) — require a codon model (e.g. -m ecm-rest.json).
    { title: 'Codon models', names: ['codon-site-omega', 'branch-omega', 'branch-site-omega'] },
    // Nucleotide / protein / general-alphabet models.
    { title: 'Any alphabet (nucleotide / protein / general)', names: ['cat', 'c-mixture', 'mixdom', 'raser', 'raser-persite', 'tkfdp', 'dynfield', 'summed-out'] },
];

/** Human-readable label overrides for value-flag plugin inputs whose raw CLI flag is opaque (keyed
 *  by OptionSpec key).  Passed to `OptionField`; absent keys fall through to its derived flag-label. */
const OPTION_LABELS: Record<string, string> = {
    branchOmega: 'Foreground taxa (comma-separated)',
    branchSiteOmega: 'Foreground taxa (comma-separated)',
    traitCtmc: 'Number of discrete trait states (or a states file)',
    // MixFrag's `[file]` is OPTIONAL (no argument ⇒ the bundled trained mixture).
    mixfrag: 'Custom fragment-mixture JSON (optional)',
    sampleMixfrag: 'Custom fragment-mixture JSON (optional)',
};

/** The three sampled coordinates of the base TKF92 indel model (driven as raw `--weight-indel-*`
 *  options, NOT via the 'indel-rates' plugin selection).  Titles come from each spec's `help`. */
const INDEL_BASE_TOGGLES: { key: string; label: string }[] = [
    { key: 'weightIndelKappa', label: 'indel ratio κ = λ/μ' },
    { key: 'weightIndelRate', label: 'overall indel rate' },
    { key: 'weightIndelR', label: 'fragment length r' },
];

/** The dated tree priors, grouped under sub-headers in the bespoke Trees panel.  A hardcoded UI
 *  grouping (NOT a descriptor field): each bucket lists `groups.treePriors` names; any registry
 *  tree prior not listed here falls into a trailing "Other" bucket (future-proofing).  Members are
 *  rendered in the descriptor's priority order, not this list's order. */
const TREE_PRIOR_SUBGROUPS: { title: string; names: string[] }[] = [
    { title: 'Population genetics', names: ['constant-coalescent', 'yule-tree-prior', 'birth-death-tree-prior', 'growth-coalescent-exp-tree-prior', 'growth-coalescent-logistic-tree-prior'] },
    { title: 'Phylodynamics', names: ['fbd-tree-prior', 'bdsky-tree-prior', 'bdsir-tree-prior', 'phydyn-tree-prior', 'bdmm-tree-prior', 'masco-tree-prior'] },
];

export function App() {
    const [registry, setRegistry] = useState<RegistryFile | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [logo, setLogo] = useState<LogoManifest | null>(null);
    // Three random critters picked ONCE per page load (not on every render).
    const [critters, setCritters] = useState<PhylopicEntry[]>([]);
    // A random ±10° spin per critter, applied over the load "fall".
    const [critterSpins, setCritterSpins] = useState<number[]>([]);

    // Model selections — ONE set of active plugin names. Conflicts (radios, cross-panel exclusivity)
    // are all derived generically from each plugin's exclusive groups (exclusiveGroupsOf), never
    // hard-coded per category.
    const [selected, setSelected] = useState<Set<string>>(new Set());
    const [optValues, setOptValues] = useState<OptValues>({});

    // File paths (as they appear on the machine that will run `evolmoves launch`).
    const [inputPath, setInputPath] = useState('');
    const [modelPath, setModelPath] = useState('');
    const [outputPath, setOutputPath] = useState('');

    // Alphabet + built-in model, used when no model file is given (emits --alphabet / --subst-model).
    const [alphabet, setAlphabet] = useState('auto');      // 'auto' (detect from data) | preset | 'custom'
    const [customAlphabet, setCustomAlphabet] = useState('');
    const [substModel, setSubstModel] = useState('');      // '' = auto-pick by alphabet
    const usingModelFile = modelPath.trim().length > 0;
    const autoDetect = !usingModelFile && alphabet === 'auto';
    const alphabetSpec = alphabet === 'custom' ? customAlphabet.trim() : alphabet;
    // The proposal substitution-model chooser only applies when an explicit alphabet is set (not
    // auto-detect, not a model file) — the alphabet's kind decides which models are offered.
    const showProposalModel = !usingModelFile && !autoDetect;
    // The kind of the chosen alphabet (presets ARE their kind names; a custom set is parsed), used to
    // offer only the substitution models that serve it.
    const alphaKind: AlphabetKind = useMemo(() => {
        if (alphabet !== 'custom') return alphabet as AlphabetKind;
        try { return alphabetKind(parseAlphabet(customAlphabet.trim())); } catch { return 'other'; }
    }, [alphabet, customAlphabet]);
    const substModelOptions = useMemo(() => proposalModelRegistry.filter((m) => m.kinds.includes(alphaKind)), [alphaKind]);
    // Keep the substitution model valid for the alphabet: when it no longer serves the chosen alphabet
    // (or is unset), snap it to that alphabet's default (the auto-pick), so the SELECTED option is the
    // default — no ambiguous "Auto" entry.
    useEffect(() => {
        if (!substModelOptions.some((m) => m.name === substModel)) setSubstModel(autoPickProposalModel(alphaKind)?.name ?? '');
    }, [alphaKind, substModelOptions, substModel]);

    useEffect(() => {
        loadRegistry().then(setRegistry).catch((e) => setError(String(e.message ?? e)));
        loadLogo().then((m) => {
            setLogo(m);
            if (m) {
                setCritters(pickRandom(m.pool, 3));
                setCritterSpins([0, 1, 2].map(() => Math.round(Math.random() * 20 - 10)));
            }
        });
    }, []);

    const groups = useMemo(() => {
        if (!registry) return null;
        const byPriority = (a: PluginDescriptor, b: PluginDescriptor) => (b.priority ?? 0) - (a.priority ?? 0);
        // Hide the sampled sibling of a fixed/sampled pair — it's folded into the fixed model's
        // "sample its parameters" toggle, not a separate model choice.
        const p = [...registry.plugins].filter((x) => !x.variantOf).sort(byPriority);
        return {
            treePriors: p.filter((x) => x.exclusiveGroup === 'tree-prior'),
            // gtr + goldman-yang are the PROMOTE targets of the base model, reached only through the
            // "Sample the substitution model's parameters" control (not the factor radio) — one source of truth.
            substFactors: p.filter((x) => x.exclusiveGroup === 'substitution-factor' && !PROMOTE_TARGETS.includes(x.name)),
            indelFactors: p.filter((x) => x.exclusiveGroup === 'indel-factor'),
            compositional: p.filter((x) => x.compositional),
        };
    }, [registry]);

    const descByName = useMemo(() => {
        const m = new Map<string, PluginDescriptor>();
        for (const p of registry?.plugins ?? []) m.set(p.name, p);
        return m;
    }, [registry]);
    const groupsOfName = (name: string) => { const d = descByName.get(name); return d ? exclusiveGroupsOf(d) : []; };
    // Select/deselect a plugin. Selecting clears any already-selected plugin sharing an exclusive group
    // — the ONE generic rule that makes radios single-select, clocks/phylogeography single-select, and
    // MixDom↔MixFrag / MASCO↔Lemey mutually exclusive, with no per-category code.
    const selectPlugin = (name: string, on: boolean) => setSelected((prev) => {
        const next = new Set(prev);
        if (!on) { next.delete(name); return next; }
        const g = new Set(groupsOfName(name));
        for (const other of prev) if (groupsOfName(other).some((x) => g.has(x))) next.delete(other);
        next.add(name);
        return next;
    });
    // Clear whichever plugin currently occupies a group (a radio's "none" option).
    const clearGroup = (group: string) => setSelected((prev) => {
        const next = new Set(prev);
        for (const n of prev) if (groupsOfName(n).includes(group)) next.delete(n);
        return next;
    });
    // The plugin currently occupying a group (a radio's selected value), '' if none.
    const selectedInGroup = (group: string) => { for (const n of selected) if (groupsOfName(n).includes(group)) return n; return ''; };

    const activePlugins = useMemo(() => [...selected], [selected]);

    const setOpt = (key: string, value: string | boolean | undefined) =>
        setOptValues((v) => ({ ...v, [key]: value }));

    // Build the manifest live (or capture the config error, e.g. a value-flag plugin missing its value).
    const built = useMemo(() => {
        if (!registry) return null;
        try {
            const cfg: BuilderConfig = {
                activePlugins,
                optionValues: optValues,
                inputPath: inputPath || 'INPUT.stk',
                modelPath: usingModelFile ? modelPath : undefined,
                alphabet: (usingModelFile || autoDetect) ? undefined : (alphabetSpec || undefined),
                substModel: showProposalModel && substModel ? substModel : undefined,
                outputPath: outputPath || undefined,
                evolmovesVersion: registry.evolmovesVersion,
                gitSha: registry.gitSha,
                timestamp: '',   // omitted for byte-stable previews
            };
            return { manifest: buildRunManifest(cfg, registry.plugins), err: null as string | null };
        } catch (e) {
            return { manifest: null, err: String((e as Error).message ?? e) };
        }
    }, [registry, activePlugins, optValues, inputPath, modelPath, outputPath, usingModelFile, alphabetSpec, substModel]);

    if (error) return <div className="app error-page">⚠ {error}</div>;
    if (!registry || !groups) return <div className="app loading">Loading registry…</div>;

    const activeDescriptors = registry.plugins
        .filter((x) => activePlugins.includes(x.name))
        .sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0));
    // The base (default) models still apply unless a plugin claims their factor.
    const substClaimed = activeDescriptors.some((d) => (d as { ownsSubstitution?: boolean }).ownsSubstitution);
    const indelClaimed = activeDescriptors.some((d) => (d as { ownsIndel?: boolean }).ownsIndel);
    // The alignment PROPOSAL is always base TKF92.  It COINCIDES with the target unless the indel
    // target is overridden (MixFrag / MixDom / summed-out) — then the proposal stays TKF92 and MH
    // corrects acceptance to the true target.
    const indelOverrideName = activeDescriptors.find((d) => (d as { ownsIndel?: boolean }).ownsIndel)?.displayName;

    // A sampled quantity is being inferred iff its move weight (current value, else the spec default)
    // is > 0.  A plugin whose sampled quantities are ALL off is fully FIXED — its inferred outputs
    // (posteriors) are moot, so the Selected-model panel greys them.
    const isSampled = (key: string): boolean => {
        const v = optValues[key];
        const raw = v === undefined ? (SPEC_BY_KEY.get(key)?.default ?? '0') : v;
        return typeof raw === 'boolean' ? raw : parseFloat(String(raw)) > 0;
    };
    const pluginFullyFixed = (d: PluginDescriptor): boolean => {
        const ctrls = sampleControls(d);
        return ctrls.length > 0 && ctrls.every((c) => !isSampled(c.key));
    };
    // Output types whose existence depends on something being sampled (grey them when fully fixed);
    // structural / reconstruction outputs (tree, alignment, ancestral labels) are always produced.
    const INFERRED_OUTPUTS = new Set(['scalar-posterior', 'site-quantity', 'node-quantity', 'coupling-matrix']);
    const descriptorsWithControls = activeDescriptors.filter((d) => sampleControls(d).length > 0 && !PROMOTE_TARGETS.includes(d.name));

    // The base substitution model's PROMOTE control (proposal→parametric target). Shown when the
    // substitution factor is the base (none) or already a promote target. Under an explicit alphabet it
    // uses the chosen model's promote metadata; under Auto-detect (dna/rna/protein ⇒ all promote to GTR)
    // a generic GTR promote; under a -m model file a generic GTR promote; a non-promotable base warns.
    const activeSubstFactor = selectedInGroup('substitution-factor');
    // The substitution-factor radio, bucketed by alphabet (mirrors the Trees panel).  Any factor not
    // named in SUBST_FACTOR_SUBGROUPS lands in a trailing "Other" bucket; each bucket keeps the
    // descriptor priority order (groups.substFactors is already priority-sorted).
    const substFactorBuckets = SUBST_FACTOR_SUBGROUPS.map((sg) => ({
        title: sg.title,
        items: groups.substFactors.filter((d) => sg.names.includes(d.name)),
    }));
    const listedSubstFactors = new Set(SUBST_FACTOR_SUBGROUPS.flatMap((sg) => sg.names));
    const otherSubstFactors = groups.substFactors.filter((d) => !listedSubstFactors.has(d.name));
    if (otherSubstFactors.length) substFactorBuckets.push({ title: 'Other', items: otherSubstFactors });
    // The base TKF92 indel "(base)" group in Parameters — shown only when no indel-factor plugin
    // (MixFrag) owns the indel likelihood (mirrors the substitution "(base)" promote group).
    const indelBaseShown = selectedInGroup('indel-factor') === '';

    const substPromote: { target: string; label: string } | 'none' | null = (() => {
        if (activeSubstFactor !== '' && !PROMOTE_TARGETS.includes(activeSubstFactor)) return null;  // a distinct target is chosen
        if (usingModelFile) return { target: 'gtr', label: "Sample the substitution model's parameters (promote to GTR)" };
        if (autoDetect) return { target: 'gtr', label: 'Sample the substitution model assigned by alphabet auto-detection' };
        const pm = proposalModelByName(substModel)?.promote;
        return pm ? { target: pm.targetPlugin, label: pm.label } : 'none';
    })();
    const substPromoteActive = substPromote !== null && substPromote !== 'none' && activeSubstFactor === substPromote.target;

    // The sampleable-parameter groups: one per active plugin (the base TKF92 indel is handled by the
    // 'indel-rates' plugin — checking it in the Indel-rates panel surfaces its λ/μ/r toggles here). Each
    // group warns if the user has activated it but unchecked ALL its per-parameter move toggles (nothing
    // would be sampled) — the generic form of the earlier indel-specific warning.
    const paramGroups: { name: string; displayName: string; controls: SampleControl[]; warning?: string }[] =
        descriptorsWithControls.map((d) => {
            const controls = sampleControls(d);
            const weightCtrls = controls.filter((c) => c.off === '0');   // the per-parameter move toggles
            const warning = weightCtrls.length > 0 && !weightCtrls.some((c) => isSampled(c.key))
                ? 'No parameters checked — nothing will be sampled (the model stays fixed). Check at least one.'
                : undefined;
            return { name: d.name, displayName: d.displayName, controls, warning };
        });

    const download = () => {
        if (!built?.manifest) return;
        const blob = new Blob([JSON.stringify(built.manifest, null, 2) + '\n'], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'manifest.json';
        a.click();
        URL.revokeObjectURL(url);
    };

    // A selected plugin's parameter controls, rendered inline right after its radio (see RadioGroup).
    const renderPluginSub = (d: PluginDescriptor) => {
        const specs = pluginOptionSpecs(d);
        return specs.length ? <PluginOptions specs={specs} optValues={optValues} setOpt={setOpt} /> : null;
    };

    return (
        <div className="app">
            <header className="site-header">
                <div className="titles">
                <h1>EvolBrew</h1>
                <p className="sub">
                    Concoct a phylogenetic analysis, then run it with <code>evolmoves launch manifest.json</code>.
                    <span className="meta"> registry v{registry.schemaVersion} · evolmoves {registry.evolmovesVersion}
                        {registry.gitSha ? ` · ${registry.gitSha.slice(0, 7)}` : ''} · {registry.plugins.length} plugins</span>
                </p>
                </div>

                {logo && critters.length > 0 && (
                    <div className="logo" aria-label="organisms falling into the potion">
                        <div className="critters">
                            {critters.map((c, i) => (
                                <img
                                    key={c.uuid}
                                    className={`critter critter-${i}`}
                                    style={{ '--spin': `${critterSpins[i] ?? 0}deg` } as CSSProperties}
                                    src={`${import.meta.env.BASE_URL}${c.file}`}
                                    width={c.w}
                                    height={c.h}
                                    alt={c.taxon}
                                    title={`${c.taxon} — silhouette via PhyloPic (${c.contributor}), public domain`}
                                />
                            ))}
                        </div>
                        <img className="pot" src={`${import.meta.env.BASE_URL}${POT_FILE}`} alt="potion" />
                    </div>
                )}
            </header>

            <div className="columns">
                <div className="config">
                    <Panel title="Files">
                        <PathField label="Input alignment (Stockholm, with #=GF NH tree)" value={inputPath} onChange={setInputPath} placeholder="/path/to/alignment.stk" />
                        <div className={`alphabet-picker${usingModelFile ? ' ap-disabled' : ''}`}>
                            <label className="ap-field">
                                <span className="ap-label">Alphabet</span>
                                <select value={alphabet} disabled={usingModelFile} onChange={(e) => setAlphabet(e.target.value)}>
                                    <option value="auto">Auto-detect (from the alignment)</option>
                                    <option value="dna">DNA (ACGT)</option>
                                    <option value="rna">RNA (ACGU)</option>
                                    <option value="protein">Protein (20 aa)</option>
                                    <option value="codon">Codons (61)</option>
                                    <option value="custom">Custom…</option>
                                </select>
                            </label>
                            {alphabet === 'custom' && !usingModelFile && (
                                <label className="ap-field">
                                    <span className="ap-label">Custom alphabet</span>
                                    <input type="text" value={customAlphabet} disabled={usingModelFile} onChange={(e) => setCustomAlphabet(e.target.value)}
                                        placeholder="e.g. ACGT  —  or comma-separated tokens (AAA,AAC,…) for codons" />
                                </label>
                            )}
                            <p className="ap-hint">{usingModelFile
                                ? 'Overridden by the model file.'
                                : autoDetect
                                    ? 'The alphabet is detected from the alignment; a built-in substitution model + default indel rates are used — no model file needed.'
                                    : 'A built-in substitution model (chosen in Sampler — proposals) + default indel rates are used — no model file needed.'}</p>
                        </div>
                        <PathField label="Model JSON (optional — or load your own model file, which overrides the alphabet)" value={modelPath} onChange={setModelPath} placeholder="/path/to/model.json" />
                        <PathField label="Output (optional)" value={outputPath} onChange={setOutputPath} placeholder="/path/to/out.stk" />
                    </Panel>

                    <TreesPanel
                        treePriors={groups.treePriors}
                        selectedTreePrior={selectedInGroup('tree-prior')}
                        selectedClock={selectedInGroup('clock')}
                        expBLActive={selected.has('exponential-branch-length')}
                        blPriorRate={optValues.blPriorRate}
                        selectPlugin={selectPlugin}
                        clearGroup={clearGroup}
                        setOpt={setOpt}
                        renderSub={renderPluginSub}
                        descByName={descByName}
                    />

                    <Panel title="Substitution model">
                        {/* Bespoke bucketed radio (like the Trees panel): the factor plugins are
                            grouped under alphabet sub-headers, preserving the none-option + each
                            selected item's inline parameter sub-form. */}
                        <div className="radio-group">
                            <label className="radio" title="Empirical model (from -m)">
                                <input type="radio" name="subst-factor" checked={activeSubstFactor === ''} onChange={() => clearGroup('substitution-factor')} />
                                <span>Empirical model (from -m)</span>
                            </label>
                            {substFactorBuckets.map((b) => b.items.length > 0 && (
                                <div className="radio-bucket" key={b.title}>
                                    <div className="radio-subheader">{b.title}</div>
                                    {b.items.map((d) => (
                                        <div className="radio-item" key={d.name}>
                                            <label className="radio" title={d.description}>
                                                <input type="radio" name="subst-factor" checked={activeSubstFactor === d.name} onChange={() => selectPlugin(d.name, true)} />
                                                <span>{d.displayName}</span>
                                            </label>
                                            {activeSubstFactor === d.name && renderPluginSub(d)}
                                        </div>
                                    ))}
                                </div>
                            ))}
                        </div>
                    </Panel>

                    <Panel title="Indel model">
                        <RadioGroup
                            name="indel-factor"
                            options={groups.indelFactors}
                            value={selectedInGroup('indel-factor')}
                            noneLabel="TKF92"
                            onChange={(n) => n ? selectPlugin(n, true) : clearGroup('indel-factor')}
                            renderSub={renderPluginSub}
                        />
                    </Panel>

                    {COMPOSITIONAL_ORDER.map(({ category, title }) => {
                        const items = groups.compositional.filter((x) => x.category === category);
                        if (items.length === 0) return null;
                        // A plugin selected as a radio elsewhere that occupies one of this panel's exclusive
                        // groups (e.g. MASCO — a tree prior — fills the phylogeography slot). Shown read-only.
                        const panelGroups = new Set(items.flatMap((it) => exclusiveGroupsOf(it)));
                        const elsewhere = activePlugins
                            .filter((n) => !items.some((it) => it.name === n) && groupsOfName(n).some((g) => panelGroups.has(g)))
                            .map((n) => descByName.get(n))
                            .filter((d): d is PluginDescriptor => !!d);
                        return (
                            <Panel title={title} key={category}>
                                {items.map((d) => (
                                    <CheckboxPlugin
                                        key={d.name}
                                        descriptor={d}
                                        checked={selected.has(d.name)}
                                        onToggle={(on) => selectPlugin(d.name, on)}
                                        optValues={optValues}
                                        setOpt={setOpt}
                                    />
                                ))}
                                {elsewhere.map((d) => {
                                    const where = groupsOfName(d.name).map((g) => RADIO_PANEL_LABEL[g]).find(Boolean) ?? 'another panel';
                                    return <p className="muted small" key={d.name}><strong>{d.displayName}</strong> is selected under {where} — it already covers this.</p>;
                                })}
                            </Panel>
                        );
                    })}

                    <Panel title="Sampler — proposals">
                        {autoDetect && (
                            <p className="small muted">
                                The substitution proposal model is chosen automatically for the detected alphabet.
                                To pick it yourself, set an explicit alphabet under Files.
                            </p>
                        )}
                        {showProposalModel && (
                            <label className="ap-field" style={{ marginBottom: '0.6rem' }}>
                                <span className="ap-label">Substitution model (proposals)</span>
                                <select value={substModel} onChange={(e) => setSubstModel(e.target.value)}>
                                    {substModelOptions.map((m) => <option key={m.name} value={m.name}>{m.displayName}</option>)}
                                </select>
                                <span className="small muted">A fixed built-in model over your <strong>{alphabetSpec}</strong> alphabet, used for proposals (its parameters don't vary).</span>
                            </label>
                        )}
                        <p className="small">
                            Alignment moves propose from the <strong>base TKF92</strong> pair-HMM
                            (λ, μ, r from your <code>-m</code> model). This tunes <em>how the chain explores</em>,
                            not the posterior — Metropolis–Hastings is invariant to it.
                        </p>
                        {indelClaimed ? (
                            <p className="small muted">
                                Your indel target is <strong>{indelOverrideName}</strong>, so the proposal <strong>diverges</strong> from
                                the target: proposals stay TKF92 and MH corrects acceptance to the true target.
                            </p>
                        ) : (
                            <p className="small muted">
                                Your indel target is also TKF92, so the proposal <strong>coincides with the target</strong> — one model in both roles.
                            </p>
                        )}
                        {activeDescriptors.some((d) => proposalControls(d).length > 0) && (
                            <div className="param-panel" style={{ marginTop: '0.6rem' }}>
                                {activeDescriptors.map((d) => {
                                    const ctrls = proposalControls(d);
                                    if (ctrls.length === 0) return null;
                                    return (
                                        <div className="param-group" key={d.name}>
                                            <div className="pg-name">{d.displayName} — mixing moves</div>
                                            {ctrls.map((c) => (
                                                <label className="param-toggle" key={c.key} title={c.title}>
                                                    <input type="checkbox" checked={isSampled(c.key)} onChange={(e) => setOpt(c.key, e.target.checked ? c.on : c.off)} />
                                                    <span>{c.label}</span>
                                                </label>
                                            ))}
                                        </div>
                                    );
                                })}
                            </div>
                        )}
                        <p className="small muted">
                            Mixing moves explore the chain without changing the posterior; learned proposal guidance is coming.
                        </p>
                    </Panel>

                    <Panel title="MCMC">
                        {['iterations', 'seed', 'thinning', 'burnIn', 'maxSeconds'].map((k) => {
                            const s = SPEC_BY_KEY.get(k);
                            return s ? <OptionField key={k} spec={s} value={optValues[k]} onChange={setOpt} /> : null;
                        })}
                    </Panel>
                </div>

                <div className="output">
                    <Panel title="Selected model">
                            <ul className="active-list">
                                {!substClaimed && (
                                    <li className="active-item base-model">
                                        <div className="ai-name">{registry.baseModels.substitution.label}</div>
                                        <div className="ai-doc"><Markdown text={registry.baseModels.substitution.doc} /></div>
                                    </li>
                                )}
                                {!indelClaimed && (
                                    <li className="active-item base-model">
                                        <div className="ai-name">{registry.baseModels.indel.label}</div>
                                        <div className="ai-doc"><Markdown text={registry.baseModels.indel.doc} /></div>
                                    </li>
                                )}
                                {activeDescriptors.map((d) => (
                                    <li key={d.name} className="active-item">
                                        <div className="ai-name">{d.displayName}</div>
                                        {d.doc && <div className="ai-doc"><Markdown text={d.doc} /></div>}
                                        {d.outputs && d.outputs.length > 0 && (
                                            <ul className="ai-outputs">
                                                {d.outputs.map((o) => {
                                                    const meaning = d.outputDocs?.[o] ?? registry.outputTypeTable[o]?.description;
                                                    // Grey an inferred output when nothing that determines it is being sampled.
                                                    const muted = INFERRED_OUTPUTS.has(o) && pluginFullyFixed(d);
                                                    return (
                                                        <li key={o} className={muted ? 'output-muted' : undefined}
                                                            title={muted ? 'Not inferred under the current sampling config (see Parameters).' : undefined}>
                                                            <span className="ai-otype">{o}</span>
                                                            {meaning && <> — {meaning}</>}
                                                        </li>
                                                    );
                                                })}
                                            </ul>
                                        )}
                                    </li>
                                ))}
                            </ul>
                    </Panel>

                    <Panel title="Parameters — what to sample">
                        {(paramGroups.length === 0 && !substPromote && !indelBaseShown) ? (
                            <p className="muted">No model parameters to sample — the chain infers the tree + alignment only.</p>
                        ) : (
                            <div className="param-panel">
                                {substPromote && (
                                    <div className="param-group">
                                        <div className="pg-name">Substitution model (base)</div>
                                        {substPromote === 'none' ? (
                                            <p className="param-warning">⚠ No MCMC sampling moves are currently implemented for this model.</p>
                                        ) : (
                                            <>
                                                <label className="param-toggle" title="Promote the fixed proposal model to a sampleable parametric target — the proposal stays fixed, the target is sampled, and Metropolis–Hastings corrects for the difference.">
                                                    <input type="checkbox" checked={substPromoteActive} onChange={(e) => selectPlugin(substPromote.target, e.target.checked)} />
                                                    <span>{substPromote.label}</span>
                                                </label>
                                                {substPromoteActive && sampleControls(descByName.get(substPromote.target)!).map((c) => (
                                                    <label className="param-toggle promote-sub" key={c.key} title={c.title}>
                                                        <input type="checkbox" checked={isSampled(c.key)} onChange={(e) => setOpt(c.key, e.target.checked ? c.on : c.off)} />
                                                        <span>{c.label}</span>
                                                    </label>
                                                ))}
                                            </>
                                        )}
                                    </div>
                                )}
                                {indelBaseShown && (
                                    <div className="param-group">
                                        <div className="pg-name">TKF92 (base indel)</div>
                                        <label className="param-toggle" title="Co-sample the base TKF92 insertion/deletion parameters (otherwise held fixed).">
                                            <input
                                                type="checkbox"
                                                checked={isSampled('sampleIndel')}
                                                onChange={(e) => setOpt('sampleIndel', e.target.checked ? true : undefined)}
                                            />
                                            <span>Sample the indel parameters</span>
                                        </label>
                                        {isSampled('sampleIndel') && (
                                            <>
                                                {INDEL_BASE_TOGGLES.map((t) => (
                                                    <label className="param-toggle promote-sub" key={t.key} title={SPEC_BY_KEY.get(t.key)?.help}>
                                                        <input
                                                            type="checkbox"
                                                            checked={isSampled(t.key)}
                                                            onChange={(e) => setOpt(t.key, e.target.checked ? '1' : '0')}
                                                        />
                                                        <span>{t.label}</span>
                                                    </label>
                                                ))}
                                                {INDEL_BASE_TOGGLES.every((t) => !isSampled(t.key)) && (
                                                    <p className="param-warning">⚠ No parameters checked — nothing will be sampled (the indel model stays fixed). Check at least one.</p>
                                                )}
                                            </>
                                        )}
                                    </div>
                                )}
                                {paramGroups.map((g) => (
                                    <div className="param-group" key={g.name}>
                                        <div className="pg-name">{g.displayName}</div>
                                        {g.controls.map((c) => (
                                            <label className="param-toggle" key={c.key} title={c.title}>
                                                <input
                                                    type="checkbox"
                                                    checked={isSampled(c.key)}
                                                    onChange={(e) => setOpt(c.key, e.target.checked ? c.on : c.off)}
                                                />
                                                <span>{c.label}</span>
                                            </label>
                                        ))}
                                        {g.warning && <p className="param-warning">⚠ {g.warning}</p>}
                                    </div>
                                ))}
                            </div>
                        )}
                    </Panel>

                    <Panel title="manifest.json">
                        {built?.err ? (
                            <div className="build-error">⚠ {built.err}</div>
                        ) : (
                            <>
                                <div className="actions">
                                    <button onClick={download}>Download manifest.json</button>
                                    <span className="run-hint">then <code>evolmoves launch manifest.json</code></span>
                                </div>
                                {!inputPath && (
                                    <p className="muted small">The input path shown is a placeholder — set the input alignment before running.</p>
                                )}
                                <pre className="manifest">{JSON.stringify(built?.manifest, null, 2)}</pre>
                            </>
                        )}
                    </Panel>
                </div>
            </div>

            {logo && (
                <footer className="credits">
                    <span>
                        Organism silhouettes from <a href={logo.sourceUrl} target="_blank" rel="noopener noreferrer">{logo.source}</a>,
                        created by {logo.creator} — public domain (CC0).
                    </span>
                </footer>
            )}
        </div>
    );
}

/** Minimal, safe inline Markdown → React: `[text](url)` links (new-tab), `**strong**`, `*em*`.
 *  Content is authored in the registry (trusted), so no HTML injection — we build React nodes. */
function Markdown({ text }: { text: string }): ReactNode {
    const nodes: ReactNode[] = [];
    const re = /\[([^\]]+)\]\((https?:\/\/[^)]+)\)|\*\*([^*]+)\*\*|\*([^*]+)\*/g;
    let last = 0;
    let m: RegExpExecArray | null;
    let k = 0;
    while ((m = re.exec(text)) !== null) {
        if (m.index > last) nodes.push(text.slice(last, m.index));
        if (m[1] && m[2]) {
            nodes.push(<a key={k++} href={m[2]} target="_blank" rel="noopener noreferrer">{m[1]}</a>);
        } else if (m[3]) {
            nodes.push(<strong key={k++}>{m[3]}</strong>);
        } else if (m[4]) {
            nodes.push(<em key={k++}>{m[4]}</em>);
        }
        last = m.index + m[0].length;
    }
    if (last < text.length) nodes.push(text.slice(last));
    return <>{nodes}</>;
}

function Panel({ title, children }: { title: string; children: ReactNode }) {
    return (
        <section className="panel">
            <h2>{title}</h2>
            <div className="panel-body">{children}</div>
        </section>
    );
}

function PathField({ label, value, onChange, placeholder }: { label: string; value: string; onChange: (v: string) => void; placeholder: string }) {
    return (
        <label className="opt opt-value path">
            <span className="opt-flag">{label}</span>
            <input type="text" value={value} placeholder={placeholder} onChange={(e) => onChange(e.target.value)} />
        </label>
    );
}

function RadioGroup({ name, options, value, noneLabel, onChange, renderSub }: {
    name: string; options: PluginDescriptor[]; value: string; noneLabel: string; onChange: (v: string) => void;
    /** Rendered inline right after the SELECTED option (its parameters), so they don't dangle at the bottom. */
    renderSub?: (d: PluginDescriptor) => ReactNode;
}) {
    return (
        <div className="radio-group">
            <label className="radio" title={noneLabel}>
                <input type="radio" name={name} checked={value === ''} onChange={() => onChange('')} />
                <span>{noneLabel}</span>
            </label>
            {options.map((d) => (
                <div className="radio-item" key={d.name}>
                    <label className="radio" title={d.description}>
                        <input type="radio" name={name} checked={value === d.name} onChange={() => onChange(d.name)} />
                        <span>{d.displayName}</span>
                    </label>
                    {value === d.name && renderSub?.(d)}
                </div>
            ))}
        </div>
    );
}

/**
 * The bespoke Trees panel (does NOT reuse the shared `RadioGroup` — its structure is one-of-a-kind):
 *   - a top-level tree-prior radio ("Free branch lengths" + the 11 dated priors, sub-grouped);
 *   - under "Free branch lengths", a nested uniform | exponential branch-length sub-radio;
 *   - a molecular-clock radio (UCLN | Strict) shown ONLY when a dated prior is selected.
 * All state flows through the same generic `selectPlugin`/`clearGroup`/`setOpt` helpers as every
 * other panel — the panel just wires the tree-specific state transitions (below).
 */
function TreesPanel({
    treePriors, selectedTreePrior, selectedClock, expBLActive, blPriorRate,
    selectPlugin, clearGroup, setOpt, renderSub, descByName,
}: {
    treePriors: PluginDescriptor[];
    selectedTreePrior: string;
    selectedClock: string;
    expBLActive: boolean;
    blPriorRate: string | boolean | undefined;
    selectPlugin: (name: string, on: boolean) => void;
    clearGroup: (group: string) => void;
    setOpt: (k: string, v: string | boolean | undefined) => void;
    renderSub: (d: PluginDescriptor) => ReactNode;
    descByName: Map<string, PluginDescriptor>;
}) {
    // Bucket the dated tree priors by the hardcoded UI grouping, preserving each descriptor's
    // priority order (treePriors is already priority-sorted). Any tree prior not listed falls into a
    // trailing "Other" bucket — future-proofing against a newly-registered prior.
    const buckets = TREE_PRIOR_SUBGROUPS.map((sg) => ({
        title: sg.title,
        items: treePriors.filter((d) => sg.names.includes(d.name)),
    }));
    const listed = new Set(TREE_PRIOR_SUBGROUPS.flatMap((sg) => sg.names));
    const other = treePriors.filter((d) => !listed.has(d.name));
    if (other.length) buckets.push({ title: 'Other', items: other });

    const onFree = selectedTreePrior === '';
    // Effective-UCLN: UCLN is the default clock, so it is selected whenever no clock (or ucln-clock) is
    // chosen; Strict is the explicit `--strict-clock` alternative (wired + DB-validated).
    const uclnEffective = selectedClock === '' || selectedClock === 'ucln-clock';
    const uclnDescriptor = descByName.get('ucln-clock');
    const blPriorSpec = SPEC_BY_KEY.get('blPriorRate');

    // Selecting a dated tree prior: (a) drop the Mode-1 exponential branch-length regulariser + clear
    // its rate — meaningless with a dated tree, and it would otherwise leak blPriorRate + timeTree
    // into the manifest together (exponential-branch-length has NO exclusiveGroup, so selectPlugin's
    // group-clear does not remove it — we must clear it explicitly).
    const selectDated = (name: string) => {
        selectPlugin(name, true);
        selectPlugin('exponential-branch-length', false);
        setOpt('blPriorRate', undefined);
    };
    // Selecting "Free branch lengths": (b) clear any molecular-clock choice — the clock is Mode-2
    // only, so it must not survive a return to free branch lengths.
    const selectFree = () => {
        clearGroup('tree-prior');
        clearGroup('clock');
    };
    // Free-branch sub-radio. uniform ⇔ no exp-bl plugin; exponential ⇔ the plugin active with its
    // rate SEEDED in the UI. blPriorRate is the plugin's flagKey, so a default in options-spec would
    // auto-activate the exponential prior on EVERY run — seed it here (optValues) only.
    const selectUniformBL = () => {
        selectPlugin('exponential-branch-length', false);
        setOpt('blPriorRate', undefined);
    };
    const selectExponentialBL = () => {
        selectPlugin('exponential-branch-length', true);
        if (blPriorRate === undefined || blPriorRate === '') setOpt('blPriorRate', '10');
    };

    return (
        <Panel title="Trees">
            <div className="radio-group">
                <div className="radio-item">
                    <label className="radio" title="No dated tree: branch lengths are free parameters.">
                        <input type="radio" name="tree-prior" checked={onFree} onChange={selectFree} />
                        <span>Free branch lengths (no dated tree)</span>
                    </label>
                    {onFree && (
                        <div className="sub-options">
                            <div className="radio-subheader">Branch-length prior</div>
                            <label className="radio" title="No branch-length prior (flat).">
                                <input type="radio" name="bl-prior" checked={!expBLActive} onChange={selectUniformBL} />
                                <span>Uniform</span>
                            </label>
                            <label className="radio" title="An i.i.d. Exp(rate) prior on each branch length (a weak regulariser).">
                                <input type="radio" name="bl-prior" checked={expBLActive} onChange={selectExponentialBL} />
                                <span>Exponential</span>
                            </label>
                            {expBLActive && blPriorSpec && (
                                <OptionField spec={blPriorSpec} value={blPriorRate} onChange={setOpt} />
                            )}
                        </div>
                    )}
                </div>

                {buckets.map((b) => b.items.length > 0 && (
                    <div className="radio-bucket" key={b.title}>
                        <div className="radio-subheader">{b.title}</div>
                        {b.items.map((d) => (
                            <div className="radio-item" key={d.name}>
                                <label className="radio" title={d.description}>
                                    <input type="radio" name="tree-prior" checked={selectedTreePrior === d.name} onChange={() => selectDated(d.name)} />
                                    <span>{d.displayName}</span>
                                </label>
                                {selectedTreePrior === d.name && renderSub(d)}
                            </div>
                        ))}
                    </div>
                ))}
            </div>

            {!onFree && (
                <div className="tree-clock">
                    <div className="radio-subheader">Molecular clock</div>
                    <div className="radio-group">
                        <div className="radio-item">
                            <label className="radio" title="Uncorrelated-lognormal relaxed clock: per-branch rates i.i.d. lognormal.">
                                <input type="radio" name="clock" checked={uclnEffective} onChange={() => selectPlugin('ucln-clock', true)} />
                                <span>UCLN relaxed clock</span>
                            </label>
                            {uclnEffective && uclnDescriptor && renderSub(uclnDescriptor)}
                        </div>
                        <div className="radio-item">
                            <label className="radio" title="A single substitution rate shared across all branches (strict molecular clock). The absolute rate is identified only via the tree/clock priors or tip dates — not from sequence data alone. Fixed topology in this mode.">
                                <input type="radio" name="clock" checked={selectedClock === 'strict-clock'} onChange={() => selectPlugin('strict-clock', true)} />
                                <span>Strict clock</span>
                            </label>
                        </div>
                    </div>
                </div>
            )}
        </Panel>
    );
}

/** The option controls to render for a selected plugin: its VALUE flagKey first (e.g.
 *  `--branch-site-omega <taxa>` carries the plugin's required input, so it MUST be offered — without
 *  it the manifest can't be built), then its bound `optionKeys` (deduped). */
function pluginOptionSpecs(d: PluginDescriptor): OptionSpec[] {
    const keys: string[] = [];
    const flagSpec = SPEC_BY_KEY.get(d.flagKey);
    if (flagSpec && flagSpec.kind !== 'boolean') keys.push(d.flagKey);
    // `--weight-*` keys are the SAMPLING toggles — they live in the Parameters panel, not here (the
    // config sub-options are the structural settings: priors, grid sizes, data files).
    for (const k of d.optionKeys ?? []) if (!/^weight[A-Z]/.test(k) && !keys.includes(k)) keys.push(k);
    return keys.map((k) => SPEC_BY_KEY.get(k)).filter((s): s is OptionSpec => !!s);
}

/** Render the option sub-form for whichever radio option (if any) is currently active. */
function CheckboxPlugin({ descriptor, checked, onToggle, optValues, setOpt }: {
    descriptor: PluginDescriptor; checked: boolean; onToggle: (on: boolean) => void;
    optValues: OptValues; setOpt: (k: string, v: string | boolean | undefined) => void;
}) {
    const specs = pluginOptionSpecs(descriptor);
    return (
        <div className="checkbox-plugin">
            <label className="checkbox" title={descriptor.description}>
                <input type="checkbox" checked={checked} onChange={(e) => onToggle(e.target.checked)} />
                <span>{descriptor.displayName}</span>
            </label>
            {checked && specs.length > 0 && (
                <PluginOptions specs={specs} optValues={optValues} setOpt={setOpt} />
            )}
        </div>
    );
}

/** The bound sub-option controls for a plugin. */
function PluginOptions({ specs, optValues, setOpt }: {
    specs: OptionSpec[]; optValues: OptValues; setOpt: (k: string, v: string | boolean | undefined) => void;
}) {
    return (
        <div className="sub-options">
            {specs.map((s) => (
                <OptionField key={s.key} spec={s} value={optValues[s.key]} onChange={setOpt} label={OPTION_LABELS[s.key]} />
            ))}
        </div>
    );
}
