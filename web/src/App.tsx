/**
 * EvolBrew v1 — the BEAUti-faithful static config builder.
 *
 * Renders every panel from `registry.json` + the MCMC option specs (no per-plugin UI code), collects
 * the user's model choices, and emits a `manifest.json` that runs unchanged via `evolmoves launch`
 * (the §4 UI→kernel contract).  All the model logic lives in the kernel's browser-safe
 * `manifest-builder` (imported directly — same language, no interop shim).
 *
 * App is a thin composition: the model state lives in `useModelSelection` (the single source of
 * truth); each panel under `panels/` receives the slices it needs and reports changes back through
 * that hook.  The pure labelling/grouping helpers live in `panels/model-helpers`.
 */
import { useCallback, useEffect, useMemo, useState, type CSSProperties } from 'react';
import { loadRegistry, RegistryFile } from './registry';
import { loadLogo, pickRandom, POT_FILE, LogoManifest, PhylopicEntry } from './logo';
import {
    buildRunManifest,
    BuilderConfig,
} from '../../ts/evolbrew/manifest-builder';
import { alphabetKind, autoPickProposalModel, proposalModelRegistry, type AlphabetKind } from '../../ts/proposal-models';
import { parseAlphabet } from '../../ts/sequence';
import { useModelSelection } from './useModelSelection';
import { useInputSources } from './useInputSources';
import { PROMOTE_TARGETS } from './panels/model-helpers';
import { InputsPanel } from './panels/InputsPanel';
import { TreesPanel } from './panels/TreesPanel';
import { SubstitutionPanel } from './panels/SubstitutionPanel';
import { IndelPanel } from './panels/IndelPanel';
import { CompositionalPanels } from './panels/CompositionalPanels';
import { SamplerPanel } from './panels/SamplerPanel';
import { MCMCPanel } from './panels/MCMCPanel';
import { SelectedModelPanel } from './panels/SelectedModelPanel';
import { ParametersPanel } from './panels/ParametersPanel';
import { ManifestPanel } from './panels/ManifestPanel';
import { DashboardPanel } from './panels/DashboardPanel';
import { ContributorKey } from './panels/ContributorKey';
import { LedgerPanel } from './panels/LedgerPanel';
import { AdminPanel } from './panels/AdminPanel';
import type { GpuPolicy } from '../../ts/gpu-policy';
import { ResultsPanel } from './panels/ResultsPanel';
import { ResultsView } from './panels/ResultsView';
import { AgentPanel } from './panels/AgentPanel';
import { useSampler } from './useSampler';
import { withInlineAnnotations } from './inline-annotations';
import { normalizeDateOption } from './manifest-options';
import { ledgerUrlForRun, contributeBackendOk, DEFAULT_LEDGER_API } from './ledger/config';

// Build-time ledger API base (`VITE_LEDGER_API`, defaulting to the live gateway).  Read here — the one
// place `import.meta.env` is legal — so `config.ts` stays pure + unit-testable.
const LEDGER_API_BASE = (import.meta.env.VITE_LEDGER_API ?? '').trim() || DEFAULT_LEDGER_API;

type AppView = 'build' | 'admin' | 'results' | 'agent';

export function App() {
    // Top-level view: the config builder ('build') vs the owner-authenticated chain admin surface ('admin').
    // Single-page — the header nav toggles which surface renders; the sampler/config state is untouched.
    const [view, setView] = useState<AppView>('build');
    const [registry, setRegistry] = useState<RegistryFile | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [logo, setLogo] = useState<LogoManifest | null>(null);
    // Three random critters picked ONCE per page load (not on every render).
    const [critters, setCritters] = useState<PhylopicEntry[]>([]);
    // Per-critter load spin (deg), fed to the generated animations as --spin: left anticlockwise 10–15°,
    // right clockwise 10–15°, centre a random ±10° (set in the load effect below).
    const [critterSpins, setCritterSpins] = useState<number[]>([]);

    // The ONE source of truth for the model being built (selected plugins + option values).
    const sel = useModelSelection(registry);

    // Alphabet + built-in model, used when no model file is given (emits --alphabet / --subst-model).
    // (The picker itself now lives at the top of the Substitution panel — the alphabet decides which
    // substitution models are offered, so it belongs there.)
    const [gpuPolicy, setGpuPolicy] = useState<GpuPolicy>('both');   // compute-backend A/B: 'both'=GPU, 'neither'=CPU/WASM
    // Opt-in "contribute this run to the crowdsourcing ledger" (off by default; only meaningful on the
    // reproducible CPU/WASM backend — a GPU run can't join the bit-exact audit chain).
    const [contribute, setContribute] = useState(false);
    const contributeEnabled = contributeBackendOk(gpuPolicy);      // toggle only usable on CPU/WASM
    const contributeActive = contribute && contributeEnabled;     // effective (GPU forces it off)
    const [alphabet, setAlphabet] = useState('auto');      // 'auto' (detect from data) | preset | 'custom'
    const [customAlphabet, setCustomAlphabet] = useState('');
    const [substModel, setSubstModel] = useState('');      // '' = auto-pick by alphabet
    const alphabetSpec = alphabet === 'custom' ? customAlphabet.trim() : alphabet;

    // Tip-dates path lives in the model-selection option store (the manifest builder reads it as an
    // option), so it is threaded into the input-sources hook rather than owned there; the dates CONTENT
    // (for upload / paste → download + path auto-fill) is owned by the hook.
    const datesPath = String(sel.optValues['dates'] ?? '');
    const setDatesPath = useCallback((v: string) => sel.setOpt('dates', v), [sel]);

    // ALL input/output state — paths (input alignment / model JSON / output), the browser-side alignment
    // parse (pasted/uploaded → History + prepared .stk), and the prepared model/dates file content.
    const sources = useInputSources({ alphabetSpec, datesPath, setDatesPath });
    const { inputPath, modelPath, outputPath } = sources;

    // In-browser MCMC sampler (Phase-2): owns a Web Worker that runs one single chain and streams
    // live trace/MSA back for the DashboardPanel.  Runs only against inline data (browser has no
    // filesystem), so it needs a prepared alignment AND no run-machine model-file path.
    const sampler = useSampler();

    const usingModelFile = modelPath.trim().length > 0;
    // A model JSON pasted / uploaded in the browser (no run-machine path) is embedded INLINE in the
    // manifest as `modelData`.  Like a model file, it fully specifies alphabet + matrices + indel rates,
    // so it stands in for both an --alphabet preset and a --subst-model choice.
    const usingModelData = !usingModelFile && sources.model.hasContent;
    const usingModel = usingModelFile || usingModelData;
    const autoDetect = !usingModel && alphabet === 'auto';
    // The proposal substitution-model chooser only applies when an explicit alphabet is set (not
    // auto-detect, not a model file/paste) — the alphabet's kind decides which models are offered.
    const showProposalModel = !usingModel && !autoDetect;
    // The kind of the chosen alphabet (presets ARE their kind names; a custom set is parsed), used to
    // offer only the substitution models that serve it.
    const alphaKind: AlphabetKind = useMemo(() => {
        if (usingModelFile) return 'other';
        if (sources.modelAlphabet) return alphabetKind(sources.modelAlphabet);
        if (alphabet !== 'custom') return alphabet as AlphabetKind;
        try { return alphabetKind(parseAlphabet(customAlphabet.trim())); } catch { return 'other'; }
    }, [alphabet, customAlphabet, usingModelFile, sources.modelAlphabet]);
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
                // Per-critter load spin (degrees the petal rotates as it settles; a +spin rotates
                // anticlockwise, −spin clockwise — see the rise-* keyframes).  Left: anticlockwise 10–15°;
                // right: clockwise 10–15°; centre: a random ±10°.
                setCritterSpins([
                    10 + Math.round(Math.random() * 5),      // 0 = left  → anticlockwise
                    Math.round(Math.random() * 20 - 10),     // 1 = centre → random
                    -(10 + Math.round(Math.random() * 5)),   // 2 = right → clockwise
                ]);
            }
        });
    }, []);

    const groups = useMemo(() => {
        if (!registry) return null;
        const byPriority = (a: { priority?: number }, b: { priority?: number }) => (b.priority ?? 0) - (a.priority ?? 0);
        // Hide the sampled sibling of a fixed/sampled pair — it's folded into the fixed model's
        // "sample its parameters" toggle, not a separate model choice.
        const p = [...registry.plugins].filter((x) => !x.variantOf).sort(byPriority);
        return {
            treePriors: p.filter((x) => x.exclusiveGroup === 'tree-prior'),
            // gtr + goldman-yang are the PROMOTE targets of the base model, reached only through the
            // "Sample the substitution model's parameters" control (not the factor radio) — one source of truth.
            substFactors: p.filter((x) => x.exclusiveGroup === 'substitution-factor' && !PROMOTE_TARGETS.includes(x.name)),
            indelFactors: p.filter((x) => x.exclusiveGroup === 'indel-factor'),
            compositional: p.filter((x) => x.compositional && x.category !== 'site-rate'),
            // +Γ / +I are compositional but belong WITH the substitution model — folded into SubstitutionPanel
            // as a sub-section, so they're excluded here and passed to SubstitutionPanel instead.
            siteRateFactors: p.filter((x) => x.compositional && x.category === 'site-rate'),
        };
    }, [registry]);

    // Build the manifest live (or capture the config error, e.g. a value-flag plugin missing its value).
    const built = useMemo(() => {
        if (!registry) return null;
        try {
            if (sources.modelError) throw new Error(sources.modelError);
            // Input alignment: a typed run-machine PATH wins; otherwise, if the alignment parsed in the
            // browser, embed the prepared Stockholm INLINE (`inputData`) so the manifest is self-contained;
            // with neither, a placeholder path keeps the preview shaped (the download stays disabled).
            const typedInput = inputPath.trim().length > 0;
            const inlineInput = !typedInput && sources.preparedStk != null;
            // Tip dates: a typed dates PATH (an option) wins; otherwise embed pasted dates content inline
            // under the `sampling.date` leaf-annotation feature (launch routes it through --leaf-annotations).
            const inlineDates = datesPath.trim() === '' && sources.dates.hasContent;
            if (inlineDates && sources.parsedHistory && inlineInput) {
                withInlineAnnotations(sources.parsedHistory, [{ feature: 'sampling.date', content: sources.dates.content }]);
            }
            if (usingModelData) {
                for (const descriptor of registry.plugins.filter((p) => sel.activePlugins.includes(p.name))) {
                    if (descriptor.alphabetKinds && !descriptor.alphabetKinds.includes(alphaKind)) {
                        throw new Error(`${descriptor.displayName} cannot run with the model JSON's ${alphaKind} alphabet.`);
                    }
                }
            }
            const cfg: BuilderConfig = {
                activePlugins: sel.activePlugins,
                optionValues: normalizeDateOption(sel.optValues),
                inputPath: typedInput ? inputPath : (inlineInput ? '' : 'INPUT.stk'),
                inputData: inlineInput ? (sources.preparedStk ?? undefined) : undefined,
                modelPath: usingModelFile ? modelPath : undefined,
                modelData: usingModelData ? sources.model.content : undefined,
                alphabet: usingModel || autoDetect ? undefined : (alphabetSpec || undefined),
                substModel: !usingModelData && showProposalModel && substModel ? substModel : undefined,
                outputPath: outputPath || undefined,
                leafAnnotationData: inlineDates ? [{ feature: 'sampling.date', content: sources.dates.content }] : undefined,
                evolmovesVersion: registry.evolmovesVersion,
                gitSha: registry.gitSha,
                timestamp: '',   // omitted for byte-stable previews
            };
            return { manifest: buildRunManifest(cfg, registry.plugins), err: null as string | null };
        } catch (e) {
            return { manifest: null, err: String((e as Error).message ?? e) };
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [registry, sel.activePlugins, sel.optValues, inputPath, sources.preparedStk, modelPath, usingModelData,
        sources.model.content, datesPath, sources.dates.content, outputPath, usingModelFile, usingModel, autoDetect,
        showProposalModel, alphabetSpec, substModel, sources.modelError, sources.parsedHistory, alphaKind]);

    if (error) return <div className="app error-page">⚠ {error}</div>;
    if (!registry || !groups) return <div className="app loading">Loading registry…</div>;

    const activeDescriptors = registry.plugins
        .filter((x) => sel.activePlugins.includes(x.name))
        .sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0));
    // The base (default) models still apply unless a plugin claims their factor.
    const substClaimed = activeDescriptors.some((d) => (d as { ownsSubstitution?: boolean }).ownsSubstitution);
    const indelClaimed = activeDescriptors.some((d) => (d as { ownsIndel?: boolean }).ownsIndel);
    // The alignment PROPOSAL is always base TKF92.  It COINCIDES with the target unless the indel
    // target is overridden (MixFrag / MixDom / summed-out) — then the proposal stays TKF92 and MH
    // corrects acceptance to the true target.
    const indelOverrideName = activeDescriptors.find((d) => (d as { ownsIndel?: boolean }).ownsIndel)?.displayName;
    // The active substitution FACTOR (empty = base point model).  Any factor overrides the point model
    // with something a single fixed Q can't represent (a DP/mixture/site-or-branch model), so it CANNOT
    // serve as its own alignment proposal — then a separate proposal-ready model is needed, and the
    // "Substitution model (proposals)" dropdown surfaces in the Sampler.  With no factor, the base point
    // model (chosen in the Substitution panel) IS the proposal, so that dropdown stays hidden.
    const activeSubstFactor = sel.selectedInGroup('substitution-factor');
    const needsSeparateProposal = showProposalModel && activeSubstFactor !== '';
    // (M10) A shared top-level input is required iff SOME active plugin declares it in `requiresInput`
    // (e.g. serial/dated tree priors need 'dates') — read the field generically, no tree-prior name list.
    const datesRequired = activeDescriptors.some((d) => (d.requiresInput ?? []).includes('dates'));

    // Run-in-browser is possible only with INLINE data (no run-machine paths the browser can't read):
    // a prepared alignment, a valid built manifest, and no model FILE path (an inline model paste is OK).
    const inputInline = inputPath.trim() === '' && sources.preparedStk != null;
    const canRun = inputInline && built?.manifest != null && !usingModelFile && datesPath.trim() === '';
    const runTitle = canRun
        ? 'Run this analysis in your browser'
        : built?.err ? built.err
        : sources.alignment.result?.error ? sources.alignment.result.error
        : datesPath.trim() !== '' ? 'A tip dates file path can only be read by the CLI — paste or upload the dates to run in-browser'
        : usingModelFile
            ? 'A model FILE path can only be read by the CLI — paste the model JSON to run in-browser'
            : 'Enter an alignment in the app (paste/upload) to run in-browser';

    return (
        <div className="app">
            <header className="site-header">
                <div className="titles">
                <h1>EvolBrew</h1>
                <p className="sub">
                    Mix up a phylogenetic analysis, then run it with <code>evolmoves launch manifest.json</code>.
                    <span className="meta"> registry v{registry.schemaVersion} · evolmoves {registry.evolmovesVersion}
                        {registry.gitSha ? ` · ${registry.gitSha.slice(0, 7)}` : ''} · {registry.plugins.length} plugins</span>
                </p>
                <nav className="app-nav" aria-label="views">
                    <button type="button" className={`app-nav-tab${view === 'build' ? ' active' : ''}`} onClick={() => setView('build')}>Build</button>
                    <button type="button" className={`app-nav-tab${view === 'results' ? ' active' : ''}`} onClick={() => setView('results')} title="Analyse the finished run: consensus alignment + tree with confidence, MCMC diagnostics, trace export">
                        Results{sampler.results ? ' •' : ''}
                    </button>
                    <button type="button" className={`app-nav-tab${view === 'admin' ? ' active' : ''}`} onClick={() => setView('admin')} title="Manage crowdsourced chains you own (close/reopen, allow/ban lists, finished threshold)">Admin</button>
                    <button type="button" className={`app-nav-tab${view === 'agent' ? ' active' : ''}`} onClick={() => setView('agent')} title="Chat with the in-browser assistant: it composes, validates, launches, and monitors an analysis for you (bring your own LLM API key)">Assistant</button>
                </nav>
                </div>

                {logo && critters.length > 0 && (
                    <div className="logo" aria-label="organisms falling into the potion">
                        <div className="critters">
                            {critters.map((c, i) => (
                                // Track div carries the horizontal drift (its own transform); the img inside
                                // carries the vertical parabola + spin.  See logo-keyframes.generated.css.
                                <div key={c.uuid} className={`critter-track critter-track-${i}`}>
                                    <img
                                        className={`critter critter-${i}`}
                                        style={{ '--spin': `${critterSpins[i] ?? 0}deg` } as CSSProperties}
                                        src={`${import.meta.env.BASE_URL}${c.file}`}
                                        width={c.w}
                                        height={c.h}
                                        alt={c.taxon}
                                        title={`${c.taxon} — silhouette via PhyloPic (${c.contributor}), public domain`}
                                    />
                                </div>
                            ))}
                        </div>
                        <img className="pot" src={`${import.meta.env.BASE_URL}${POT_FILE}`} alt="potion" />
                    </div>
                )}
            </header>

            {view === 'admin' && <AdminPanel apiBase={LEDGER_API_BASE} />}

            {view === 'agent' && (
                <div className="agent-view">
                    <AgentPanel />
                </div>
            )}

            {view === 'results' && (
                <div className="results-view">
                    <ResultsView sampler={sampler} inputStockholm={sources.alignment.primary} />
                </div>
            )}

            {view === 'build' && <>
            {/* Primary action + live results, up top where they belong — the dashboard appears above the
                (frozen) config the moment a run starts. */}
            <div className="run-section">
                {sampler.status === 'running' ? (
                    <button className="run-cta running" onClick={sampler.stop} title="Stop the run and keep the trace collected so far">■ Stop</button>
                ) : sampler.status === 'done' ? (
                    // A run has finished/stopped — the chain is a resumable epoch chain.  Primary CTA
                    // continues the SAME chain (bit-exactly) by another epoch of N; the muted secondary
                    // RESETS back to the editable config (does not re-run).
                    <div className="run-cta-group">
                        {/* "Run more" resumes to the NEXT epoch boundary: it runs (N − epochIter) iterations,
                            which after a mid-epoch STOP is LESS than a full N (epoch.ts:runEpoch). Label the
                            actual count so a stop-then-resume doesn't claim a full N when only the tail remains. */}
                        {sampler.canContinue && (() => {
                            const more = Math.max(1, sampler.epochSize - (sampler.summary?.epochIter ?? 0));
                            return (
                                <button
                                    className="run-cta"
                                    title="Continue the retained checkpoint to the next epoch boundary — the trace compounds (bit-exact resume)."
                                    onClick={sampler.runMore}
                                >
                                    ▶ Run {more.toLocaleString()} more
                                </button>
                            );
                        })()}
                        {!sampler.canContinue && <p className="run-hint">The worker was stopped without a resumable checkpoint. Reset to start a new run; current results remain available.</p>}
                        <button
                            className="run-cta muted"
                            title="Clear this run and return to the configuration (unfreezes the inputs so you can reconfigure). Does not re-run."
                            onClick={sampler.reset}
                        >
                            ↺ Reset
                        </button>
                    </div>
                ) : (
                    <button
                        className="run-cta"
                        disabled={!canRun}
                        title={runTitle}
                        aria-describedby={!canRun ? 'run-readiness' : undefined}
                        onClick={() => built?.manifest && sampler.start(built.manifest, gpuPolicy, ledgerUrlForRun(contribute, gpuPolicy, LEDGER_API_BASE))}
                    >
                        ▶ Run in browser
                    </button>
                )}
                {(sampler.status === 'idle' || sampler.status === 'error') && !canRun && <p id="run-readiness" className="run-hint">{runTitle}</p>}
                {/* Contribute opt-in — only offered before a run starts; gated on the reproducible backend. */}
                {sampler.status === 'idle' && (
                    <label
                        className={`contribute-toggle small${contributeEnabled ? '' : ' disabled'}`}
                        title={contributeEnabled
                            ? 'Share this run with the crowdsourcing ledger: sign + post each completed epoch as a verifiable block under your contributor id. Off by default; posting never changes your sampling.'
                            : 'Contributing needs the reproducible CPU/WASM backend (bit-exact). Switch the compute backend to CPU/WASM in the model panel to enable it.'}
                    >
                        <input type="checkbox" checked={contributeActive} disabled={!contributeEnabled} onChange={(e) => setContribute(e.target.checked)} />
                        <span>Contribute this run to the ledger{contributeEnabled ? '' : ' (CPU/WASM only)'}</span>
                    </label>
                )}
                {sampler.ledger && <LedgerPanel ledger={sampler.ledger} />}
                {sampler.status === 'done' && sampler.results && <ResultsPanel results={sampler.results} />}
                {sampler.status !== 'idle' && <DashboardPanel s={sampler} />}
            </div>

            {/* Config is frozen while a run is live AND after it finishes/stops (the frozen config is the
                one that produced the shown results); "Reset" returns to 'idle', unfreezing it. */}
            <fieldset disabled={sampler.status === 'running' || sampler.status === 'done'}
                {...{ inert: sampler.status === 'running' || sampler.status === 'done' ? '' : undefined }}
                aria-label="Analysis configuration"
                className={`columns${sampler.status === 'running' || sampler.status === 'done' ? ' running-frozen' : ''}`}>
                <div className="config">
                    <InputsPanel
                        sources={sources}
                        datesPath={datesPath} setDatesPath={setDatesPath}
                        datesRequired={datesRequired}
                        setAlphabet={setAlphabet}
                    />

                    <SubstitutionPanel
                        substFactors={groups.substFactors} siteRateFactors={groups.siteRateFactors} sel={sel}
                        usingModel={usingModel} autoDetect={autoDetect}
                        substModel={substModel} setSubstModel={setSubstModel} substModelOptions={substModelOptions}
                        modelPath={modelPath} alphaKind={alphaKind}
                        alphabet={alphabet} setAlphabet={setAlphabet}
                        customAlphabet={customAlphabet} setCustomAlphabet={setCustomAlphabet}
                    />

                    <IndelPanel indelFactors={groups.indelFactors} sel={sel} />

                    <TreesPanel treePriors={groups.treePriors} sel={sel} />

                    <CompositionalPanels compositional={groups.compositional} sel={sel} />
                </div>

                <div className="output">
                    <SelectedModelPanel
                        registry={registry}
                        substClaimed={substClaimed}
                        indelClaimed={indelClaimed}
                        activeDescriptors={activeDescriptors}
                        sel={sel}
                        usingModel={usingModel} autoDetect={autoDetect}
                        substModel={substModel} modelPath={modelPath} alphaKind={alphaKind}
                        gpuPolicy={gpuPolicy} setGpuPolicy={setGpuPolicy}
                    />

                    <ParametersPanel
                        activeDescriptors={activeDescriptors}
                        sel={sel}
                        usingModel={usingModel}
                        autoDetect={autoDetect}
                        substModel={substModel}
                    />

                    <SamplerPanel
                        autoDetect={autoDetect}
                        showProposalModel={needsSeparateProposal}
                        substModel={substModel} setSubstModel={setSubstModel}
                        substModelOptions={substModelOptions}
                        alphabetSpec={alphabetSpec}
                        indelClaimed={indelClaimed}
                        indelOverrideName={indelOverrideName}
                        activeDescriptors={activeDescriptors}
                        sel={sel}
                        gpuActive={gpuPolicy === 'both'}
                    />

                    <MCMCPanel sel={sel} />

                    <ManifestPanel
                        built={built}
                        inputReady={inputPath.trim() !== '' || sources.preparedStk != null}
                        plugins={registry.plugins}
                    />
                </div>
            </fieldset>
            </>}

            {logo && (
                <footer className="credits">
                    <span>
                        Organism silhouettes from <a href={logo.sourceUrl} target="_blank" rel="noopener noreferrer">{logo.source}</a>,
                        created by {logo.creator} — public domain (CC0).
                    </span>
                    <ContributorKey />
                    <span className="small muted" title="Build fingerprint — confirms which deploy you're seeing (Pages' edge cache can lag).">build {__BUILD_SHA__}</span>
                </footer>
            )}
        </div>
    );
}
