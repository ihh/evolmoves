/**
 * EvolPlans v1 — the BEAUti-faithful static config builder.
 *
 * Renders every panel from `registry.json` + the MCMC option specs (no per-plugin UI code), collects
 * the user's model choices, and emits a `manifest.json` that runs unchanged via `evolmoves rerun`
 * (the §4 UI→kernel contract).  All the model logic lives in the kernel's browser-safe
 * `manifest-builder` (imported directly — same language, no interop shim).
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { loadRegistry, RegistryFile, PluginDescriptor } from './registry';
import { loadLogo, pickRandom, LogoManifest, PhylopicEntry } from './logo';
import { OptionField } from './components/OptionField';
import {
    buildRunManifest,
    MCMC_OPTION_SPECS,
    BuilderConfig,
} from '../../ts/evolplans/manifest-builder';
import type { OptionSpec } from '../../ts/options-spec';

const SPEC_BY_KEY = new Map<string, OptionSpec>(MCMC_OPTION_SPECS.map((s) => [s.key, s]));

type OptValues = Record<string, string | boolean | undefined>;

/** The compositional categories, in the order they appear as panels. */
const COMPOSITIONAL_ORDER: { category: string; title: string }[] = [
    { category: 'site-rate', title: 'Site-rate variation' },
    { category: 'clock', title: 'Molecular clock' },
    { category: 'phylogeography', title: 'Phylogeography' },
    { category: 'indel', title: 'Indel rates' },
    { category: 'constraint', title: 'Constraints & calibrations' },
    { category: 'tree-prior', title: 'Branch-length prior' },
];

export function App() {
    const [registry, setRegistry] = useState<RegistryFile | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [logo, setLogo] = useState<LogoManifest | null>(null);
    // Three random critters picked ONCE per page load (not on every render).
    const [critters, setCritters] = useState<PhylopicEntry[]>([]);

    // Model selections.
    const [treePrior, setTreePrior] = useState('');       // plugin name, '' = Mode-1 (no tree prior)
    const [substFactor, setSubstFactor] = useState('');   // '' = base model (-m)
    const [indelFactor, setIndelFactor] = useState('');
    const [compositional, setCompositional] = useState<Record<string, boolean>>({});
    const [optValues, setOptValues] = useState<OptValues>({});

    // File paths (as they appear on the machine that will run `evolmoves rerun`).
    const [inputPath, setInputPath] = useState('');
    const [modelPath, setModelPath] = useState('');
    const [outputPath, setOutputPath] = useState('');

    useEffect(() => {
        loadRegistry().then(setRegistry).catch((e) => setError(String(e.message ?? e)));
        loadLogo().then((m) => {
            setLogo(m);
            if (m) setCritters(pickRandom(m.pool, 3));
        });
    }, []);

    const groups = useMemo(() => {
        if (!registry) return null;
        const p = registry.plugins;
        return {
            treePriors: p.filter((x) => x.exclusiveGroup === 'tree-prior'),
            substFactors: p.filter((x) => x.exclusiveGroup === 'substitution-factor'),
            indelFactors: p.filter((x) => x.exclusiveGroup === 'indel-factor'),
            compositional: p.filter((x) => x.compositional),
        };
    }, [registry]);

    const activePlugins = useMemo(() => {
        const names = [treePrior, substFactor, indelFactor].filter(Boolean);
        for (const [name, on] of Object.entries(compositional)) if (on) names.push(name);
        return names;
    }, [treePrior, substFactor, indelFactor, compositional]);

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
                modelPath: modelPath || 'MODEL.json',
                outputPath: outputPath || undefined,
                evolmovesVersion: registry.evolmovesVersion,
                gitSha: registry.gitSha,
                timestamp: '',   // omitted for byte-stable previews
            };
            return { manifest: buildRunManifest(cfg, registry.plugins), err: null as string | null };
        } catch (e) {
            return { manifest: null, err: String((e as Error).message ?? e) };
        }
    }, [registry, activePlugins, optValues, inputPath, modelPath, outputPath]);

    if (error) return <div className="app error-page">⚠ {error}</div>;
    if (!registry || !groups) return <div className="app loading">Loading registry…</div>;

    const activeDescriptors = registry.plugins.filter((x) => activePlugins.includes(x.name));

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

    return (
        <div className="app">
            <header>
                <div className="brand">
                    <h1>EvolPlans</h1>
                    {logo && critters.length > 0 && (
                        <div className="logo-row" aria-label="phylogenetic ingredients going into the cauldron">
                            {critters.map((c) => (
                                <img
                                    key={c.uuid}
                                    className="critter"
                                    src={`${import.meta.env.BASE_URL}${c.file}`}
                                    alt={c.taxon}
                                    title={`${c.taxon} — silhouette via PhyloPic (${c.contributor}), public domain`}
                                />
                            ))}
                            <img
                                className="cauldron"
                                src={`${import.meta.env.BASE_URL}${logo.cauldron.file}`}
                                alt={logo.cauldron.title}
                                title={`${logo.cauldron.title} — ${logo.cauldron.source}, ${logo.cauldron.license}`}
                            />
                        </div>
                    )}
                </div>
                <p className="sub">
                    Build an EvolMoves analysis, then run it with <code>evolmoves rerun manifest.json</code>.
                    <span className="meta"> registry v{registry.schemaVersion} · evolmoves {registry.evolmovesVersion}
                        {registry.gitSha ? ` · ${registry.gitSha.slice(0, 7)}` : ''} · {registry.plugins.length} plugins</span>
                </p>
            </header>

            <div className="columns">
                <div className="config">
                    <Panel title="Files">
                        <PathField label="Input alignment (Stockholm, with #=GF NH tree)" value={inputPath} onChange={setInputPath} placeholder="/path/to/alignment.stk" />
                        <PathField label="Model JSON" value={modelPath} onChange={setModelPath} placeholder="/path/to/model.json" />
                        <PathField label="Output (optional)" value={outputPath} onChange={setOutputPath} placeholder="/path/to/out.stk" />
                    </Panel>

                    <Panel title="Trees — genealogy prior">
                        <RadioGroup
                            name="tree-prior"
                            options={groups.treePriors}
                            value={treePrior}
                            noneLabel="(none — Mode-1 uniform tree prior)"
                            onChange={setTreePrior}
                        />
                        <SubOptions descriptors={groups.treePriors} activeName={treePrior} optValues={optValues} setOpt={setOpt} />
                    </Panel>

                    <Panel title="Substitution model">
                        <RadioGroup
                            name="subst-factor"
                            options={groups.substFactors}
                            value={substFactor}
                            noneLabel="(base model from -m / --model)"
                            onChange={setSubstFactor}
                        />
                        <SubOptions descriptors={groups.substFactors} activeName={substFactor} optValues={optValues} setOpt={setOpt} />
                    </Panel>

                    <Panel title="Indel model">
                        <RadioGroup
                            name="indel-factor"
                            options={groups.indelFactors}
                            value={indelFactor}
                            noneLabel="(base TKF92 indels)"
                            onChange={setIndelFactor}
                        />
                        <SubOptions descriptors={groups.indelFactors} activeName={indelFactor} optValues={optValues} setOpt={setOpt} />
                    </Panel>

                    {COMPOSITIONAL_ORDER.map(({ category, title }) => {
                        const items = groups.compositional.filter((x) => x.category === category);
                        if (items.length === 0) return null;
                        return (
                            <Panel title={title} key={category}>
                                {items.map((d) => (
                                    <CheckboxPlugin
                                        key={d.name}
                                        descriptor={d}
                                        checked={!!compositional[d.name]}
                                        onToggle={(on) => setCompositional((c) => ({ ...c, [d.name]: on }))}
                                        optValues={optValues}
                                        setOpt={setOpt}
                                    />
                                ))}
                            </Panel>
                        );
                    })}

                    <Panel title="MCMC">
                        {['iterations', 'seed', 'thinning', 'burnIn', 'maxSeconds'].map((k) => {
                            const s = SPEC_BY_KEY.get(k);
                            return s ? <OptionField key={k} spec={s} value={optValues[k]} onChange={setOpt} /> : null;
                        })}
                    </Panel>
                </div>

                <div className="output">
                    <Panel title="Selected model">
                        {activeDescriptors.length === 0 ? (
                            <p className="muted">Base TKF92 chain (no plugins selected).</p>
                        ) : (
                            <ul className="active-list">
                                {activeDescriptors.map((d) => (
                                    <li key={d.name}>
                                        <strong>{d.displayName}</strong>
                                        {d.outputs && d.outputs.length > 0 && (
                                            <span className="outputs"> → {d.outputs.join(', ')}</span>
                                        )}
                                    </li>
                                ))}
                            </ul>
                        )}
                    </Panel>

                    <Panel title="manifest.json">
                        {built?.err ? (
                            <div className="build-error">⚠ {built.err}</div>
                        ) : (
                            <>
                                <div className="actions">
                                    <button onClick={download} disabled={!inputPath || !modelPath}>Download manifest.json</button>
                                    <span className="run-hint">then <code>evolmoves rerun manifest.json</code></span>
                                </div>
                                {(!inputPath || !modelPath) && (
                                    <p className="muted small">Set the input alignment + model paths to enable download.</p>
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
                        Silhouettes from <a href={logo.sourceUrl} target="_blank" rel="noopener noreferrer">{logo.source}</a>,
                        created by {logo.creator} — public domain (CC0).
                    </span>
                    <span>
                        Cauldron: <a href={logo.cauldron.sourceUrl} target="_blank" rel="noopener noreferrer">“{logo.cauldron.title}”</a>,
                        {' '}{logo.cauldron.source}, <a href={logo.cauldron.licenseUrl} target="_blank" rel="noopener noreferrer">{logo.cauldron.license}</a>.
                    </span>
                </footer>
            )}
        </div>
    );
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

function RadioGroup({ name, options, value, noneLabel, onChange }: {
    name: string; options: PluginDescriptor[]; value: string; noneLabel: string; onChange: (v: string) => void;
}) {
    return (
        <div className="radio-group">
            <label className="radio" title={noneLabel}>
                <input type="radio" name={name} checked={value === ''} onChange={() => onChange('')} />
                <span>{noneLabel}</span>
            </label>
            {options.map((d) => (
                <label className="radio" key={d.name} title={d.description}>
                    <input type="radio" name={name} checked={value === d.name} onChange={() => onChange(d.name)} />
                    <span>{d.displayName}</span>
                </label>
            ))}
        </div>
    );
}

/** Render the option sub-form for whichever radio option (if any) is currently active. */
function SubOptions({ descriptors, activeName, optValues, setOpt }: {
    descriptors: PluginDescriptor[]; activeName: string; optValues: OptValues; setOpt: (k: string, v: string | boolean | undefined) => void;
}) {
    const d = descriptors.find((x) => x.name === activeName);
    if (!d || !d.optionKeys || d.optionKeys.length === 0) return null;
    return <PluginOptions descriptor={d} optValues={optValues} setOpt={setOpt} />;
}

function CheckboxPlugin({ descriptor, checked, onToggle, optValues, setOpt }: {
    descriptor: PluginDescriptor; checked: boolean; onToggle: (on: boolean) => void;
    optValues: OptValues; setOpt: (k: string, v: string | boolean | undefined) => void;
}) {
    return (
        <div className="checkbox-plugin">
            <label className="checkbox" title={descriptor.description}>
                <input type="checkbox" checked={checked} onChange={(e) => onToggle(e.target.checked)} />
                <span>{descriptor.displayName}</span>
            </label>
            {checked && descriptor.optionKeys && descriptor.optionKeys.length > 0 && (
                <PluginOptions descriptor={descriptor} optValues={optValues} setOpt={setOpt} />
            )}
        </div>
    );
}

/** The bound sub-options for a plugin (its `optionKeys` → OptionField controls). */
function PluginOptions({ descriptor, optValues, setOpt }: {
    descriptor: PluginDescriptor; optValues: OptValues; setOpt: (k: string, v: string | boolean | undefined) => void;
}) {
    const specs = (descriptor.optionKeys ?? []).map((k) => SPEC_BY_KEY.get(k)).filter((s): s is OptionSpec => !!s);
    if (specs.length === 0) return null;
    return (
        <div className="sub-options">
            {specs.map((s) => (
                <OptionField key={s.key} spec={s} value={optValues[s.key]} onChange={setOpt} />
            ))}
        </div>
    );
}
