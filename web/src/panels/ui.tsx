/**
 * Shared, reusable UI primitives for the EvolBrew panels: the section frame (`Panel`), a path input
 * (`PathField`), a tiny safe Markdown renderer, the generic single-select `RadioGroup`, and the
 * per-plugin option sub-form (`PluginOptions` / `CheckboxPlugin`).  None hold selection state — they
 * render whatever they are given and report changes back through callbacks.
 */
import type { ReactNode } from 'react';
import type { OptionSpec } from '../../../ts/options-spec';
import type { PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';
import { OptionField } from '../components/OptionField';
import { Collapse } from '../components/Collapse';
import { humanizeOptionLabel, pluginOptionSpecs, requiredOptionKeysOf, type OptValues, type SetOpt } from './model-helpers';

export function Panel({ title, children }: { title: string; children: ReactNode }) {
    return (
        <section className="panel">
            <h2>{title}</h2>
            <div className="panel-body">{children}</div>
        </section>
    );
}

export function PathField({ label, value, onChange, placeholder, error, hint }: {
    label: string; value: string; onChange: (v: string) => void; placeholder: string;
    /** Mark required-and-empty — error-styled like M8 option inputs. */ error?: boolean;
    /** Optional one-line guidance under the field. */ hint?: ReactNode;
}) {
    return (
        <label className={`opt opt-value path${error ? ' opt-error' : ''}`}>
            <span className="opt-flag">{label}</span>
            <input type="text" value={value} placeholder={placeholder} onChange={(e) => onChange(e.target.value)} />
            {hint && <span className="small muted path-hint">{hint}</span>}
        </label>
    );
}

/** Minimal, safe inline Markdown → React: `[text](url)` links (new-tab), `**strong**`, `*em*`.
 *  Content is authored in the registry (trusted), so no HTML injection — we build React nodes. */
export function Markdown({ text }: { text: string }): ReactNode {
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

/** The bound sub-option controls for a plugin.  (M8) `requiredKeys` are error-styled when empty.
 *  `flagPrefix` (the owning plugin's cliFlag) lets each input show a humanized label (see humanizeOptionLabel)
 *  instead of the raw `--plugin-suboption` flag. */
export function PluginOptions({ specs, optValues, setOpt, requiredKeys, flagPrefix }: {
    specs: OptionSpec[]; optValues: OptValues; setOpt: SetOpt; requiredKeys?: Set<string>; flagPrefix?: string;
}) {
    const isEmpty = (k: string) => optValues[k] === undefined || optValues[k] === '';
    return (
        <div className="sub-options">
            {specs.map((s) => (
                <OptionField
                    key={s.key} spec={s} value={optValues[s.key]} onChange={setOpt} label={humanizeOptionLabel(s, flagPrefix)}
                    error={!!requiredKeys?.has(s.key) && isEmpty(s.key)}
                />
            ))}
        </div>
    );
}

/** A selected plugin's parameter controls, rendered inline right after its radio.  Returns null when
 *  the plugin has no config sub-options (so a `Collapse` wraps an empty block harmlessly). */
export function pluginSub(d: PluginDescriptor, optValues: OptValues, setOpt: SetOpt): ReactNode {
    const specs = pluginOptionSpecs(d);
    return specs.length ? <PluginOptions specs={specs} optValues={optValues} setOpt={setOpt} requiredKeys={requiredOptionKeysOf(d)} flagPrefix={d.cliFlag} /> : null;
}

/** (M3) The cross-group wayfinding / active-state notes for a panel: for each plugin declaring a
 *  `groupNotes` entry whose `group` matches, render `whenActive` when that plugin is selected, else its
 *  `always` standing hint.  Data-driven — this REPLACES the old ad-hoc "selected elsewhere" logic (a
 *  MASCO tree-prior surfaces its Phylogeography note; MixDom surfaces an Indel-panel note). */
export function GroupNotes({ group, sel }: { group: string; sel: ModelSelection }) {
    const notes: { name: string; text: string }[] = [];
    for (const d of sel.descByName.values()) {
        const gn = d.groupNotes?.find((n) => n.group === group);
        if (!gn) continue;
        const text = sel.selected.has(d.name) ? (gn.whenActive ?? gn.always) : gn.always;
        if (text) notes.push({ name: d.name, text });
    }
    if (notes.length === 0) return null;
    return <>{notes.map((n) => <p className="muted small" key={n.name}><Markdown text={n.text} /></p>)}</>;
}

export function RadioGroup({ name, options, value, noneLabel, onChange, renderSub, ownedBy }: {
    name: string; options: PluginDescriptor[]; value: string; noneLabel: string; onChange: (v: string) => void;
    /** Rendered inline right after each option (its parameters).  Always MOUNTED and wrapped in a
     *  `Collapse` so switching siblings contracts the old sub-params smoothly instead of jumping. */
    renderSub?: (d: PluginDescriptor) => ReactNode;
    /** (M13) When this group's factor is owned by a plugin chosen in ANOTHER panel (e.g. MixDom owns the
     *  indel factor from Substitution), its display name — the radios are replaced by ONE read-only row so
     *  the panel doesn't read as broken (all-unchecked). */
    ownedBy?: string;
}) {
    if (ownedBy) {
        return (
            <div className="radio-group">
                <label className="radio radio-owned" title={`Provided by ${ownedBy}, chosen under Substitution`}>
                    <input type="radio" checked readOnly disabled />
                    <span>Provided by <strong>{ownedBy}</strong> (chosen under Substitution)</span>
                </label>
            </div>
        );
    }
    // (M11) Experimental options (developer / reference seams) live under ONE collapsed "Advanced"
    // disclosure with a standing caution — driven by the declarative `experimental` flag, no per-plugin case.
    const renderItem = (d: PluginDescriptor) => (
        <div className="radio-item" key={d.name}>
            <label className="radio" title={d.description}>
                <input type="radio" name={name} checked={value === d.name} onChange={() => onChange(d.name)} />
                <span>{d.displayName}</span>
            </label>
            {renderSub && <Collapse open={value === d.name}>{renderSub(d)}</Collapse>}
        </div>
    );
    const normal = options.filter((d) => !d.experimental);
    const experimental = options.filter((d) => d.experimental);
    return (
        <div className="radio-group">
            <label className="radio" title={noneLabel}>
                <input type="radio" name={name} checked={value === ''} onChange={() => onChange('')} />
                <span>{noneLabel}</span>
            </label>
            {normal.map(renderItem)}
            {experimental.length > 0 && (
                <details className="radio-advanced" open={experimental.some((d) => value === d.name)}>
                    <summary>Advanced / experimental</summary>
                    <p className="small muted">Developer / reference schemes — not general-purpose analyses.</p>
                    {experimental.map(renderItem)}
                </details>
            )}
        </div>
    );
}

/** Render the option sub-form for a compositional checkbox plugin.  The sub-options are always MOUNTED
 *  and wrapped in a `Collapse` (like the radio sub-options) so toggling the checkbox reveals/hides them
 *  with the SAME smooth animation as every other panel, instead of the list jumping. */
export function CheckboxPlugin({ descriptor, checked, onToggle, optValues, setOpt }: {
    descriptor: PluginDescriptor; checked: boolean; onToggle: (on: boolean) => void;
    optValues: OptValues; setOpt: SetOpt;
}) {
    const specs = pluginOptionSpecs(descriptor);
    return (
        <div className="checkbox-plugin">
            <label className="checkbox" title={descriptor.description}>
                <input type="checkbox" checked={checked} onChange={(e) => onToggle(e.target.checked)} />
                <span>{descriptor.displayName}</span>
            </label>
            {specs.length > 0 && (
                <Collapse open={checked}>
                    <PluginOptions specs={specs} optValues={optValues} setOpt={setOpt} requiredKeys={requiredOptionKeysOf(descriptor)} flagPrefix={descriptor.cliFlag} />
                </Collapse>
            )}
        </div>
    );
}
