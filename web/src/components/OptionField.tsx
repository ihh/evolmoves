/**
 * OptionField — renders ONE control for an `OptionSpec`, driven purely by its `kind`/`choices`.
 * The value flows back up as the raw string/boolean the CLI would receive, so the manifest-builder's
 * `parseOptions` coerces it exactly as the CLI does.
 */
import type { OptionSpec } from '../../../ts/options-spec';

interface Props {
    spec: OptionSpec;
    value: string | boolean | undefined;
    onChange: (key: string, value: string | boolean | undefined) => void;
    /** A human-readable label override; when absent, the label is derived from the raw CLI flag. */
    label?: string;
    /** (M8) Mark this input as required-and-empty — error-styled (same colour as the manifest error). */
    error?: boolean;
}

export function OptionField({ spec, value, onChange, label: labelOverride, error }: Props) {
    const id = `opt-${spec.key}`;
    const label = labelOverride ?? spec.cliFlag.replace(/,?\s*<.*?>|,?\s*\[.*?\]/g, '').trim();
    const errCls = error ? ' opt-error' : '';

    if (spec.kind === 'boolean') {
        return (
            <label className={'opt opt-bool' + errCls} htmlFor={id} title={spec.help}>
                <input
                    id={id}
                    type="checkbox"
                    checked={value === true}
                    onChange={(e) => onChange(spec.key, e.target.checked)}
                />
                <span className="opt-flag">{label}</span>
            </label>
        );
    }

    const strValue = value === undefined || value === true || value === false ? '' : String(value);
    const control =
        spec.kind === 'enum' ? (
            <select id={id} value={strValue} onChange={(e) => onChange(spec.key, e.target.value || undefined)}>
                <option value="">{spec.default ?? '(default)'}</option>
                {(spec.choices ?? []).map((c) => (
                    <option key={c} value={c}>{c}</option>
                ))}
            </select>
        ) : (
            <input
                id={id}
                type={spec.kind === 'int' || spec.kind === 'number' ? 'text' : 'text'}
                inputMode={spec.kind === 'int' || spec.kind === 'number' ? 'decimal' : 'text'}
                placeholder={spec.default ?? ''}
                value={strValue}
                onChange={(e) => onChange(spec.key, e.target.value === '' ? undefined : e.target.value)}
            />
        );

    return (
        <label className={'opt opt-value' + errCls} htmlFor={id} title={spec.help}>
            <span className="opt-flag">{label}</span>
            {control}
            {spec.default !== undefined && <span className="opt-default">default {spec.default}</span>}
        </label>
    );
}
