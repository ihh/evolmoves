/**
 * MCMCPanel — the chain-run controls (iterations, seed, thinning, burn-in, wall-clock cap), rendered
 * from their MCMC option specs with human labels (the raw `-n, --iterations` flags are jargon).
 */
import { OptionField } from '../components/OptionField';
import { Panel } from './ui';
import { SPEC_BY_KEY } from './model-helpers';
import type { ModelSelection } from '../useModelSelection';

// Presentation labels for the five chain controls — the OptionField `label` override (the spec's own
// derived label would be the raw combined short+long flag).
const MCMC_FIELDS: { key: string; label: string }[] = [
    { key: 'iterations', label: 'Chain length (iterations)' },
    { key: 'seed', label: 'Random seed' },
    { key: 'thinning', label: 'Thinning (record every N)' },
    { key: 'burnIn', label: 'Burn-in (iterations discarded)' },
    { key: 'maxSeconds', label: 'Max wall-clock (seconds)' },
];

export function MCMCPanel({ sel }: { sel: ModelSelection }) {
    return (
        <Panel title="MCMC">
            {/* `.opt-grid` lines the labels, inputs and default hints up in columns (shared style). */}
            <div className="opt-grid">
                {MCMC_FIELDS.map((f) => {
                    const s = SPEC_BY_KEY.get(f.key);
                    return s ? <OptionField key={f.key} spec={s} value={sel.optValues[f.key]} onChange={sel.setOpt} label={f.label} /> : null;
                })}
            </div>
            <p className="small muted">Real analyses usually need <strong>10⁶+</strong> iterations — 1000 is a quick smoke-test.</p>
        </Panel>
    );
}
