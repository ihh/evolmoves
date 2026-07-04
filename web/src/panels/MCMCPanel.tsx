/**
 * MCMCPanel — the chain-run controls (iterations, seed, thinning, burn-in, wall-clock cap), rendered
 * straight from their MCMC option specs.
 */
import { OptionField } from '../components/OptionField';
import { Panel } from './ui';
import { SPEC_BY_KEY } from './model-helpers';
import type { ModelSelection } from '../useModelSelection';

const MCMC_KEYS = ['iterations', 'seed', 'thinning', 'burnIn', 'maxSeconds'];

export function MCMCPanel({ sel }: { sel: ModelSelection }) {
    return (
        <Panel title="MCMC">
            {/* `.opt-grid` lines the flag labels, inputs and default hints up in columns (shared style). */}
            <div className="opt-grid">
                {MCMC_KEYS.map((k) => {
                    const s = SPEC_BY_KEY.get(k);
                    return s ? <OptionField key={k} spec={s} value={sel.optValues[k]} onChange={sel.setOpt} /> : null;
                })}
            </div>
        </Panel>
    );
}
