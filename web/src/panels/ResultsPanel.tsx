/**
 * ResultsPanel — the post-run analysis view.  When an in-browser MCMC run completes (or is stopped
 * with a usable trace), the sampler Worker decodes the posterior CONSENSUS and posts it as a
 * `results` message; this panel renders it: the maximum-clade-credibility consensus TREE (reusing the
 * larger {@link TreeGlyph}) beside the maximum-expected-accuracy consensus ALIGNMENT (reusing
 * {@link MsaOverview}), with the MEA / MCC scores and the number of posterior samples summarised.
 *
 * Pure: it renders whatever `results` it is handed (see {@link ResultsMsg}); nothing is decoded here.
 */
import { Panel } from './ui';
import { MsaOverview } from './MsaOverview';
import { TreeGlyph } from './TreeGlyph';
import type { ResultsMsg } from '../sampler-protocol';

export function ResultsPanel({ results }: { results: ResultsMsg }) {
    const { consensusMsa, consensusNewick, meaScore, mccScore, nSamples } = results;
    return (
        <Panel title="Posterior consensus">
            <div className="small muted">
                Summary of {nSamples.toLocaleString()} posterior samples: the point estimates the sampler
                is most confident in.
            </div>
            <div className="results-grid">
                <div className="results-item">
                    <div className="snap-label">Consensus tree (MCC)</div>
                    <TreeGlyph newick={consensusNewick} width={320} height={240} />
                    <div className="small muted">clade credibility Σ log P = {mccScore.toFixed(2)}</div>
                </div>
                <div className="results-item results-msa">
                    <div className="snap-label">Consensus alignment (MEA)</div>
                    <MsaOverview
                        names={consensusMsa.names}
                        symbols={consensusMsa.symbols}
                        matrix={consensusMsa.matrix}
                        pxPerResidue={3}
                    />
                    <div className="small muted">
                        MEA score {meaScore.toFixed(2)} · {consensusMsa.matrix[0]?.length ?? 0} columns ·{' '}
                        {consensusMsa.names.length} sequences
                    </div>
                </div>
            </div>
        </Panel>
    );
}
