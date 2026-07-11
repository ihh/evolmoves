/**
 * ResultsView — the post-run analysis surface (a distinct app view, like Admin), reading a FINISHED
 * in-browser run's own samples off the sampler hook: the posterior consensus the Worker decoded
 * (`sampler.results`) + the full numeric trace the hook accumulated (`sampler.trace`).  Four v1 pieces:
 *
 *   1. Consensus alignment with per-column confidence  ({@link ConfidenceMsa}, over the MEA consensus).
 *   2. Consensus tree with per-branch clade support     ({@link ConsensusTreeView}, the MCC tree).
 *   3. Standard MCMC diagnostics (trace + density + ESS + burn-in)  ({@link DiagnosticsView}).
 *   4. Trace export — BEAST/Tracer `.log`, `.trees` NEXUS, consensus Newick + Stockholm (+ FASTA).
 *
 * Additive + read-only: it renders whatever a completed run left behind and shows a friendly empty
 * state otherwise.  The runner / Build / Admin views are untouched.
 */
import { Panel } from './ui';
import { ConfidenceMsa } from './ConfidenceMsa';
import { ConsensusTreeView } from './ConsensusTreeView';
import { DiagnosticsView } from './DiagnosticsView';
import { StructurePanel } from '../structure/StructurePanel';
import {
    traceToBeastLog, sampledTreesToNexus, consensusMsaToStockholm, consensusMsaToFasta, triggerDownload,
} from '../results-export';
import type { Sampler } from '../useSampler';

function DownloadBtn({ label, title, onClick, disabled }: { label: string; title: string; onClick: () => void; disabled?: boolean }) {
    return (
        <button type="button" className="secondary" onClick={onClick} disabled={disabled} title={title}>
            ↓ {label}
        </button>
    );
}

export function ResultsView({ sampler, inputStockholm }: { sampler: Sampler; inputStockholm?: string }) {
    const { results, trace, traceTruncated, summary, status } = sampler;

    // Empty state: no completed run to analyse yet.
    if (!results && trace.length === 0) {
        return (
            <Panel title="Results">
                <p className="small muted">
                    No finished run to analyse yet. Configure an analysis in <strong>Build</strong>, paste an
                    alignment, and press <strong>Run in browser</strong>. When the run finishes (or you Stop it
                    with a usable trace), its posterior consensus, diagnostics and exports appear here.
                </p>
            </Panel>
        );
    }

    const consensusMsa = results?.consensusMsa;
    const treeNewick = results?.annotatedNewick ?? results?.consensusNewick ?? '';
    const stem = 'evolbrew-run';

    return (
        <>
            <Panel title="Results — posterior summary">
                <div className="small muted">
                    {results
                        ? <>Summary of {results.nSamples.toLocaleString()} posterior samples
                            {summary ? <> · {summary.samples.toLocaleString()} recorded draws</> : null}
                            {status === 'running' ? ' · run still in progress (partial)' : ''}.</>
                        : <>The consensus needs ≥ 2 posterior samples; only the numeric diagnostics are available for this run.</>}
                </div>

                <div className="dash-actions" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem' }}>
                    <DownloadBtn
                        label="Trace (.log, Tracer)"
                        title="BEAST/Tracer tab-separated log: state, posterior, likelihood, prior, each sampled parameter"
                        disabled={trace.length === 0}
                        onClick={() => triggerDownload(`${stem}.log`, traceToBeastLog(trace), 'text/plain')}
                    />
                    <DownloadBtn
                        label="Trees (.trees, NEXUS)"
                        title="NEXUS trees block of the sampled topologies (FigTree / DensiTree / TreeAnnotator)"
                        disabled={!results?.sampledNewicks?.length}
                        onClick={() => results?.sampledNewicks &&
                            triggerDownload(`${stem}.trees`, sampledTreesToNexus(results.sampledNewicks, results.sampledTreesTruncated), 'text/plain')}
                    />
                    <DownloadBtn
                        label="Consensus tree (.nwk)"
                        title="The MCC consensus tree as plain Newick"
                        disabled={!results?.consensusNewick}
                        onClick={() => results?.consensusNewick &&
                            triggerDownload(`${stem}.consensus.nwk`, results.consensusNewick.trim() + '\n', 'text/plain')}
                    />
                    <DownloadBtn
                        label="Consensus MSA (.stk)"
                        title="The MEA consensus alignment as Stockholm, with per-column support as a #=GC PP track"
                        disabled={!consensusMsa}
                        onClick={() => consensusMsa &&
                            triggerDownload(`${stem}.consensus.stk`, consensusMsaToStockholm(consensusMsa, results?.columnReliabilities), 'text/plain')}
                    />
                    <DownloadBtn
                        label="Consensus MSA (.fasta)"
                        title="The MEA consensus alignment as aligned FASTA"
                        disabled={!consensusMsa}
                        onClick={() => consensusMsa &&
                            triggerDownload(`${stem}.consensus.fasta`, consensusMsaToFasta(consensusMsa), 'text/x-fasta')}
                    />
                </div>
                {results?.sampledTreesTruncated && (
                    <div className="small muted">Note: the `.trees` export is a capped subset of the sampled topologies.</div>
                )}
            </Panel>

            {results && (
                <Panel title="Consensus tree (maximum clade credibility)">
                    <div className="small muted">Branch labels = posterior clade support · Σ log P(clade) = {results.mccScore.toFixed(2)}</div>
                    <div style={{ overflowX: 'auto' }}>
                        <ConsensusTreeView newick={treeNewick} />
                    </div>
                </Panel>
            )}

            {results && consensusMsa && (
                <Panel title="Consensus alignment (maximum expected accuracy)">
                    <div className="small muted">
                        MEA score {results.meaScore.toFixed(2)} · {consensusMsa.matrix[0]?.length ?? 0} columns · {consensusMsa.names.length} sequences
                    </div>
                    <ConfidenceMsa
                        names={consensusMsa.names}
                        symbols={consensusMsa.symbols}
                        matrix={consensusMsa.matrix}
                        reliabilities={results.columnReliabilities}
                    />
                </Panel>
            )}

            {results && consensusMsa && (
                <Panel title="3-D structure — reference, coloured by per-site confidence">
                    <div className="small muted">
                        Fetch a reference structure and paint it by the per-column posterior support — the same
                        palette as the alignment track above. Opt-in; contacts external services.
                    </div>
                    <StructurePanel
                        consensusMsa={consensusMsa}
                        columnValues={results.columnReliabilities}
                        quantityLabel="column support"
                        inputStockholm={inputStockholm}
                    />
                </Panel>
            )}

            <Panel title="MCMC diagnostics">
                <DiagnosticsView trace={trace} truncated={traceTruncated} />
            </Panel>
        </>
    );
}
