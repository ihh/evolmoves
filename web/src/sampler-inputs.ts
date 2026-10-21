/**
 * sampler-inputs.ts — reconstruct the three positional inputs `runSingleChainAnalysis`
 * needs (`initialHistory`, `params`, `alphabet`) plus `opts` from the app's built
 * `RunManifest`, IN THE BROWSER.  Imported only by `sampler.worker.ts`.
 *
 * The manifest carries the model CHOICE (an `--alphabet` preset / `--subst-model`, or
 * inline model JSON in `inputs.modelData`) and the prepared alignment inline
 * (`inputs.inputData`), but NOT a constructed `TKF92Params` — that is the one thing this
 * helper builds, mirroring the CLI's `buildModellessParams` (no-model path) and
 * `loadModel` (inline model JSON) EXACTLY so a browser run matches a CLI run on the same
 * manifest.  fs-free: it uses only browser-safe kernel modules (`data-input`, `submat`,
 * `proposal-models`, `sequence`).
 */
import type { RunManifest } from '../../ts/evolbrew/manifest-builder';
import { parseData, resolveAlphabet, detectFormat } from './data-input';
import {
    DenseRateMatrix,
    denseRateMatrixFromJSON,
    blockyRateMatrixFromJSON,
    alphabetFromModelJSON,
    type RateMatrix,
} from '../../ts/submat';
import { alphabetKind, autoPickProposalModel, proposalModelByName } from '../../ts/proposal-models';
import type { TKF92Params, TKF92IndelParams } from '../../ts/tkf';
import type { Alphabet } from '../../ts/sequence';
import type { History } from '../../ts/history';
import { withInlineAnnotations } from './inline-annotations';

export interface RunInputs {
    initialHistory: History;
    params: TKF92Params;
    alphabet: Alphabet;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- coerced ParsedOptions bag, passed straight through
    opts: any;
}

/** The CLI's default TKF92 indel rates (`buildModellessParams` — no `-m` given). */
const DEFAULT_INDEL: TKF92IndelParams = { lambda: 0.01, mu: 0.011, r: 0.5 };

/**
 * No-model path: mirror the CLI's `buildModellessParams` — auto-pick (or force via
 * `--subst-model`) a built-in proposal-ready model for the alphabet kind, build its
 * proposal Q over a uniform equilibrium, and use the default indel rates.  This is the
 * SAME `RateMatrix` the CLI would use, so results match.
 */
function modellessParams(alphabet: Alphabet, substModel: string | undefined): TKF92Params {
    const kind = alphabetKind(alphabet);
    const model = substModel ? proposalModelByName(substModel) : autoPickProposalModel(kind);
    if (substModel && !model) {
        throw new Error(`Substitution model '${substModel}' is not a known built-in model.`);
    }
    if (!model) {
        throw new Error(
            `No built-in substitution model for this alphabet (kind '${kind}'). ` +
            `Paste a model JSON, or choose an explicit alphabet/substitution model.`);
    }
    const uniform = new Array(alphabet.length).fill(1 / alphabet.length);
    const sub = model.buildProposalQ({ alphabet, observedFreqs: uniform });
    return { sub, indel: { ...DEFAULT_INDEL } };
}

/**
 * Inline-model path: mirror the CLI's `loadModel` — build a Dense (single-component) or
 * Blocky (profile-mixture) rate matrix from the JSON, apply the #163 unit-rate rescale
 * for a dense empirical matrix, and read the indel rates (with the TKF92 λ<μ guard).
 * The CLI's stderr notes are dropped (no `process` in a Worker); the numerics match.
 */
export function inlineModelParams(json: {
    alphabet: unknown;
    mixture?: unknown;
    insrate?: number;
    delrate?: number;
    insextprob?: number;
    delextprob?: number;
}): { params: TKF92Params; alphabet: Alphabet } {
    const alphabet: Alphabet = alphabetFromModelJSON(json.alphabet);
    let sub: RateMatrix = json.mixture ? blockyRateMatrixFromJSON(json) : denseRateMatrixFromJSON(json);

    // #163: rescale a non-unit-rate dense empirical matrix so branch lengths are
    // expected-substitutions-per-site (bit-identical no-op for an already-unit-rate matrix).
    if (sub instanceof DenseRateMatrix) {
        const M = sub.getMatrix();
        const pi = sub.getEqmProbs();
        const k = pi.length;
        let rate = 0;
        for (let i = 0; i < k; i++) rate -= pi[i] * (M.get([i, i]) as number);
        if (Number.isFinite(rate) && rate > 0 && Math.abs(rate - 1) > 1e-9) {
            const norm = new DenseRateMatrix(sub.getAlphabetMapping(), pi);
            for (let i = 0; i < k; i++) {
                for (let j = 0; j < k; j++) {
                    if (i !== j) norm.setRate(i, j, (M.get([i, j]) as number) / rate);
                }
            }
            norm.setNegativeDiagonal();
            sub = norm;
        }
    }

    const lambda = json.insrate ?? 0.01;
    let mu = json.delrate ?? lambda * 1.1;
    const r = json.insextprob ?? json.delextprob ?? 0.5;
    if (lambda >= mu) mu = lambda * 1.1;   // TKF92 requires λ < μ
    return { params: { sub, indel: { lambda, mu, r } }, alphabet };
}

/**
 * Reconstruct `{ initialHistory, params, alphabet, opts }` from a built manifest.  Throws
 * a clear message (surfaced by the worker as an `error` message) when the manifest is not
 * browser-runnable: no inline alignment (a typed run-machine path can't be read in the
 * browser), or an alignment the browser parser can't turn into a History.
 */
export function resolveRunInputs(manifest: RunManifest): RunInputs {
    const opts = manifest.options;
    if (opts.dates || manifest.inputs.leafAnnotationAbsPaths?.length) {
        throw new Error('Tip dates / annotation file paths can only be read by the CLI. Paste or upload the dates to run in-browser.');
    }
    if (manifest.inputs.modelAbsPath && !manifest.inputs.modelData) throw new Error('A model file path can only be read by the CLI. Paste or upload model JSON to run in-browser.');
    const inputText = manifest.inputs.inputData;
    if (!inputText) {
        throw new Error(
            'This run has no inline alignment. Enter your alignment in the app (paste/upload) ' +
            'so it can run in the browser — a typed file path can only be read by the CLI.');
    }

    // 1. alphabet + params.
    let alphabet: Alphabet;
    let params: TKF92Params;
    if (manifest.inputs.modelData) {
        const json = JSON.parse(manifest.inputs.modelData);
        ({ params, alphabet } = inlineModelParams(json));
    } else {
        const fmt = detectFormat(inputText);
        alphabet = resolveAlphabet(String((opts as { alphabet?: unknown }).alphabet ?? 'auto'), inputText, fmt);
        params = modellessParams(alphabet, (opts as { substModel?: string }).substModel);
    }

    // 2. history (re-parse the inline Stockholm; parseData never throws — errors come back as a field).
    const pr = parseData(inputText, undefined, alphabet);
    if (!pr.history) {
        const why = pr.error ?? (pr.needs ? `it needs a companion ${pr.needs}` : 'it could not be parsed');
        throw new Error(`Could not prepare the inline alignment: ${why}.`);
    }

    const initialHistory = withInlineAnnotations(pr.history, manifest.inputs.leafAnnotationData ?? []);
    return { initialHistory, params, alphabet, opts };
}
