/**
 * Per-sample model parameters in the `--samples` posterior trace (issue #46).
 *
 * A posterior-predictive check must simulate each replicate from ITS posterior draw's model
 * parameters, not from the starting `-m` model.  The `mcmc --samples` writer therefore records,
 * on every Stockholm record, the sampled values of the canonical model-parameter slots that
 * {@link tkf92ParamsFromState} folds into `TKF92Params` (indel rates / multiplier, GTR
 * exchangeabilities + frequencies, the site-class mixture, +Γ α / K, +I p_inv) as
 *
 *     #=GF param.<slot> <v1> <v2> ...
 *
 * (space-separated shortest-round-trip JS number strings ⇒ exact f64 round-trip).  `#=GF` lines are
 * free-text metadata that every existing Stockholm reader ignores.  Two marker lines let the
 * consumer REFUSE a trace it cannot honour instead of silently substituting `-m`:
 *
 *   - `#=GF param.unsimulable <flags>` — a plugin substitution / indel model was active that the
 *     forward TKF92 simulator cannot reproduce;
 *   - `#=GF param.unrecorded 1` — the run sampled parameters but the per-sample values were not
 *     captured (e.g. a path that does not record per-sample extras).
 *
 * Pure (no fs); the CLI owns the I/O.
 */
import { Real } from '../mathutil';
import { StateSlot } from '../priors';

/** The canonical model-parameter slots {@link tkf92ParamsFromState} reads (all `RealArray`). */
export const SAMPLED_PARAM_SLOTS: readonly string[] = [
    'indel.multiplier', 'indel.rates',
    'gtr.exchangeabilities', 'gtr.frequencies', 'gtr.normalize',
    'mix.weights', 'mix.frequencies', 'mix.exchangeabilities', 'mix.normalize',
    'rates.gammaAlpha', 'rates.gammaK', 'rates.invariantFraction',
];

export const PARAM_GF_PREFIX = 'param.';
export const PARAM_UNSIMULABLE_TAG = 'param.unsimulable';
export const PARAM_UNRECORDED_TAG = 'param.unrecorded';

/** Factor-plugin registry names whose model the simulator reproduces via `tkf92ParamsFromState`. */
export const SIMULABLE_FACTOR_PLUGINS: ReadonlySet<string> = new Set(['gtr', 'c-mixture']);

/** The `#=GF param.<slot>` fields for one sample's `extra` (only slots present, in canonical order). */
export function sampleParamGFFields(extra: Map<string, StateSlot> | undefined): Array<[string, string]> {
    const out: Array<[string, string]> = [];
    if (!extra) return out;
    for (const slot of SAMPLED_PARAM_SLOTS) {
        const s = extra.get(slot);
        if (!s || s.kind !== 'RealArray') continue;
        out.push([PARAM_GF_PREFIX + slot, (s.value as Real[]).map(v => v.toString()).join(' ')]);
    }
    return out;
}

export interface ParsedSampleParams {
    /** The recorded canonical parameter slots (empty ⇒ none recorded). */
    extra: Map<string, StateSlot>;
    /** `param.unsimulable` payload, if present. */
    unsimulable?: string;
    /** True if the record carries `param.unrecorded`. */
    unrecorded: boolean;
}

/** Parse the `#=GF param.*` lines out of one Stockholm record's text. */
export function parseSampleParamGF(recordText: string): ParsedSampleParams {
    const extra = new Map<string, StateSlot>();
    let unsimulable: string | undefined;
    let unrecorded = false;
    for (const line of recordText.split(/\r?\n/)) {
        const m = /^#=GF\s+(param\.\S+)\s*(.*)$/.exec(line);
        if (!m) continue;
        const tag = m[1], payload = m[2].trim();
        if (tag === PARAM_UNSIMULABLE_TAG) { unsimulable = payload; continue; }
        if (tag === PARAM_UNRECORDED_TAG) { unrecorded = true; continue; }
        const slot = tag.slice(PARAM_GF_PREFIX.length);
        if (!SAMPLED_PARAM_SLOTS.includes(slot)) {
            throw new Error(`unknown sampled-parameter field '#=GF ${tag}'`);
        }
        const value = payload.length === 0 ? [] : payload.split(/\s+/).map(Number);
        if (value.some(v => !Number.isFinite(v))) {
            throw new Error(`non-numeric value in '#=GF ${tag} ${payload}'`);
        }
        extra.set(slot, { kind: 'RealArray', value });
    }
    return { extra, unsimulable, unrecorded };
}
