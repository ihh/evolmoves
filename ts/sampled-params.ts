/**
 * Sampled model parameters in the posterior trace.
 *
 * The `--samples` trace recorded posterior HISTORIES and log-likelihoods but no model parameters,
 * so every downstream consumer had to be handed one fixed `-m` model and apply it to all samples.
 * For a run that samples indel rates, GTR exchangeabilities, +Γ, +I, ω, clock or tree-prior
 * parameters, that silently substitutes the STARTING model for the posterior draws — computing,
 * for example, the wrong posterior-predictive distribution while exiting 0.
 *
 * This module is the serialization layer for the parameters that ride alongside each sample.
 * It is PURE and browser-safe (no node builtins), so the web results view can read a trace too.
 *
 * ## What gets traced
 *
 * Only slots that the kernel is ACTUALLY RESAMPLING under the current configuration — see
 * {@link resampledSlotNames}.  Everything else is frozen at initialization and is already
 * recoverable from the run manifest, so tracing it per sample would be redundant bulk.
 *
 * ## The three properties consumers depend on
 *
 * - **Lossless** — `parse(serialize(x))` restores every traced slot's value exactly, including
 *   float bit patterns. Slot values round-trip through the same per-kind codecs the resumable
 *   checkpoint uses, so anything checkpointable is traceable.
 * - **Idempotent** — `serialize(parse(s)) === s`. Re-encoding a decoded record reproduces the
 *   record byte-for-byte, so a trace can be read and rewritten without drift.
 * - **Reproducible** — the same state always produces the same bytes, independent of the
 *   insertion order of the `extra` map or of object key order inside a slot value. Guaranteed by
 *   {@link canonicalJson}'s recursive key sorting.
 *
 * All three are gated in `ts/__tests__/sampled-params.test.ts`.
 */
import { StateSlot, LogTargetTerm, serializeExtra, deserializeExtra } from './priors';
import { canonicalJson } from './canonical-json';

/** The `#=GF` feature name carrying one sample's parameters in the Stockholm trace. */
export const SAMPLED_PARAMS_GF = 'EvolMovesParams';

/**
 * The slot names the kernel is actually resampling, given the configured terms.
 *
 * A term contributes its declared `stateSchema` slots iff it has at least one operator with a
 * non-zero weight: an operator at weight 0 is never selected, so that term's slots keep their
 * `sampleInitial` values for the whole run and are frozen, not sampled.  Terms with no operators
 * at all (a fixed hyperparameter prior such as `exponentialBranchLengthPrior`) contribute nothing.
 *
 * This is deliberately derived from CONFIGURATION rather than observed from the trace: a slot that
 * is being sampled but happens to have no accepted move in a short run must still be recorded, or
 * the trace's meaning would depend on chain length.
 *
 * Returned sorted and de-duplicated, so the set itself is reproducible.
 */
export function resampledSlotNames(terms: readonly LogTargetTerm[]): string[] {
    const names = new Set<string>();
    for (const term of terms) {
        const active = (term.operators ?? []).some((op) => (op.weight ?? 1) > 0);
        if (!active) continue;
        for (const slot of term.stateSchema ?? []) names.add(slot.slotName);
    }
    return [...names].sort();
}

/**
 * Encode the traced slots of one sample's `extra` as a single-line canonical JSON string.
 *
 * Restricted to `slotNames` (typically {@link resampledSlotNames}); a name absent from `extra` is
 * skipped rather than erroring, so a term that seeds its slot lazily does not break the trace.
 * The result contains no newline, so it is safe as a Stockholm `#=GF` value.
 */
export function serializeSampledParams(
    extra: Map<string, StateSlot>,
    slotNames: readonly string[],
): string {
    const subset = new Map<string, StateSlot>();
    // Sorted so the serialized subset never depends on `extra`'s insertion order.
    for (const name of [...slotNames].sort()) {
        const slot = extra.get(name);
        if (slot !== undefined) subset.set(name, slot);
    }
    return canonicalJson(serializeExtra(subset));
}

/**
 * Decode what {@link serializeSampledParams} wrote, back into a slot map.
 *
 * Throws a clear error on malformed input rather than returning a partial map: a trace consumer
 * that silently dropped parameters would reintroduce exactly the bug this module exists to fix.
 */
export function parseSampledParams(json: string): Map<string, StateSlot> {
    let obj: unknown;
    try {
        obj = JSON.parse(json);
    } catch (e) {
        throw new Error(`Malformed ${SAMPLED_PARAMS_GF} record: ${e instanceof Error ? e.message : String(e)}`);
    }
    if (obj === null || typeof obj !== 'object' || Array.isArray(obj)) {
        throw new Error(`Malformed ${SAMPLED_PARAMS_GF} record: expected a JSON object`);
    }
    return deserializeExtra(obj as Record<string, { kind: string; value: unknown }>);
}

/**
 * Re-encode a decoded map. `reserializeSampledParams(parseSampledParams(s))` MUST equal `s` —
 * the idempotence property. Separate from {@link serializeSampledParams} only because it takes no
 * slot filter: everything present was already selected when the record was written.
 */
export function reserializeSampledParams(extra: Map<string, StateSlot>): string {
    return canonicalJson(serializeExtra(extra));
}
