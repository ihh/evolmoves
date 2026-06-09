/**
 * Unit tests for the forward-compat `onHistoryProposed` injection seam
 * (`applyHistoryProposedHooks` in ts/priors.ts) — the point where a
 * state-expanding LogTargetTerm (e.g. a relaxed clock) patches its `extra`
 * slots and contributes a Hastings term when a core structural move changes the
 * History.  See roadmap F5.5.
 *
 * The helper is not yet wired into mcmc.ts (the moves don't thread a ChainState
 * yet); these tests lock its contract so it is genuinely a tested seam.
 */
import {
    applyHistoryProposedHooks,
    chainStateFromHistory,
    LogTargetTerm,
    StateSlot,
} from '../priors';
import { History } from '../history';
import { seededRNG } from '../rng';

// The helper passes `proposedHistory` through to each hook but does not inspect
// it itself, so a placeholder is fine for these contract tests.
const dummyHistory = {} as History;

function noHookTerm(name: string): LogTargetTerm {
    return {
        name,
        stateSchema: [],
        logProb: () => 0,
        operators: [],
        requiredConstraints: {},
        sampleInitial: () => new Map(),
    };
}

/** A term whose hook draws one rng value, writes it to `slot`, and reports `hr`. */
function hookTerm(name: string, slot: string, hr: number): LogTargetTerm {
    return {
        ...noHookTerm(name),
        onHistoryProposed: (_old, _proposed, rng) => {
            const v = rng();
            const patch = new Map<string, StateSlot>();
            patch.set(slot, { kind: 'RealArray', value: [v] });
            return { extraPatch: patch, logHR: hr };
        },
    };
}

describe('applyHistoryProposedHooks', () => {
    test('no-op when no term defines the hook (same extra reference, logHR 0)', async () => {
        const state = chainStateFromHistory(dummyHistory);
        const { extra, logHR } = applyHistoryProposedHooks(
            [noHookTerm('a'), noHookTerm('b')], state, dummyHistory, seededRNG(1));
        expect(logHR).toBe(0);
        expect(extra).toBe(state.extra); // copy-on-first-write: untouched ⇒ same ref
    });

    test('merges patch + sums logHR; never mutates oldState.extra', () => {
        const state = chainStateFromHistory(dummyHistory);
        state.extra.set('keep', { kind: 'RealArray', value: [1] });
        const { extra, logHR } = applyHistoryProposedHooks(
            [hookTerm('clock', 'clock.rates', -1.5)], state, dummyHistory, seededRNG(1));
        expect(logHR).toBeCloseTo(-1.5);
        expect(extra.has('clock.rates')).toBe(true); // patched
        expect(extra.has('keep')).toBe(true);        // pre-existing slot preserved
        expect(extra).not.toBe(state.extra);         // copied, not mutated
        expect(state.extra.has('clock.rates')).toBe(false); // original untouched
    });

    test('two terms: both patches applied, logHRs summed', async () => {
        const state = chainStateFromHistory(dummyHistory);
        const { extra, logHR } = applyHistoryProposedHooks(
            [hookTerm('a', 'a.slot', -1), hookTerm('b', 'b.slot', -2)],
            state, dummyHistory, seededRNG(1));
        expect(logHR).toBeCloseTo(-3);
        expect(extra.has('a.slot')).toBe(true);
        expect(extra.has('b.slot')).toBe(true);
    });

    test('walks terms in registration order (deterministic rng draws)', async () => {
        // Reference draws from an independent generator with the same seed.
        const ref = seededRNG(42);
        const firstDraw = ref();
        const secondDraw = ref();
        const { extra } = applyHistoryProposedHooks(
            [hookTerm('a', 'a', 0), hookTerm('b', 'b', 0)],
            chainStateFromHistory(dummyHistory), dummyHistory, seededRNG(42));
        expect((extra.get('a')!.value as number[])[0]).toBeCloseTo(firstDraw);
        expect((extra.get('b')!.value as number[])[0]).toBeCloseTo(secondDraw);
    });
});
