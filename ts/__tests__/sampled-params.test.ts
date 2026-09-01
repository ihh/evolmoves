/**
 * Sampled-parameter trace serialization (`ts/sampled-params.ts`) — issue #46.
 *
 * The posterior trace recorded histories but no model parameters, so `posterior-predictive` (and
 * every other trace consumer) applied one fixed `-m` model to all samples, silently substituting
 * the STARTING model for the posterior draws in any parameter-sampling run.
 *
 * These gates pin the three properties consumers depend on — LOSSLESS, IDEMPOTENT, REPRODUCIBLE —
 * plus the rule that only slots the kernel is actually resampling are traced.
 */
import { describe, it, expect } from '@jest/globals';
import {
    resampledSlotNames,
    serializeSampledParams,
    parseSampledParams,
    reserializeSampledParams,
    SAMPLED_PARAMS_GF,
} from '../sampled-params';
import { StateSlot, LogTargetTerm, Operator } from '../priors';

// ---------------------------------------------------------------- fixtures --

const realArray = (v: number[]): StateSlot => ({ kind: 'RealArray', value: v });
const realMap = (v: Record<string, number>): StateSlot => ({ kind: 'RealMap', value: new Map(Object.entries(v)) });

/** A term stub: `slots` are its stateSchema, `weights` the weights of its operators. */
function term(name: string, slots: string[], weights: number[]): LogTargetTerm {
    const operators = weights.map((w, i) => ({
        name: `${name}.op${i}`, constraints: {}, weight: w,
        propose: () => { throw new Error('not called'); },
    })) as unknown as Operator[];
    return {
        name,
        stateSchema: slots.map((slotName) => ({ slotName, kind: 'RealArray' })),
        logProb: () => 0,
        operators,
        sampleInitial: () => new Map<string, StateSlot>(),
    } as unknown as LogTargetTerm;
}

// ------------------------------------------------------- resampledSlotNames --

describe('resampledSlotNames — only what the kernel is actually resampling', () => {
    it('includes slots of a term with a non-zero-weight operator', () => {
        expect(resampledSlotNames([term('gtr', ['gtr.exch', 'gtr.freqs'], [1])]))
            .toEqual(['gtr.exch', 'gtr.freqs']);
    });

    it('EXCLUDES a term whose operators are all weight 0 (frozen at init)', () => {
        expect(resampledSlotNames([term('frozen', ['frozen.x'], [0, 0])])).toEqual([]);
    });

    it('excludes a term with no operators at all (a fixed hyperparameter prior)', () => {
        expect(resampledSlotNames([term('fixedPrior', ['unused.slot'], [])])).toEqual([]);
    });

    it('includes a term with a mix of zero and non-zero weights', () => {
        expect(resampledSlotNames([term('mixed', ['mixed.a'], [0, 0.5])])).toEqual(['mixed.a']);
    });

    it('treats an omitted weight as 1 (the runner default)', () => {
        const t = term('dflt', ['dflt.a'], [1]);
        delete (t.operators[0] as { weight?: number }).weight;
        expect(resampledSlotNames([t])).toEqual(['dflt.a']);
    });

    it('is sorted and de-duplicated, so the set itself is reproducible', () => {
        const a = term('a', ['z.slot', 'a.slot'], [1]);
        const b = term('b', ['a.slot', 'm.slot'], [1]);
        expect(resampledSlotNames([a, b])).toEqual(['a.slot', 'm.slot', 'z.slot']);
        expect(resampledSlotNames([b, a])).toEqual(['a.slot', 'm.slot', 'z.slot']);
    });

    it('returns [] for no terms', () => {
        expect(resampledSlotNames([])).toEqual([]);
    });
});

// ---------------------------------------------------------------- LOSSLESS --

describe('serialize/parse is LOSSLESS', () => {
    it('restores every traced slot value exactly', () => {
        const extra = new Map<string, StateSlot>([
            ['gtr.exch', realArray([0.1, 2.5, 0.33333333333333331, 1e-12, 1234567.875])],
            ['rates.gammaAlpha', realArray([0.7071067811865476])],
            ['clock.rates', realMap({ '5': 0.125, '3': 2.5 })],
        ]);
        const names = ['clock.rates', 'gtr.exch', 'rates.gammaAlpha'];
        const back = parseSampledParams(serializeSampledParams(extra, names));
        expect([...back.keys()].sort()).toEqual(names);
        for (const n of names) {
            expect(back.get(n)!.kind).toBe(extra.get(n)!.kind);
            expect(back.get(n)!.value).toEqual(extra.get(n)!.value);   // Maps compare by content
        }
    });

    it('preserves float bit patterns exactly (not just to some tolerance)', () => {
        const tricky = [
            Math.PI, 1 / 3, 5e-324 /* denormal min */, Number.MAX_SAFE_INTEGER,
            -0.1 - 0.2, 1e308,
        ];
        const back = parseSampledParams(
            serializeSampledParams(new Map([['p', realArray(tricky)]]), ['p']));
        const got = back.get('p')!.value as number[];
        got.forEach((v, i) => expect(Object.is(v, tricky[i])).toBe(true));
    });

    it('round-trips an empty selection', () => {
        expect([...parseSampledParams(serializeSampledParams(new Map(), [])).keys()]).toEqual([]);
    });
});

// -------------------------------------------------------------- IDEMPOTENT --

describe('serialization is IDEMPOTENT', () => {
    const extra = new Map<string, StateSlot>([
        ['b.slot', realArray([2, 1])],
        ['a.slot', realArray([0.5])],
    ]);

    it('re-encoding a decoded record reproduces it byte-for-byte', () => {
        const s1 = serializeSampledParams(extra, ['a.slot', 'b.slot']);
        const s2 = reserializeSampledParams(parseSampledParams(s1));
        expect(s2).toBe(s1);
        // and again — a second pass must not drift either
        expect(reserializeSampledParams(parseSampledParams(s2))).toBe(s1);
    });

    it('a parse/serialize cycle is stable across many rounds', () => {
        let s = serializeSampledParams(extra, ['a.slot', 'b.slot']);
        const first = s;
        for (let i = 0; i < 10; i++) s = reserializeSampledParams(parseSampledParams(s));
        expect(s).toBe(first);
    });
});

// ------------------------------------------------------------ REPRODUCIBLE --

describe('serialization is REPRODUCIBLE', () => {
    it('is independent of the extra map insertion order', () => {
        const names = ['a.slot', 'b.slot', 'c.slot'];
        const forward = new Map<string, StateSlot>([
            ['a.slot', realArray([1])], ['b.slot', realArray([2])], ['c.slot', realArray([3])]]);
        const reverse = new Map<string, StateSlot>([
            ['c.slot', realArray([3])], ['b.slot', realArray([2])], ['a.slot', realArray([1])]]);
        expect(serializeSampledParams(reverse, names)).toBe(serializeSampledParams(forward, names));
    });

    it('is independent of the order slot names are requested in', () => {
        const extra = new Map<string, StateSlot>([
            ['a.slot', realArray([1])], ['b.slot', realArray([2])]]);
        expect(serializeSampledParams(extra, ['b.slot', 'a.slot']))
            .toBe(serializeSampledParams(extra, ['a.slot', 'b.slot']));
    });

    it('produces identical bytes for two separately built but equal states', () => {
        const build = () => new Map<string, StateSlot>([['p', realArray([0.25, 0.75])]]);
        expect(serializeSampledParams(build(), ['p'])).toBe(serializeSampledParams(build(), ['p']));
    });

    it('emits no newline, so it is safe as a Stockholm #=GF value', () => {
        const s = serializeSampledParams(new Map([['p', realArray([1, 2, 3])]]), ['p']);
        expect(s).not.toMatch(/[\r\n]/);
        expect(SAMPLED_PARAMS_GF).not.toMatch(/\s/);
    });
});

// ------------------------------------------------------------------ errors --

describe('parse rejects malformed input loudly', () => {
    it('throws on non-JSON', () => {
        expect(() => parseSampledParams('{not json')).toThrow(/Malformed/);
    });
    it('throws on a JSON array', () => {
        expect(() => parseSampledParams('[1,2]')).toThrow(/expected a JSON object/);
    });
    it('throws on a JSON scalar', () => {
        expect(() => parseSampledParams('42')).toThrow(/expected a JSON object/);
    });
});

// ------------------------------------------------------------- selectivity --

describe('only the requested slots are traced', () => {
    it('omits a slot that is not in the resampled set', () => {
        const extra = new Map<string, StateSlot>([
            ['sampled.a', realArray([1])], ['frozen.b', realArray([2])]]);
        const s = serializeSampledParams(extra, ['sampled.a']);
        expect(s).toContain('sampled.a');
        expect(s).not.toContain('frozen.b');
        expect([...parseSampledParams(s).keys()]).toEqual(['sampled.a']);
    });

    it('skips a requested slot that is absent from extra rather than throwing', () => {
        const s = serializeSampledParams(new Map([['present', realArray([1])]]), ['present', 'absent']);
        expect([...parseSampledParams(s).keys()]).toEqual(['present']);
    });
});
