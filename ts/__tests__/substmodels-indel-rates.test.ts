/**
 * Unit tests for the TKF92 indel-parameter resampling term
 * (`ts/substmodels/indel-rates.ts`, LaTeX \secref{indelparam}).
 *
 * Verifies each operator's exact proposal Jacobian + in-bounds-by-construction
 * invariants, the prior log-density (incl. the λ/μ² coordinate Jacobian), the
 * initial draw, and the `tkf92ParamsFromState` fold.  Mirrors
 * `substmodels-gamma.test.ts`.
 */
import { indelRatesPrior } from '../substmodels/indel-rates';
import { StateSlot, ChainState } from '../priors';
import { tkf92ParamsFromState, TKF92Params } from '../tkf';
import { Real } from '../mathutil';

function stateWith(lam: Real, mu: Real, r: Real): ChainState {
    return {
        history: null as never,
        extra: new Map<string, StateSlot>([
            ['indel.rates', { kind: 'RealArray', value: [lam, mu, r] }],
        ]),
    };
}
const opByName = (name: string) => {
    const op = indelRatesPrior().operators.find((o) => o.name === name);
    if (!op) throw new Error(`no operator ${name}`);
    return op;
};
const read = (s: ChainState): [Real, Real, Real] => {
    const v = s.extra.get('indel.rates')!.value as Real[];
    return [v[0], v[1], v[2]];
};
const EMPTY_PARTIAL: ChainState = { history: null as never, extra: new Map() };

describe('indelRatesPrior: operator Jacobians + invariants', () => {
    test('indelKappaSlide holds μ and r, keeps λ < μ, matches the logit-κ Jacobian', () => {
        const op = opByName('indelKappaSlide');
        for (let i = 0; i < 200; i++) {
            const [lam, mu, r] = [0.05, 0.10, 0.3];
            const { proposed, logHR } = op.propose(stateWith(lam, mu, r), Math.random);
            const [lamN, muN, rN] = read(proposed);
            expect(muN).toBe(mu);                      // μ held
            expect(rN).toBe(r);                        // r held
            expect(lamN).toBeGreaterThan(0);
            expect(lamN).toBeLessThan(muN);            // κ' ∈ (0,1) ⇒ λ' < μ
            const k = lam / mu, kN = lamN / muN;
            expect(logHR).toBeCloseTo(Math.log((kN * (1 - kN)) / (k * (1 - k))), 12);
        }
    });

    test('indelRateScale preserves κ, holds r, matches the s² scaling Jacobian', () => {
        const op = opByName('indelRateScale');
        for (let i = 0; i < 200; i++) {
            const [lam, mu, r] = [0.05, 0.10, 0.3];
            const { proposed, logHR } = op.propose(stateWith(lam, mu, r), Math.random);
            const [lamN, muN, rN] = read(proposed);
            expect(rN).toBe(r);                        // r held
            expect(lamN / muN).toBeCloseTo(lam / mu, 12);   // κ preserved
            const s = lamN / lam;
            expect(muN / mu).toBeCloseTo(s, 12);       // both scaled by the same s
            expect(logHR).toBeCloseTo(2 * Math.log(s), 12);
        }
    });

    test('indelRSlide holds λ and μ, keeps r ∈ (0,1), matches the logit-r Jacobian', () => {
        const op = opByName('indelRSlide');
        for (let i = 0; i < 200; i++) {
            const [lam, mu, r] = [0.05, 0.10, 0.3];
            const { proposed, logHR } = op.propose(stateWith(lam, mu, r), Math.random);
            const [lamN, muN, rN] = read(proposed);
            expect(lamN).toBe(lam);                    // λ held
            expect(muN).toBe(mu);                      // μ held
            expect(rN).toBeGreaterThan(0);
            expect(rN).toBeLessThan(1);
            expect(logHR).toBeCloseTo(Math.log((rN * (1 - rN)) / (r * (1 - r))), 12);
        }
    });
});

describe('indelRatesPrior: prior log-density', () => {
    test('matches log h − h·λ + log λ − 2·log μ inside support', () => {
        const h = 2.0;
        const term = indelRatesPrior({ lambdaPriorRate: h });
        const [lam, mu, r] = [0.05, 0.10, 0.3];
        const expected = Math.log(h) - h * lam + Math.log(lam) - 2 * Math.log(mu);
        expect(term.logProb(stateWith(lam, mu, r))).toBeCloseTo(expected, 12);
    });
    test('−∞ outside support (λ ≥ μ, or r ∉ (0,1))', () => {
        const term = indelRatesPrior({ lambdaPriorRate: 1 });
        expect(term.logProb(stateWith(0.10, 0.05, 0.3))).toBe(-Infinity);   // λ > μ
        expect(term.logProb(stateWith(0.06, 0.06, 0.3))).toBe(-Infinity);   // λ = μ
        expect(term.logProb(stateWith(0.05, 0.10, 1.2))).toBe(-Infinity);   // r > 1
        expect(term.logProb(stateWith(0.05, 0.10, -0.1))).toBe(-Infinity);  // r < 0
    });
    test('returns 0 (no contribution) when the slot is absent', () => {
        expect(indelRatesPrior().logProb({ history: null as never, extra: new Map() })).toBe(0);
    });
});

describe('indelRatesPrior: sampleInitial', () => {
    test('init mode returns the configured (λ,μ,r) exactly', () => {
        const m = indelRatesPrior({ init: { lambda: 0.05, mu: 0.10, r: 0.3 } }).sampleInitial(Math.random, EMPTY_PARTIAL);
        expect(m.get('indel.rates')!.value).toEqual([0.05, 0.10, 0.3]);
    });
    test('init mode throws when λ ≥ μ', () => {
        expect(() => indelRatesPrior({ init: { lambda: 0.2, mu: 0.1, r: 0.3 } }).sampleInitial(Math.random, EMPTY_PARTIAL))
            .toThrow(/λ < μ/);
    });
    test('prior mode draws a valid (λ<μ, r∈(0,1)) triple', () => {
        const term = indelRatesPrior({ lambdaPriorRate: 1 });
        for (let i = 0; i < 500; i++) {
            const v = term.sampleInitial(Math.random, EMPTY_PARTIAL).get('indel.rates')!.value as Real[];
            expect(v[0]).toBeGreaterThan(0);
            expect(v[0]).toBeLessThan(v[1]);                 // λ < μ
            expect(v[2]).toBeGreaterThan(0);
            expect(v[2]).toBeLessThan(1);
            expect(v.every(Number.isFinite)).toBe(true);
        }
    });
});

describe('tkf92ParamsFromState: indel.rates fold', () => {
    const base = { sub: {} as never, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } } as TKF92Params;
    test('replaces the indel params with the slot triple, leaves sub by reference', () => {
        const out = tkf92ParamsFromState(
            new Map<string, StateSlot>([['indel.rates', { kind: 'RealArray', value: [0.1, 0.25, 0.5] }]]),
            base,
        );
        expect(out.indel).toEqual({ lambda: 0.1, mu: 0.25, r: 0.5 });
        expect(out.sub).toBe(base.sub);
    });
    test('no indel.rates slot ⇒ base params by identity', () => {
        expect(tkf92ParamsFromState(new Map(), base)).toBe(base);
    });
});
