/**
 * detmath — deterministic scalar transcendentals (WASM-everywhere M2a, doc/plans/wasm-everywhere.md).
 *
 * Validates that the Rust-libm-via-WASM path (a) is active in Node, (b) is CORRECT — agrees with the
 * engine's Math.* to a few ULP (both are ~correctly-rounded; the point is detmath is right, not that it
 * matches V8 bit-for-bit — it deliberately does NOT, that ULP gap IS the cross-engine nondeterminism we're
 * routing around), and (c) is deterministic (same input → exactly identical output).  Cross-engine
 * bit-identicality itself is measured by the determinism gate (Playwright V8 vs JSC), not here.
 */
import * as detmath from '../detmath';

function relDiff(a: number, b: number): number {
    if (a === b) return 0;
    return Math.abs(a - b) / Math.max(Math.abs(a), Math.abs(b), Number.MIN_VALUE);
}
const FEW_ULP = 1e-15;   // ≈ 4.5 ULP relative — tight enough to catch a wrong impl, loose enough for libm↔libm

describe('detmath — deterministic scalar transcendentals', () => {
    it('the wasm det-math path is active in Node (else these are just Math.* and prove nothing)', () => {
        expect(detmath.detMathDeterministic()).toBe(true);
    });

    it('exp agrees with Math.exp to a few ULP', () => {
        for (const x of [-700, -5, -1, -0.5, -1e-6, 0, 1e-8, 0.5, 1, 2, 5, 10, 100, 700]) {
            if (Number.isFinite(Math.exp(x))) expect(relDiff(detmath.exp(x), Math.exp(x))).toBeLessThan(FEW_ULP);
        }
    });

    it('log agrees with Math.log to a few ULP', () => {
        for (const x of [1e-300, 1e-8, 1e-3, 0.5, 1, 2, 10, 1e6, 1e300]) {
            expect(relDiff(detmath.log(x), Math.log(x))).toBeLessThan(FEW_ULP);
        }
    });

    it('log1p / expm1 agree with Math.* to a few ULP (incl. the near-0 regime they exist for)', () => {
        for (const x of [-0.9, -1e-3, -1e-9, 0, 1e-12, 1e-6, 0.5, 5]) {
            expect(relDiff(detmath.log1p(x), Math.log1p(x))).toBeLessThan(FEW_ULP);
            expect(relDiff(detmath.expm1(x), Math.expm1(x))).toBeLessThan(FEW_ULP);
        }
    });

    it('pow agrees with Math.pow to a few ULP', () => {
        for (const [b, e] of [[2, 10], [0.5, 3], [10, -2], [1.5, 2.7], [Math.E, 1.234], [3, 0.5]]) {
            expect(relDiff(detmath.pow(b, e), Math.pow(b, e))).toBeLessThan(FEW_ULP);
        }
    });

    it('the full transcendental set (trig/hyperbolic/log2/…) agrees with Math.* to a few ULP', () => {
        const unary: [keyof typeof detmath, (x: number) => number, number[]][] = [
            ['log2', Math.log2, [1e-8, 0.5, 1, 2, 8, 1e6]],
            ['log10', Math.log10, [1e-8, 0.5, 1, 10, 1000]],
            ['sin', Math.sin, [-3, -1, 0, 0.5, 1.5, 3, 6]],
            ['cos', Math.cos, [-3, -1, 0, 0.5, 1.5, 3, 6.28]],
            ['tan', Math.tan, [-1, -0.3, 0, 0.3, 1]],
            ['asin', Math.asin, [-0.9, -0.3, 0, 0.3, 0.9]],
            ['acos', Math.acos, [-0.9, -0.3, 0, 0.3, 0.9]],
            ['atan', Math.atan, [-5, -1, 0, 1, 5]],
            ['sinh', Math.sinh, [-2, -0.5, 0, 0.5, 2]],
            ['cosh', Math.cosh, [-2, -0.5, 0, 0.5, 2]],
            ['tanh', Math.tanh, [-2, -0.5, 0, 0.5, 2]],
            ['asinh', Math.asinh, [-3, -0.5, 0, 0.5, 3]],
            ['acosh', Math.acosh, [1, 1.5, 5, 100]],
            ['atanh', Math.atanh, [-0.9, -0.3, 0, 0.3, 0.9]],
            ['cbrt', Math.cbrt, [-27, -1, 0, 1, 8, 1000]],
        ];
        for (const [name, ref, xs] of unary) {
            const fn = detmath[name] as (x: number) => number;
            for (const x of xs) if (Number.isFinite(ref(x))) expect(relDiff(fn(x), ref(x))).toBeLessThan(FEW_ULP);
        }
        for (const [y, x] of [[1, 1], [-1, 1], [1, -1], [3, 4], [-2, -5]]) {
            expect(relDiff(detmath.atan2(y, x), Math.atan2(y, x))).toBeLessThan(FEW_ULP);
        }
        for (const [a, b] of [[3, 4], [5, 12], [0, 7], [1e-8, 1]]) {
            expect(relDiff(detmath.hypot(a, b), Math.hypot(a, b))).toBeLessThan(FEW_ULP);
        }
    });

    it('is deterministic: same input → EXACTLY identical output', () => {
        for (const x of [-5, -0.3, 1e-8, 0.7, 3.14, 42, 700]) {
            expect(detmath.exp(x)).toBe(detmath.exp(x));
            expect(detmath.log(Math.abs(x) + 1)).toBe(detmath.log(Math.abs(x) + 1));
            expect(detmath.pow(1.7, x)).toBe(detmath.pow(1.7, x));
        }
    });
});
