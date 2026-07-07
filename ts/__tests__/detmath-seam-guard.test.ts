/**
 * det-math seam guard — the "lint rule" for the WASM-everywhere determinism program
 * (doc/plans/wasm-everywhere.md, M2).
 *
 * The ONLY cross-engine floating-point nondeterminism is the `Math.*` transcendentals: IEEE-754 does not
 * mandate correct rounding for exp/log/log1p/expm1/pow, so each JS engine's libm differs in the last ULP, and
 * a near-boundary Metropolis accept tipping on that ULP forks the accepted chain.  The fix is to route every
 * chain-affecting transcendental through the ONE deterministic seam `Util.{exp,log,log1p,expm1,pow}`
 * (ts/mathutil.ts → detmath → Rust-libm-via-WASM).  This guard is the enforcement: a raw
 * `Math.{exp,log,log1p,expm1,pow}(` reappearing in a chain-affecting module is a BUILD FAILURE, so a future
 * edit cannot silently re-open a nondeterminism hole (the cross-engine determinism gate is the empirical
 * backstop; this is the static one).
 *
 * The repo has no eslint; this jest scan is the equivalent, in the house style of the other source-scanning
 * guards (no-silent-reject-guards, mode2-move-guards).  A deliberate exception is marked with an
 * `eslint-disable no-restricted-properties` … `eslint-enable no-restricted-properties` region (honored here
 * even though eslint is not wired), e.g. the self-contained `RUtil` software-libm namespace in mathutil.ts.
 *
 * NOT banned (deliberately): `Math.{sqrt,min,max,floor,round,abs,sign,LN2,PI,…}` are IEEE-754
 * bit-identical/deterministic already; `Math.{sin,cos,tan,…}` are transcendental leaks too but are NOT on the
 * minimal accept path — they enter only via Box-Muller in not-yet-widened moves, and get their own det seam
 * when those configs are brought into the gate (there is no det-`cos` in the substrate yet).
 */
import * as fs from 'fs';
import * as path from 'path';

/** Modules whose transcendentals are on (or adjacent to) the minimal-config MCMC accept path and MUST route
 *  through the `Util.*` seam.  Widen this list as further configs are brought into the determinism gate. */
const GUARDED_MODULES = [
    'mathutil.ts',      // the seam definition itself (RUtil is an eslint-disable'd exception region)
    'tkf.ts',
    'hmm.ts',
    'felsenstein.ts',
    'mcmc.ts',
    'mcmc-runner.ts',
    'envelope.ts',
];

/** Raw transcendentals banned in chain-affecting code (each has a `Util.*` deterministic counterpart). */
const BANNED = /\bMath\.(exp|log|log1p|expm1|pow)\s*\(/;

/** Strip lines inside `eslint-disable no-restricted-properties` … `eslint-enable …` regions, plus single-line
 *  `eslint-disable-line` / `eslint-disable-next-line` opt-outs, so a documented exception is honored. */
function scanForBanned(source: string): { line: number; text: string }[] {
    const lines = source.split('\n');
    const hits: { line: number; text: string }[] = [];
    let disabled = false;
    let disableNext = false;
    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        if (/eslint-disable\b(?!-)/.test(line) && /no-restricted-properties/.test(line)) disabled = true;
        if (/eslint-enable\b/.test(line) && /no-restricted-properties/.test(line)) { disabled = false; continue; }
        const lineExempt = disableNext
            || (/eslint-disable-line/.test(line) && /no-restricted-properties/.test(line));
        disableNext = /eslint-disable-next-line/.test(line) && /no-restricted-properties/.test(line);
        if (disabled || lineExempt) continue;
        if (BANNED.test(line)) hits.push({ line: i + 1, text: line.trim() });
    }
    return hits;
}

describe('det-math seam guard — chain-affecting transcendentals route through Util.*', () => {
    for (const mod of GUARDED_MODULES) {
        test(`${mod} has no raw Math.{exp,log,log1p,expm1,pow}`, () => {
            const file = path.join(__dirname, '..', mod);
            const src = fs.readFileSync(file, 'utf8');
            const hits = scanForBanned(src);
            const detail = hits.map(h => `  ${mod}:${h.line}  ${h.text}`).join('\n');
            expect(hits.length === 0
                ? ''
                : `raw Math transcendental(s) on the accept path — use Util.* (the det-math seam):\n${detail}`,
            ).toBe('');
        });
    }

    test('the guard actually fires on a raw Math transcendental (self-test)', () => {
        expect(scanForBanned('const y = Math.log(x);').length).toBe(1);
        // one hit per offending LINE (two banned calls on two lines → two hits)
        expect(scanForBanned('const y = Math.exp(x);\nconst z = Math.pow(a, b);').length).toBe(2);
        // deterministic ops are allowed
        expect(scanForBanned('const y = Math.sqrt(x) + Math.max(a, b) + Math.LN2;').length).toBe(0);
        // Util.* is the seam, not a violation
        expect(scanForBanned('const y = Util.log(x);').length).toBe(0);
        // an eslint-disable region is honored
        expect(scanForBanned(
            '/* eslint-disable no-restricted-properties */\nconst y = Math.pow(2, n);\n/* eslint-enable no-restricted-properties */',
        ).length).toBe(0);
    });
});
