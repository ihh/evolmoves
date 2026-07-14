/**
 * DETAILED-BALANCE gate for the FULL-MATRIX rescaled-probspace SMIDE traceback
 * ({@link smideProbspaceForwardMatrixTraceback}) — the DROP-IN for the DEFAULT
 * (`forwardMemoryBudget = Infinity`) production traceback (the materialised-matrix walk),
 * as distinct from the D&C linear-space {@link smideProbspaceForwardTraceback} (window-3 note in
 * doc/findings/probspace-conversion-2026-07-13.md).
 *
 * (a) SAME-SEED PARITY vs the LOG full-matrix reference `new SmideForwardMatrix(...).traceback(rng)`:
 *     both reuse the identical `smideTraceback` backward walk, so for the SAME seeded rng they draw the
 *     identical categoricals (the per-cell Forward masses agree to ~1e-13) ⇒ the IDENTICAL path, and the
 *     reported logProb agrees to < 1e-8.  This is the strict gate — it proves the probspace arithmetic
 *     leaves every stochastic CHOICE (hence the sampling law + reverse density) unchanged, so wiring it
 *     into the full-matrix backing is DB-safe.
 * (b) logProb VALIDITY / forward-consistency: the reported logProb == logPathProb(path) − getLogForward
 *     (a valid conditional sampling density; ≤ 0), matching the SmideForwardMatrix invariant.
 */
import { SmideForwardMatrix, SmidePairHMM } from '../smide';
import { logPathProb } from '../hmm';
import { smideProbspaceForwardMatrixTraceback } from '../smide-probspace';
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { FullEnvelope } from '../envelope';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { LogProfile } from '../felsenstein';
import * as fs from 'fs';
import * as path from 'path';

function lcg(seed: number) { let s = seed >>> 0; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }
function randProfile(L: number, A: number, seed: number): LogProfile {
    const r = lcg(seed); const out: number[][] = [];
    for (let i = 0; i < L; i++) { const v = Array.from({ length: A }, () => r() + 0.02); const z = v.reduce((a, b) => a + b, 0); out.push(v.map(x => Math.log(x / z))); }
    return out;
}
function dnaParams(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']));
    const ex = [[0, 1, 0.3, 0.4], [1, 0, 0.5, 0.2], [0.3, 0.5, 0, 0.9], [0.4, 0.2, 0.9, 0]];
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, ex[i][j] * 0.25);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.06, mu: 0.065, r: 0.4 } };
}
const lg = JSON.parse(fs.readFileSync(path.join(__dirname, '__data__/lg.json'), 'utf8'));
const protParams: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.02, mu: 0.021, r: 0.5 } };

interface Fixture { name: string; hmm: SmidePairHMM; x: LogProfile; y: LogProfile; }
function fixtures(): Fixture[] {
    const out: Fixture[] = [];
    const dp = dnaParams();
    for (const [Lx, Ly] of [[6, 6], [10, 7], [4, 9]] as [number, number][]) {
        out.push({ name: `DNA ${Lx}x${Ly}`, hmm: new TKF92JointPairHMM(dp, 0.3), x: randProfile(Lx, 4, 11 + Lx), y: randProfile(Ly, 4, 91 + Ly) });
    }
    for (const [Lx, Ly] of [[8, 8], [12, 9]] as [number, number][]) {
        out.push({ name: `protein ${Lx}x${Ly}`, hmm: new TKF92JointPairHMM(protParams, 0.4), x: randProfile(Lx, 20, 3 + Lx), y: randProfile(Ly, 20, 71 + Ly) });
    }
    return out;
}

describe('full-matrix probspace traceback == log full-matrix traceback, SAME seed → identical path', () => {
    for (const fx of fixtures()) {
        test(`${fx.name}`, () => {
            const Lx = fx.x.length, Ly = fx.y.length;
            const env = FullEnvelope(Lx, Ly, fx.hmm.getNumStates());
            let mismatches = 0, total = 0, maxDlp = 0;
            for (let seed = 1; seed <= 40; seed++) {
                const logR = new SmideForwardMatrix(fx.hmm, fx.x, fx.y, env).traceback(lcg(1000 + seed));
                const psR = smideProbspaceForwardMatrixTraceback(fx.hmm, fx.x, fx.y, env, lcg(1000 + seed));
                total++;
                const eq = logR.path.length === psR.path.length && logR.path.every((s, k) => s === psR.path[k]);
                if (!eq) mismatches++;
                if (eq) maxDlp = Math.max(maxDlp, Math.abs(logR.logProb - psR.logProb));
            }
            // Aim for EXACT path parity; allow < 0.5% float-tie divergence with logProb still < 1e-6.
            expect(mismatches / total).toBeLessThan(0.005);
            expect(maxDlp).toBeLessThan(1e-8);
        });
    }
});

describe('full-matrix probspace traceback logProb is a valid conditional density', () => {
    test('logProb == logPathProb(path) − getLogForward, across seeds', () => {
        const fx = fixtures()[0];
        const Lx = fx.x.length, Ly = fx.y.length;
        const env = FullEnvelope(Lx, Ly, fx.hmm.getNumStates());
        const forward = new SmideForwardMatrix(fx.hmm, fx.x, fx.y, env).getLogForward();
        let maxErr = 0;
        for (let seed = 1; seed <= 30; seed++) {
            const r = smideProbspaceForwardMatrixTraceback(fx.hmm, fx.x, fx.y, env, lcg(500 + seed));
            const joint = logPathProb(fx.hmm as unknown as import('../hmm').PairHMM, r.path, fx.x, fx.y);
            maxErr = Math.max(maxErr, Math.abs(r.logProb - (joint - forward)));
            expect(r.logProb).toBeLessThanOrEqual(1e-9);
        }
        expect(maxErr).toBeLessThan(1e-8);
    });
});
