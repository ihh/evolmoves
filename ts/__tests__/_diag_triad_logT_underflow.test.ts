// Diagnostic for AS NaN at tiny branch lengths (task #99).
// Sweeps TriadHMM logT[Dm=9][IM=5] across (t_lm, t_mn) to see where the
// transition probability underflows to -Inf, and whether that matches the
// crash-site values (t_lm=2.09e-7, t_mn=7.76e-8).

import { TKF92Params, TriadHMM, TriadStateIndex } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { Real } from '../mathutil';

function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const alphabet = ['A','C','G','T'];
    const mapping = createDummyAlphabetMapping(alphabet);
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 1/4);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

describe('TriadHMM logT[Dm][IM] underflow diagnostic', () => {
    const params: TKF92Params = dnaParams(0.04, 0.05, 0.5);

    function logT_Dm_IM(t_lm: Real, t_mn: Real): Real {
        const triad = new TriadHMM(params, t_lm, t_mn);
        return triad.getLogTransition(TriadStateIndex.Dm, TriadStateIndex.IM);
    }

    it('reports logT[Dm→IM] across decreasing t scale', async () => {
        const scales = [1, 0.1, 0.01, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10];
        console.log('       t_lm            t_mn        logT[Dm→IM]');
        for (const s of scales) {
            const v = logT_Dm_IM(s, s);
            console.log(`  ${s.toExponential(2)}    ${s.toExponential(2)}      ${v}`);
        }
        // Also the exact crash values
        const v_crash = logT_Dm_IM(2.09e-7, 7.76e-8);
        console.log(`\n  Crash-site (t_lm=2.09e-7, t_mn=7.76e-8): logT[Dm→IM] = ${v_crash}`);
        expect(true).toBe(true); // diagnostic only
    });

    it('reports all transitions from Dm at the crash-site t', async () => {
        const t_lm = 2.09e-7;
        const t_mn = 7.76e-8;
        const triad = new TriadHMM(params, t_lm, t_mn);
        console.log(`At crash-site t_lm=${t_lm}, t_mn=${t_mn}, all transitions from state 9 (Dm):`);
        for (let j = 0; j < 13; j++) {
            const v = triad.getLogTransition(TriadStateIndex.Dm, j);
            console.log(`  Dm → ${TriadStateIndex[j].padEnd(3)} (${j}):  logT = ${v}`);
        }
        // Row sum sanity check
        let pSum = 0;
        for (let j = 0; j < 13; j++) {
            const v = triad.getLogTransition(TriadStateIndex.Dm, j);
            pSum += Math.exp(v);
        }
        console.log(`  Row sum (probability) from Dm = ${pSum} (should be 1.0)`);
        expect(true).toBe(true);
    });

    it('sweeps ratio at fixed t_lm to find where logT[Dm→IM] goes to -Inf', async () => {
        const t_lm = 2.09e-7;
        console.log(`Fixed t_lm = ${t_lm}, sweep t_mn / t_lm ratio:`);
        for (const ratio of [1.0, 0.5, 0.371, 0.371293, 0.3713, 0.3714, 0.4, 0.1, 1e-3, 2.0, 5.0]) {
            const t_mn = t_lm * ratio;
            const v = logT_Dm_IM(t_lm, t_mn);
            console.log(`  t_mn/t_lm = ${ratio}: t_mn=${t_mn.toExponential(3)}, logT[Dm→IM] = ${v}`);
        }
        expect(true).toBe(true);
    });

    it('sweeps ratio at larger t_lm=1e-3 for comparison', async () => {
        const t_lm = 1e-3;
        console.log(`Fixed t_lm = ${t_lm}, sweep t_mn / t_lm ratio:`);
        for (const ratio of [1.0, 0.5, 0.371, 0.371293, 0.3713, 0.3714, 0.4, 0.1, 1e-3, 2.0, 5.0]) {
            const t_mn = t_lm * ratio;
            const v = logT_Dm_IM(t_lm, t_mn);
            console.log(`  t_mn/t_lm = ${ratio}: t_mn=${t_mn.toExponential(3)}, logT[Dm→IM] = ${v}`);
        }
        expect(true).toBe(true);
    });

    it('fine sweep of symmetric t to find the underflow threshold', async () => {
        const ts = [1e-9, 5e-8, 1e-7, 1.5e-7, 1.8e-7, 1.9e-7, 1.95e-7, 1.99e-7, 2e-7, 2.05e-7, 2.09e-7, 2.5e-7, 5e-7, 1e-6];
        console.log('Symmetric t sweep, logT[Dm→IM]:');
        for (const t of ts) {
            const v = logT_Dm_IM(t, t);
            console.log(`  t=${t.toExponential(3)}  logT = ${v}`);
        }
        expect(true).toBe(true);
    });

    it('reports all transitions from Dm at a SAFE t for contrast', async () => {
        const t_lm = 1.0;
        const t_mn = 1.0;
        const triad = new TriadHMM(params, t_lm, t_mn);
        console.log(`At safe t=(1.0, 1.0), all transitions from state 9 (Dm):`);
        for (let j = 0; j < 13; j++) {
            const v = triad.getLogTransition(TriadStateIndex.Dm, j);
            console.log(`  Dm → ${TriadStateIndex[j].padEnd(3)} (${j}):  logT = ${v}`);
        }
        let pSum = 0;
        for (let j = 0; j < 13; j++) {
            const v = triad.getLogTransition(TriadStateIndex.Dm, j);
            pSum += Math.exp(v);
        }
        console.log(`  Row sum (probability) from Dm = ${pSum} (should be 1.0)`);
        expect(true).toBe(true);
    });
});
