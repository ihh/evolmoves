/**
 * Is the per-residue odds factorization in SmideForwardMatrix exact for soft
 * PSWM profiles?  Reproduce EXACTLY what the code computes for a single match
 * cell — `oddsEmit(i,j)·E_D(i)·E_I(j)` where `oddsEmit = Σ_{κ,k} X[κ]·odds[κ][k]·Y[k]`,
 * `odds[κ][k] = e_M(κ,k)/(e_D(κ)·e_I(k))` — and compare to the LaTeX-direct match
 * emission `E_M = Σ_{κ,k} X[κ]·e_M(κ,k)·Y[k]`.  Done for protein LG (non-uniform π)
 * and DNA JC (uniform π), with raw and row-normalized soft profiles.
 *
 *   npx tsx diag-odds-emission.ts
 */
import { logSumExp } from '../../../mathutil';
import { TKF92JointPairHMM } from '../../../tkf';
import { SmideStateIndex } from '../../../smide';
import { seededRNG } from '../../../rng';

function emTables(hmm: TKF92JointPairHMM, A: number) {
    const logEmit = hmm.getLogEmissionFunction();
    const logSub: number[][] = [], logDel: number[] = [], logIns: number[] = [];
    for (let i = 0; i < A; i++) {
        logSub[i] = [];
        for (let j = 0; j < A; j++) logSub[i][j] = logEmit(SmideStateIndex.SmideStateM, i, j);
        logDel[i] = logEmit(SmideStateIndex.SmideStateD, i, null as any);
        logIns[i] = logEmit(SmideStateIndex.SmideStateI, null as any, i);
    }
    const logOdds: number[][] = logSub.map((row, i) => row.map((v, j) => v - logDel[i] - logIns[j]));
    return { logSub, logDel, logIns, logOdds };
}

// random soft log-profile row (length A), optionally row-normalized to sum 1
function softRow(rng: () => number, A: number, normalize: boolean): number[] {
    const lin = Array.from({ length: A }, () => 0.05 + rng()); // strictly positive
    const s = lin.reduce((a, b) => a + b, 0);
    const log = lin.map(v => Math.log(normalize ? v / s : v)); // un-normalized keeps Σ≠1
    return log;
}

function compare(label: string, params: any, A: number, normalize: boolean) {
    const hmm = new TKF92JointPairHMM(params, 0.3);
    const { logSub, logDel, logIns, logOdds } = emTables(hmm, A);
    const rng = seededRNG(123);
    let maxAbs = 0, sumAbs = 0, n = 0;
    for (let t = 0; t < 200; t++) {
        const X = softRow(rng, A, normalize), Y = softRow(rng, A, normalize);
        // CODE: oddsEmit = Σ_k (Σ_κ X[κ]+logOdds[κ][k]) + Y[k];  realized = oddsEmit + logE_D + logE_I
        const xOdds = Array.from({ length: A }, (_, k) => logSumExp(Array.from({ length: A }, (_, kap) => X[kap] + logOdds[kap][k])));
        const oddsEmit = logSumExp(xOdds.map((xo, k) => xo + Y[k]));
        const logE_D = logSumExp(X.map((x, kap) => x + logDel[kap]));
        const logE_I = logSumExp(Y.map((y, k) => y + logIns[k]));
        const codeMatch = oddsEmit + logE_D + logE_I;
        // DIRECT (LaTeX): E_M = Σ_{κ,k} X[κ] e_M(κ,k) Y[k]
        const directMatch = logSumExp(
            Array.from({ length: A }, (_, kap) => Array.from({ length: A }, (_, k) => X[kap] + logSub[kap][k] + Y[k])).flat()
        );
        const d = Math.abs(codeMatch - directMatch);
        maxAbs = Math.max(maxAbs, d); sumAbs += d; n++;
    }
    console.log(`${label.padEnd(34)} normalize=${normalize}:  mean|code-direct|=${(sumAbs / n).toFixed(4)}  max=${maxAbs.toFixed(4)} nats`);
}

async function main() {
    const { buildProteinTkfParams, buildDnaTkfParams } = await import('../recovery');
    const protein = buildProteinTkfParams(0.475, 0.5, 0.9);   // LG: NON-uniform π
    const dna = buildDnaTkfParams(0.1, 0.12, 0.4);            // K80: π is UNIFORM (1/4 each)
    console.log('# match emission: code (per-residue odds) vs LaTeX-direct.  0 nats = exact.');
    compare('PROTEIN LG (non-uniform pi)', protein, 20, false);
    compare('PROTEIN LG (non-uniform pi)', protein, 20, true);
    compare('DNA K80 (uniform pi)', dna, 4, false);
    compare('DNA K80 (uniform pi)', dna, 4, true);
}
main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
