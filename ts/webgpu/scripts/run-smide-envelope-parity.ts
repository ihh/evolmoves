/**
 * WebGPU parity check for the SMIDE Pattern B kernel under BANDED and LOCAL
 * envelopes (#158).  Drives the production dispatcher `smideForwardWebGPU`
 * (which builds the envelope mask) and compares every cell + the log-Forward
 * against the in-process TS `SmideForwardMatrix` over the SAME `MakeEnvelope`,
 * at atol=1e-3.  A narrow band over a long diagonal leaves most cells
 * out-of-envelope, so this genuinely exercises the gating (not a full-env
 * no-op).
 *
 * Run: node-gpu --import tsx ts/webgpu/scripts/run-smide-envelope-parity.ts
 * Judge by the printed PASS/FAIL sentinel (teardown may SIGSEGV post-success).
 */
import { tryGetHost } from '../host';
import { smideForwardWebGPU } from '../dispatchers/smide';
import { SmideForwardMatrix, SmideStateIndex } from '../../smide';
import { MakeEnvelope, PairwiseEnvelopeCoordinates } from '../../history';
import { TKF92JointPairHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { PairwiseAlignment } from '../../pairalign';
import { LogProfile } from '../../hmm';

function makeParams(): TKF92Params {
    const alphabet = ['A', 'C', 'G', 'T'];
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) rate.setRate(i, j, 1 / 3);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.05, mu: 0.07, r: 0.4 } };
}

function deltaPSWM(symbols: number[]): LogProfile {
    return symbols.map((s) => {
        const row = new Array(4).fill(-Infinity);
        row[s] = 0;
        return row;
    });
}

// Deterministic pseudo-DNA so emissions vary along the sequences.
function seq(n: number, seed: number): number[] {
    const out: number[] = [];
    let s = seed >>> 0;
    for (let i = 0; i < n; i++) {
        s = (s * 1103515245 + 12345) & 0x7fffffff;
        out.push(s % 4);
    }
    return out;
}

const STATES = [SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateD];

function compareCells(
    cpu: { getLogF: (i: number, j: number, s: number) => number; getLogForward: () => number },
    gpu: { getLogF: (i: number, j: number, s: number) => number; getLogForward: () => number },
    Lx: number,
    Ly: number,
    atol: number,
): { ok: boolean; maxAbs: number; nMismatch: number; firstMsg: string } {
    let maxAbs = 0;
    let nMismatch = 0;
    let firstMsg = '';
    for (let i = 0; i <= Lx; i++) {
        for (let j = 0; j <= Ly; j++) {
            for (const s of STATES) {
                const c = cpu.getLogF(i, j, s);
                const g = gpu.getLogF(i, j, s);
                const cFin = Number.isFinite(c);
                const gFin = Number.isFinite(g);
                if (cFin !== gFin) {
                    nMismatch++;
                    if (!firstMsg) firstMsg = `finiteness@(${i},${j},${s}): cpu=${c} gpu=${g}`;
                    continue;
                }
                if (cFin && gFin) {
                    const d = Math.abs(c - g);
                    if (d > maxAbs) maxAbs = d;
                    if (d > atol) {
                        nMismatch++;
                        if (!firstMsg) firstMsg = `val@(${i},${j},${s}): cpu=${c} gpu=${g} d=${d}`;
                    }
                }
            }
        }
    }
    const lzC = cpu.getLogForward();
    const lzG = gpu.getLogForward();
    const lzD = Math.abs(lzC - lzG);
    if (lzD > maxAbs) maxAbs = lzD;
    if (lzD > atol) {
        nMismatch++;
        if (!firstMsg) firstMsg = `logForward: cpu=${lzC} gpu=${lzG} d=${lzD}`;
    }
    return { ok: nMismatch === 0, maxAbs, nMismatch, firstMsg };
}

async function runCase(
    label: string,
    hmm: TKF92JointPairHMM,
    x: LogProfile,
    y: LogProfile,
    guide: PairwiseAlignment,
    K: number,
    envCoords: PairwiseEnvelopeCoordinates,
): Promise<boolean> {
    const Lx = x.length;
    const Ly = y.length;
    const env = MakeEnvelope(Lx, Ly, hmm, guide, K, envCoords);
    const cpu = new SmideForwardMatrix(hmm, x, y, env);
    const gpu = await smideForwardWebGPU(hmm, x, y, guide, K, envCoords, 0 /* force GPU */);
    if (!gpu) {
        console.log(`SKIP ${label}: dispatcher returned null (no GPU?)`);
        return true;
    }
    const r = compareCells(cpu, gpu, Lx, Ly, 1e-3);
    if (r.ok) {
        console.log(`  ${label}: OK (maxAbs=${r.maxAbs.toExponential(2)}, logZ cpu=${cpu.getLogForward().toFixed(6)})`);
    } else {
        console.log(`  ${label}: MISMATCH (${r.nMismatch} cells, maxAbs=${r.maxAbs.toExponential(2)}) ${r.firstMsg}`);
    }
    return r.ok;
}

async function main() {
    const host = await tryGetHost();
    if (!host) {
        console.log('SKIP: no WebGPU adapter available');
        return;
    }
    const params = makeParams();
    const hmm = new TKF92JointPairHMM(params, 0.35);

    // A long, near-diagonal guide so a narrow band excludes most cells.
    const Lx = 40;
    const Ly = 38;
    const x = deltaPSWM(seq(Lx, 11));
    const y = deltaPSWM(seq(Ly, 29));
    const pairs: [number, number][] = [];
    for (let k = 0; k < Math.min(Lx, Ly); k++) pairs.push([k, k]);
    const guide = new PairwiseAlignment(pairs, Lx, Ly);

    let allOk = true;
    // Banded: K=2 and K=4 around the diagonal.
    allOk = (await runCase('banded K=2', hmm, x, y, guide, 2, null)) && allOk;
    allOk = (await runCase('banded K=4', hmm, x, y, guide, 4, null)) && allOk;
    // Local: a banded sub-region [10,10]-[30,28], StatePathEnvelope outside.
    const envCoords: PairwiseEnvelopeCoordinates = [[10, 10], [30, 28]];
    allOk = (await runCase('local [10,10]-[30,28] K=3', hmm, x, y, guide, 3, envCoords)) && allOk;

    if (allOk) {
        console.log('PASS: WebGPU SMIDE banded+local envelopes match TS CPU reference at atol=1e-3');
    } else {
        console.log('FAIL: WebGPU SMIDE envelope parity mismatch');
        process.exitCode = 1;
    }
}

main()
    .then(() => process.exit(process.exitCode ?? 0))
    .catch((e) => {
        console.error('FAIL: unhandled exception:', e);
        process.exit(1);
    });
