/**
 * BMTR (\secref{batchreattach}) Increment 3 — WASM-f64 tier determinism / ledger firewall.
 *
 * batchReattachMTM adds NO new DP kernel: each candidate's realign-marginal Forward is a
 * plain pruneGraftAlignForward call whose SMIDE Forward + Felsenstein peel route through the
 * tier-selected async backend (WGSL > WASM > TS per the program-wide gpuPolicy).  So the
 * TS↔WASM↔WGSL kernel parity (atol 1e-12 / 1e-3) is INHERITED from the existing per-kernel
 * parity suites (wasm-parity, mcmc.test.ts) — BMTR introduces no new numerical surface.
 *
 * What IS BMTR-specific and worth pinning is the LEDGER firewall: under bitExactMode()
 * (gpuPolicy='neither' ⇒ the wasm-f64 audit tier) the move must be BYTE-IDENTICAL across two
 * independent runs — the "run N more, bit-exact" replay guarantee the ledger's wasm-f64 tier
 * rests on (ts/ledger/exec-mode.ts).  A non-determinism (Map-iteration-order dependence, a
 * parallel-reduction float wobble) would break that guarantee silently.
 */
import { batchReattachMTM, BmtrOpts } from '../mcmc-runner';
import { forkRng } from '../rng';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { bitExactMode } from '../ledger/exec-mode';
import { getGpuPolicyRaw, setGpuPolicy } from '../gpu-policy';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.1);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.02, mu: 0.021, r: 0.5 } };
}
function hist(): History {
    return parseTreeAndMSA('(((a:1,b:1)h:1,c:1)i:1,((d:1,e:1)j:1,f:1)k:1)g;', new Map([
        ['a', 'ACGTAC'], ['b', 'ACGTAC'], ['c', 'ACG-AC'], ['d', 'ACGTAC'], ['e', '-CGTAC'], ['f', 'ACGT-C'],
        ['h', '******'], ['i', '******'], ['j', '******'], ['k', '******'], ['g', '******'],
    ]), dna).history;
}
const expPrior = (h: History): number => { let s = 0; for (const l of h.branchLength.values()) s += -l; return s; };
function mkLCG(seed: number): () => number { let s = (seed >>> 0) || 1; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }
function f64hex(x: number): string {
    const b = new ArrayBuffer(8); new Float64Array(b)[0] = x; const u = new Uint8Array(b);
    let h = ''; for (let i = 0; i < 8; i++) h += u[i].toString(16).padStart(2, '0'); return h;
}
function outHex(o: { logHR?: number; accepted: boolean; h_prime: History }): string {
    const bl = [...o.h_prime.branchLength.entries()].sort((a, b) => a[0] - b[0]).map(([b, l]) => `${b}:${f64hex(l)}`).join(',');
    const tr = [...o.h_prime.tree].sort((a, b) => a - b).join('|');
    return `${o.accepted}|${f64hex(o.logHR ?? -Infinity)}|${tr}|${bl}`;
}

describe('BMTR WASM-f64 ledger determinism (Increment 3)', () => {
    let saved: ReturnType<typeof getGpuPolicyRaw>;
    beforeAll(() => { saved = getGpuPolicyRaw(); bitExactMode(); });
    afterAll(() => { setGpuPolicy(saved); });

    test('bitExactMode: two independent runs are BYTE-identical (the wasm-f64 replay guarantee)', async () => {
        const p = params(); const h = hist();
        const configs: BmtrOpts[] = [
            { realign: true, N: 1000, pendant: 'inherited', external: 'uniform' },              // exhaustive
            { realign: true, N: 2, pendant: 'inherited', external: 'carried', beta: 0.1 },       // subsampled carried
            { realign: true, N: 3, pendant: { sigma: 1.0 }, external: 'carried', beta: 0.1 },     // + resampled pendant
        ];
        for (const opts of configs) {
            for (let seed = 1; seed <= 12; seed++) {
                const a = await batchReattachMTM(forkRng(mkLCG(seed * 2654435761)), h, p, Infinity, expPrior, 500, opts);
                const b = await batchReattachMTM(forkRng(mkLCG(seed * 2654435761)), h, p, Infinity, expPrior, 500, opts);
                expect(outHex(b)).toBe(outHex(a));   // byte-identical replay
            }
        }
    });

    test('bitExactMode: logA is finite / accepts under the audit tier (sanity)', async () => {
        const p = params(); const h = hist();
        const opts: BmtrOpts = { realign: true, N: 1000, pendant: 'inherited', external: 'carried', beta: 0.1 };
        let finite = 0, accepts = 0;
        for (let seed = 1; seed <= 30; seed++) {
            const out = await batchReattachMTM(forkRng(mkLCG(seed * 40503)), h, p, Infinity, expPrior, 500, opts);
            if (out.logHR !== undefined && Number.isFinite(out.logHR)) finite++;
            if (out.accepted) accepts++;
        }
        expect(finite).toBeGreaterThan(15);
        expect(accepts).toBeGreaterThan(0);
    });
});
