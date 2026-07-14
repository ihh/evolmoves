/**
 * M3b Phase B wiring — BIT-IDENTITY: the batched deferPendant forward loop (batchedDeferredWeights,
 * TS impl) produces the identical move trajectory to the per-candidate Phase A path, because
 * batchedDeferredWeights is bit-identical to N deferredReattachWeightFromSplit calls and the assembly
 * replicates reattachWeight's formula.  This test prints a trajectory FINGERPRINT (blKeys + logAs over
 * a fixed-seed chain); run it on the wired code AND on the pre-wiring commit (git stash) — the
 * fingerprints must match exactly.  (Also serves as a live-chain smoke + regression.)
 */
import { batchReattachMTM, BmtrOpts } from '../mcmc-runner';
import { forkRng } from '../rng';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.12);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.06, mu: 0.065, r: 0.4 } };
}
function gappy(): History {
    return parseTreeAndMSA('(((a:1,b:1)h:1,c:1)i:1,((d:1,e:1)m:1,f:1)k:1)g;', new Map([
        ['a', 'AC-GTA'], ['b', 'A-CGTA'], ['c', 'ACG-TA'], ['d', 'A-CGAT'], ['e', 'AC-GAT'], ['f', 'ACGT-A'],
        ['h', '******'], ['i', '******'], ['m', '******'], ['k', '******'], ['g', '******'],
    ]), dna).history;
}
function mkLCG(seed: number): () => number { let s = (seed >>> 0) || 1; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }
const expPrior = (h: History): number => { let s = 0; for (const l of h.branchLength.values()) s += -l; return s; };
function f64hex(x: number): string { const b = new ArrayBuffer(8); new Float64Array(b)[0] = x; return [...new Uint8Array(b)].map(v => v.toString(16).padStart(2, '0')).join(''); }
function blKey(h: History): string { return [...h.branchLength.entries()].sort((a, b) => a[0] - b[0]).map(([b, l]) => `${b}:${f64hex(l)}`).join(','); }

test('BIT-IDENTITY fingerprint: batched deferPendant trajectory (compare across git stash)', async () => {
    const p = params(); let h = gappy();
    const opts: BmtrOpts = { realign: true, N: 1000, pendant: 'inherited', external: 'uniform', deferPendant: true };
    const rng = forkRng(mkLCG(4242));
    const fp: string[] = [];
    for (let it = 0; it < 60; it++) {
        const out = await batchReattachMTM(rng, h, p, Infinity, expPrior, 500, opts);
        fp.push(`${out.accepted ? 'A' : 'r'}|${out.logHR === undefined ? 'X' : (out.logHR as number).toFixed(10)}`);
        if (out.accepted) h = out.h_prime;
    }
    fp.push(`FINAL:${blKey(h)}`);
    const hash = f64hex(fp.join(';').split('').reduce((a, c) => (a * 31 + c.charCodeAt(0)) % 1e15, 7));
    // eslint-disable-next-line no-console
    console.log(`FINGERPRINT ${fp.join(';').length}chars hash=${hash}`);
    expect(fp.length).toBe(61);
    // Bit-identity regression: this fingerprint == the pre-wiring Phase A path (originally verified
    // via git stash, both f080dd86d7b80843).  A change here means the batched wiring diverged from the
    // DB-validated move.  RE-BASELINED 2026-07-14 (f080dd86→20cfddb5): the candidate enumeration now
    // iterates in CANONICAL (sorted-BranchKey) order — the checkpoint/resume bit-identicality fix — which
    // re-labels the pickProportionalLog selection identically for BOTH the batched and Phase A paths (they
    // share enumerateAttachmentCandidates/timeValidEdges), so the invariant holds; only the absolute value
    // shifted.  Corroborated by batch-reattach-reduction (batched N=1 == reattachMTM K=1) still passing.
    expect(hash).toBe('20cfddb59006ff42');
});
