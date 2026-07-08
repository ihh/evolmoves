/**
 * BMTR (\secref{batchreattach}) Increment 9 — N-candidate trajectory logging.
 *
 * batchReattachMTM populates `MoveOutcome.reattachTrace` (the same ReattachTrace the
 * neural-proposal logger consumes) ONLY under `logTrajectory:true` with the carried
 * external proposal.  Unlike reattachMTM (whose trace carries a SINGLE selected branch
 * among the policy's candidates), BMTR's trace carries the WHOLE candidate-branch set
 * (`candBranches`), their g-selection logits (`logWs`), and the chosen index — the N
 * real branches, not one.
 *
 * Contracts:
 *  (1) OFF (default) ⇒ trace undefined ⇒ the chain is bit-identical (the trace is a
 *      pure read-out of already-computed logits + the selection index; no extra rng).
 *  (2) ON ⇒ a well-formed trace: candBranches index-aligned with logWs, chosenIdx in
 *      range, and (subsampled carried) the chosen branch is the one that produced h'.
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
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.1);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}
function hist(): History {
    return parseTreeAndMSA('(((a:1,b:1)h:1,c:1)i:1,((d:1,e:1)j:1,f:1)k:1)g;', new Map([
        ['a', 'ACG'], ['b', 'ACG'], ['c', 'A-G'], ['d', 'ACG'], ['e', '-CG'], ['f', 'AC-'],
        ['h', '***'], ['i', '***'], ['j', '***'], ['k', '***'], ['g', '***'],
    ]), dna).history;
}
const expPrior = (h: History): number => { let s = 0; for (const l of h.branchLength.values()) s += -l; return s; };
function mkLCG(seed: number): () => number { let s = (seed >>> 0) || 1; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }
function f64hex(x: number): string {
    const b = new ArrayBuffer(8); new Float64Array(b)[0] = x; const u = new Uint8Array(b);
    let h = ''; for (let i = 0; i < 8; i++) h += u[i].toString(16).padStart(2, '0'); return h;
}
function outHex(o: { logHR?: number; h_prime: History }): string {
    const bl = [...o.h_prime.branchLength.entries()].sort((a, b) => a[0] - b[0]).map(([b, l]) => `${b}:${f64hex(l)}`).join(',');
    return `${f64hex(o.logHR ?? -Infinity)}|${bl}`;
}

describe('BMTR trajectory logging (Increment 9)', () => {
    test('logTrajectory OFF == ON is chain-bit-identical (pure read-out, no extra rng)', async () => {
        const p = params(); const h = hist();
        const base: BmtrOpts = { realign: true, N: 2, pendant: 'inherited', external: 'carried', beta: 0.1 };
        for (let seed = 1; seed <= 20; seed++) {
            const off = await batchReattachMTM(forkRng(mkLCG(seed * 2654435761)), h, p, Infinity, expPrior, 500, { ...base, logTrajectory: false });
            const on = await batchReattachMTM(forkRng(mkLCG(seed * 2654435761)), h, p, Infinity, expPrior, 500, { ...base, logTrajectory: true });
            expect(outHex(on)).toBe(outHex(off));       // bit-identical chain
            expect(off.reattachTrace).toBeUndefined();   // off ⇒ no trace
        }
    });

    test('ON ⇒ well-formed N-branch trace (candBranches ↔ logWs, chosenIdx in range)', async () => {
        const p = params(); const h = hist();
        const opts: BmtrOpts = { realign: true, N: 1000, pendant: 'inherited', external: 'carried', beta: 0.1, logTrajectory: true };
        let traced = 0, multiBranch = 0;
        for (let seed = 1; seed <= 40; seed++) {
            const out = await batchReattachMTM(forkRng(mkLCG(seed * 40503)), h, p, Infinity, expPrior, 500, opts);
            const tr = out.reattachTrace;
            if (tr === undefined) continue;              // early-reject prunes (x=degree-2 side) leave it unset
            traced++;
            expect(tr.candBranches.length).toBe(tr.logWs.length);
            expect(tr.candBranches.length).toBeGreaterThan(0);
            expect(tr.chosenIdx).toBeGreaterThanOrEqual(0);
            expect(tr.chosenIdx).toBeLessThan(tr.candBranches.length);
            expect(Number.isFinite(tr.logWs[tr.chosenIdx])).toBe(true);
            if (tr.candBranches.length > 1) multiBranch++;
        }
        expect(traced).toBeGreaterThan(10);
        expect(multiBranch).toBeGreaterThan(0);          // the point of BMTR: N>1 real branches, not one
    });

    test('uniform external leaves the trace undefined (no per-candidate logits worth logging)', async () => {
        const p = params(); const h = hist();
        const opts: BmtrOpts = { realign: true, N: 1000, pendant: 'inherited', external: 'uniform', logTrajectory: true };
        for (let seed = 1; seed <= 10; seed++) {
            const out = await batchReattachMTM(forkRng(mkLCG(seed * 7)), h, p, Infinity, expPrior, 500, opts);
            expect(out.reattachTrace).toBeUndefined();
        }
    });
});
