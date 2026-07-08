/**
 * M3b Phase B primitive: `batchedDeferredWeights` (N candidates, shared descendant, batched pendant
 * Forward) is bit-identical to N separate `deferredReattachWeightFromSplit` calls — the parity oracle
 * for swapping the TS-loop batch Forward for the WASM/GPU batched dispatch (inc-5).  Uses REAL sampled
 * midpoints (via pruneGraftDeferredForward) on a gappy fixture, so the ancestors have varying lengths.
 */
import { pruneGraftDeferredForward } from '../mcmc';
import { batchedDeferredWeights, deferredReattachWeightFromSplit } from '../reattach-marginal';
import { enumerateAttachmentCandidates, neighboursOf } from '../mcmc-runner';
import { forkRng } from '../rng';
import { parseTreeAndMSA, History, DeleteBranch } from '../history';
import { GetTreeNodes, degree, makeBranchKey } from '../tree';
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

test('batchedDeferredWeights == N × deferredReattachWeightFromSplit (bit-identical)', async () => {
    const p = params(); const h = gappy();
    const internal = [...GetTreeNodes(h.tree)].filter(v => degree(v, h.tree) >= 3);
    // Gather several REAL sampled splits sharing ONE prune (same j, x, hx) — the batch the move forms.
    const j = internal[0];
    const nbrs = neighboursOf(j, h.tree);
    const x = nbrs.find(nb => degree(nb, h.tree) === 1)!;
    const cands = enumerateAttachmentCandidates(h.tree, j, x, nbrs, false);
    const splits: { h_m: History; l_mx: number }[] = []; let hx!: History; let seed = 1;
    for (const c of cands) {
        const rng = forkRng(mkLCG(seed++ * 2654435761));
        const lTarget = h.branchLength.get(makeBranchKey(c.l, c.n))!;
        const l_mx = h.branchLength.get(makeBranchKey(j, x))!;
        const bd = await pruneGraftDeferredForward(rng, c.i, j, x, c.l, c.n, h, 0.4 * lTarget, l_mx, p);
        if (!bd.valid) continue;
        const [h_m, hxk] = DeleteBranch(j, x, bd.h_prime);
        splits.push({ h_m, l_mx }); hx = hxk;
    }
    expect(splits.length).toBeGreaterThan(2);

    const batched = await batchedDeferredWeights(splits, hx, j, x, p);
    for (let k = 0; k < splits.length; k++) {
        const single = await deferredReattachWeightFromSplit(splits[k].h_m, hx, j, x, splits[k].l_mx, p);
        expect(batched[k].deferredWeight).toBe(single.deferredWeight);       // bit-identical (same TS Forward)
        expect(batched[k].getLogForward).toBe(single.getLogForward);
        expect(batched[k].mInvisibleSub).toBe(single.mInvisibleSub);
    }
});
