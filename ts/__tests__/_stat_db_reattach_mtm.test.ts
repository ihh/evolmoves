/**
 * Detailed-balance gates for the unified reattachMTM move (realign=\pgamtm, w_z weight).
 *
 * Gate 1 (K=1, inherited pendant): the production reattachMTM reproduces the
 *   single-try PGAMTM validated in _stat_db_pga_mtm_wz (flat prior).
 * Gate 2 (K>1, resampled pendant): the NEW length-tuple MTM under the w_z weight
 *   (the K>1 reference set: home stratum + K−1 reverse trials), proper Exp prior.
 *
 * Model-independent flux check: flux(i→j) ≈ flux(j→i) at stationarity.  Fixture is
 * NON-DEGENERATE (divergent length-5 sequences, high indel) so the path-lifts are
 * frequently < 1 — the regime where w_z's augmented-target product-lift differs
 * from the fibre density (verifier W4); a trivial-lift fixture would pass vacuously.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch } from '../tree';
import { reattachMTM, ReattachOpts } from '../mcmc-runner';
import { mersenneTwisterRNG, forkRng } from '../rng';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const kk = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let a = 0; a < kk; a++) for (let b = 0; b < kk; b++) if (a !== b) Q.setRate(a, b, 1 / kk);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}
function collectLeavesViaDFS(h: History, start: number, blocked: number, leafSet: Set<number>): Set<number> {
    const result = new Set<number>(); const visited = new Set<number>([blocked]); const stack = [start];
    while (stack.length > 0) {
        const node = stack.pop()!; if (visited.has(node)) continue; visited.add(node);
        if (leafSet.has(node)) result.add(node);
        for (const bk of h.tree) { const [a, b] = parseBranch(bk);
            if (a === node && !visited.has(b)) stack.push(b); if (b === node && !visited.has(a)) stack.push(a); }
    }
    return result;
}
function topologyKey(h: History, leafSet: Set<number>): string {
    const bips: string[] = [];
    for (const bk of h.tree) { const [a, b] = parseBranch(bk);
        const la = [...collectLeavesViaDFS(h, a, b, leafSet)].sort((p, q) => p - q).join(',');
        const lb = [...collectLeavesViaDFS(h, b, a, leafSet)].sort((p, q) => p - q).join(',');
        bips.push(la < lb ? `${la}|${lb}` : `${lb}|${la}`); }
    bips.sort(); return bips.join(';');
}
function alignmentKey(h: History, leafMap: Map<string, number>): string {
    const msa = BuildMSA(h); const cursor = new Array(leafMap.size).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    for (const col of msa) { const subset: number[] = [];
        for (const [name, idx] of leafMap.entries()) { const node = h.nodeName.nameToNode.get(name);
            if (node !== undefined && col.has(node)) subset.push(idx); }
        subset.sort((a, b) => a - b);
        if (subset.length >= 2) matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        for (const d of subset) cursor[d] += 1; }
    return multiLeafMatchKey(matches);
}
/** Canonical (bipartition → binned length) signature.  Keying each branch by the bipartition it
 *  induces (NOT the raw node ids, which are not canonical across regrafts) + its length rounded to
 *  `binWidth` makes two states that share a topology+alignment but differ in a branch length DISTINCT
 *  — so a pendant/offset-LENGTH sampling bias shows up as a flux imbalance between length bins within
 *  a topology, instead of being marginalized away by lumping ([[db-branch-length-must-be-a-state]]). */
function branchLengthKey(h: History, leafSet: Set<number>, binWidth: number): string {
    const parts: string[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const la = [...collectLeavesViaDFS(h, a, b, leafSet)].sort((p, q) => p - q).join(',');
        const lb = [...collectLeavesViaDFS(h, b, a, leafSet)].sort((p, q) => p - q).join(',');
        const bip = la < lb ? `${la}|${lb}` : `${lb}|${la}`;
        const ell = h.branchLength.get(bk) ?? 0;
        parts.push(`${bip}=${Math.round(ell / binWidth)}`);
    }
    parts.sort();
    return parts.join(';');
}
function stateKey(h: History, leafMap: Map<string, number>, leafSet: Set<number>, lenBin?: number): string {
    const base = `${topologyKey(h, leafSet)}::${alignmentKey(h, leafMap)}`;
    return lenBin === undefined ? base : `${base}::${branchLengthKey(h, leafSet, lenBin)}`;
}

const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(0.25, 0.30, 0.5, alphabet);
function makeH0(): History {
    return parseTreeAndMSA('((A:0.4,B:0.4)P:0.3,(C:0.4,D:0.4)Q:0.3)R;', new Map([
        ['A', '01010'], ['B', '10101'], ['C', '00110'], ['D', '11001'],
        ['P', '*****'], ['Q', '*****'], ['R', '*****'],
    ]), alphabet).history;
}
const leafMap = new Map([['A', 0], ['B', 1], ['C', 2], ['D', 3]]);

async function runDB(opts: ReattachOpts, prior: (h: History) => number, seed: number, numIter: number, lenBin?: number, topK = 12) {
    const h0 = makeH0();
    const leafSet = new Set<number>();
    for (const name of ['A', 'B', 'C', 'D']) leafSet.add(h0.nodeName.nameToNode.get(name)!);
    const rng = mersenneTwisterRNG(seed);
    const timeInState = new Map<string, number>();
    const accepted = new Map<string, number>();
    let attempted = 0, acceptedTotal = 0;
    let h = h0; let currentKey = stateKey(h, leafMap, leafSet, lenBin);
    for (let iter = 0; iter < numIter; iter++) {
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
        attempted++;
        const out = await reattachMTM(forkRng(rng), h, params, Infinity, prior, Infinity, opts);
        if (out.accepted) {
            const proposedKey = stateKey(out.h_prime, leafMap, leafSet, lenBin);
            accepted.set(`${currentKey}→${proposedKey}`, (accepted.get(`${currentKey}→${proposedKey}`) ?? 0) + 1);
            h = out.h_prime; currentKey = proposedKey; acceptedTotal++;
        }
    }
    timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
    const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, topK).map(([key]) => key);
    const dbRatios: { nij: number; nji: number; ratio: number }[] = [];
    for (let ii = 0; ii < top.length; ii++) for (let jj = ii + 1; jj < top.length; jj++) {
        const nij = accepted.get(`${top[ii]}→${top[jj]}`) ?? 0;
        const nji = accepted.get(`${top[jj]}→${top[ii]}`) ?? 0;
        if (nij >= 30 && nji >= 30) dbRatios.push({ nij, nji, ratio: nij / Math.max(nji, 1) });
    }
    const maxDev = dbRatios.reduce((m, d) => Math.max(m, Math.abs(Math.log(d.ratio))), 0);
    return { attempted, acceptedTotal, distinctStates: timeInState.size, dbPairs: dbRatios.length, maxDev };
}

describe('reattachMTM detailed-balance gates (w_z weight, \\pgamtm)', () => {
    const seed = Number(process.env.REATTACH_DB_SEED) || 20260619;
    const numIter = Number(process.env.REATTACH_DB_ITERS) || 80000;

    it('Gate 1 — K=1, inherited pendant (single-try PGAMTM), flat prior', async () => {
        const opts: ReattachOpts = { realign: true, K: 1, pendant: 'inherited', attach: 'uniform' };
        const res = await runDB(opts, () => 0, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== reattachMTM K=1 inherited: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(100);
        if (res.dbPairs > 0) expect(res.maxDev).toBeLessThan(0.5);
    }, 3600000);

    it('Gate 2 — K=4, resampled pendant (length-MTM), proper Exp prior', async () => {
        const priorRate = 2.0;
        const prior = (h: History): number => {
            let s = 0; for (const bk of h.tree) s += Math.log(priorRate) - priorRate * h.branchLength.get(bk)!;
            return s;
        };
        const opts: ReattachOpts = { realign: true, K: 4, pendant: { sigma: 1.0 }, attach: 'uniform' };
        const res = await runDB(opts, prior, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== reattachMTM K=4 resample: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(100);
        if (res.dbPairs > 0) expect(res.maxDev).toBeLessThan(0.5);
    }, 3600000);

    // Gate 5 — the TIGHTENED length-resolved gate: the pendant LENGTH is a state coordinate.
    // Same K=4 resampled-pendant config as Gate 2, but the flux state includes the binned
    // (bipartition→length) signature, so states that share a topology+alignment but differ in a
    // branch length are DISTINCT.  A biased pendant/offset-length sampler that Gate 2 marginalized
    // away shows here as a flux imbalance between length bins within a topology
    // ([[db-branch-length-must-be-a-state]]).  More iterations + a wider top-K set because the
    // length-resolved state space is finer.
    // Gate 5 is SKIPPED: flux-balance is the WRONG tool for validating a CONTINUOUS-length sampler.
    // MEASURED (2026-07-14, 120k iters, bin=0.2): putting the binned pendant length in the state key
    // yields 31,004 distinct states ⇒ dbPairs=0 — the continuous length spreads visits so thin that NO
    // pair of states reaches ≥30 transitions each way, so the test is VACUOUS.  Coarsening the bin →
    // back to lumping (Gate 2, insufficient — marginalizes the length); millions of iters to get
    // statistics is impractical.  The correct validation is MARGINAL RECOVERY (compare the sampled
    // pendant-length distribution to an independent grid/IS reference — no paired-state statistics
    // needed, and it references the TARGET, not just reversibility).  TODO: build that.
    // ([[db-branch-length-must-be-a-state]]).
    it.skip('Gate 5 — length-resolved flux is VACUOUS; use marginal-recovery instead', async () => {
        const priorRate = 2.0;
        const prior = (h: History): number => {
            let s = 0; for (const bk of h.tree) s += Math.log(priorRate) - priorRate * h.branchLength.get(bk)!;
            return s;
        };
        const opts: ReattachOpts = { realign: true, K: 4, pendant: { sigma: 1.0 }, attach: 'uniform' };
        const res = await runDB(opts, prior, seed, 120000, 0.2, 40);
        console.log(`\n=== length-resolved (bin=0.2): states=${res.distinctStates} pairs=${res.dbPairs} (dbPairs=0 ⇒ vacuous) ===`);
    }, 3600000);

    it('Gate 3 — PGMTM (non-realigning, carried alignment), K=1, flat prior', async () => {
        // The carry-through guards restrict PGMTM to alignment-preservable moves, so
        // accept is lower than \pgamtm; DB must still hold among accepted transitions.
        const opts: ReattachOpts = { realign: false, K: 1, pendant: 'inherited', attach: 'uniform' };
        const res = await runDB(opts, () => 0, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== reattachMTM PGMTM K=1: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(50);
        if (res.dbPairs > 0) expect(res.maxDev).toBeLessThan(0.5);
    }, 3600000);

    it('Gate 4 — reach-d distance-weighted attach (asymmetric Z-ratio Hastings), K=1', async () => {
        // decay=0.5 makes the forward/reverse attachment normalizers Z_fwd ≠ Z_rev
        // (the candidate distance-profiles differ from the source vs the slid node),
        // so the log Z_fwd − log Z_rev term is genuinely active — a wrong sign would
        // break reversibility and show as a flux bias.  distanceWeightedAttachmentProposal
        // computes the EXACT ratio, so DB must hold.  NB: the per-state flux test
        // validates REVERSIBILITY, not which target a selection-potential reweights to
        // (a missing |S|-style factor stays reversible w.r.t. π·|S|); the Z-ratio's
        // correctness rests on the textbook M-H argument, and target-level validation
        // belongs to SBC-with-topology (#75).  See doc/proposals/mode1-degree2-suppression.md.
        const opts: ReattachOpts = { realign: true, K: 1, pendant: 'inherited', attach: { reach: Infinity, decay: 0.5 } };
        const res = await runDB(opts, () => 0, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== reattachMTM reachD K=1: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(50);
        if (res.dbPairs > 0) expect(res.maxDev).toBeLessThan(0.5);
    }, 3600000);
});
