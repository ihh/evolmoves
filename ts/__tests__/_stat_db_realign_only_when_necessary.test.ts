/**
 * F2.10 Part 1 — detailed-balance gate for the `realignOnlyWhenNecessary` downgrade
 * (`\secref{minimalrealignenvelope}`).
 *
 * The DB-safety claim: turning the flag ON makes a realigning single-target Mode-1 move
 * (NNIA / PGA) DOWNGRADE to its non-realigning sibling (NNI / PG) whenever the sampled
 * attachment's pendant homology is fully cross-topology-persistent.  PG/NNI are already
 * DB-validated, so the downgraded move adds no new acceptance math.  The subtle worry is a
 * FORWARD/REVERSE ASYMMETRY of the persistence predicate (the `~30×` local-envelope footgun
 * class): if the forward downgrades but the matched reverse does not, the composite chain
 * could violate DB.  This gate settles it EMPIRICALLY on a genuinely MIXED fixture (about
 * half the attachments persistent, half not — the interesting regime; a fully-gapless
 * fixture downgrades 100% and only re-tests the NNI gate).
 *
 * Method = the `_stat_db_nni` flux-balance gate (continuous branch lengths ⇒ flux, not an
 * exact oracle): bin by the canonical (topology ⊕ alignment) key, require per-pair accepted-
 * count symmetry `max |log(n_ij/n_ji)| < 0.5` over the reliable pairs.  Run with the flag ON.
 * Non-vacuity is pinned separately: the start fixture must have BOTH persistent and
 * non-persistent attachments (so the flag actually mixes PG and PGA).
 *
 * Observed (seed 20260710, 50k iter): flag OFF maxDev 0.247 / flag ON maxDev 0.246 — the
 * downgrade is DB-neutral; the flag ON visits fewer distinct alignment micro-states (skipping
 * the no-op realigns), a benign efficiency gain.  With DB confirmed, the flag DEFAULTS ON as of
 * 2026-07-10 (toggle off with the CLI `--no-realign-only-when-necessary`).
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch, degree, GetTreeNodes } from '../tree';
import {
    reattachMTM, neighboursOf, enumerateAttachmentCandidates, allMatchesPersistent,
} from '../mcmc-runner';
import { mersenneTwisterRNG, forkRng } from '../rng';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function collectLeaves(h: History, s: number, b: number, ls: Set<number>): Set<number> {
    const res = new Set<number>(); const vis = new Set<number>([b]); const st = [s];
    while (st.length) {
        const nd = st.pop()!; if (vis.has(nd)) continue; vis.add(nd); if (ls.has(nd)) res.add(nd);
        for (const bk of h.tree) { const [a, c] = parseBranch(bk); if (a === nd && !vis.has(c)) st.push(c); if (c === nd && !vis.has(a)) st.push(a); }
    }
    return res;
}
function topoKey(h: History, ls: Set<number>): string {
    const bp: string[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const la = [...collectLeaves(h, a, b, ls)].sort((p, q) => p - q).join(',');
        const lb = [...collectLeaves(h, b, a, ls)].sort((p, q) => p - q).join(',');
        bp.push(la < lb ? `${la}|${lb}` : `${lb}|${la}`);
    }
    bp.sort(); return bp.join(';');
}
function alnKey(h: History, lm: Map<string, number>): string {
    const msa = BuildMSA(h); const cur = new Array(lm.size).fill(0); const parts: string[] = [];
    for (const col of msa) {
        const sub: number[] = [];
        for (const [nm, idx] of lm) { const nd = h.nodeName.nameToNode.get(nm); if (nd !== undefined && col.has(nd)) sub.push(idx); }
        sub.sort((a, b) => a - b);
        if (sub.length >= 2) parts.push(sub.map(d => `${d}:${cur[d]}`).join(','));
        for (const d of sub) cur[d]++;
    }
    return parts.join('|');
}

// Unrooted 6-leaf trifurcating-R fixture (2(n-3)=6 NN interchanges ⇒ real topology mixing),
// within-pair-identical leaves (peaks on the cherry resolutions) — but WITH GAPS so ~half the
// attachments are cross-topology-persistent (downgrade) and half are not (realign).
const NEWICK = '((A:0.5,B:0.5)P:0.4,(C:0.5,D:0.5)Q:0.4,(E:0.5,F:0.5)S:0.4)R;';
const MSA = new Map([
    ['A', '01-10'], ['B', '01-10'], ['C', '1010-'], ['D', '1010-'], ['E', '00-11'], ['F', '00-11'],
    ['P', '01-10'], ['Q', '1010-'], ['S', '00-11'], ['R', '01-10'],
]);
const LEAF_NAMES = ['A', 'B', 'C', 'D', 'E', 'F'];

function fixture(): { h0: History; leafMap: Map<string, number>; leafSet: Set<number>; params: TKF92Params } {
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(0.08, 0.11, 0.37, alphabet);
    const h0 = parseTreeAndMSA(NEWICK, MSA, alphabet).history;
    const leafMap = new Map(LEAF_NAMES.map((n, i) => [n, i] as [string, number]));
    const leafSet = new Set<number>();
    for (const n of LEAF_NAMES) leafSet.add(h0.nodeName.nameToNode.get(n)!);
    return { h0, leafMap, leafSet, params };
}

describe('DB gate for the realignOnlyWhenNecessary downgrade (mixed-gap 6-leaf fixture)', () => {
    it('is non-vacuous: the fixture has BOTH persistent and non-persistent attachments', () => {
        const { h0 } = fixture();
        let total = 0, persistent = 0;
        for (const j of GetTreeNodes(h0.tree)) {
            if (degree(j, h0.tree) < 3) continue;
            const nbrs = neighboursOf(j, h0.tree);
            for (const x of nbrs) {
                for (const c of enumerateAttachmentCandidates(h0.tree, j, x, nbrs, false)) {
                    total++;
                    if (allMatchesPersistent(h0, { i: c.i, j, k: c.k, l: c.l, n: c.n, x })) persistent++;
                }
            }
        }
        // Both regimes present ⇒ the flag genuinely mixes PG (downgrade) and PGA (realign).
        expect(persistent).toBeGreaterThan(0);
        expect(persistent).toBeLessThan(total);
    });

    it('NNIA chain with realignOnlyWhenNecessary ON satisfies detailed balance', async () => {
        const { h0, leafMap, leafSet, params } = fixture();
        const seed = Number(process.env.RONW_DB_SEED) || 20260710;
        const numIter = Number(process.env.RONW_DB_ITERS) || 60000;
        const rng = mersenneTwisterRNG(seed);
        const flatPrior = () => 0;

        const timeIn = new Map<string, number>();
        const accepted = new Map<string, number>();
        let h = h0;
        let key = `${topoKey(h, leafSet)}::${alnKey(h, leafMap)}`;
        let acceptedTotal = 0;
        for (let it = 0; it < numIter; it++) {
            timeIn.set(key, (timeIn.get(key) ?? 0) + 1);
            const out = await reattachMTM(forkRng(rng), h, params, Infinity, flatPrior, Infinity, {
                realign: true, K: 1, pendant: 'inherited', attach: 'nn',
                realignOnlyWhenNecessary: true,   // <-- the flag under test, forced ON
            });
            if (out.accepted) {
                const pk = `${topoKey(out.h_prime, leafSet)}::${alnKey(out.h_prime, leafMap)}`;
                if (pk !== key) accepted.set(`${key}=>${pk}`, (accepted.get(`${key}=>${pk}`) ?? 0) + 1);
                h = out.h_prime; key = pk; acceptedTotal++;
            }
        }
        timeIn.set(key, (timeIn.get(key) ?? 0) + 1);

        const top = [...timeIn.entries()].sort((a, b) => b[1] - a[1]).slice(0, 16).map(e => e[0]);
        const minCount = 20;
        const devs: number[] = [];
        for (let i = 0; i < top.length; i++) for (let j = i + 1; j < top.length; j++) {
            const nij = accepted.get(`${top[i]}=>${top[j]}`) ?? 0;
            const nji = accepted.get(`${top[j]}=>${top[i]}`) ?? 0;
            if (nij >= minCount && nji >= minCount) devs.push(Math.abs(Math.log(nij / nji)));
        }
        const maxDev = devs.reduce((m, x) => Math.max(m, x), 0);
        // eslint-disable-next-line no-console
        console.log(`\n=== realignOnlyWhenNecessary DB gate: ${numIter} iter, seed=${seed} ===`);
        // eslint-disable-next-line no-console
        console.log(`accepted=${acceptedTotal}, states=${timeIn.size}, reliablePairs=${devs.length}, maxDev=${maxDev.toFixed(3)}`);

        expect(acceptedTotal).toBeGreaterThan(100);
        expect(devs.length).toBeGreaterThan(0);          // must actually mix topologies
        expect(maxDev).toBeLessThan(0.5);                // the flux-balance DB gate
    }, 3600000);
});
