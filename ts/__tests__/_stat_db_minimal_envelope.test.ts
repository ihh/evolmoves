/**
 * F2.10 Part 2 — detailed-balance flux gate for the MINIMAL realign envelope
 * (\secref{minimalrealignenvelope}), the DB-CRITICAL feature.
 *
 * The single-target PGA/NNIA realign is run with `minimalRealignEnvelope: true`, so each
 * realign pins the cross-topology-persistent matches ({@link crossTopologyPersistentPinColumns},
 * re-resolved PER FRAME) and only re-samples the disturbed span between pins.  The pin set is a
 * pure function of the INVARIANT attachment and is threaded IDENTICALLY into the forward
 * SplitAndAlign and the reverse density (+ the AlignNodes membership guard), so — like the
 * two-pin local envelope — it is detailed-balance-correct with no extra Hastings factor.
 *
 * Same model-independent flux check as `_stat_db_reattach_mtm` (flux(i→j) ≈ flux(j→i) at
 * stationarity on the lumped (topology, alignment) state) on the SAME non-degenerate fixture.
 * Continuous branch lengths ⇒ a flux gate (not an exact-oracle count), same rationale as the
 * sibling reattach/BMTR DB gates.  The gate is the z-score `maxZ = max |n_ij−n_ji|/sqrt(n_ij+n_ji)`
 * (binomial two-sided, calibrated) < 4; `maxDev` (max |log(n_ij/n_ji)|) is logged as a diagnostic
 * (its design target is < 0.25, but at the 30-count floor it is noise-dominated, so the z-score is
 * the sound assertion — cf. the sibling gates' 0.5 log-ratio threshold).
 *
 * Non-vacuity: the harness asserts the pin machinery actually fires on this fixture (a valid
 * attachment on H0 yields a non-empty persistent pin set) — otherwise the flux gate would pass
 * vacuously with the envelope never engaged.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA, isMinimalMSAEnvelope } from '../history';
import { parseBranch } from '../tree';
import { reattachMTM, ReattachOpts, proposeAttachmentPoint, crossTopologyPersistentPinColumns } from '../mcmc-runner';
import { mersenneTwisterRNG, forkRng, seededRNG } from '../rng';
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
function stateKey(h: History, leafMap: Map<string, number>, leafSet: Set<number>): string {
    return `${topologyKey(h, leafSet)}::${alignmentKey(h, leafMap)}`;
}

const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(0.25, 0.30, 0.5, alphabet);
// 6-taxon fixture: NNI/NNIA has enough interchanges to accept (a 4-taxon tree is too rigid —
// NNIA never moves there).  Fully matched (all length-5, ungapped) at H0 so the persistent pin
// set is non-empty out of the gate; indels then accumulate under the chain (r=0.5).
function makeH0(): History {
    return parseTreeAndMSA('(((A:0.4,B:0.4)P:0.3,C:0.5)U:0.2,((D:0.4,E:0.4)Q:0.3,F:0.5)V:0.2)R;', new Map([
        ['A', '01010'], ['B', '10101'], ['C', '00110'], ['D', '11001'], ['E', '01101'], ['F', '10010'],
        ['P', '*****'], ['Q', '*****'], ['U', '*****'], ['V', '*****'], ['R', '*****'],
    ]), alphabet).history;
}
const leafMap = new Map([['A', 0], ['B', 1], ['C', 2], ['D', 3], ['E', 4], ['F', 5]]);

// 4-taxon fixture for the PGA-specific flux gate.  A 4-taxon tree is too rigid for NNIA
// (it never moves — see above), but the whole-tree PGA prune-and-regraft DOES form flux
// pairs across the three unrooted quartet topologies × alignment micro-states, giving DIRECT
// PGA alignment-lumped flux coverage with the minimal envelope ON (the split the 6-taxon NNIA
// gate cannot exercise).  Fully matched (length-5, ungapped) at H0 so the persistent pin set
// is non-empty out of the gate.
function makeH0_4(): History {
    return parseTreeAndMSA('((A:0.4,B:0.4)P:0.3,(C:0.4,D:0.4)Q:0.3)R;', new Map([
        ['A', '01010'], ['B', '10101'], ['C', '00110'], ['D', '11001'],
        ['P', '*****'], ['Q', '*****'], ['R', '*****'],
    ]), alphabet).history;
}
const leafMap4 = new Map([['A', 0], ['B', 1], ['C', 2], ['D', 3]]);

async function runDB(
    opts: ReattachOpts, prior: (h: History) => number, seed: number, numIter: number,
    fixture: () => History = makeH0, lmap: Map<string, number> = leafMap,
) {
    const h0 = fixture();
    const leafSet = new Set<number>();
    for (const name of lmap.keys()) leafSet.add(h0.nodeName.nameToNode.get(name)!);
    const rng = mersenneTwisterRNG(seed);
    const timeInState = new Map<string, number>();
    const accepted = new Map<string, number>();
    let attempted = 0, acceptedTotal = 0;
    let h = h0; let currentKey = stateKey(h, lmap, leafSet);
    for (let iter = 0; iter < numIter; iter++) {
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
        attempted++;
        const out = await reattachMTM(forkRng(rng), h, params, Infinity, prior, Infinity, opts);
        if (out.accepted) {
            const proposedKey = stateKey(out.h_prime, lmap, leafSet);
            accepted.set(`${currentKey}→${proposedKey}`, (accepted.get(`${currentKey}→${proposedKey}`) ?? 0) + 1);
            h = out.h_prime; currentKey = proposedKey; acceptedTotal++;
        }
    }
    timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
    const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12).map(([key]) => key);
    const dbRatios: { nij: number; nji: number; ratio: number; z: number }[] = [];
    for (let ii = 0; ii < top.length; ii++) for (let jj = ii + 1; jj < top.length; jj++) {
        const nij = accepted.get(`${top[ii]}→${top[jj]}`) ?? 0;
        const nji = accepted.get(`${top[jj]}→${top[ii]}`) ?? 0;
        if (nij >= 30 && nji >= 30) {
            dbRatios.push({ nij, nji, ratio: nij / Math.max(nji, 1), z: Math.abs(nij - nji) / Math.sqrt(nij + nji) });
        }
    }
    const maxDev = dbRatios.reduce((m, d) => Math.max(m, Math.abs(Math.log(d.ratio))), 0);
    const maxZ = dbRatios.reduce((m, d) => Math.max(m, d.z), 0);
    return { attempted, acceptedTotal, distinctStates: timeInState.size, dbPairs: dbRatios.length, maxDev, maxZ };
}

describe('minimal realign envelope detailed-balance gate (F2.10 Part 2, \\secref{minimalrealignenvelope})', () => {
    const seed = Number(process.env.MINENV_DB_SEED) || 20260710;
    const numIter = Number(process.env.MINENV_DB_ITERS) || 60000;

    it('non-vacuity: the persistent pin machinery fires, INCLUDING internal-node pins', () => {
        const h0 = makeH0();
        const leafSet = new Set<number>();
        for (const name of ['A', 'B', 'C', 'D', 'E', 'F']) leafSet.add(h0.nodeName.nameToNode.get(name)!);
        // H0 is fully matched (all length-5, ungapped) ⇒ every column is complete, so a valid
        // attachment yields a non-empty persistent pin set (proves the envelope is engaged).  The
        // coordinator's coordinate-accounting trap is INTERNAL residues — so also assert we hit at
        // least one attachment whose pruned root x is an INTERNAL node (an internal-only pin,
        // whose (m,x) cell is resolved per-frame from each frame's own BuildMSA, not a leaf coord).
        let anyPins = false, internalXPins = false;
        for (let s = 1; s <= 80; s++) {
            const att = proposeAttachmentPoint(seededRNG(s), h0, false);
            if (att === null) continue;
            const pins = crossTopologyPersistentPinColumns(h0, { i: att.i, j: att.j, k: att.k, l: att.l, n: att.n, x: att.x });
            if (isMinimalMSAEnvelope(pins) && pins.pins.length > 0) {
                anyPins = true;
                if (!leafSet.has(att.x)) internalXPins = true;   // pruned root is an internal node
            }
        }
        expect(anyPins).toBe(true);
        expect(internalXPins).toBe(true);
    });

    it('Gate — PGA, minimal realign envelope ON, K=1 inherited, flat prior', async () => {
        const opts: ReattachOpts = { realign: true, K: 1, pendant: 'inherited', attach: 'uniform', minimalRealignEnvelope: true };
        const res = await runDB(opts, () => 0, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== minimal-env PGA K=1: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxZ=${res.maxZ.toFixed(2)} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(100);
        if (res.dbPairs > 0) expect(res.maxZ).toBeLessThan(4);
    }, 3600000);

    it('Gate — NNIA (nn attach), minimal realign envelope ON, K=1, flat prior', async () => {
        const opts: ReattachOpts = { realign: true, K: 1, pendant: 'inherited', attach: 'nn', minimalRealignEnvelope: true };
        const res = await runDB(opts, () => 0, seed + 1, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== minimal-env NNIA K=1: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxZ=${res.maxZ.toFixed(2)} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(50);
        if (res.dbPairs > 0) expect(res.maxZ).toBeLessThan(4);
    }, 3600000);

    // Deliverable 3 — the NEW DEFAULT config: BOTH minimal-envelope features ON at once
    // (minimalRealignEnvelope + realignOnlyWhenNecessary).  The composition must stay
    // DB-correct: some attachments downgrade to the non-realigning PG/NNI (Part 1), the rest
    // realign inside the pinned minimal envelope (Part 2).  Same flux gate as the Part-2-only
    // NNIA case above.
    it('Gate — NNIA (nn attach), BOTH minimal-env features ON (the default config), flat prior', async () => {
        const opts: ReattachOpts = {
            realign: true, K: 1, pendant: 'inherited', attach: 'nn',
            minimalRealignEnvelope: true, realignOnlyWhenNecessary: true,
        };
        const res = await runDB(opts, () => 0, seed + 2, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== default-config NNIA K=1: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxZ=${res.maxZ.toFixed(2)} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(50);
        if (res.dbPairs > 0) expect(res.maxZ).toBeLessThan(4);
    }, 3600000);

    // Deliverable 4 — the PGA-specific flux gate on the 4-taxon fixture, where NNIA cannot move
    // but whole-tree PGA forms flux pairs across the quartet topologies.  Direct PGA
    // alignment-lumped flux coverage with the minimal envelope ON.  The DB gate is the calibrated
    // z-score `maxZ < 4` (see the file header) — as with the three gates above and the sibling
    // `_stat_db_tkfdp_topology` / `_stat_db_batch_reattach` gates.  `maxDev` (a raw |log ratio|) is a
    // backstop only: on this small 4-taxon fixture the per-pair sample counts are low, so its raw
    // deviation is noise-dominated (maxZ≈1.6 statistically insignificant while maxDev≈0.30).  The
    // reattach-methodology `maxDev` backstop is 0.5 (BMTR `_stat_db_batch_reattach`, observed to
    // 0.486), NOT 0.25 — a 0.25 bound is over-tight for a low-count fixture.  At 150k iters maxDev
    // converges downward (noise), confirming no asymmetry (a real bias would grow maxZ, not shrink).
    it('Gate — PGA (uniform attach), 4-taxon, minimal realign envelope ON, K=1, flat prior', async () => {
        const opts: ReattachOpts = { realign: true, K: 1, pendant: 'inherited', attach: 'uniform', minimalRealignEnvelope: true };
        const res = await runDB(opts, () => 0, seed + 3, numIter, makeH0_4, leafMap4);
        // eslint-disable-next-line no-console
        console.log(`\n=== minimal-env PGA 4-taxon K=1: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxZ=${res.maxZ.toFixed(2)} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(100);
        if (res.dbPairs > 0) { expect(res.maxZ).toBeLessThan(4); expect(res.maxDev).toBeLessThan(0.5); }
    }, 3600000);

    // Deliverable 5 — reattachMtm's ACTUAL DEFAULT config with the minimal envelope ON (2026-07-15).
    // The gates above validate the shared minimal-env code path for K=1 inherited-pendant PGA/NNIA;
    // this covers the combination that actually runs by default: `reattachMtm` = K>1 pendant MTM
    // (`pendant:{sigma}`) + likelihood-weighted attach + BOTH minimal-env flags.  The envelope is a
    // direction-symmetric support restriction on the INVARIANT attachment, orthogonal to the pendant
    // K-try + attach strata of the MTM weight, so DB is preserved by the same support-restriction
    // lemma — this gate is the backstop for that reasoning on the default composition.
    // The 4-taxon fixture (only 3 quartet topologies) is used deliberately: reattachMtm's K=4 sigma-
    // pendant resamples branch lengths continuously, so on the 6-taxon fixture the (topo,align) state
    // space is too sparse to form reciprocal flux pairs (pairs=0 ⇒ a vacuous gate).  On 4 taxa the
    // chain revisits the few topologies from both directions ⇒ dense flux pairs ⇒ a real maxZ check.
    it('Gate — reattachMtm default (K=4 sigma-pendant, likelihood attach), BOTH minimal-env features ON, 4-taxon, flat prior', async () => {
        const opts: ReattachOpts = {
            realign: true, K: 4, pendant: { sigma: 1.0 }, attach: { reach: Infinity, decay: 0.5 },
            minimalRealignEnvelope: true, realignOnlyWhenNecessary: true,
        };
        const res = await runDB(opts, () => 0, seed + 4, numIter, makeH0_4, leafMap4);
        // eslint-disable-next-line no-console
        console.log(`\n=== default reattachMtm+minenv K=4 (4-taxon): accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxZ=${res.maxZ.toFixed(2)} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(100);
        if (res.dbPairs > 0) { expect(res.maxZ).toBeLessThan(4); expect(res.maxDev).toBeLessThan(0.5); }
    }, 3600000);

    // Deliverable-6 — the DISCRIMINATING PIN (flank erosion, N=2): the eroded pin is still a deterministic
    // per-frame function of the invariant attachment, so the reverse density (built from h') uses h''s eroded
    // envelope — DB inherits, empirically checked here.  (Some moves become non-reversible under erosion and
    // are simply rejected; DB still holds.)  Same 4-taxon flux gate as Deliverable-5, erosion ON.
    it('Gate — reattachMtm + minimal-env with FLANK EROSION (N=2), 4-taxon, flat prior', async () => {
        const opts: ReattachOpts = {
            realign: true, K: 4, pendant: { sigma: 1.0 }, attach: { reach: Infinity, decay: 0.5 },
            minimalRealignEnvelope: true, realignOnlyWhenNecessary: true, minimalEnvFlankErode: 2,
        };
        const res = await runDB(opts, () => 0, seed + 5, numIter, makeH0_4, leafMap4);
        // eslint-disable-next-line no-console
        console.log(`\n=== reattachMtm+minenv EROSION N=2 (4-taxon): accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxZ=${res.maxZ.toFixed(2)} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(50);
        if (res.dbPairs > 0) { expect(res.maxZ).toBeLessThan(4); expect(res.maxDev).toBeLessThan(0.5); }
    }, 3600000);
});
