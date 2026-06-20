/**
 * Detailed-balance diagnostic for the time-valid subtree-slide, MULTIPLE-TRY
 * variant (`tryTimeValidSlideMTM`, \secref{timevalidspr}, #111) — the Mode-2
 * topology move that exploits the relaxed-clock reattachment freedom.
 *
 * Same model-independent flux-balance methodology as `_stat_db_timevalid_slide`
 * (the single-try gate): lump states into (topology, alignment) cells and verify
 * N(i→j) ≈ N(j→i) for the accepted between-cell transitions at stationarity under
 * the genuine Mode-2 target (fixed-Ne coalescent × UCLN).  The MTM is gibbsSPR-in-
 * Mode-2 (Liu–Liang–Wong over the time-valid attachment edges), so the home-stratum
 * rate bookkeeping and the reverse present-state rate-draw refinement are the
 * error-prone spots this test guards: a wrong weight substitution, a missing
 * rate-draw cancellation, or a misbalanced ΣW/ΣW̃ over the different-sized forward/
 * reverse valid-edge sets would break the flux balance.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch, Node, makeBranchKey, BranchKey } from '../tree';
import { StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, deriveBranchLengths } from '../tree-state';
import { tryTimeValidSlideMTM, reattachMTM } from '../mcmc-runner';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { uclnClockTerm } from '../timetree/clocks';
import { mersenneTwisterRNG } from '../rng';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function collectLeavesViaDFS(h: History, start: number, blocked: number, leafSet: Set<number>): Set<number> {
    const result = new Set<number>();
    const visited = new Set<number>([blocked]);
    const stack = [start];
    while (stack.length > 0) {
        const node = stack.pop()!;
        if (visited.has(node)) continue;
        visited.add(node);
        if (leafSet.has(node)) result.add(node);
        for (const bk of h.tree) {
            const [a, b] = parseBranch(bk);
            if (a === node && !visited.has(b)) stack.push(b);
            if (b === node && !visited.has(a)) stack.push(a);
        }
    }
    return result;
}
function topologyKey(h: History, leafSet: Set<number>): string {
    const bips: string[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const la = [...collectLeavesViaDFS(h, a, b, leafSet)].sort((p, q) => p - q).join(',');
        const lb = [...collectLeavesViaDFS(h, b, a, leafSet)].sort((p, q) => p - q).join(',');
        bips.push(la < lb ? `${la}|${lb}` : `${lb}|${la}`);
    }
    bips.sort();
    return bips.join(';');
}
function alignmentKey(h: History, leafSet: Set<number>): string {
    const msa = BuildMSA(h);
    const cols: string[] = [];
    for (const col of msa) {
        const present = [...col].filter(([node]) => leafSet.has(node)).map(([node]) => node).sort((p, q) => p - q);
        if (present.length > 0) cols.push(present.join(','));
    }
    return cols.join(';');
}

describe('Detailed balance — time-valid subtree-slide MTM (Mode-2 topology move)', () => {
    it('flux(i→j) ≈ flux(j→i) on lumped (topology, alignment) cells', async () => {
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(0.08, 0.11, 0.37, alphabet);
        // 4-leaf, short sequences ⇒ weak likelihood ⇒ healthy topology acceptance.
        const newick = `((A:0.5,B:0.5)P:0.4,(C:0.5,D:0.5)Q:0.4)R;`;
        const msa = new Map([['A', '010'], ['B', '011'], ['C', '110'], ['D', '100'],
                             ['P', '***'], ['Q', '***'], ['R', '***']]);
        const h0parsed = parseTreeAndMSA(newick, msa, alphabet).history;
        const id = (nm: string): Node => h0parsed.nodeName.nameToNode.get(nm)!;
        const [A, B, C, D, P, Q, R] = ['A', 'B', 'C', 'D', 'P', 'Q', 'R'].map(id);
        const leafSet = new Set<number>([A, B, C, D]);

        const Ne = 0.8, M = 0.0, sigma = 0.4;
        const terms = [constantCoalescentTermFixedNe(Ne), uclnClockTerm({ logMean: M, logSd: sigma })];
        const nodeTimes = new Map<Node, number>([[A, 0], [B, 0], [C, 0], [D, 0], [P, 0.5], [Q, 0.6], [R, 1.0]]);
        const clockRates = new Map<BranchKey, number>();
        for (const bk of h0parsed.tree) clockRates.set(bk, 1.0);
        const extra0 = new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
            ['tree.clockRates', clockRatesStateSlot(clockRates)],
            ['tree.root', rootStateSlot(R)],
        ]);
        // Mode-2: branch lengths are DERIVED; seed the working history with them.
        const h0: History = { ...h0parsed, branchLength: deriveBranchLengths(extra0, h0parsed.tree) };

        const seed = Number(process.env.TVSLIDE_DB_SEED) || 20260618;
        const numIter = Number(process.env.TVSLIDE_DB_ITERS) || 60000;
        // TVSLIDE_REACH exercises the DB-exact reach-d local variant (#112) — a finite
        // graph-distance cap on the time-valid candidate set.  Default ∞ (full enumeration).
        const reach = Number(process.env.TVSLIDE_REACH) || Infinity;
        const rng = mersenneTwisterRNG(seed);

        const timeInState = new Map<string, number>();
        const accepted = new Map<string, number>();
        let attempted = 0, acceptedTotal = 0;

        let h = h0;
        let extra = extra0;
        const cellKey = (hh: History): string => `${topologyKey(hh, leafSet)}::${alignmentKey(hh, leafSet)}`;
        let currentKey = cellKey(h);

        for (let iter = 0; iter < numIter; iter++) {
            timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
            attempted++;
            const outcome = await tryTimeValidSlideMTM(rng, h, params, Infinity, terms, extra, { logMean: M, logSd: sigma }, Infinity, reach);
            if (outcome.accepted) {
                const proposedKey = cellKey(outcome.h_prime);
                if (proposedKey !== currentKey) {
                    accepted.set(`${currentKey}→${proposedKey}`, (accepted.get(`${currentKey}→${proposedKey}`) ?? 0) + 1);
                }
                h = outcome.h_prime;
                extra = outcome.proposedExtra!;
                currentKey = proposedKey;
                acceptedTotal++;
            }
        }

        const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 14);
        const names = new Map<string, string>();
        top.forEach(([k], i) => names.set(k, `s${i}`));
        const minCount = 25;
        const dbRatios: Array<{ i: string; j: string; nij: number; nji: number }> = [];
        const keys = top.map(([k]) => k);
        for (let ii = 0; ii < keys.length; ii++) for (let jj = ii + 1; jj < keys.length; jj++) {
            const nij = accepted.get(`${keys[ii]}→${keys[jj]}`) ?? 0;
            const nji = accepted.get(`${keys[jj]}→${keys[ii]}`) ?? 0;
            if (nij >= minCount && nji >= minCount) dbRatios.push({ i: names.get(keys[ii])!, j: names.get(keys[jj])!, nij, nji });
        }
        const maxDev = dbRatios.reduce((m, x) => Math.max(m, Math.abs(Math.log(x.nij / x.nji))), 0);
        // eslint-disable-next-line no-console
        console.log(`\n=== DB: time-valid slide MTM, ${numIter} iter seed=${seed} — accepted ${acceptedTotal} ` +
            `(${(acceptedTotal * 100 / attempted).toFixed(1)}%), ${timeInState.size} cells, ${dbRatios.length} reliable pairs ===`);
        for (const d of dbRatios.sort((a, b) => (b.nij + b.nji) - (a.nij + a.nji)).slice(0, 12)) {
            // eslint-disable-next-line no-console
            console.log(`  ${d.i} ↔ ${d.j}: N(i→j)=${d.nij} N(j→i)=${d.nji} |log|=${Math.abs(Math.log(d.nij / d.nji)).toFixed(3)}`);
        }
        // eslint-disable-next-line no-console
        console.log(`  Max |log DB-ratio| across reliable pairs: ${maxDev.toFixed(3)}`);

        expect(acceptedTotal).toBeGreaterThan(100);
        expect(dbRatios.length).toBeGreaterThan(0);
        expect(maxDev).toBeLessThan(0.5);
    }, 3600000);

    // The dated MTM (K>1, reach-d) routed through reattachMTM — the timeValidSlideMtm
    // variant: K-try forward + (K-1) reverse + the reach-d |fwdSet|/|revSet| count
    // (selection-weight, flux-DB-blind otherwise).
    it('reattachMTM dated MTM (K=4, reach-d): flux(i→j) ≈ flux(j→i)', async () => {
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(0.08, 0.11, 0.37, alphabet);
        const newick = `((A:0.5,B:0.5)P:0.4,(C:0.5,D:0.5)Q:0.4)R;`;
        const msa = new Map([['A', '010'], ['B', '011'], ['C', '110'], ['D', '100'],
                             ['P', '***'], ['Q', '***'], ['R', '***']]);
        const h0parsed = parseTreeAndMSA(newick, msa, alphabet).history;
        const id = (nm: string): Node => h0parsed.nodeName.nameToNode.get(nm)!;
        const [A, B, C, D, P, Q, R] = ['A', 'B', 'C', 'D', 'P', 'Q', 'R'].map(id);
        const leafSet = new Set<number>([A, B, C, D]);
        const Ne = 0.8, M = 0.0, sigma = 0.4;
        const terms = [constantCoalescentTermFixedNe(Ne), uclnClockTerm({ logMean: M, logSd: sigma })];
        const nodeTimes = new Map<Node, number>([[A, 0], [B, 0], [C, 0], [D, 0], [P, 0.5], [Q, 0.6], [R, 1.0]]);
        const clockRates = new Map<BranchKey, number>();
        for (const bk of h0parsed.tree) clockRates.set(bk, 1.0);
        const extra0 = new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
            ['tree.clockRates', clockRatesStateSlot(clockRates)],
            ['tree.root', rootStateSlot(R)],
        ]);
        const h0: History = { ...h0parsed, branchLength: deriveBranchLengths(extra0, h0parsed.tree) };
        const seed = Number(process.env.REATTACH_DATED_MTM_SEED) || 20260618;
        const numIter = Number(process.env.REATTACH_DATED_MTM_ITERS) || 60000;
        const reach = Number(process.env.REATTACH_DATED_MTM_REACH) || Infinity;
        const K = Number(process.env.REATTACH_DATED_MTM_K) || 4;
        const rng = mersenneTwisterRNG(seed);
        const timeInState = new Map<string, number>();
        const accepted = new Map<string, number>();
        let attempted = 0, acceptedTotal = 0;
        let h = h0, extra = extra0;
        const cellKey = (hh: History): string => `${topologyKey(hh, leafSet)}::${alignmentKey(hh, leafSet)}`;
        let currentKey = cellKey(h);
        for (let iter = 0; iter < numIter; iter++) {
            timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
            attempted++;
            const outcome = await reattachMTM(
                rng, h, params, Infinity, () => 0, Infinity,
                { realign: true, K, pendant: 'inherited', attach: 'uniform', dated: { ucln: { logMean: M, logSd: sigma }, reach } },
                extra, terms,
            );
            if (outcome.accepted) {
                const proposedKey = cellKey(outcome.h_prime);
                if (proposedKey !== currentKey) {
                    accepted.set(`${currentKey}→${proposedKey}`, (accepted.get(`${currentKey}→${proposedKey}`) ?? 0) + 1);
                }
                h = outcome.h_prime;
                extra = outcome.proposedExtra!;
                currentKey = proposedKey;
                acceptedTotal++;
            }
        }
        const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 14);
        const names = new Map<string, string>();
        top.forEach(([k], i) => names.set(k, `s${i}`));
        const minCount = 25;
        const dbRatios: Array<{ i: string; j: string; nij: number; nji: number }> = [];
        const keys = top.map(([k]) => k);
        for (let ii = 0; ii < keys.length; ii++) for (let jj = ii + 1; jj < keys.length; jj++) {
            const nij = accepted.get(`${keys[ii]}→${keys[jj]}`) ?? 0;
            const nji = accepted.get(`${keys[jj]}→${keys[ii]}`) ?? 0;
            if (nij >= minCount && nji >= minCount) dbRatios.push({ i: names.get(keys[ii])!, j: names.get(keys[jj])!, nij, nji });
        }
        const maxDev = dbRatios.reduce((m, x) => Math.max(m, Math.abs(Math.log(x.nij / x.nji))), 0);
        // eslint-disable-next-line no-console
        console.log(`\n=== DB: reattachMTM DATED MTM K=${K} reach=${reach}, ${numIter} iter seed=${seed} — accepted ${acceptedTotal} ` +
            `(${(acceptedTotal * 100 / attempted).toFixed(1)}%), ${timeInState.size} cells, ${dbRatios.length} reliable pairs, maxDev=${maxDev.toFixed(3)} ===`);
        expect(acceptedTotal).toBeGreaterThan(100);
        expect(dbRatios.length).toBeGreaterThan(0);
        expect(maxDev).toBeLessThan(0.5);
    }, 3600000);
});
