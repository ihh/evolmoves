/**
 * Detailed-balance diagnostic for the Extension I MONOPHYLY support restriction
 * (`\secref{pluggableattach}`) on the Mode-2 time-valid subtree-slide MTM.
 *
 * A `monophylyConstraintTerm({A,B})` supplies an `attachmentPolicy.candidateFilter` that the
 * reattach kernel applies IDENTICALLY to the forward and reverse candidate sets.  Two claims:
 *   (1) the chain NEVER leaves the constrained space — every visited state keeps {A,B} a clade
 *       (the filter's support restriction is complete for the only Mode-2 topology move); and
 *   (2) detailed balance holds ON that constrained space — flux(i→j) ≈ flux(j→i) among the
 *       monophyletic states (the support-restriction lemma: the SAME filter forward+reverse ⇒
 *       the restricted selection normalisers stay balanced).
 * Same model-independent flux methodology as `_stat_db_timevalid_slide_mtm`.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch, Node, makeBranchKey, BranchKey, isMonophyletic } from '../tree';
import { StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, deriveBranchLengths } from '../tree-state';
import { reattachMTM } from '../mcmc-runner';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { uclnClockTerm } from '../timetree/clocks';
import { monophylyConstraintTerm } from '../timetree/monophyly';
import { mersenneTwisterRNG, forkRng } from '../rng';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}
function collectLeaves(h: History, start: number, blocked: number, leafSet: Set<number>): Set<number> {
    const result = new Set<number>();
    const visited = new Set<number>([blocked]);
    const stack = [start];
    while (stack.length) {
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
        const la = [...collectLeaves(h, a, b, leafSet)].sort((p, q) => p - q).join(',');
        const lb = [...collectLeaves(h, b, a, leafSet)].sort((p, q) => p - q).join(',');
        bips.push(la < lb ? `${la}|${lb}` : `${lb}|${la}`);
    }
    bips.sort();
    return bips.join(';');
}
function alignmentKey(h: History, leafSet: Set<number>): string {
    const cols: string[] = [];
    for (const col of BuildMSA(h)) {
        const present = [...col].filter(([node]) => leafSet.has(node)).map(([node]) => node).sort((p, q) => p - q);
        if (present.length > 0) cols.push(present.join(','));
    }
    return cols.join(';');
}

describe('Detailed balance — Extension I monophyly support restriction (Mode-2 reattach MTM)', () => {
    it('constraint {A,B} never broken; flux(i→j) ≈ flux(j→i) on the constrained space', async () => {
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(0.08, 0.11, 0.37, alphabet);
        // 5-leaf tree; the constraint {A,B} must remain a clade throughout.
        const newick = `(((A:0.3,B:0.3)G:0.3,C:0.6)P:0.4,(D:0.4,E:0.4)Q:0.6)R;`;
        const msa = new Map([['A', '010'], ['B', '011'], ['C', '110'], ['D', '100'], ['E', '001'],
                             ['G', '***'], ['P', '***'], ['Q', '***'], ['R', '***']]);
        const h0parsed = parseTreeAndMSA(newick, msa, alphabet).history;
        const id = (nm: string): Node => h0parsed.nodeName.nameToNode.get(nm)!;
        const [A, B, C, D, E, G, P, Q, R] = ['A', 'B', 'C', 'D', 'E', 'G', 'P', 'Q', 'R'].map(id);
        const leafSet = new Set<number>([A, B, C, D, E]);
        const AB = new Set<number>([A, B]);
        const Ne = 0.8, M = 0.0, sigma = 0.4;
        const terms = [
            constantCoalescentTermFixedNe(Ne),
            uclnClockTerm({ logMean: M, logSd: sigma }),
            monophylyConstraintTerm({ clades: [{ name: 'AB', taxa: ['A', 'B'] }] }),
        ];
        const nodeTimes = new Map<Node, number>([[A, 0], [B, 0], [C, 0], [D, 0], [E, 0], [G, 0.3], [Q, 0.4], [P, 0.6], [R, 1.0]]);
        const clockRates = new Map<BranchKey, number>();
        for (const bk of h0parsed.tree) clockRates.set(bk, 1.0);
        const extra0 = new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
            ['tree.clockRates', clockRatesStateSlot(clockRates)],
            ['tree.root', rootStateSlot(R)],
        ]);
        const h0: History = { ...h0parsed, branchLength: deriveBranchLengths(extra0, h0parsed.tree) };
        expect(isMonophyletic(AB, h0.tree, R)).toBe(true);   // seed conforms

        const seed = Number(process.env.MONO_DB_SEED) || 20260701;
        const numIter = Number(process.env.MONO_DB_ITERS) || 50000;
        const K = 4;
        const rng = mersenneTwisterRNG(seed);
        const timeInState = new Map<string, number>();
        const accepted = new Map<string, number>();
        let attempted = 0, acceptedTotal = 0, violations = 0;
        let h = h0, extra = extra0;
        const cellKey = (hh: History): string => `${topologyKey(hh, leafSet)}::${alignmentKey(hh, leafSet)}`;
        let currentKey = cellKey(h);
        for (let iter = 0; iter < numIter; iter++) {
            timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
            attempted++;
            const outcome = await reattachMTM(
                forkRng(rng), h, params, Infinity, () => 0, Infinity,
                { realign: true, K, pendant: 'inherited', attach: 'uniform', dated: { ucln: { logMean: M, logSd: sigma }, reach: Infinity } },
                extra, terms,
            );
            if (outcome.accepted) {
                if (!isMonophyletic(AB, outcome.h_prime.tree, R)) violations++;   // (1) must never happen
                const proposedKey = cellKey(outcome.h_prime);
                if (proposedKey !== currentKey) {
                    accepted.set(`${currentKey}→${proposedKey}`, (accepted.get(`${currentKey}→${proposedKey}`) ?? 0) + 1);
                }
                h = outcome.h_prime; extra = outcome.proposedExtra!; currentKey = proposedKey; acceptedTotal++;
            }
        }
        // (2) flux DB on the visited (constrained) cells.
        const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 14).map(([k]) => k);
        const minCount = 25;
        const dbRatios: number[] = [];
        for (let ii = 0; ii < top.length; ii++) for (let jj = ii + 1; jj < top.length; jj++) {
            const nij = accepted.get(`${top[ii]}→${top[jj]}`) ?? 0;
            const nji = accepted.get(`${top[jj]}→${top[ii]}`) ?? 0;
            if (nij >= minCount && nji >= minCount) dbRatios.push(Math.abs(Math.log(nij / nji)));
        }
        const maxDev = dbRatios.reduce((m, x) => Math.max(m, x), 0);
        // eslint-disable-next-line no-console
        console.log(`\n=== monophyly-DB: ${numIter} iter seed=${seed} — accepted ${acceptedTotal} ` +
            `(${(acceptedTotal * 100 / attempted).toFixed(1)}%), ${timeInState.size} cells, ` +
            `${dbRatios.length} reliable pairs, maxDev=${maxDev.toFixed(3)}, VIOLATIONS=${violations} ===`);

        expect(violations).toBe(0);                       // (1) support restriction is complete
        expect(acceptedTotal).toBeGreaterThan(100);
        expect(dbRatios.length).toBeGreaterThan(0);
        expect(maxDev).toBeLessThan(0.5);                 // (2) DB on the constrained space
    }, 3600000);

    it('WITHOUT the constraint the same move DOES break {A,B} (the filter is doing work)', async () => {
        // Sanity: the unconstrained move can leave the {A,B}-monophyletic space, so (1) above is
        // a real restriction, not a vacuous one.
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(0.08, 0.11, 0.37, alphabet);
        const newick = `(((A:0.3,B:0.3)G:0.3,C:0.6)P:0.4,(D:0.4,E:0.4)Q:0.6)R;`;
        const msa = new Map([['A', '010'], ['B', '011'], ['C', '110'], ['D', '100'], ['E', '001'],
                             ['G', '***'], ['P', '***'], ['Q', '***'], ['R', '***']]);
        const h0parsed = parseTreeAndMSA(newick, msa, alphabet).history;
        const id = (nm: string): Node => h0parsed.nodeName.nameToNode.get(nm)!;
        const [A, B, C, D, E, G, P, Q, R] = ['A', 'B', 'C', 'D', 'E', 'G', 'P', 'Q', 'R'].map(id);
        const AB = new Set<number>([A, B]);
        const M = 0.0, sigma = 0.4;
        const terms = [constantCoalescentTermFixedNe(0.8), uclnClockTerm({ logMean: M, logSd: sigma })];  // NO monophyly term
        const nodeTimes = new Map<Node, number>([[A, 0], [B, 0], [C, 0], [D, 0], [E, 0], [G, 0.3], [Q, 0.4], [P, 0.6], [R, 1.0]]);
        const clockRates = new Map<BranchKey, number>();
        for (const bk of h0parsed.tree) clockRates.set(bk, 1.0);
        const extra0 = new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
            ['tree.clockRates', clockRatesStateSlot(clockRates)],
            ['tree.root', rootStateSlot(R)],
        ]);
        let h: History = { ...h0parsed, branchLength: deriveBranchLengths(extra0, h0parsed.tree) };
        let extra = extra0;
        const rng = mersenneTwisterRNG(424242);
        let broke = false;
        for (let iter = 0; iter < 4000 && !broke; iter++) {
            const outcome = await reattachMTM(forkRng(rng), h, params, Infinity, () => 0, Infinity,
                { realign: true, K: 4, pendant: 'inherited', attach: 'uniform', dated: { ucln: { logMean: M, logSd: sigma }, reach: Infinity } },
                extra, terms);
            if (outcome.accepted) {
                if (!isMonophyletic(AB, outcome.h_prime.tree, R)) broke = true;
                h = outcome.h_prime; extra = outcome.proposedExtra!;
            }
        }
        expect(broke).toBe(true);
    }, 3600000);
});
