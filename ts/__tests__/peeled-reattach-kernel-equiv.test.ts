/**
 * End-to-end equivalence gate for the peeled `logSub` wired into
 * `tryTimeValidSlideReattachMTM`.  `makePeeledLogSub` is proven bit-identical to
 * the full re-score in `peeled-logsub-bit-identical.test.ts`; here we drive the
 * WHOLE kernel twice from the SAME seed — once with the peel (default) and once
 * with `EVOLMOVES_DISABLE_PEELED_LOGSUB=1` (full `components(hk)` re-score) — and
 * require the returned `logHR` (and accept decision) to coincide to f64
 * round-off.  Neither path consumes RNG differently, so the proposals are
 * identical and the only admissible difference is the ~1e-13 root-invariance
 * round-off of the peeled substitution likelihood.  This pins the wiring: same
 * branch keys, same neighbour assignment, same forward/reverse peels.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA } from '../history';
import { Node, BranchKey } from '../tree';
import { StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, deriveBranchLengths } from '../tree-state';
import { tryTimeValidSlideReattachMTM } from '../mcmc-runner';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { uclnClockTerm } from '../timetree/clocks';
import { mersenneTwisterRNG } from '../rng';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) if (a !== b) Q.setRate(a, b, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

describe('peeled logSub — wired-kernel equivalence (peel on ≡ full re-score)', () => {
    it('tryTimeValidSlideReattachMTM logHR matches with peel on vs off', async () => {
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(0.08, 0.11, 0.37, alphabet);
        const newick = `((A:0.5,B:0.5)P:0.4,(C:0.5,D:0.5)Q:0.4)R;`;
        const msa = new Map([['A', '010'], ['B', '011'], ['C', '110'], ['D', '100'],
                             ['P', '***'], ['Q', '***'], ['R', '***']]);
        const h0parsed = parseTreeAndMSA(newick, msa, alphabet).history;
        const id = (nm: string): Node => h0parsed.nodeName.nameToNode.get(nm)!;
        const [A, B, C, D, P, Q, R] = ['A', 'B', 'C', 'D', 'P', 'Q', 'R'].map(id);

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

        const callOnce = async (seed: number, disablePeel: boolean) => {
            const saved = process.env.EVOLMOVES_DISABLE_PEELED_LOGSUB;
            if (disablePeel) process.env.EVOLMOVES_DISABLE_PEELED_LOGSUB = '1';
            else delete process.env.EVOLMOVES_DISABLE_PEELED_LOGSUB;
            try {
                return await tryTimeValidSlideReattachMTM(
                    mersenneTwisterRNG(seed), h0, params, Infinity, terms, extra0,
                    { logMean: M, logSd: sigma }, Infinity, 6,
                );
            } finally {
                if (saved === undefined) delete process.env.EVOLMOVES_DISABLE_PEELED_LOGSUB;
                else process.env.EVOLMOVES_DISABLE_PEELED_LOGSUB = saved;
            }
        };

        let compared = 0, maxDiff = 0, acceptMismatches = 0;
        for (let seed = 1; seed <= 200; seed++) {
            const on = await callOnce(seed, false);
            const off = await callOnce(seed, true);
            if (on.logHR === undefined || off.logHR === undefined) continue;
            if (!Number.isFinite(on.logHR) || !Number.isFinite(off.logHR)) {
                // both should be non-finite together (same structural path)
                expect(Number.isFinite(on.logHR)).toBe(Number.isFinite(off.logHR));
                continue;
            }
            compared++;
            maxDiff = Math.max(maxDiff, Math.abs(on.logHR - off.logHR));
            if (on.accepted !== off.accepted) acceptMismatches++;
        }
        // eslint-disable-next-line no-console
        console.log(`[reattach kernel equiv] compared=${compared} maxDiff(logHR)=${maxDiff.toExponential(3)} acceptMismatches=${acceptMismatches}`);
        expect(compared).toBeGreaterThan(20);
        expect(maxDiff).toBeLessThan(1e-9);
        expect(acceptMismatches).toBe(0);
    }, 120000);
});
