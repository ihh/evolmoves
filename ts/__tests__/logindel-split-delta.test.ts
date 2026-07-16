/**
 * Bit-identity gate for {@link computeLogIndelSplitDelta} — the O(L) per-candidate indel amortisation
 * the deferred BMTR move uses instead of a whole-tree `computeLogIndel(h_m)` per candidate.  For any
 * edge split at a degree-2 midpoint m: `computeLogIndel(contracted) + delta === computeLogIndel(h_m)`.
 */
import { PairwiseAlignment } from '../pairalign';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, SplitBranch, History } from '../history';
import { computeLogIndel, computeLogIndelSplitDelta } from '../mcmc';
import { TKF92Params } from '../tkf';
import { makeBranchKey, parseBranch, GetTreeNodes, degree } from '../tree';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) if (a !== b) Q.setRate(a, b, 0.25);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.05, mu: 0.055, r: 0.4 }, temperature: 1, temperatureSub: 1, temperatureIndel: 1 };
}

// A 5-taxon fixture (⇒ two internal edges to split).
const NWK = '((A:0.1,B:0.12):0.08,(C:0.11,D:0.09):0.07,E:0.13);';
const MSA = new Map<string, string>([
    ['A', 'ACGTAC'], ['B', 'ACG-AC'], ['C', 'A-GTAC'], ['D', 'ACGTAG'], ['E', 'ACGTTC'],
]);

function allMatchSplit(contracted: History, l: number, n: number): { h_m: History; m: number } {
    const bk = makeBranchKey(l, n);
    const ell = contracted.branchLength.get(bk)!;
    const seqLenL = contracted.seqLen.get(l)!;
    const aLN = contracted.pairwise.get(l, n)!;                 // original l→n alignment (inherited by m→n)
    const idPairs: [number, number][] = [];
    for (let p = 0; p < seqLenL; p++) idPairs.push([p, p]);
    const aLM = new PairwiseAlignment(idPairs, seqLenL, seqLenL); // l→m all-match (m copies l)
    const m = Math.max(...GetTreeNodes(contracted.tree)) + 1;
    const h_m = SplitBranch(l, m, n, contracted, 0.5 * ell, 0.5 * ell, seqLenL, aLM, aLN, `m${m}`);
    return { h_m, m };
}

describe('computeLogIndelSplitDelta bit-identity', () => {
    const p = params();
    const { history } = parseTreeAndMSA(NWK, MSA, dna, '-');

    // Every internal edge (both endpoints degree > 1) is a valid split site.
    const internalEdges = [...history.tree].map(parseBranch)
        .filter(([a, b]) => degree(a, history.tree) > 1 && degree(b, history.tree) > 1);

    test('has internal edges to split', () => expect(internalEdges.length).toBeGreaterThan(0));

    for (const [a, b] of internalEdges) {
        test(`split of edge (${a},${b}): contracted + delta === computeLogIndel(h_m)`, () => {
            const { h_m, m } = allMatchSplit(history, a, b);
            const full = computeLogIndel(h_m, p);
            const base = computeLogIndel(history, p);
            const delta = computeLogIndelSplitDelta(history, h_m, m, p);
            expect(Math.abs((base + delta) - full)).toBeLessThan(1e-12);
        });
    }
});
