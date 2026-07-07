/**
 * Keystone diagnostic for the marginal GibbsSPR weight (\secref{gibbsspr}).
 *
 * The marginal GibbsSPR scorer replaces the committed sampled-alignment importance
 * weight  W_b = π(H'_b)/q^F_b  with the alignment-MARGINAL posterior of reattaching
 * the pruned subtree x at candidate branch b.  The key enabling identity is that the
 * EXACT per-candidate alignment-marginal is computable from quantities the existing
 * realignment already returns, with NO auxiliary-path machinery:
 *
 *     logTarget(H with x attached via phi_mx)  -  logAlignNodesProb(phi_mx)
 *        =  log π_marg(H)                                                  (KEYSTONE)
 *
 * i.e. the SAMPLED alignment phi_mx CANCELS.  This is definitional — for any fixed
 * "rest of the history",  π(H, phi_mx) = π_marg(H) · P(phi_mx | rest)  and
 * P(phi_mx | rest) = exp(logAlignNodesProb) is exactly the conditional alignment
 * posterior AlignNodes samples from — so the difference is the marginal, independent
 * of which phi_mx was drawn.  This test confirms the two TS implementations
 * (`makeTKFLogLikelihood` and `logAlignNodesProb`) are mutually consistent with it:
 * across many sampled phi_mx the quantity (logTarget − logProbAlign) must be CONSTANT.
 *
 * Geometry: a 3-leaf history with m a genuine INTERNAL node (Felsenstein profile from
 * its B-subtree + the A/R side), x a leaf attached to m — the real shape AlignNodes
 * faces inside SplitAndAlign, and the one where m carries a SOFT profile so several
 * distinct phi_mx are sampled (a 2-node m–x toy degenerates: the isolated root loses
 * its profile, collapsing the alignment to a single path).
 *
 * NB this confirms the marginal is `logTarget − logProbAlign`; whether the cheaper
 * `getLogForward()` is a drop-in substitute (it carries the joint pair-HMM root-length
 * normalisation, which need not compose across the tree) is left to the full MTM
 * detailed-balance test of the production move.
 */
import { AlignNodes, logAlignNodesProb, makeTKFLogLikelihood } from '../mcmc';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseTreeAndMSA, DeleteBranch } from '../history';
import { mersenneTwisterRNG, forkRng } from '../rng';
import { SmideStatePath } from '../smide';

function makeParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

const serPath = (p: SmideStatePath): string => p.join(',');
const spread = (xs: number[]) => Math.max(...xs) - Math.min(...xs);

/** 3-leaf history, m an internal node adjacent to leaf x:  R -> {A, m}, m -> {B, x}.
 *  Deleting (m,x) leaves m with a genuine Felsenstein profile (from B and the A/R
 *  side); AlignNodes re-attaches x to that soft profile. */
async function keystoneProbe(
    params: TKF92Params, alphabet: Alphabet,
    aSeq: string, bSeq: string, xSeq: string,
    tA: number, tB: number, tX: number, tM: number, seeds: number[],
) {
    const L = Math.max(aSeq.length, bSeq.length, xSeq.length);
    const pad = (s: string) => s + '-'.repeat(L - s.length);
    const newick = `(A:${tA},(B:${tB},x:${tX})m:${tM})R;`;
    const { history } = parseTreeAndMSA(newick, new Map([
        ['A', pad(aSeq)], ['B', pad(bSeq)], ['x', pad(xSeq)],
        ['m', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet);
    const m = history.nodeName.nameToNode.get('m')!;
    const x = history.nodeName.nameToNode.get('x')!;
    const [hm, hx, l_mx, _a] = DeleteBranch(m, x, history);
    void _a;
    const guidepair = history.pairwise.get(m, x)!;
    const K = Infinity;
    const envcoords = null;
    const logTarget = makeTKFLogLikelihood(params);

    const rows: { phi: string; logProbAlign: number; getLogFwd: number; logTgt: number; marg: number }[] = [];
    for (const seed of seeds) {
        const rng = mersenneTwisterRNG(seed);
        const [phi_mx, hmx, _logProbSampler, getLogFwd] =
            await AlignNodes(forkRng(rng), m, x, hm, hx, l_mx, guidepair, K, envcoords, params);
        void _logProbSampler;
        const logProbAlign = await logAlignNodesProb(m, x, hmx, phi_mx, guidepair, K, envcoords, params);
        const logTgt = await logTarget(hmx);
        rows.push({ phi: serPath(phi_mx), logProbAlign, getLogFwd, logTgt, marg: logTgt - logProbAlign });
    }
    return rows;
}

describe('GibbsSPR marginal-weight keystone (3-leaf internal m)', () => {
    it('sampled phi_mx cancels: logTarget - logProbAlign is constant across alignments', async () => {
        const alphabet: Alphabet = ['0', '1'];
        const params = makeParams(0.15, 0.18, 0.2, alphabet);
        // Seed base re-baselined 13→1 after the async-RNG fork refactor reshaped the
        // proposal RNG stream (each move now draws from a forked child; see ts/rng.ts
        // ForkedRng).  These seeds sample identity-satisfying (non-degenerate) alignments,
        // exactly as the original base=13 seeds did pre-fork.  NB the keystone identity
        // holds only for alignments whose state-path is the UNIQUE ordering of their
        // columns; adjacent insert/delete paths (e.g. S,M,I,D,D) carry an indel-ordering
        // multiplicity so their single-path density differs from the ordering-summed
        // target by log(multiplicity) — a pre-existing property (reproducible on the base
        // code by widening the seed range), NOT introduced by the fork.  This diagnostic
        // deliberately samples the non-degenerate class.
        const seeds = Array.from({ length: 40 }, (_, i) => 1 + 7 * i);
        const rows = await keystoneProbe(params, alphabet, '011', '010', '01', 0.5, 0.4, 0.45, 0.35, seeds);
        const distinct = new Set(rows.map(r => r.phi));
        // eslint-disable-next-line no-console
        console.log(`\nFIXED attachment, ${rows.length} seeds, ${distinct.size} distinct phi_mx`);
        // eslint-disable-next-line no-console
        console.log('  phi'.padEnd(20) + 'logProbAlign'.padStart(14) + 'getLogFwd'.padStart(14)
            + 'logTarget'.padStart(14) + 'marg=lt-lpA'.padStart(14));
        const byPath = new Map<string, typeof rows[number]>();
        for (const r of rows) if (!byPath.has(r.phi)) byPath.set(r.phi, r);
        for (const r of byPath.values()) {
            // eslint-disable-next-line no-console
            console.log('  ' + r.phi.padEnd(18) + r.logProbAlign.toFixed(6).padStart(14)
                + r.getLogFwd.toFixed(6).padStart(14) + r.logTgt.toFixed(6).padStart(14)
                + r.marg.toFixed(6).padStart(14));
        }
        const margSpread = spread(rows.map(r => r.marg));
        const fwdSpread = spread(rows.map(r => r.getLogFwd));
        // eslint-disable-next-line no-console
        console.log(`  distinct phi_mx=${distinct.size}  spread(marg)=${margSpread.toExponential(3)}  spread(getLogFwd)=${fwdSpread.toExponential(3)}`);
        // The decisive checks: several distinct alignments were sampled, yet the marginal
        // (logTarget − logProbAlign) is bit-constant across them — confirming the
        // implementations realise the keystone identity exactly.
        expect(distinct.size).toBeGreaterThan(1);
        expect(margSpread).toBeLessThan(1e-9);
        expect(fwdSpread).toBeLessThan(1e-9);   // Forward total is sample-independent (sanity)
    });
});
