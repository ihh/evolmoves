/**
 * BMTR (\secref{batchreattach}) Increment 1 — reduction + smoke gates for the TS
 * reference `batchReattachMTM`.
 *
 *  (1) THE LOAD-BEARING ANCHOR — `N=1, external:'carried'` reduces to
 *      `reattachMTM({K:1, attach:'likelihood'})`.  Both are driven from the SAME rng
 *      stream; the rng order is identical by construction (pick j, pick x, ∝g branch
 *      pick, wrapper l_lm draw, forward DP, selection draw, accept draw), so the
 *      proposed history h' is BIT-IDENTICAL.  The acceptance logA is ALGEBRAICALLY
 *      identical (\secref{batchweight} N=1 reduction: the g-selection density that
 *      reattachMTM carries as a separate `logAttach` is, in BMTR, folded into `logQ`),
 *      and matches to float SUMMATION ORDER (~1e-13) — the two engines add the same
 *      terms in a different grouping, so it is not bit-exact, only algebra-exact.
 *
 *  (2) `external:'uniform', exhaustive` is a pure product-space MTM (no surrogate):
 *      a direct-call smoke over a live chain — never throws, produces a valid history,
 *      and accepts a non-trivial fraction (exercises the exhaustive branch + reference
 *      set).  Plus a subsampled `N<|C|` smoke (the ∝g importance path).
 *
 * Fast-suite (no underscore prefix): runs every commit.  The DB flux gate is the
 * separate `_stat_db_batch_reattach` (Increment 2).
 */
import { reattachMTM, batchReattachMTM, BmtrOpts, ReattachOpts } from '../mcmc-runner';
import { forkRng } from '../rng';
import { parseTreeAndMSA, History, isValidHistory } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

/** A 6-leaf tree with several internal degree-3 nodes ⇒ each prune has |C|>1
 *  candidate branches, so N=1 is genuinely the SUBSAMPLED regime (not exhaustive). */
function makeHistory(): History {
    return parseTreeAndMSA(
        '(((a:1,b:1)h:1,c:1)i:1,((d:1,e:1)j:1,f:1)k:1)g;',
        new Map([
            ['a', 'ACG'], ['b', 'ACG'], ['c', 'A-G'], ['d', 'ACG'], ['e', '-CG'], ['f', 'AC-'],
            ['h', '***'], ['i', '***'], ['j', '***'], ['k', '***'], ['g', '***'],
        ]),
        dnaAlphabet,
    ).history;
}

/** A deterministic branch-length prior (Exp(1), so it is non-trivial and identical
 *  in both engines — it must cancel exactly in the N=1 reduction). */
const expPrior = (h: History): number => {
    let s = 0;
    for (const l of h.branchLength.values()) s += -l;
    return s;
};

function f64hex(x: number): string {
    const buf = new ArrayBuffer(8);
    new Float64Array(buf)[0] = x;
    const bytes = new Uint8Array(buf);
    let hex = '';
    for (let i = 0; i < 8; i++) hex += bytes[i].toString(16).padStart(2, '0');
    return hex;
}

/** LCG standalone so both engines see IDENTICAL draws. */
function mkLCG(seed: number): () => number {
    let s = (seed >>> 0) || 1;
    return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; };
}

function blHex(h: History): string {
    return [...h.branchLength.entries()].sort((a, b) => a[0] - b[0])
        .map(([b, l]) => `${b}:${f64hex(l)}`).join(',');
}

const BAND = Infinity;
const MAXLEN = 500;
const BETA = 1;

describe('BMTR N=1 carried reduces to reattachMTM K=1 likelihood (the anchor)', () => {
    test('proposed h\' bit-identical; logA algebra-identical (float summation ~1e-13)', async () => {
        const params = dnaTKFParams();
        const h0 = makeHistory();
        const rmOpts: ReattachOpts = { realign: true, K: 1, pendant: 'inherited', attach: { kind: 'likelihood', beta: BETA } };
        const bmOpts: BmtrOpts = { realign: true, N: 1, pendant: 'inherited', external: 'carried', beta: BETA };

        let compared = 0, proposedSeen = 0, maxLogADelta = 0;
        for (let seed = 1; seed <= 40; seed++) {
            const rm = await reattachMTM(forkRng(mkLCG(seed * 2654435761)), h0, params, BAND, expPrior, MAXLEN, rmOpts);
            const bm = await batchReattachMTM(forkRng(mkLCG(seed * 2654435761)), h0, params, BAND, expPrior, MAXLEN, bmOpts);

            // The proposed history (topology + branch lengths) is BIT-identical — the
            // rng streams are identical, so the DP-sampled proposal is the same history.
            expect(bm.proposed === undefined).toBe(rm.proposed === undefined);
            if (bm.proposed && rm.proposed) {
                expect([...bm.proposed.tree].sort()).toEqual([...rm.proposed.tree].sort());
                expect(blHex(bm.proposed)).toBe(blHex(rm.proposed));   // bit-exact
                proposedSeen++;
            }
            // logA is algebraically identical; the engines assemble the same terms in a
            // different grouping (BMTR folds g into the weights; reattachMTM adds it as
            // logAttach), so it agrees to float summation order, not bit-for-bit.
            if (rm.logHR !== undefined && bm.logHR !== undefined) {
                const d = Math.abs((rm.logHR as number) - (bm.logHR as number));
                maxLogADelta = Math.max(maxLogADelta, d);
                expect(d).toBeLessThan(1e-11);
            }
            compared++;
        }
        expect(compared).toBe(40);
        expect(proposedSeen).toBeGreaterThan(5);   // the move actually did something
        expect(maxLogADelta).toBeLessThan(1e-11);
    });
});

describe('BMTR smoke — exhaustive + subsampled live chains never throw', () => {
    test('exhaustive uniform: valid histories, some accepts, no NaN', async () => {
        const params = dnaTKFParams();
        let h = makeHistory();
        const opts: BmtrOpts = { realign: true, N: 1000, pendant: 'inherited', external: 'uniform' };
        const rng = forkRng(mkLCG(12345));
        let accepts = 0, proposed = 0;
        for (let it = 0; it < 120; it++) {
            const out = await batchReattachMTM(rng, h, params, BAND, expPrior, MAXLEN, opts);
            expect(Number.isNaN(out.logHR ?? 0)).toBe(false);
            if (out.proposed) { proposed++; expect(isValidHistory(out.proposed)).toBe(true); }
            if (out.accepted) { accepts++; expect(isValidHistory(out.h_prime)).toBe(true); h = out.h_prime; }
        }
        expect(proposed).toBeGreaterThan(20);
        expect(accepts).toBeGreaterThan(0);
    });

    test('subsampled carried (N=2 < |C|): importance path never throws, accepts', async () => {
        const params = dnaTKFParams();
        let h = makeHistory();
        const opts: BmtrOpts = { realign: true, N: 2, pendant: 'inherited', external: 'carried', beta: 0.1 };
        const rng = forkRng(mkLCG(99));
        let accepts = 0;
        for (let it = 0; it < 120; it++) {
            const out = await batchReattachMTM(rng, h, params, BAND, expPrior, MAXLEN, opts);
            expect(Number.isNaN(out.logHR ?? 0)).toBe(false);
            if (out.accepted) { accepts++; expect(isValidHistory(out.h_prime)).toBe(true); h = out.h_prime; }
        }
        expect(accepts).toBeGreaterThan(0);
    });
});
