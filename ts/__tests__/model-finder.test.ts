/**
 * F2.7 ModelFinder-style model-selection sweep.
 *
 * Gates:
 *   1. IC arithmetic pinned on hand values (AIC / AICc / BIC).
 *   2. Alphabet detection (nucleotide vs amino-acid).
 *   3. Recovery: on a synthetic DNA alignment generated under a transition-biased
 *      model (K80, κ=6), the sweep ranks a κ-aware model (K80 / HKY85 / GTR) at
 *      the top — never JC69 — and K80 beats JC69 head-to-head.  We do NOT assert
 *      the exact generating model wins (a nesting superset is allowed).
 */
import { seededRNG } from '../rng';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick, parseBranch } from '../tree';
import { buildNucleotideRateMatrix } from '../substmodels/nucleotide';
import {
    modelFinder, computeIC, detectSeqType, InformationCriterion,
} from '../model-finder';

const DNA: Alphabet = ['A', 'C', 'G', 'T'];

// ---- A tiny substitution-only site simulator (no indels): full control over
// the number of sites + the generating model, giving a clean recovery signal. --
function simulateGaplessDNA(opts: { kappa: number; nSites: number; seed: number }): Map<string, string> {
    const { kappa, nSites, seed } = opts;
    const rng = seededRNG(seed);
    const newick = '(((a:0.4,b:0.35)e:0.2,(c:0.3,d:0.45)f:0.2)g:0.15,(h:0.4,i:0.35)j:0.25)k;';
    const { tree, branchLengths, nodeNames } = parseNewick(newick);
    const name = (idx: number) => nodeNames[idx];
    const nameToNode = new Map<string, number>();
    nodeNames.forEach((nm, i) => nameToNode.set(nm, i));
    const root = Math.max(...nodeNames.map((_, i) => i));

    // K80 generator + per-branch transition matrices P(t)=exp(Qt).
    const Q = buildNucleotideRateMatrix(kappa, [0.25, 0.25, 0.25, 0.25], DNA, true);
    // Build undirected adjacency (node → neighbours + branch length), BFS from root.
    const undirected = new Map<number, { nb: number; t: number }[]>();
    const addEdge = (a: number, b: number, t: number) => {
        if (!undirected.has(a)) undirected.set(a, []);
        undirected.get(a)!.push({ nb: b, t });
    };
    for (const bk of tree) {
        const [lo, hi] = parseBranch(bk);
        const t = branchLengths.get(bk)!;
        addEdge(lo, hi, t);
        addEdge(hi, lo, t);
    }

    const sampleCat = (probs: number[]): number => {
        const u = rng();
        let acc = 0;
        for (let i = 0; i < probs.length; i++) { acc += probs[i]; if (u < acc) return i; }
        return probs.length - 1;
    };

    const rows = new Map<string, string>();
    const leafSeqs = new Map<number, string[]>();
    // Precompute P(t) rows per branch length (cache by t).
    const Pcache = new Map<number, number[][]>();
    const Pfor = (t: number): number[][] => {
        let P = Pcache.get(t);
        if (!P) {
            const m = Q.expBlocks(t)[0];
            P = Array.from({ length: 4 }, (_, i) => Array.from({ length: 4 }, (_, j) => Math.max(0, m.get([i, j]) as number)));
            Pcache.set(t, P);
        }
        return P;
    };

    for (let site = 0; site < nSites; site++) {
        const state = new Map<number, number>();
        state.set(root, sampleCat([0.25, 0.25, 0.25, 0.25]));
        // BFS from root
        const visited = new Set<number>([root]);
        const queue = [root];
        while (queue.length) {
            const parent = queue.shift()!;
            for (const { nb, t } of undirected.get(parent) ?? []) {
                if (visited.has(nb)) continue;
                visited.add(nb);
                const P = Pfor(t);
                state.set(nb, sampleCat(P[state.get(parent)!]));
                queue.push(nb);
            }
        }
        // record leaf residues
        for (const [node, s] of state) {
            const nm = name(node);
            if ((undirected.get(node)?.length ?? 0) === 1) {   // leaf = degree 1
                if (!leafSeqs.has(node)) leafSeqs.set(node, []);
                leafSeqs.get(node)!.push(DNA[s]);
            }
        }
    }
    for (const [node, chars] of leafSeqs) rows.set(name(node), chars.join(''));
    return rows;
}

describe('model-finder IC arithmetic', () => {
    it('AIC = 2k - 2lnL', () => {
        expect(computeIC('aic', -100, 2, 50)).toBeCloseTo(204, 9);
    });
    it('BIC = k*ln(n) - 2lnL', () => {
        expect(computeIC('bic', -100, 2, 50)).toBeCloseTo(207.8240460109, 8);
    });
    it('AICc = AIC + 2k(k+1)/(n-k-1)', () => {
        expect(computeIC('aicc', -100, 2, 50)).toBeCloseTo(204 + 12 / 47, 9);
    });
    it('AICc falls back to AIC when n-k-1 <= 0', () => {
        expect(computeIC('aicc', -100, 5, 5)).toBeCloseTo(computeIC('aic', -100, 5, 5), 12);
    });
});

describe('model-finder alphabet detection', () => {
    it('detects nucleotide', () => {
        const rows = new Map([['s1', 'ACGT-ACGT'], ['s2', 'ACGTAACGT'], ['s3', 'ACGTAACGT']]);
        expect(detectSeqType(rows)).toBe('nucleotide');
    });
    it('detects amino-acid', () => {
        const rows = new Map([['s1', 'MKLPWY'], ['s2', 'MKLPWF'], ['s3', 'MRLPWY']]);
        expect(detectSeqType(rows)).toBe('amino-acid');
    });
});

describe('model-finder recovery (transition-biased DNA)', () => {
    it('ranks a ts/tv-aware model above JC69 and JC69 never wins', () => {
        const rows = simulateGaplessDNA({ kappa: 6, nSites: 150, seed: 12345 });
        expect(rows.size).toBe(6);
        // Rate-scheme sweep restricted to the base (no +Γ/+I) rung keeps the fast
        // suite cheap; the base rung is where the ts/tv (κ) signal lives.
        const res = modelFinder(rows, {
            ic: 'aic',
            seqType: 'nucleotide',
            models: ['JC69', 'K80', 'HKY85'],
            rateSchemes: [''],
        });
        // Winner must be κ-aware (transition/transversion), NOT JC69.
        expect(res.best.baseModel).not.toBe('JC69');
        expect(['K80', 'HKY85', 'GTR']).toContain(res.best.baseModel);

        // Head-to-head: K80 must beat JC69 (lower AIC = better).
        const jc = res.ranked.find(f => f.name === 'JC69')!;
        const k80 = res.ranked.find(f => f.name === 'K80')!;
        expect(k80.ic).toBeLessThan(jc.ic);
        // K80 should recover a κ clearly > 1 (the injected transition bias, κ=6).
        expect(k80.params.kappa).toBeGreaterThan(2);

        // Ranked table is sorted best-first with deltaIC 0 at the top.
        expect(res.ranked[0].deltaIC).toBeCloseTo(0, 12);
        for (let i = 1; i < res.ranked.length; i++) {
            expect(res.ranked[i].ic).toBeGreaterThanOrEqual(res.ranked[i - 1].ic - 1e-9);
        }
    }, 60000);

    it('runs the +G and +I rate schemes and counts their parameters', () => {
        // A cheap smoke over a tiny alignment: exercises the discretized-Γ mixture
        // and the invariable-sites class end-to-end + the k accounting.
        const rows = simulateGaplessDNA({ kappa: 3, nSites: 40, seed: 777 });
        const res = modelFinder(rows, {
            ic: 'bic',
            seqType: 'nucleotide',
            models: ['JC69'],
            rateSchemes: ['', '+G', '+I', '+I+G'],
            gammaCategories: 2,
        });
        expect(res.ranked.length).toBe(4);
        const by = (n: string) => res.ranked.find(f => f.name === n)!;
        expect(by('JC69').k).toBe(0);
        expect(by('JC69+G').k).toBe(1);       // α
        expect(by('JC69+I').k).toBe(1);       // p_inv
        expect(by('JC69+I+G').k).toBe(2);     // α + p_inv
        // +G fits a finite positive shape; +I fits a proportion in [0,1).
        expect(by('JC69+G').params.gammaAlpha).toBeGreaterThan(0);
        expect(by('JC69+I').params.pInv).toBeGreaterThanOrEqual(0);
        expect(by('JC69+I').params.pInv).toBeLessThan(1);
        // Every fit has a finite log-likelihood.
        for (const f of res.ranked) expect(Number.isFinite(f.logL)).toBe(true);
    }, 60000);
});
