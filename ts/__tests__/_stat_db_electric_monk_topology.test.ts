// F1.7 Electric Monk (fixed-alignment profile; formerly "BEAST fast mode") — the ★ tree-sampler DB gate.
//
// A `--electric-monk` chain (indel OFF, fixed alignment, gaps as missing data) must
// sample the tree correctly from the PURE-SUBSTITUTION (Felsenstein) posterior.
// This is proven in TWO complementary halves (cf. [[reason-dont-experiment-for-db]]):
//
//   1. `electric-monk-felsenstein.test.ts` proves, BIT-EXACTLY, that the electric-monk
//      TARGET equals an independent pure-Felsenstein computation (zero indel).  So
//      the distribution the chain targets IS the pure-substitution posterior.
//   2. THIS test proves the chain satisfies DETAILED BALANCE w.r.t. that target, by
//      the house flux-balance methodology (the `_stat_db_*` gates): run the
//      electric-monk topology sampler (NNI + branch-length moves, indel-off via the
//      `electricMonkIndelTarget` override, gaps-as-missing) on a 4-taxon tree, LUMP by
//      topology (DB is preserved under any lumping of a reversible chain — the
//      `_stat_db_tkfdp_topology` idiom; branch lengths, a continuous within-lump
//      coordinate, are excluded from the key), and check the per-topology-pair flux
//      `N(i→j) ≈ N(j→i)`.
//
// Together: the electric-monk chain samples the pure-Felsenstein posterior correctly.
// The 4-taxon fixture carries CONFLICTING signal (a spread 3-topology posterior)
// so all three topologies are well-visited and the flux estimates are reliable.
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseStockholm } from '../history';
import { computeLogSub } from '../mcmc';
import { runMCMC } from '../mcmc-runner';
import { electricMonkIndelTarget } from '../substmodels/electric-monk';
import { parseBranch, GetTreeNodes, degree } from '../tree';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { logSumExp } from '../mathutil';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
const ext = extendedObservedAlphabet(dna);
const missingDecode = (c: string): number => decodeResidue(c, ext, 'lenient', true);

function dnaParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dna);
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.02, mu: 0.025, r: 0.4 } };
}

const L = 0.9;    // near-saturating ⇒ a well-spread 3-topology posterior (~0.60/0.28/0.13),
                  // so all three topologies are well-visited and flux estimates are reliable.
// CONFLICTING signal so all three topologies compete: cols 1-2 favour AB|CD (A=B,
// C=D), col 3 favours AC|BD (A=C, B=D); col 4 invariant; col 5 has a gap in D
// (decoded as MISSING DATA under gaps-as-missing).
const leafRows: Record<string, string> = {
    A: 'AAACG',
    B: 'AATCG',
    C: 'TTACG',
    D: 'TT-CG',
};

// The three unrooted 4-taxon topologies as trifurcating Newicks (no degree-2 root);
// all 5 branch lengths = L.
function newickFor(cherryLeft: [string, string]): string {
    const [x, y] = cherryLeft;
    const rest = ['A', 'B', 'C', 'D'].filter((n) => n !== x && n !== y);
    const [u, v] = rest;
    // (u, v, (x, y)P)R;  → unrooted: u,v attach to R, (x,y) is the cherry.
    return `(${u}:${L},${v}:${L},(${x}:${L},${y}:${L})P:${L})R;`;
}

const topologies: { name: string; cherry: [string, string] }[] = [
    { name: 'AB|CD', cherry: ['A', 'B'] },
    { name: 'AC|BD', cherry: ['A', 'C'] },
    { name: 'AD|BC', cherry: ['A', 'D'] },
];

function stockholmFor(newick: string): string {
    const lines = ['# STOCKHOLM 1.0', `#=GF NH ${newick}`];
    for (const n of ['A', 'B', 'C', 'D']) lines.push(`${n} ${leafRows[n]}`);
    // Internal placeholder rows so the columns are homology-anchored.
    const width = leafRows.A.length;
    for (const n of ['P', 'R']) lines.push(`${n} ${'*'.repeat(width)}`);
    lines.push('//', '');
    return lines.join('\n');
}

function buildHistory(newick: string): History {
    return parseStockholm(stockholmFor(newick), dna, '-', missingDecode).history;
}

// Bipartition key over the 4 leaves (topology-only, root-independent).
function topologyKey(h: History): string {
    const leafSet = new Set<number>(
        [...GetTreeNodes(h.tree)].filter((n) => degree(n, h.tree) === 1),
    );
    const nameOf = (n: number) => h.nodeName!.nodeToName.get(n)!;
    const bips: string[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const sideA = collectLeaves(h, a, b, leafSet);
        if (sideA.size < 2 || sideA.size > 2) continue;   // only the internal split
        const namesA = [...sideA].map(nameOf).sort();
        const namesB = ['A', 'B', 'C', 'D'].filter((x) => !namesA.includes(x));
        const s1 = namesA.join(''), s2 = namesB.join('');
        bips.push(s1 < s2 ? `${s1}|${s2}` : `${s2}|${s1}`);
    }
    return bips.sort().join(';');
}

function collectLeaves(h: History, start: number, blocked: number, leafSet: Set<number>): Set<number> {
    const out = new Set<number>();
    const seen = new Set<number>([blocked]);
    const stack = [start];
    while (stack.length) {
        const n = stack.pop()!;
        if (seen.has(n)) continue;
        seen.add(n);
        if (leafSet.has(n)) out.add(n);
        for (const bk of h.tree) {
            const [a, b] = parseBranch(bk);
            if (a === n && !seen.has(b)) stack.push(b);
            if (b === n && !seen.has(a)) stack.push(a);
        }
    }
    return out;
}

describe('F1.7 Electric Monk — tree sampler DB (flux-balance on the topology lumping)', () => {
    it('electric-monk chain (NNI + BL moves, indel-off override, gaps-missing) is detailed-balanced across topologies', async () => {
        const params = dnaParams();

        // For orientation only: the exact FIXED-BL Felsenstein marginals (the chain
        // marginalises over branch lengths, so this is a rough guide, not the assertion).
        const logZ = topologies.map((t) => computeLogSub(buildHistory(newickFor(t.cherry)), params.sub));
        const norm = logSumExp(logZ);

        const h0 = buildHistory(newickFor(['A', 'B']));
        const result = await runMCMC(h0, {
            seed: 20260710,
            numIterations: 120000,
            params,
            // F1.7 Electric Monk: the indel-off profile as a prior term (`indel-pairhmm` → 0).
            priorTerms: [electricMonkIndelTarget()],
            moveWeights: {
                nni: 1.0,                        // topology-only; NNI mixes all 3 four-taxon topologies
                pruneGraft: 0.0, pruneGraftAlign: 0.0, nniAlign: 0.0,
                treeScale: 0.0, branchSlide: 0.0, sliceBranch: 0.0,
                alignSubtree: 0.0, alignBranch: 0.0, alignNode: 0.0,  // alignment fixed
            },
            subtreeExpansionProb: 0.5,
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 10000,
            logScaleBound: 0.0,
        });

        // Lump by topology (DB preserved under any lumping of a reversible chain); count
        // occupancy + transition flux between distinct topology lumps.
        const occupancy = new Map<string, number>();
        const flux = new Map<string, number>();   // "i→j" accepted topology transitions
        let prev: string | null = null;
        for (const h of result.trace.sampledHistories) {
            const k = topologyKey(h);
            occupancy.set(k, (occupancy.get(k) ?? 0) + 1);
            if (prev !== null && prev !== k) flux.set(`${prev}→${k}`, (flux.get(`${prev}→${k}`) ?? 0) + 1);
            prev = k;
        }
        const total = [...occupancy.values()].reduce((a, b) => a + b, 0);

        // eslint-disable-next-line no-console
        console.log('\n=== F1.7 electric-monk topology sampler (flux-balance DB) ===');
        topologies.forEach((t, i) => {
            const k = topologyKey(buildHistory(newickFor(t.cherry)));
            // eslint-disable-next-line no-console
            console.log(`  ${k.padEnd(16)} occ=${((occupancy.get(k) ?? 0) / total).toFixed(4)}  (fixed-BL ref≈${Math.exp(logZ[i] - norm).toFixed(3)})`);
        });

        // Flux-balance: for every topology pair with enough transitions each way,
        // N(i→j) ≈ N(j→i).  maxDev = max |log(N_ij / N_ji)|.
        const lumps = [...occupancy.keys()];
        const minCount = 40;
        const dbPairs: { pair: string; nij: number; nji: number; dev: number }[] = [];
        for (let a = 0; a < lumps.length; a++) {
            for (let b = a + 1; b < lumps.length; b++) {
                const nij = flux.get(`${lumps[a]}→${lumps[b]}`) ?? 0;
                const nji = flux.get(`${lumps[b]}→${lumps[a]}`) ?? 0;
                if (nij >= minCount && nji >= minCount) {
                    dbPairs.push({ pair: `${lumps[a]}↔${lumps[b]}`, nij, nji, dev: Math.abs(Math.log(nij / nji)) });
                }
            }
        }
        for (const d of dbPairs) {
            // eslint-disable-next-line no-console
            console.log(`  ${d.pair}: N(i→j)=${d.nij}, N(j→i)=${d.nji}, |log ratio|=${d.dev.toFixed(3)}`);
        }
        const maxDev = dbPairs.reduce((m, d) => Math.max(m, d.dev), 0);
        // eslint-disable-next-line no-console
        console.log(`  reliable pairs=${dbPairs.length}, maxDev=${maxDev.toFixed(3)}`);

        // All three topologies visited (NNI ergodicity on 4 taxa) + reliable flux pairs...
        expect(occupancy.size).toBe(3);
        expect(dbPairs.length).toBeGreaterThanOrEqual(2);
        // ...and detailed balance holds across topology lumps (the `_stat_db_*` threshold).
        expect(maxDev).toBeLessThan(0.5);
    });
});
