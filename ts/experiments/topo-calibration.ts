/**
 * Exact-posterior topology calibration (experiment #1).
 *
 * For small leaf counts (n=4/5/6 → 3/15/105 unrooted topologies) the topology
 * space is enumerable, so we can compute the EXACT topology posterior and ask
 * whether the MCMC actually samples it — the gold-standard "does it converge to
 * the RIGHT answer", not just "ASDSF → 0" (which two chains stuck on the same
 * wrong tree can fake).
 *
 * Matched setup (justified by the move-behaviour probe): on GAP-FREE data with a
 * low indel rate, the topology moves (nni/pruneGraft/nniAlign) keep the leaf
 * alignment FIXED but DO vary branch lengths.  So the comparison is:
 *
 *   - Fix the gap-free alignment A* (the data).
 *   - Use a proper Exp(rate) branch-length prior in BOTH oracle and MCMC.
 *   - Exact posterior per topology τ: prior-Monte-Carlo marginal likelihood
 *       Z(τ) = E_{t~Exp}[ P(A* | τ, t) ],   logZ = logSumExp_i logL_i − log N,
 *     normalised across the enumerated topologies (= P(τ | A*) under the Exp BL
 *     prior — exactly what the MCMC marginalises to).
 *   - MCMC: K chains started from DIVERSE topologies, topology moves only, same
 *     Exp BL prior; tally topology frequencies → P̂(τ).
 *   - Report TV(P̂, P), per-chain ASDSF, true-topology mass, oracle MC-ESS, and
 *     the fraction of samples that left A* (the residual that bounds any gap).
 *
 * Usage:
 *   tsx ts/experiments/topo-calibration.ts <nLeaves> <nCols> <internalBL> \
 *       <iters> <moveset> <nChains> <oracleMC> [seed]
 *   moveset ∈ { nni, nniAlign, mix, mixReplica }
 */
import { runMCMC, MCMCConfig, MCMCMoveWeights } from '../mcmc-runner';
import { runReplicaMCMC } from '../replica-mcmc';
import { makeTKFLogLikelihoodComponents } from '../mcmc';
import { exponentialBranchLengthPrior } from '../priors';
import { parseTreeAndMSA, BuildMSA, History } from '../history';
import { SimulateHistory } from '../simulator';
import { parseNewick, degree } from '../tree';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { historySplits, averageStdDevSplitFrequencies } from '../diagnostics';
import { seededRNG } from '../rng';
import { logSumExp } from '../mathutil';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const m = createDummyAlphabetMapping(dna);
    const M = new DenseRateMatrix(m);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) M.setRate(i, j, 0.4);
    M.setNegativeDiagonal();
    return { sub: M, indel: { lambda, mu, r } };
}

// ---- topology enumeration (unrooted, via rooted insertion + split-set dedup) ----
type T = string | [T, T];
function insertions(t: T, leaf: string): T[] {
    const out: T[] = [[t, leaf]];
    if (Array.isArray(t)) {
        for (const s of insertions(t[0], leaf)) out.push([s, t[1]]);
        for (const s of insertions(t[1], leaf)) out.push([t[0], s]);
    }
    return out;
}
function allRootedTrees(leaves: string[]): T[] {
    let trees: T[] = [[leaves[0], leaves[1]]];
    for (let k = 2; k < leaves.length; k++) {
        const next: T[] = [];
        for (const t of trees) for (const ins of insertions(t, leaves[k])) next.push(ins);
        trees = next;
    }
    return trees;
}
/** Render a rooted structure to Newick with internal names i0.. and per-branch
 *  lengths from `bl()`; the root carries a name but no branch length. */
function renderNewick(t: T, bl: () => number): { newick: string; internalNames: string[] } {
    const names: string[] = [];
    let ic = 0;
    function rec(node: T, isRoot: boolean): string {
        if (typeof node === 'string') return `${node}:${bl().toFixed(6)}`;
        const nm = `i${ic++}`;
        names.push(nm);
        const inner = `(${rec(node[0], false)},${rec(node[1], false)})${nm}`;
        return isRoot ? inner : `${inner}:${bl().toFixed(6)}`;
    }
    return { newick: rec(t, true) + ';', internalNames: names };
}
function splitKeyOf(h: History): string {
    return Array.from(historySplits(h)).sort().join(';');
}

// ---- main ----
const nLeaves = parseInt(process.argv[2] ?? '4', 10);
const nCols = parseInt(process.argv[3] ?? '30', 10);
const internalBL = parseFloat(process.argv[4] ?? '0.10');
const iters = parseInt(process.argv[5] ?? '4000', 10);
const moveset = (process.argv[6] ?? 'nniAlign') as 'nni' | 'nniAlign' | 'mix' | 'mixReplica';
const nChains = parseInt(process.argv[7] ?? '4', 10);
const oracleMC = parseInt(process.argv[8] ?? '20000', 10);
const seed = parseInt(process.argv[9] ?? '1', 10);
// priorMode: 'exp' = iid Exp BL prior (WRONG for total-preserving topology
// moves — they live on the constant-total simplex, manifold mismatch).
// 'simplex' = flat prior + oracle marginalises over the uniform simplex with
// the chain's FIXED total (the matched manifold; use total-preserving moves
// only: nni/nniAlign/branchSlide, NO treeScale).
const priorMode = (process.argv[11] ?? 'exp') as 'exp' | 'simplex';

const leaves = ['a', 'b', 'c', 'd', 'e', 'f'].slice(0, nLeaves);
const pendantBL = 0.3;
const blPriorMean = parseFloat(process.argv[10] ?? '0.3');   // prior mean (DB is prior-independent → bias must persist)
const blRate = 1 / blPriorMean;
const params = dnaParams(0.005, 0.006, 0.3);   // low indel ⇒ gap-free, alignment effectively fixed
const expSample = (rng: () => number) => { let u = rng(); while (u <= 0) u = rng(); return -blPriorMean * Math.log(u); };

(async () => {
    // 1. Enumerate unrooted topologies.
    const rooted = allRootedTrees(leaves);
    const byKey = new Map<string, T>();
    for (const t of rooted) {
        const { newick } = renderNewick(t, () => 0.1);
        const rows = new Map<string, string>();
        for (const l of leaves) rows.set(l, 'A');
        const { internalNames } = renderNewick(t, () => 0.1);
        for (const nm of internalNames) rows.set(nm, '*');
        const h = parseTreeAndMSA(newick, rows, dna).history;
        const key = splitKeyOf(h);
        if (!byKey.has(key)) byKey.set(key, t);
    }
    const topos = [...byKey.entries()].map(([key, t]) => ({ key, t }));
    console.log(`n=${nLeaves} leaves → ${topos.length} unrooted topologies (expected ${doubleFact(2 * nLeaves - 5)}); cols=${nCols}, internalBL=${internalBL}, moveset=${moveset}, chains=${nChains}, oracleMC=${oracleMC}`);

    // 2. Simulate GAP-FREE data on a chosen TRUE topology (topos[0]) until no indels.
    const trueT = topos[0].t;
    const dataRng = seededRNG(seed * 7919);
    let leafRows: Map<string, string> | null = null;
    let trueKey = '';
    for (let attempt = 0; attempt < 2000 && !leafRows; attempt++) {
        const { newick, internalNames } = renderNewickFixed(trueT, pendantBL, internalBL);
        const { tree, branchLengths, nodeNames } = parseNewick(newick);
        const nameToNode = new Map<string, number>(); const nodeToName = new Map<number, string>();
        nodeNames.forEach((nm, idx) => { nameToNode.set(nm, idx); nodeToName.set(idx, nm); });
        const rootNode = nameToNode.get(internalNames[0])!;
        // crude: simulate until every leaf has the same length and BuildMSA is gap-free.
        const h = SimulateHistory(seededRNG(seed * 7919 + attempt + 1), tree, branchLengths, rootNode,
            { nameToNode, nodeToName }, params);
        const lens = leaves.map(l => h.seqLen.get(nameToNode.get(l)!) ?? -1);
        if (lens.some(x => x !== nCols)) continue;
        const msa = BuildMSA(h);
        const gapFree = msa.length === nCols && msa.every(col => leaves.every(l => col.has(nameToNode.get(l)!)));
        if (!gapFree) continue;
        // extract gap-free leaf rows
        const rows = new Map<string, string>();
        for (const l of leaves) {
            const node = nameToNode.get(l)!;
            const seq = h.seqs.get(node)!;
            rows.set(l, Array.from(seq).map(c => dna[c]).join(''));
        }
        leafRows = rows;
        trueKey = topos[0].key;
    }
    if (!leafRows) { console.log('FAILED to simulate gap-free data; raise indel tolerance or lower nCols'); return; }
    void trueKey;

    // 3. Oracle: prior-MC marginal logZ per topology, normalise.
    const comp = makeTKFLogLikelihoodComponents(params);
    const oRng = seededRNG(seed * 104729 + 3);
    const logZ: number[] = [];
    const mcESS: number[] = [];
    for (const { t } of topos) {
        // Build this topology's History ONCE; per MC draw only mutate branch
        // lengths (parseTreeAndMSA per draw was the bottleneck — 200k×).
        const { newick, internalNames } = renderNewick(t, () => 0.1);
        const rows = new Map(leafRows);
        for (const nm of internalNames) rows.set(nm, '*'.repeat(nCols));
        const baseH = parseTreeAndMSA(newick, rows, dna).history;
        const bks = [...baseH.branchLength.keys()];
        const totalBL = nLeaves * pendantBL + (nLeaves - 2) * internalBL;   // = chain's preserved total
        const logLs: number[] = [];
        for (let i = 0; i < oracleMC; i++) {
            if (priorMode === 'simplex') {
                // Marginalise over the UNIFORM simplex with the chain's fixed
                // total — the manifold the total-preserving topology moves live on.
                const sx = uniformSimplex(oRng, bks.length, totalBL);
                bks.forEach((bk, j) => baseH.branchLength.set(bk, sx[j]));
            } else {
                for (const bk of bks) baseH.branchLength.set(bk, expSample(oRng));
            }
            const { logIndel, logSub } = comp(baseH);
            logLs.push(logIndel + logSub);
        }
        // Loop-based log-sum-exp + ESS (logLs can be >100k → no spread/Math.max(...)).
        let mx = -Infinity; for (const v of logLs) if (v > mx) mx = v;
        let s1 = 0, s2 = 0; for (const v of logLs) { const w = Math.exp(v - mx); s1 += w; s2 += w * w; }
        logZ.push(mx + Math.log(s1) - Math.log(oracleMC));
        mcESS.push((s1 * s1) / s2);
    }
    const lognorm = logSumExp(logZ);
    const exact = logZ.map(z => Math.exp(z - lognorm));

    // 4. MCMC: K chains from DIVERSE start topologies, topology moves only.
    //    simplex mode → FLAT prior (the chain's total-preserving moves keep it on
    //    the constant-total simplex, matching the oracle); exp mode → Exp prior.
    const priorTerms = priorMode === 'simplex' ? [] : [exponentialBranchLengthPrior(blRate)];
    const mw = movesetWeights(moveset);
    const perChainSamples: History[][] = [];
    for (let c = 0; c < nChains; c++) {
        const startT = topos[c % topos.length].t;       // overdispersed starts
        const { newick, internalNames } = renderNewickFixed(startT, pendantBL, internalBL);
        const rows = new Map(leafRows);
        for (const nm of internalNames) rows.set(nm, '*'.repeat(nCols));
        const startH = parseTreeAndMSA(newick, rows, dna).history;
        let samples: History[];
        if (moveset === 'mixReplica') {
            const rr = await runReplicaMCMC(startH, {
                seed: seed * 31 + c, numIterations: iters, params, moveWeights: mw,
                subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning: 5, burnIn: Math.floor(iters * 0.25),
                priorTerms, temperatures: [1, 1.5, 2.2, 3.3], swapInterval: 20, alphabet: dna,
            });
            samples = rr.coldTrace.sampledHistories;
        } else {
            const r = await runMCMC(startH, {
                seed: seed * 31 + c, numIterations: iters, params, moveWeights: mw,
                subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning: 5, burnIn: Math.floor(iters * 0.25),
                priorTerms,
                reattachAttach: (['reattachLik', 'pgaLik'] as string[]).includes(moveset) ? 'likelihood' : 'uniform',
                reattachAttachBeta: parseFloat(process.argv[12] ?? '0.1'),
                pendantTries: parseInt(process.argv[13] ?? '4', 10),  // K; lower = faster DB calibration (same in both arms)
            } as MCMCConfig);
            samples = r.sampledHistories;
        }
        perChainSamples.push(samples);
    }

    // 5. Empirical topology marginal (pooled) + residual alignment-move fraction.
    const keyToIdx = new Map(topos.map((t, i) => [t.key, i]));
    const counts = new Array(topos.length).fill(0);
    let pooled = 0, offManifold = 0;
    const firstAln = alnSig(perChainSamples[0]?.[0]);
    for (const chain of perChainSamples) for (const h of chain) {
        const k = splitKeyOf(h);
        const idx = keyToIdx.get(k);
        if (idx !== undefined) counts[idx]++; else offManifold++;
        if (alnSig(h) !== firstAln) offManifold += 0;  // (tracked separately below)
        pooled++;
    }
    const alnMoved = perChainSamples.flat().filter(h => alnSig(h) !== firstAln).length;
    const empirical = counts.map(c => c / Math.max(1, pooled - offManifold));

    // 6. Metrics.
    const tv = 0.5 * exact.reduce((s, p, i) => s + Math.abs(p - empirical[i]), 0);
    const asdsf = nChains >= 2 ? averageStdDevSplitFrequencies(perChainSamples) : NaN;
    const trueIdx = topos.findIndex(t => t.key === topos[0].key); // truth = topos[0]
    const exactSorted = exact.map((p, i) => ({ i, p })).sort((a, b) => b.p - a.p);

    console.log(`\nsimulated ${nCols}-col gap-free data; pooled MCMC samples=${pooled}, off-manifold(topo)=${offManifold}, alignment-moved=${alnMoved}`);
    console.log(`oracle MC-ESS per topology: min=${Math.min(...mcESS).toFixed(0)} median=${median(mcESS).toFixed(0)} (of ${oracleMC})`);
    console.log(`\n  topo   exactP    mcmcP    | (top by exactP)`);
    for (const { i, p } of exactSorted.slice(0, Math.min(8, topos.length))) {
        const star = i === trueIdx ? ' *TRUE' : '';
        console.log(`  ${String(i).padStart(3)}   ${p.toFixed(4)}   ${empirical[i].toFixed(4)}${star}`);
    }
    console.log(`\n=== TV(exact, mcmc) = ${tv.toFixed(4)}   ASDSF = ${Number.isFinite(asdsf) ? asdsf.toFixed(4) : 'n/a'}   true-topo exactP=${exact[trueIdx].toFixed(4)} mcmcP=${empirical[trueIdx].toFixed(4)} ===`);
    console.log(`per-chain distinct topologies: ${perChainSamples.map(c => new Set(c.map(splitKeyOf)).size).join('/')}`);
})();

// ---- helpers ----
function doubleFact(n: number): number { let r = 1; for (let k = n; k > 1; k -= 2) r *= k; return r; }
/** Uniform on the simplex {Σ x = total, x ≥ 0} (Dirichlet(1..1) scaled). */
function uniformSimplex(rng: () => number, k: number, total: number): number[] {
    const g = new Array(k);
    let s = 0;
    for (let i = 0; i < k; i++) { let u = rng(); while (u <= 0) u = rng(); g[i] = -Math.log(u); s += g[i]; }
    return g.map(x => (x / s) * total);
}
function median(a: number[]): number { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; }
function renderNewickFixed(t: T, pendant: number, internal: number): { newick: string; internalNames: string[] } {
    // leaves get `pendant`, internal edges get `internal`.
    const names: string[] = [];
    let ic = 0;
    function rec(node: T, isRoot: boolean): string {
        if (typeof node === 'string') return `${node}:${pendant.toFixed(6)}`;
        const nm = `i${ic++}`; names.push(nm);
        const inner = `(${rec(node[0], false)},${rec(node[1], false)})${nm}`;
        return isRoot ? inner : `${inner}:${internal.toFixed(6)}`;
    }
    return { newick: rec(t, true) + ';', internalNames: names };
}
function movesetWeights(m: string): MCMCMoveWeights {
    switch (m) {
        case 'nniPure': return { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0, nni: 1 };
        // PGA is the move whose uniform-simplex BL base measure SBC validated
        // (sampleBranchLengthsPerReplicate). Cleanest match for the simplex oracle.
        case 'pgaPure': return { alignSubtree: 0, pruneGraftAlign: 1, pruneGraft: 0, treeScale: 0, branchSlide: 0 };
        // Total-preserving moves only (nni + branchSlide both keep Σ bl fixed) —
        // for the 'simplex' priorMode comparison.  NO treeScale (it scales the total).
        case 'nniSlide': return { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 2, nni: 4 };
        case 'nniAlignSlide': return { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 2, nniAlign: 4 };
        case 'nniAlignPure': return { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0, nniAlign: 1 };
        case 'tsbsNni': return { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 4, branchSlide: 4, nni: 1 };
        case 'nni': return { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 1, branchSlide: 1, nni: 4 };
        // reattachMtm differential pair: identical weights, differ ONLY in the
        // attachment policy (uniform vs likelihood) via `reattachAttach` in the
        // runMCMC config — isolates the likelihood selection-Hastings.  branchSlide
        // (identical in both arms) mixes branch lengths for the BL marginal.
        case 'reattachUniform': return { reattachMtm: 4, branchSlide: 2 };
        case 'reattachLik': return { reattachMtm: 4, branchSlide: 2 };
        // SPRA differential pair (validates the #SPRA/SPR-use-likelihood change):
        // identical weights, differ ONLY in attach policy (uniform vs likelihood)
        // via `reattachAttach` — isolates the SPRA(K=1) likelihood selection-Hastings.
        case 'pgaUniform': return { alignSubtree: 0, pruneGraftAlign: 4, pruneGraft: 0, treeScale: 0, branchSlide: 2 };
        case 'pgaLik': return { alignSubtree: 0, pruneGraftAlign: 4, pruneGraft: 0, treeScale: 0, branchSlide: 2 };
        case 'mix': return { alignSubtree: 0, pruneGraftAlign: 1, pruneGraft: 1, treeScale: 1, branchSlide: 1, nniAlign: 2, nni: 2 };
        case 'mixReplica': return { alignSubtree: 0, pruneGraftAlign: 1, pruneGraft: 1, treeScale: 1, branchSlide: 1, nniAlign: 2, nni: 2 };
        case 'nniAlign':
        default: return { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 1, branchSlide: 1, nniAlign: 4 };
    }
}
function alnSig(h: History | undefined): string {
    if (!h) return '';
    const msa = BuildMSA(h);
    // leaf-only presence pattern per column (alignment structure over leaves).
    const leafNodes = Array.from(h.seqLen.keys()).filter(n => degree(n, h.tree) === 1).sort((a, b) => a - b);
    return msa.map(col => leafNodes.map(n => (col.has(n) ? '1' : '0')).join('')).join('|');
}
