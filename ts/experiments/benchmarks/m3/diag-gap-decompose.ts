/**
 * Gap decomposition of the displaced START (no MCMC) — the prerequisite
 * measurement for the alignment-recovery / T(D) study.
 *
 * For a fixed 12-leaf truth, build the D-PGA-displaced start for a sweep of
 * D and report, per (D, dispSeed):
 *   - realized RF(start, truth)            ← measured topology severity (P1-7)
 *   - alignmentDistance(start, truth) ∈[0,1]← measured alignment severity
 *   - total / indel / sub logL gap = start − truth (negative = worse)
 *   - max internal seq len, mean leaf len   ← catch PGA length blow-up
 *
 * This answers two prerequisite questions before any relaxation-time harness:
 *   (1) does displacement severity grow monotonically with D?  (P1-7: D is
 *       a generator, the x-axis must be MEASURED severity)
 *   (2) where does the 790-nat displaced-gap live — indel side (bad gaps /
 *       length) or substitution side (misaligned residues / branch lengths)?
 *       (Phase D, decompose before speculating).
 *
 *   npx tsx ts/experiments/benchmarks/m3/diag-gap-decompose.ts [nLeaves] [truthSeed]
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap, degree } from '../../../tree';
import { History } from '../../../history';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { robinsonFouldsDistance, alignmentDistance } from '../../../diagnostics';
import { makeTKFLogLikelihoodComponents } from '../../../mcmc';

async function main() {
    const nLeaves = Number(process.argv[2] ?? 12);
    const truthSeed = Number(process.argv[3] ?? 20260611);
    const ROOT = 2 * nLeaves - 2;
    const BAND = 24;
    const Ds = [0, 1, 2, 3, 5, 8];
    const dispSeeds = [52, 53, 54]; // multiple displacement seeds = random effect (P1-7)

    const { buildProteinTkfParams, randomBifurcatingTree, displaceHistory } = await import('../recovery');
    const params = buildProteinTkfParams(0.475, 0.5, 0.90);
    // makeTKFLogLikelihood is async; use the sync component sum logIndel+logSub
    // (= logL at T=1) for these scalar diagnostics.
    const comp = makeTKFLogLikelihoodComponents(params);
    const llOf = (h: History) => { const c = comp(h); return c.logIndel + c.logSub; };

    const truthRng = seededRNG(truthSeed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, nLeaves);
    const bk = Array.from(tree); const bl: BranchLengthMap = new Map();
    const d = sampleUniformSimplex(truthRng, bk.length, 1.0); bk.forEach((k, i) => bl.set(k, d[i]));
    const truth = SimulateHistory(truthRng, tree, bl, rootNode, nodeName, params);

    const rfTo = (a: History, b: History) =>
        robinsonFouldsDistance(a.tree, ROOT, a.nodeName.nodeToName, b.tree, ROOT, b.nodeName.nodeToName);
    const leafLens = (h: History) => Array.from(h.seqLen.entries())
        .filter(([n]) => degree(n, h.tree) === 1).map(([, L]) => L);
    const maxInternalLen = (h: History) => Math.max(...Array.from(h.seqLen.entries())
        .filter(([n]) => degree(n, h.tree) > 1).map(([, L]) => L));
    const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);

    const truthLL = llOf(truth);
    const truthC = comp(truth);
    const truthLeafLens = leafLens(truth).sort((a, b) => a - b);
    console.log(`# TRUTH ${nLeaves}-leaf seed=${truthSeed}: logL=${truthLL.toFixed(1)} (indel=${truthC.logIndel.toFixed(1)} sub=${truthC.logSub.toFixed(1)})`);
    console.log(`#   leaf L: min=${truthLeafLens[0]} median=${truthLeafLens[Math.floor(truthLeafLens.length / 2)]} max=${truthLeafLens[truthLeafLens.length - 1]} mean=${mean(truthLeafLens).toFixed(0)}; maxInternal=${maxInternalLen(truth)}`);
    console.log(`# Each row = displaced START (D force-accepted PGA moves), gap = start − truth.`);
    console.log(`# D  seed | RF  alnDist |   ΔlogL   Δindel    Δsub | maxIntL meanLeafL`);

    for (const D of Ds) {
        const rows: string[] = [];
        const gaps: number[] = [];
        for (const ds of dispSeeds) {
            const dispRng = seededRNG(truthSeed + ds);
            const start = D === 0 ? truth : await displaceHistory(dispRng, truth, D, params, BAND);
            const rf = rfTo(start, truth);
            const aln = alignmentDistance(start, truth);
            const c = comp(start);
            const ll = c.logIndel + c.logSub;
            gaps.push(ll - truthLL);
            rows.push(`${String(D).padStart(2)} ${String(ds).padStart(4)} | ${String(rf).padStart(2)}  ${aln.toFixed(3)} | ${(ll - truthLL).toFixed(1).padStart(8)} ${(c.logIndel - truthC.logIndel).toFixed(1).padStart(8)} ${(c.logSub - truthC.logSub).toFixed(1).padStart(8)} | ${String(maxInternalLen(start)).padStart(6)} ${mean(leafLens(start)).toFixed(0).padStart(7)}`);
            if (D === 0) break; // D=0 is the truth itself; one row suffices
        }
        for (const r of rows) console.log(r);
        if (D > 0) console.log(`#   D=${D} meanΔlogL over ${dispSeeds.length} seeds = ${mean(gaps).toFixed(1)}`);
    }
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
