/**
 * Does AlignSubtree on the MINIMAL 3-branch star around one internal node
 * behave like BAli-Phy's `sample_node` (joint CLV-emission resample of all
 * incident alignments)?  Earlier probes used random subExp (mostly single
 * branch) or large connected peels — neither is the clean around-a-node case.
 *
 * Here we force, for each internal node m of degree 3, the subtree
 * {(m,a),(m,b),(m,c)} with rootNode=a, leaves=[b,c] (matching SampleSubtree's
 * peripheral-root convention), and run N AlignSubtree proposals, decomposing
 * logHR into Target / Q and measuring whether the proposed alignment improves.
 * Compared against the single-branch case, at band 24 and full band.
 *
 *   npx tsx diag-as-around-node.ts [D] [nPerNode]
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap, degree, parseBranch, Node, BranchKey } from '../../../tree';
import { History } from '../../../history';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { AlignSubtree, makeTKFLogLikelihoodComponents } from '../../../mcmc';

function neighbours(m: Node, tree: Set<BranchKey>): Node[] {
    const ns: Node[] = [];
    for (const bk of tree) { const [u, v] = parseBranch(bk); if (u === m) ns.push(v); else if (v === m) ns.push(u); }
    return ns;
}

async function main() {
    const D = Number(process.argv[2] ?? 1);
    const nPerNode = Number(process.argv[3] ?? 40);
    const nLeaves = 12, truthSeed = 20260611, dispSeed = 52;

    const { buildProteinTkfParams, randomBifurcatingTree, displaceHistory } = await import('../recovery');
    const params = buildProteinTkfParams(0.475, 0.5, 0.90);
    // makeTKFLogLikelihood is async; this scout only needs the sync component sum
    // logIndel+logSub (= logL at T=1).
    const comp = makeTKFLogLikelihoodComponents(params);
    const llOf = (h: History) => { const c = comp(h); return c.logIndel + c.logSub; };
    const truthRng = seededRNG(truthSeed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, nLeaves);
    const bkk = Array.from(tree); const bl: BranchLengthMap = new Map();
    const dd = sampleUniformSimplex(truthRng, bkk.length, 1.0); bkk.forEach((k, i) => bl.set(k, dd[i]));
    const truth = SimulateHistory(truthRng, tree, bl, rootNode, nodeName, params);
    const start = D === 0 ? truth : await displaceHistory(seededRNG(truthSeed + dispSeed), truth, D, params, 24);
    const startSub = comp(start).logSub;
    console.log(`# D=${D} stuck start: logL=${llOf(start).toFixed(1)} dSub=${(startSub - comp(truth).logSub).toFixed(1)} nPerNode=${nPerNode}`);

    const internalNodes = Array.from(new Set(Array.from(start.tree).flatMap(bk => parseBranch(bk))))
        .filter(n => degree(n, start.tree) === 3);
    const singleBranches = Array.from(start.tree);

    for (const band of [24, Infinity]) {
        // --- around-a-node: 3-branch star ---
        let aValid = 0, aAcc = 0, aTpos = 0; let aBestT = -Infinity; let aSumT = 0;
        const rngA = seededRNG(4242);
        for (const m of internalNodes) {
            const nb = neighbours(m, start.tree);
            if (nb.length !== 3) continue;
            const [a, b, c] = nb;
            const nodesToRealign = new Set<Node>([m, a, b, c]);
            for (let p = 0; p < nPerNode; p++) {
                let h2: History, logHR: number, bd: any;
                try { [h2, logHR, bd] = await AlignSubtree(rngA, nodesToRealign, a, [b, c], start, band, params); }
                catch { continue; }
                aValid++;
                const target = bd.logTargetHistoryPrime - bd.logTargetHistory;
                aSumT += target; aBestT = Math.max(aBestT, target); if (target > 0) aTpos++;
                if (Math.log(rngA()) < logHR) aAcc++;
            }
        }
        // --- single branch (baseline) ---
        let sValid = 0, sAcc = 0, sTpos = 0; let sBestT = -Infinity; let sSumT = 0;
        const rngS = seededRNG(4242);
        for (const bk of singleBranches) {
            const [u, v] = parseBranch(bk);
            for (let p = 0; p < nPerNode; p++) {
                let h2: History, logHR: number, bd: any;
                try { [h2, logHR, bd] = await AlignSubtree(rngS, new Set([u, v]), u, [v], start, band, params); }
                catch { continue; }
                sValid++;
                const target = bd.logTargetHistoryPrime - bd.logTargetHistory;
                sSumT += target; sBestT = Math.max(sBestT, target); if (target > 0) sTpos++;
                if (Math.log(rngS()) < logHR) sAcc++;
            }
        }
        const bn = band === Infinity ? 'inf' : '24';
        console.log(`band=${bn} AROUND-NODE (3-star, ${internalNodes.length} nodes): valid=${aValid} accept=${aAcc} (${(100 * aAcc / Math.max(1, aValid)).toFixed(1)}%)  Target mean=${(aSumT / Math.max(1, aValid)).toFixed(1)} BEST=${aBestT.toFixed(1)} frac(>0)=${(aTpos / Math.max(1, aValid)).toFixed(3)}`);
        console.log(`band=${bn} SINGLE-BRANCH (${singleBranches.length} br):      valid=${sValid} accept=${sAcc} (${(100 * sAcc / Math.max(1, sValid)).toFixed(1)}%)  Target mean=${(sSumT / Math.max(1, sValid)).toFixed(1)} BEST=${sBestT.toFixed(1)} frac(>0)=${(sTpos / Math.max(1, sValid)).toFixed(3)}`);
    }
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
