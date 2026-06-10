/**
 * Is the single-branch alignment resample a GIBBS move, and is the "~4%" we see
 * an ACCEPTANCE rate (bug — Gibbs must never reject) or merely the fraction of
 * resamples that CHANGE the alignment under 100% acceptance (fine)?
 *
 * For a Gibbs move logHR ≡ 0 for EVERY proposal (proposal density = exact
 * conditional ⇒ q-ratio cancels target ratio), so `log(u) < logHR` is always
 * true ⇒ 100% acceptance.  This probe measures, per single-branch proposal:
 *   - logHR (returned by AlignSubtree) and whether it is ~0;
 *   - whether the resampled alignment on (u,v) is SILENT (== current) or CHANGED;
 *   - the decomposition logHR = rewind + pathsRatio + targetRatio.
 * Then it reports the runner's acceptance criterion `log(u) < logHR` split by
 * silent/changed, so we can read off directly:
 *   (A) logHR~0 everywhere, accept~100%, "4%" == changed-rate  → fine (metric);
 *   (B) logHR<0, accept~4%                                     → BUG (not Gibbs).
 *
 *   npx tsx diag-branch-gibbs.ts [D] [band|both] [nPerBranch]
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap, parseBranch, makeBranchKey, Node } from '../../../tree';
import { History } from '../../../history';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { AlignSubtree } from '../../../mcmc';

function alnPairs(h: History, u: Node, v: Node): string {
    const key = makeBranchKey(u, v);
    for (const [bk, a] of h.pairwise) if (bk === key) return JSON.stringify(a.getPairs());
    return 'MISSING';
}
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);

function meanLeafLen(h: History): number {
    const ls: number[] = [];
    for (const [n, L] of h.seqLen.entries()) {
        let d = 0; for (const bk of h.tree) { const [a, b] = parseBranch(bk); if (a === n || b === n) d++; }
        if (d === 1) ls.push(L);
    }
    return ls.reduce((a, b) => a + b, 0) / Math.max(1, ls.length);
}

async function run(start: History, label: string, band: number, nPer: number, params: any) {
    const branches = Array.from(start.tree);
    const L = meanLeafLen(start);
    const rng = seededRNG(7777);
    type Rec = { logHR: number; rewind: number; path: number; target: number; silent: boolean; accept: boolean };
    const recs: Rec[] = [];
    for (const branchKey of branches) {
        const [u, v] = parseBranch(branchKey);
        const cur = alnPairs(start, u, v);
        for (let p = 0; p < nPer; p++) {
            let h2: History, logHR: number, bd: any;
            try { [h2, logHR, bd] = await AlignSubtree(rng, new Set([u, v]), u, [v], start, band, params); }
            catch { continue; }
            recs.push({
                logHR,
                rewind: bd.rewindLogHR,
                path: bd.logSampledPathsProbRev_usingPostRebuild - bd.logProbSampledPathsFwd,
                target: bd.logTargetHistoryPrime - bd.logTargetHistory,
                silent: alnPairs(h2, u, v) === cur,
                accept: Math.log(rng()) < logHR, // the runner's exact criterion
            });
        }
    }
    const n = recs.length;
    const sil = recs.filter(r => r.silent), chg = recs.filter(r => !r.silent);
    const near0 = (rs: Rec[]) => rs.filter(r => Math.abs(r.logHR) < 0.01).length;
    const acc = (rs: Rec[]) => rs.filter(r => r.accept).length;
    const mLogHR = mean(recs.map(r => r.logHR));
    console.log(`\n## ${label}  band=${band === Infinity ? 'inf' : band}  meanLeafL=${L.toFixed(1)}  (${n} single-branch proposals)`);
    console.log(`  logHR overall: mean=${mLogHR.toFixed(2)}  per-residue=${(mLogHR / Math.max(1, L)).toFixed(3)}  |logHR|<0.01: ${near0(recs)}/${n} (${(100 * near0(recs) / n).toFixed(1)}%)`);
    console.log(`  SILENT (resample==current): ${sil.length} (${(100 * sil.length / n).toFixed(1)}%)  meanLogHR=${mean(sil.map(r => r.logHR)).toFixed(3)}  |logHR|<0.01:${near0(sil)}/${sil.length}  accepted=${acc(sil)}/${sil.length}`);
    console.log(`  CHANGED(resample!=current): ${chg.length} (${(100 * chg.length / n).toFixed(1)}%)  meanLogHR=${mean(chg.map(r => r.logHR)).toFixed(2)}  |logHR|<0.01:${near0(chg)}/${chg.length}  accepted=${acc(chg)}/${chg.length}`);
    console.log(`  RUNNER acceptance (log(u)<logHR): ${acc(recs)}/${n} = ${(100 * acc(recs) / n).toFixed(1)}%`);
    console.log(`  decomp means: rewind=${mean(recs.map(r => r.rewind)).toFixed(2)}  paths=${mean(recs.map(r => r.path)).toFixed(2)}  target=${mean(recs.map(r => r.target)).toFixed(2)}  | for Gibbs need rewind+paths==-target: ${(mean(recs.map(r => r.rewind)) + mean(recs.map(r => r.path))).toFixed(2)} vs ${(-mean(recs.map(r => r.target))).toFixed(2)}`);
}

async function main() {
    const D = Number(process.argv[2] ?? 1);
    const bandArg = process.argv[3] ?? 'both';
    const nPer = Number(process.argv[4] ?? 15);
    const nLeaves = Number(process.argv[5] ?? 12);
    const lambda = Number(process.argv[6] ?? 0.475);
    const mu = Number(process.argv[7] ?? 0.5);
    const r = Number(process.argv[8] ?? 0.90);
    const truthSeed = 20260611, dispSeed = 52;
    const { buildProteinTkfParams, randomBifurcatingTree, displaceHistory } = await import('../recovery');
    const params = buildProteinTkfParams(lambda, mu, r);
    const truthRng = seededRNG(truthSeed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, nLeaves);
    const bkk = Array.from(tree); const bl: BranchLengthMap = new Map();
    const dd = sampleUniformSimplex(truthRng, bkk.length, 1.0); bkk.forEach((k, i) => bl.set(k, dd[i]));
    const truth = SimulateHistory(truthRng, tree, bl, rootNode, nodeName, params);
    const displaced = D === 0 ? truth : await displaceHistory(seededRNG(truthSeed + dispSeed), truth, D, params, 24);
    const bands = bandArg === 'both' ? [24, Infinity] : [bandArg === 'inf' ? Infinity : Number(bandArg)];
    console.log(`# single-branch AlignSubtree: Gibbs ⇒ logHR≡0 ⇒ 100% accept; nPerBranch=${nPer}`);
    for (const band of bands) {
        await run(truth, 'TRUTH-INIT', band, nPer, params);
        await run(displaced, `DISPLACED(D=${D})`, band, nPer, params);
    }
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
