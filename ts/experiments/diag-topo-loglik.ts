/**
 * Decisive sampler-vs-model test for BB12029: equilibrate the alignment under
 * OUR TKF92 model on ONE topology and report the equilibrated marginal logL.
 * Run one topology per process (parallelism); compare across topologies.
 *   npx tsx ts/experiments/diag-topo-loglik.ts <tag>     (tag in ours/t200/t380/t555)
 * If bali-phy topologies equilibrate competitively with ours → flat TKF92
 * posterior → SAMPLER failure.  If much worse → peaked → MODEL difference.
 */
import * as fs from 'fs';
import { parseTreeAndMSA } from '../history';
import { makeTKFLogLikelihood } from '../mcmc';
import { runMCMC } from '../mcmc-runner';
import { denseRateMatrixFromJSON } from '../submat';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { TKF92Params } from '../tkf';

function loadModel(modelPath: string): { params: TKF92Params; alphabet: string[] } {
    const json: any = JSON.parse(fs.readFileSync(modelPath, 'utf-8'));
    const alphabet: string[] = json.alphabet.split('');
    const sub = denseRateMatrixFromJSON(json);
    const lambda = json.insrate ?? 0.01;
    let mu = json.delrate ?? lambda * 1.1;
    const r = json.insextprob ?? json.delextprob ?? 0.5;
    if (lambda >= mu) mu = lambda * 1.1;
    return { params: { sub, indel: { lambda, mu, r } }, alphabet };
}

async function main(): Promise<void> {
    const tag = process.argv[2] || 'ours';
    const { params, alphabet } = loadModel('ts/__tests__/__data__/lg.json');
    const ext = extendedObservedAlphabet(alphabet);
    const decodeChar = (c: string): number => decodeResidue(c, ext, 'lenient');
    const leafLines = fs.readFileSync('/tmp/bb12029-reattach/bp/leaves.rows', 'utf-8').trim().split('\n');
    const leafMap = new Map<string, string>();
    for (const ln of leafLines) { const p = ln.split(/\s+/); leafMap.set(p[0], p.slice(1).join('')); }

    const logTarget = makeTKFLogLikelihood(params);
    const newick = fs.readFileSync(`/tmp/bb12029-reattach/bp/${tag}.len.nwk`, 'utf-8').trim();
    const { history } = parseTreeAndMSA(newick, leafMap, ext.alphabet, '-', decodeChar);
    const l0 = await logTarget(history);
    const SECS = Number(process.env.EQ_SECS) || 500;
    const res = await runMCMC(history, {
        seed: 1, numIterations: 100000000, thinning: 100, burnIn: 0,
        bandWidth: Infinity, params, subtreeExpansionProb: 0.6, logScaleBound: 0.5,
        maxWallClockSeconds: SECS,
        moveWeights: {
            alignSubtree: 4, alignBranch: 4, alignNode: 1, treeScale: 1, branchSlide: 2,
            pruneGraftAlign: 0, pruneGraft: 0, gibbsSpr: 0, nniAlign: 0, nni: 0,
        } as any,
    } as any);
    const ll = res.logLikelihoods;
    const max = Math.max(...ll);
    const lastQ = ll.slice(Math.floor(0.75 * ll.length));
    const meanLastQ = lastQ.reduce((s, x) => s + x, 0) / Math.max(1, lastQ.length);
    const firstHalfMax = Math.max(...ll.slice(0, Math.floor(ll.length / 2)));
    // eslint-disable-next-line no-console
    console.log(`${tag}: init=${l0.toFixed(1)} max=${max.toFixed(1)} meanLastQuarter=${meanLastQ.toFixed(1)} firstHalfMax=${firstHalfMax.toFixed(1)} records=${ll.length} plateaued=${(max - firstHalfMax < 8)}`);
}
main().catch((e) => { console.error(e); process.exit(1); });
