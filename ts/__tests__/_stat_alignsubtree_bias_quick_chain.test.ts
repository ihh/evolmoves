/**
 * Quick chain test: run AS-only chain starting from S1, verify
 * the 5x over-visit bias on the bug channel.
 *
 * If the bias is real and reproducible here, then the chain DOES
 * produce wrong stationary even though per-(src, aux) Q-densities
 * are calibrated (Suspect 1) and matched-reverse density is calibrated.
 *
 * If the bias is gone in current code, my findings are consistent.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, isValidHistory, BuildMSA } from '../history';
import { AlignSubtree, makeTKFLogLikelihood } from '../mcmc';
import { GetTreeNodes, parseBranch } from '../tree';
import { seededRNG, forkRng } from '../rng';

const FIXTURE_ROOT = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases');

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, 1 / k);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function loadFixture(): { S3: History, S1: History, params: TKF92Params } {
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const S3 = parseTreeAndMSA(newick, new Map([
        ['A', '0101'], ['B', '--01'], ['C', '01--'], ['P', '****'], ['R', '****'],
    ]), alphabet).history;
    const S1 = parseTreeAndMSA(newick, new Map([
        ['A', '01--01'], ['B', '----01'], ['C', '--01--'], ['P', '----**'], ['R', '--****'],
    ]), alphabet).history;
    return { S3, S1, params };
}

function historyKey(h: History): string {
    const parts: string[] = [];
    const treeBranches = [...h.tree].sort();
    const pwKeys: string[] = [];
    for (const bk of treeBranches) {
        const [a, b] = parseBranch(bk);
        const pw = h.pairwise.get(a, b);
        if (!pw) continue;
        const pairs = pw.getPairs();
        pwKeys.push(`${bk}:${pairs.map(p => `${p[0]}-${p[1]}`).join(';')}`);
    }
    parts.push('PW=' + pwKeys.join('|'));
    const lenEntries: string[] = [];
    for (const n of [...h.nodeName.nodeToName.keys()].sort((a, b) => a - b)) {
        const l = h.seqLen.get(n);
        lenEntries.push(`${n}=${l ?? '?'}`);
    }
    parts.push('LENS=' + lenEntries.join(','));
    return parts.join('||');
}

describe('AS-only chain bias verification on bimodal fixture', () => {
    it('Restricted (S1, S3) chain: do we observe the 5x bias?', async () => {
        const { S3, S1, params } = loadFixture();
        const allNodes = new Set<number>(S3.nodeName.nodeToName.keys());
        const logTarget = await makeTKFLogLikelihood(params);
        const lp_S3 = await logTarget(S3);
        const lp_S1 = await logTarget(S1);
        const target_ratio = Math.exp(lp_S3 - lp_S1);

        const keyS3 = historyKey(S3);
        const keyS1 = historyKey(S1);

        const N = 20000;
        const rng = seededRNG(20260929);
        let current = S1;   // Start at S1 (low-π state to verify over-visit)
        let visitsS1 = 0, visitsS3 = 0, visitsOther = 0;
        const startT = Date.now();
        const proposalChannel = (rootNode: number, leaves: number[]) =>
            `r=${rootNode},l=${leaves.join('-')}`;

        // Just do the full sampler (no restriction) to see overall stationary
        let nAS = 0;
        for (let i = 0; i < N; i++) {
            // Pick a random subtree
            const { SampleSubtree } = require('../mcmc');
            const expansionProb = 0.5;
            const [subtree, rootNode, leaves] = SampleSubtree(rng, current.tree, expansionProb);
            if (leaves.length < 2) {
                // sample again next iter; visit current
            } else {
                const filtered = leaves.filter((l: number) => l !== rootNode);
                if (filtered.length >= 2) {
                    const nodes = new Set(GetTreeNodes(subtree));
                    nodes.add(rootNode);
                    const [proposed, logHR, /*breakdown*/] = await AlignSubtree(
                        forkRng(rng), nodes, rootNode, filtered, current, Infinity, params,
                    );
                    nAS++;
                    if (!isValidHistory(proposed) || Number.isNaN(logHR)) {
                        // accept fails
                    } else if (Math.log(rng()) < logHR) {
                        current = proposed;
                    }
                }
            }
            const ck = historyKey(current);
            if (ck === keyS1) visitsS1++;
            else if (ck === keyS3) visitsS3++;
            else visitsOther++;
            if ((i + 1) % 2000 === 0) {
                const empR = visitsS1 > 0 ? visitsS3 / visitsS1 : NaN;
                const elapsed = (Date.now() - startT) / 1000;
                process.stderr.write(`  ... ${i+1}/${N} iters: S1=${visitsS1} S3=${visitsS3} other=${visitsOther} ratio=${empR.toFixed(2)} (target ${target_ratio.toFixed(0)}) elapsed=${elapsed.toFixed(1)}s\n`);
            }
        }

        const empRatio = visitsS3 / visitsS1;
        const bias = empRatio / target_ratio;
        process.stderr.write(`\n=== Quick chain test (${N} iter) starting at S1 ===\n`);
        process.stderr.write(`  Target ratio π(S3)/π(S1) = ${target_ratio.toFixed(2)}\n`);
        process.stderr.write(`  Empirical ratio visitS3/visitS1 = ${empRatio.toFixed(2)}\n`);
        process.stderr.write(`  Bias (= empRatio / target_ratio) = ${bias.toFixed(4)}\n`);
        process.stderr.write(`  Bias interpretation:\n`);
        process.stderr.write(`    bias = 1.0: chain converges to target\n`);
        process.stderr.write(`    bias < 1.0: over-visits S1 (low-π state); larger 1/bias means more S1 over-visit\n`);
        process.stderr.write(`  Visits: S1=${visitsS1}, S3=${visitsS3}, other=${visitsOther}\n`);
        process.stderr.write(`  Chain attempted nAS = ${nAS} AS moves\n`);
        process.stderr.write(`  log(empRatio) = ${Math.log(empRatio).toFixed(4)}, log(target) = ${(lp_S3 - lp_S1).toFixed(4)}, diff = ${(Math.log(empRatio) - (lp_S3 - lp_S1)).toFixed(4)}\n`);
    }, 600_000);
});
