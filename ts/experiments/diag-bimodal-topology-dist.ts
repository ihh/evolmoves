/**
 * Track tree topology distribution across move configurations on the
 * bimodal fixture.  REFRAMES the bimodal investigation.
 *
 * Result (50k iter each):
 *   alignSubtree=1     : 100% (AB)C [original h0 topology]
 *   AS=0.5+PGA=0.5     : 99.0% (BC)A, 0.6% (AC)B, 0.4% (AB)C
 *   PGA=1.0            : 89.6% (BC)A, 5.2% (AC)B, 5.2% (AB)C
 *
 * PGA does SPR.  Chain prefers (BC)A topology where Y=Z (identical
 * sequences both = "01") are sisters.  Biologically natural — the
 * data favours grouping the identical pair.
 *
 * Earlier observations now reinterpreted:
 *   - The OTHER bucket inflation in mixed AS+PGA wasn't a DB violation
 *     in P-length sampling.  It corresponds to the chain being in
 *     (BC)A topology where the (AB)C-defined M1-M5 buckets are
 *     differently populated.
 *
 *   - PGA's apparent "P=2 bias" (88% mass at P=2) was an aggregate
 *     across topologies.  Specific to (BC)A topology, P=2 is the
 *     natural P-length (B,C identical → P matches both perfectly).
 *
 *   - The bimodal mh_vs_exact test compares chain to a boss oracle
 *     baked on a FIXED tree topology, which doesn't account for the
 *     SPR moves PGA performs.
 *
 * Next question: in AS+PGA mixed, the chain in (BC)A topology gives
 * M1 emp = 0.013 (under-allocation).  Pure PGA in (BC)A gives M1 emp
 * roughly correct.  This suggests AS — applied to a (BC)A history
 * (not its original topology) — perturbs the alignment marginal
 * away from π.  Worth a focused audit.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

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

function topoKey(h: History): string {
    return Array.from(h.tree).sort().join(';');
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '50000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);
    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length)],
        ['B', cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length)],
        ['C', cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length)],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    process.stderr.write(`h0 topology: ${topoKey(h0)}\n`);

    const configs: Array<[string, { alignSubtree: number; pruneGraftAlign: number }]> = [
        ['alignSubtree=1', { alignSubtree: 1, pruneGraftAlign: 0 }],
        ['AS=0.5+PGA=0.5', { alignSubtree: 0.5, pruneGraftAlign: 0.5 }],
        ['PGA=1', { alignSubtree: 0, pruneGraftAlign: 1 }],
    ];

    for (const [name, w] of configs) {
        const tCounts = new Map<string, number>();
        let samples = 0;
        const onSample = (h: History, it: number) => {
            if (it < 5000) return;
            samples++;
            const t = topoKey(h);
            tCounts.set(t, (tCounts.get(t) ?? 0) + 1);
            if ((it + 1) % 20000 === 0) {
                const top = [...tCounts.entries()].sort((a, b) => b[1] - a[1])[0];
                process.stderr.write(`  iter ${it + 1}: top topo=${top[0].slice(0, 30)}…(${(top[1] / samples).toFixed(3)})\n`);
            }
        };
        process.stderr.write(`\n=== ${name} ===\n`);
        await runMCMC(h0, {
            seed: SEED, numIterations: NUM_ITER, params,
            moveWeights: { ...w, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            onSample, skipSampledHistoriesStorage: true,
        });
        process.stderr.write(`\nTopology distribution (${name}):\n`);
        for (const [t, c] of [...tCounts.entries()].sort((a, b) => b[1] - a[1]))
            process.stderr.write(`  ${t}: ${(c / samples).toFixed(4)}\n`);
    }
}

main();
