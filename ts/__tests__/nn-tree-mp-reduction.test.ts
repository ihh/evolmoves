/**
 * INC-A gate: the pluggable-component Pass reproduces the Felsenstein oracle BIT-IDENTICALLY.
 *
 * `runTreeMPPass(FELS_EXPM_PASS)` must be `Object.is`-equal to `computeColumnNodeMarginals` (the untouched
 * Increment-1 oracle) at every present node + column, and Σ_col of the root readout == `computeLogSub`. This
 * proves the framework generalizes the exact inside+outside pass without a single-ULP drift — the reduction
 * anchor every neural rung sits on. `computeColumnNodeMarginals` stays untouched, so its own R²=1 test is the
 * cross-check.
 */
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, BuildMSA } from '../history';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { computeLogSub } from '../mcmc';
import { GetTreeNodes } from '../tree';
import { logSumExp } from '../mathutil';
import { computeColumnNodeMarginals } from '../felsenstein-marginals';
import { makeTreeMPContext, runTreeMPPass, FELS_EXPM_PASS } from '../nn/shared/tree-mp';

const dna: Alphabet = ['A', 'C', 'G', 'T'];

function dnaQ(): DenseRateMatrix {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    const rates = [[0, 0.3, 0.15, 0.1], [0.3, 0, 0.12, 0.25], [0.15, 0.12, 0, 0.2], [0.1, 0.25, 0.2, 0]];
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rates[i][j]);
    Q.setNegativeDiagonal();
    return Q;
}

describe('nn-tree-mp — FelsExpm config is BIT-IDENTICAL to the Felsenstein oracle (INC-A reduction gate)', () => {
    it('runTreeMPPass(FELS_EXPM_PASS) == computeColumnNodeMarginals (Object.is) at every node/column; Σ == computeLogSub', () => {
        const sub = dnaQ();
        const newick = '(((a:0.3,b:0.5)e:0.2,(c:0.4,d:0.35)f:0.25)g:0.3,x:0.45)h;';
        const rows = new Map<string, string>([
            ['a', 'ACGTACG'], ['b', 'ACCTACA'], ['c', 'AGGTTCG'], ['d', 'ACGTACG'], ['x', 'TCGAACG'],
            ['e', '*******'], ['f', '*******'], ['g', '*******'], ['h', '*******'],
        ]);
        const history = parseTreeAndMSA(newick, rows, dna).history;
        const A = sub.getSize() - 1;
        const nodes = Array.from(GetTreeNodes(history.tree));
        const root = nodes[nodes.length - 1];
        const prefels = precomputeFelsensteinParams(sub, history.branchLength, history.tree, root);
        const ctx = makeTreeMPContext(prefels, root, A);
        const msa = BuildMSA(history);

        let total = 0, checked = 0;
        for (const col of msa) {
            const res = ColumnResidues(col, history.seqs);
            const oracle = computeColumnNodeMarginals(prefels, col, res, root, A);
            const framework = runTreeMPPass(ctx, col, res, FELS_EXPM_PASS);
            // Same node set.
            expect([...framework.keys()].sort()).toEqual([...oracle.keys()].sort());
            // BIT-IDENTICAL per node + per channel.
            for (const [v, g] of oracle) {
                const gf = framework.get(v)!;
                expect(gf.length).toBe(g.length);
                for (let i = 0; i < g.length; i++) { expect(Object.is(gf[i], g[i])).toBe(true); checked++; }
            }
            total += ColumnLogProb(res, col, history.tree, prefels, root);
        }
        expect(total).toBeCloseTo(computeLogSub(history, sub), 9);
        expect(checked).toBeGreaterThan(100);
        // and the framework's own readout sums to computeLogSub too (root marginal per column).
        let fwdTotal = 0;
        for (const col of msa) {
            const res = ColumnResidues(col, history.seqs);
            fwdTotal += logSumExp(runTreeMPPass(ctx, col, res, FELS_EXPM_PASS).get(root)!);
        }
        expect(fwdTotal).toBeCloseTo(computeLogSub(history, sub), 9);
    });
});
