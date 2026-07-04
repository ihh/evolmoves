/**
 * Increment 1 (reproduce-Felsenstein tree MP): the per-node marginals ARE Felsenstein — the R²=1 anchor.
 *
 * The log-semiring inside+outside pass (`computeColumnNodeMarginals`) must reproduce the exact column
 * likelihood at EVERY present node: `logSumExp_i γ_v[i] == ColumnLogProb` for every v, the root readout ==
 * `ColumnLogProb`, and Σ_col == `computeLogSub`.  This is the reference the neural tree message-passing (Rung 0
 * of the ladder) sits exactly on — pure Felsenstein, no learnable weights.  Gapless fixture ⇒ every node is
 * present (the induced-subtree/gap-column bookkeeping is a later increment).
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

const dna: Alphabet = ['A', 'C', 'G', 'T'];

function dnaQ(): DenseRateMatrix {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    // A non-symmetric-but-reversible GTR-ish Q (distinct off-diagonals + non-uniform π via setRate scaling)
    // to make the outside pass exercise the pullUp-not-pullDown reversible handling.
    const rates = [[0, 0.3, 0.15, 0.1], [0.3, 0, 0.12, 0.25], [0.15, 0.12, 0, 0.2], [0.1, 0.25, 0.2, 0]];
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rates[i][j]);
    Q.setNegativeDiagonal();
    return Q;
}

describe('felsenstein-marginals — per-node marginals reproduce the column likelihood exactly (Rung-0 anchor)', () => {
    it('every present node reads out ColumnLogProb; Σ_col == computeLogSub', () => {
        const sub = dnaQ();
        // Gapless 5-leaf MSA (every column fully present ⇒ every node present).
        const newick = '(((a:0.3,b:0.5)e:0.2,(c:0.4,d:0.35)f:0.25)g:0.3,x:0.45)h;';
        const rows = new Map<string, string>([
            ['a', 'ACGTACG'], ['b', 'ACCTACA'], ['c', 'AGGTTCG'], ['d', 'ACGTACG'], ['x', 'TCGAACG'],
            ['e', '*******'], ['f', '*******'], ['g', '*******'], ['h', '*******'],
        ]);
        const history = parseTreeAndMSA(newick, rows, dna).history;
        const A = sub.getSize() - 1;
        const nodes = Array.from(GetTreeNodes(history.tree));
        const root = nodes[nodes.length - 1];   // same root pick as computeLogSub
        const prefels = precomputeFelsensteinParams(sub, history.branchLength, history.tree, root);
        const msa = BuildMSA(history);
        expect(msa.length).toBe(7);

        let total = 0, checkedNodes = 0;
        for (const col of msa) {
            const res = ColumnResidues(col, history.seqs);
            const clp = ColumnLogProb(res, col, history.tree, prefels, root);
            total += clp;
            const gamma = computeColumnNodeMarginals(prefels, col, res, root, A);
            // EVERY present node's marginal == the column likelihood (the reproduction identity).
            expect(gamma.size).toBeGreaterThan(1);
            for (const [, g] of gamma) { expect(logSumExp(g)).toBeCloseTo(clp, 10); checkedNodes++; }
            // and the root readout specifically.
            expect(logSumExp(gamma.get(root)!)).toBeCloseTo(clp, 10);
        }
        // Σ over columns == the whole-history substitution log-likelihood.
        expect(total).toBeCloseTo(computeLogSub(history, sub), 9);
        expect(checkedNodes).toBeGreaterThan(30);   // 7 cols × ≥5 present nodes each
    });
});
