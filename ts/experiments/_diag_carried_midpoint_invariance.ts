/**
 * Design probe for the optimized carried-CLV scorer (#127): does
 * `pruneGraftCarriedLogSub` return the SAME substitution score regardless of the
 * midpoint indel-attribution sample (the `rng` it is handed)?  σ-invariance of
 * SampleMidpoint preserves the residue homology a_ln = a_lm∘a_mn and the offset
 * u=0.5 is fixed, so the only thing the rng varies is which INSERTION columns the
 * internal midpoint node m is attributed to — which (hypothesis) does not change
 * the substitution likelihood.  If invariant, the peeled scorer can build the
 * column structure deterministically and reuse pruned-tree directional CLVs.
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/_diag_carried_midpoint_invariance.ts
 */
import { pruneGraftCarriedLogSub } from '../mcmc';
import { parseTreeAndMSA } from '../history';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { Node, BranchKey, parseBranch, Children, makeBranchKey } from '../tree';
import { seededRNG } from '../rng';

const alphabet: Alphabet = ['0', '1'];
function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const m = createDummyAlphabetMapping(alphabet);
    const M = new DenseRateMatrix(m);
    M.setRate(0, 1, 1.0); M.setRate(1, 0, 1.0); M.setNegativeDiagonal();
    return { sub: M, indel: { lambda, mu, r } };
}
const params = dnaParams(0.08, 0.11, 0.37);
const newick = `(((A:0.4,B:0.4)P:0.3,C:0.7)U:0.3,((D:0.4,E:0.4)Q:0.3,F:0.7)V:0.3)R;`;
const msa = new Map([['A', '0101'], ['B', '0111'], ['C', '1101'], ['D', '1001'], ['E', '1011'], ['F', '0011'],
                     ['P', '****'], ['Q', '****'], ['U', '****'], ['V', '****'], ['R', '****']]);
const h0 = parseTreeAndMSA(newick, msa, alphabet).history;
const id = (nm: string): Node => h0.nodeName.nameToNode.get(nm)!;

(async () => {
    // Prune x=C from its parent U; candidate target edges = every other edge.
    const x = id('C');
    const j = [...h0.tree].map(parseBranch).flatMap(([a, b]) => [[a, b], [b, a]] as [number, number][])
        .find(([a, b]) => b === x)![0];           // parent of x
    const i = Children(j, h0.tree, x).length ? [...h0.tree].map(parseBranch)
        .flatMap(([a, b]) => [[a, b], [b, a]] as [number, number][])
        .find(([a, b]) => b === j && a !== x)![0] : -1;  // grandparent (i)
    console.log(`# prune x=C (node ${x}) from parent j=${j}, grandparent i=${i}`);
    let maxSpread = 0;
    for (const bk of h0.tree) {
        const [a, b] = parseBranch(bk);
        // orient candidate (l,n): try both orientations
        for (const [l, n] of [[a, b], [b, a]] as [number, number][]) {
            if (l === j || n === j || l === x || n === x) continue;       // skip the pruned edges
            const lLn = h0.branchLength.get(makeBranchKey(l, n))!;
            const scores: number[] = [];
            for (let s = 0; s < 6; s++) {
                const sc = await pruneGraftCarriedLogSub(seededRNG(1000 + s), i, j, x, l, n, h0, 0.5 * lLn, h0.branchLength.get(makeBranchKey(j, x))!, params);
                scores.push(sc);
            }
            const finite = scores.filter(Number.isFinite);
            const spread = finite.length ? Math.max(...finite) - Math.min(...finite) : 0;
            maxSpread = Math.max(maxSpread, spread);
            const lbl = `${h0.nodeName.nodeToName.get(l) ?? l}->${h0.nodeName.nodeToName.get(n) ?? n}`;
            console.log(`#   edge ${lbl.padEnd(8)} scores=[${scores.map(v => Number.isFinite(v) ? v.toFixed(6) : '-inf').join(', ')}] spread=${spread.toExponential(2)}`);
        }
    }
    console.log(`\n# MAX SPREAD across all edges & 6 seeds = ${maxSpread.toExponential(3)}`);
    console.log(maxSpread < 1e-6 ? '# => MIDPOINT-INVARIANT: peeled scorer can be deterministic.' : '# => midpoint-DEPENDENT: scorer must replicate the exact midpoint sample.');
})().catch(e => { console.error(e); process.exit(1); });
