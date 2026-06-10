// Isolate the mcmc-checkpoint round-trip gap: does historyToCigarTree ->
// cigarTreeToHistory preserve the log-likelihood of a NON-TRIVIAL (post-
// alignment-move) history?  The checkpoint test froze pre-fix because
// alignment moves rejected; now they accept, so the snapshot must round-trip
// a real alignment.  Run: npx tsx ts/experiments/benchmarks/m3/diag-cigar-roundtrip.ts
import { parseTreeAndMSA } from '../../../history';
import { Alphabet, createDummyAlphabetMapping } from '../../../sequence';
import { DenseRateMatrix } from '../../../submat';
import { TKF92Params } from '../../../tkf';
import { historyToCigarTree, cigarTreeToHistory } from '../../../cigartree';
import { runMCMC, MCMCConfig } from '../../../mcmc-runner';
import { makeTKFLogLikelihood } from '../../../mcmc';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
    const m = createDummyAlphabetMapping(dna);
    const Q = new DenseRateMatrix(m);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.1);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}
function makeHistory() {
    return parseTreeAndMSA('((a:1,b:1)e:1,(c:1,d:1)f:1)g;', new Map([
        ['a', 'AC-'], ['b', 'AC-'], ['c', '-AC'], ['d', '-AC'],
        ['e', '**-'], ['f', '-**'], ['g', '***'],
    ]), dna).history;
}

async function main() {
    const p = params();
    const ll = makeTKFLogLikelihood(p);

    // Run a short chain so alignment moves accept and the alignment becomes non-trivial.
    const cfg: MCMCConfig = {
        seed: 42, numIterations: 15, params: p,
        moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning: 1, logScaleBound: 0.1,
        alphabet: dna,
    };
    const res = await runMCMC(makeHistory(), cfg);
    const H = res.finalHistory;
    const llBefore = await ll(H);

    // Round-trip via the snapshot's exact mechanism.
    const cigar = historyToCigarTree(H, undefined, dna);
    const H2 = cigarTreeToHistory(cigar, dna);
    const llAfter = await ll(H2);

    console.log(`accept(alignSubtree)=${JSON.stringify(res.trace.acceptanceRates.get('alignSubtree'))}`);
    console.log(`logL before round-trip = ${llBefore}`);
    console.log(`logL after  round-trip = ${llAfter}`);
    console.log(`diff = ${llAfter - llBefore}`);

    // Also: does a SECOND round-trip change it again (idempotency)?
    const H3 = cigarTreeToHistory(historyToCigarTree(H2, undefined, dna), dna);
    const llH3 = await ll(H3);
    console.log(`logL after 2nd round-trip = ${llH3}  (idempotent vs 1st: ${llH3 - llAfter})`);

    // Dump per-leaf sequences before/after to see what changed.
    for (const name of ['a', 'b', 'c', 'd', 'e', 'f', 'g']) {
        const nB = H.nodeName.nameToNode.get(name);
        const nA = H2.nodeName.nameToNode.get(name);
        const sB = nB !== undefined ? (H.seqs.get(nB) ?? []).join('') : '?';
        const sA = nA !== undefined ? (H2.seqs.get(nA) ?? []).join('') : '?';
        if (sB !== sA) console.log(`  seq[${name}] B="${sB}" A="${sA}"  ${sB === sA ? '' : '<-- DIFF'}`);
    }
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
