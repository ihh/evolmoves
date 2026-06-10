// Pin WHERE resumeMCMC diverges from the full run.  Round-trip is lossless
// (diag-cigar-roundtrip), so any divergence is RNG-stream re-alignment.
import * as fs from 'fs'; import * as os from 'os'; import * as path from 'path';
import { parseTreeAndMSA } from '../../../history';
import { Alphabet, createDummyAlphabetMapping } from '../../../sequence';
import { DenseRateMatrix } from '../../../submat';
import { TKF92Params } from '../../../tkf';
import { runMCMC, resumeMCMC, MCMCConfig } from '../../../mcmc-runner';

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
function base(o: Partial<MCMCConfig> = {}): MCMCConfig {
    return { seed: 42, numIterations: 30, params: params(),
        moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning: 1, logScaleBound: 0.1, ...o };
}

async function main() {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'rt-'));
    const snap = path.join(tmp, 'c.json');

    const A = await runMCMC(makeHistory(), base({ numIterations: 30 }));
    const B1 = await runMCMC(makeHistory(), base({ numIterations: 15, snapshotPath: snap, snapshotInterval: 10, alphabet: dna }));
    const B2 = await resumeMCMC(snap, base({ numIterations: 30, alphabet: dna }));

    const la = A.trace.logLikelihood, lb = B2.trace.logLikelihood;
    console.log(`A.len=${la.length} B2.len=${lb.length}  (snapshot at iter 9, resume runs iters 10..29)`);
    console.log(`A.last=${la[la.length - 1]}  B2.last=${lb[lb.length - 1]}`);
    // The traces are indexed differently (A is full 0..29, B2 is 10..29).  Align by tail.
    const n = Math.min(la.length, lb.length);
    console.log(`\niter  A(full)            B2(resume)         match?`);
    for (let k = 0; k < n; k++) {
        const a = la[la.length - n + k], b = lb[lb.length - n + k];
        const m = Math.abs(a - b) < 1e-9 ? 'ok' : '<-- DIVERGE';
        console.log(`tail-${String(n - k).padStart(2)} ${a.toFixed(10)}  ${b.toFixed(10)}  ${m}`);
    }
    // Snapshot accounting.
    const s = JSON.parse(fs.readFileSync(snap, 'utf-8'));
    console.log(`\nsnapshot: iter=${s.iter} rngCallCount=${s.rngCallCount} currentLL=${s.currentLogLikelihood}`);
    console.log(`B1.last (iter14) = ${B1.trace.logLikelihood.slice(-1)[0]}`);
    fs.rmSync(tmp, { recursive: true, force: true });
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
