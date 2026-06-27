/**
 * DP-6 "real S-1" — fixture-FREEDOM probe for the pinned-realign DB gate.
 *
 * The DB gate needs a fixture whose pinned single-branch realign genuinely EXPLORES several
 * roughly-equiprobable span-alignments (so the visit-ratio test has ≥4 states with n≥50).  The
 * obstacle: no single-branch realign can change an INTERNAL node's length (its OTHER branches pin
 * it), so a homopolymer length difference is only accessible when it is an INSERTION on the
 * realigned PENDANT branch — the leaf has one extra residue vs its (short, sibling-pinned) parent,
 * and WHICH leaf residue is the insert slides freely WITHOUT moving the parent.  That requires
 * INITIALISING the parent short (a gapped ancestor: the parent absent at the leaf-only column),
 * because the chain cannot shrink the parent 3→2 either.
 *
 * This probe runs the pinned alignBranch-only chain on candidate fixtures and reports how many
 * distinct span-alignments it visits (+ the top counts), so we can pick a fixture that loosens up.
 *
 * Run: npx tsx ts/experiments/diag-pinned-realign-freedom.ts
 */
import { runMCMC, MCMCConfig, MoveType } from '../mcmc-runner';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { parseTreeAndMSA, History } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { parseBranch } from '../tree';
import { buildClusterContext, pairClusterId } from '../cluster/cluster-likelihood';
import { seededRNG } from '../rng';

const bin: Alphabet = ['0', '1'];
function reversibleBin(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]); Q.setNegativeDiagonal();
  return Q;
}
const blocky = new BlockyRateMatrix([reversibleBin([0.55, 0.45], 1.3), reversibleBin([0.4, 0.6], 2.1)], [0.5, 0.5]);
const initH = [[0.5, -0.7], [-0.7, 0.5]];

function historyKey(h: History): string {
  const pw: string[] = [];
  for (const bk of [...h.tree].sort()) {
    const [a, b] = parseBranch(bk);
    const p = h.pairwise.get(a, b);
    if (p) pw.push(`${bk}:${p.getPairs().map(pp => `${pp[0]}-${pp[1]}`).join(';')}`);
  }
  const lens = [...h.seqLen.entries()].sort((x, y) => x[0] - y[0]).map(([n, l]) => `${n}=${l}`).join(',');
  return 'PW=' + pw.join('|') + '||L=' + lens;
}

async function probe(label: string, seqs: Map<string, string>, newick: string, indel: TKF92Params['indel'], move: 'alignBranch' | 'alignNode' = 'alignBranch', N = 20000) {
  const base: TKF92Params = { sub: blocky, indel };
  let history: History;
  try { history = parseTreeAndMSA(newick, seqs as never, bin).history; }
  catch (e) { console.log(`${label.padEnd(34)} PARSE FAILED: ${(e as Error).message.slice(0, 80)}`); return; }
  const ctx = buildClusterContext(history);
  const k0 = ctx.colHash.get(ctx.msa[0])!, kL = ctx.colHash.get(ctx.msa[ctx.msa.length - 1])!;
  const cid = pairClusterId(k0, kL);
  const term = columnCRPCap2Prior(base, { initH, alphaZ: 1.4, pinnedRealign: true, reassignWeight: 0, pottsSlideWeight: 0, alphaZWeight: 0 });
  const extra = term.sampleInitial(seededRNG(1), { history, extra: new Map() });
  extra.set('column.partition', { kind: 'StringMap', value: new Map([[k0, cid], [kL, cid]]) });
  const visits = new Map<string, number>();
  let accepted = 0;
  const onSample = (h: History, iter: number, _mt: MoveType, acc: boolean) => {
    if (acc) accepted++;
    if (iter < 2000) return;
    const key = historyKey(h);
    visits.set(key, (visits.get(key) ?? 0) + 1);
  };
  const config: MCMCConfig = {
    seed: 4242, params: base, numIterations: N, subtreeExpansionProb: 0.5, bandWidth: Infinity,
    strictMoves: true, priorTerms: [term], resumeExtra: extra,
    moveWeights: { [move]: 1 } as MCMCConfig['moveWeights'], onSample, skipSampledHistoriesStorage: true,
  };
  try { await runMCMC(history, config); }
  catch (e) { console.log(`${(move + ' | ' + label).padEnd(46)} THREW: ${(e as Error).message.slice(0, 90)}`); return; }
  const sorted = [...visits.values()].sort((a, b) => b - a);
  console.log(`${(move + ' | ' + label).padEnd(46)} distinct=${String(sorted.length).padStart(3)} accept=${(accepted * 100 / N).toFixed(1).padStart(5)}%  top8=${sorted.slice(0, 8).join(',')}`);
}

(async () => {
  // SIMPLE fixture: A has one extra '1' (3 vs B,C's 2); ancestors present everywhere (P initially
  // long).  alignBranch CAN'T move P's length (sibling-pinned) ⇒ frozen.  alignNode resamples the
  // P 3-star JOINTLY (m=P marginalised) ⇒ CAN change P's length ⇒ should explore.
  const simple = new Map<string, string>([['A', '01110'], ['B', '011-0'], ['C', '011-0'], ['P', '*****'], ['R', '*****']]);
  const tree = '((A:0.30,B:0.30)P:0.20,C:0.30)R;';
  await probe('simple (A=3,B=C=2)', simple, tree, { lambda: 0.10, mu: 0.13, r: 0.35 }, 'alignBranch');
  await probe('simple (A=3,B=C=2)', simple, tree, { lambda: 0.10, mu: 0.13, r: 0.35 }, 'alignNode');
  await probe('simple + hi-indel', simple, tree, { lambda: 0.35, mu: 0.40, r: 0.5 }, 'alignNode');
  await probe('simple + hi-indel + long-br', simple, '((A:0.6,B:0.6)P:0.4,C:0.6)R;', { lambda: 0.35, mu: 0.40, r: 0.5 }, 'alignNode');
  // Longer homopolymer (A=4, B=C=2 ⇒ 2 extra) — more register + length-variant states for the gate.
  const longHP = new Map<string, string>([['A', '011110'], ['B', '011--0'], ['C', '011--0'], ['P', '******'], ['R', '******']]);
  await probe('long-HP (A=4,B=C=2)', longHP, '((A:0.5,B:0.5)P:0.3,C:0.5)R;', { lambda: 0.35, mu: 0.40, r: 0.5 }, 'alignNode');
})();
