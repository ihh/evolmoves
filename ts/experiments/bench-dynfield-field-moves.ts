/**
 * Benchmark the dynfield FIELD-PARAMETER moves (piClass / piField / rho / rhoChain) — acceptance
 * + ESS per move on a small fixed synthetic dynfield history.  This is the "benchmark" half of the
 * benchmark-then-LaTeX rule for the field-parameter moves: it reports whether each move mixes well
 * enough to be worth proposing for the spec.  NOT a calibration test (no generative simulator yet);
 * it measures sampler efficiency on a representative fixed dataset.
 *
 * Run: npx tsx ts/experiments/bench-dynfield-field-moves.ts
 */
import { columnDynfieldPrior } from '../cluster/column-dynfield';
import { DynfieldParams, readDynfieldParams, DYNFIELD_PICLASS_SLOT, DYNFIELD_RHOCHAIN_SLOT, DYNFIELD_RHOBETAS_SLOT, DYNFIELD_PIFIELD_SLOT } from '../cluster/dynfield-moves';
import { buildClusterContext, blockSizesFromSlot } from '../cluster/cluster-likelihood';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { ChainState, StateSlot, Operator } from '../priors';
import { seededRNG } from '../rng';
import { effectiveSampleSize } from '../diagnostics';

const A4 = 4, KC = 2, L = 2;
const ALPH4 = '0123'.split('') as Alphabet;

function dynfieldParams(): DynfieldParams {
  const piField: number[][][] = [];
  for (let c = 0; c < KC; c++) {
    piField.push([]);
    for (let th = 0; th < L; th++) {
      const raw = Array.from({ length: A4 }, (_, a) => 1 + ((c * 53 + th * 17 + a * 7) % 11));
      const s = raw.reduce((u, v) => u + v, 0);
      piField[c].push(raw.map((v) => v / s));
    }
  }
  const S: number[][] = Array.from({ length: A4 }, () => new Array<number>(A4).fill(0));
  for (let i = 0; i < A4; i++) for (let j = 0; j < A4; j++) if (i !== j) { const mn = Math.min(i, j), mx = Math.max(i, j); S[i][j] = 1 + ((mn * 31 + mx * 13) % 17) * 0.2; }
  return { rho: [0.55, 0.45], piField, S, piClass: [0.6, 0.4], eta: 1, rhoChain: 0.7 };
}
function sub4(): DenseRateMatrix {
  const pi = new Array(A4).fill(1 / A4);
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPH4), pi);
  for (let i = 0; i < A4; i++) for (let j = 0; j < A4; j++) if (i !== j) Q.setRate(i, j, pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}

async function main() {
  const base: TKF92Params = { sub: sub4(), indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
  // 4-leaf tree, 6-column MSA (internal placeholders so columns homologise across all nodes).
  const rows = { A: '013201', B: '123013', C: '203120', D: '031230', I: '******', J: '******', R: '******' };
  const { history } = parseTreeAndMSA('(((A:0.2,B:0.25)I:0.15,C:0.3)J:0.18,D:0.28)R;', new Map(Object.entries(rows)) as never, ALPH4);
  const params = dynfieldParams();
  const term = columnDynfieldPrior(base, params, {
    reassignSubsample: 1, reassignWeight: 1, siteClassSubsample: 1, siteClassWeight: 1,
    piClassWeight: 1, piFieldWeight: 1, rhoWeight: 1, rhoChainWeight: 1,
  });
  const override = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
  const ops: Operator[] = term.operators!;
  const ell = (extra: Map<string, StateSlot>) => override(history, base, extra);

  let extra = term.sampleInitial!(seededRNG(11), { history, extra: new Map() });
  let curLL = await ell(extra);
  let curLP = term.logProb({ history, extra });
  const rng = seededRNG(20260630);

  const N = 40000, burn = 8000, adaptEvery = 100;
  const stat = new Map<string, { prop: number; acc: number }>();
  for (const op of ops) stat.set(op.name, { prop: 0, acc: 0 });
  const win = new Map<string, { prop: number; acc: number }>();
  for (const op of ops) win.set(op.name, { prop: 0, acc: 0 });

  const trace = { piClass0: [] as number[], rhoChain: [] as number[], rho0: [] as number[], pf000: [] as number[], nBlocks: [] as number[] };

  for (let i = 0; i < N; i++) {
    const op = ops[Math.floor(rng() * ops.length)];
    const { proposed, logHR } = op.propose({ history, extra }, rng);
    const newLL = await ell(proposed.extra);
    const newLP = term.logProb({ history, extra: proposed.extra });
    const logAccept = logHR + (newLL - curLL) + (newLP - curLP);
    const s = stat.get(op.name)!, w = win.get(op.name)!;
    s.prop++; w.prop++;
    const accept = op.kind === 'gibbs' ? true : Math.log(rng()) < logAccept;
    if (accept) { extra = proposed.extra; curLL = newLL; curLP = newLP; s.acc++; w.acc++; }
    // burn-in adaptation (mirror the runner: every 100 iters, per-op).
    if (i < burn && (i + 1) % adaptEvery === 0) {
      for (const o of ops) { const ww = win.get(o.name)!; if (o.adapt && ww.prop > 0) o.adapt({ acceptanceRate: ww.acc / ww.prop }); ww.prop = 0; ww.acc = 0; }
    }
    if (i >= burn) {
      const p = readDynfieldParams(extra)!;
      trace.piClass0.push(p.piClass[0]);
      trace.rhoChain.push(p.rhoChain!);
      trace.rho0.push(p.rho[0]);
      trace.pf000.push((extra.get(DYNFIELD_PIFIELD_SLOT)!.value as number[])[0]);
      const ctx = buildClusterContext(history);
      trace.nBlocks.push(blockSizesFromSlot((extra.get('column.partition')!.value as Map<string, string>), ctx).length);
    }
  }

  const M = trace.rhoChain.length;
  console.log(`\n=== dynfield field-parameter move benchmark (N=${N}, burn=${burn}, M=${M} post-burn) ===`);
  console.log(`fixture: 4 leaves × 6 columns, K_c=${KC}, L=${L}, A=${A4}\n`);
  console.log('move                       proposals   accept%');
  for (const op of ops) { const s = stat.get(op.name)!; console.log(`  ${op.name.padEnd(26)} ${String(s.prop).padStart(8)}   ${(100 * s.acc / Math.max(1, s.prop)).toFixed(1)}%`); }
  const essLine = (name: string, xs: number[]) => {
    const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
    const ess = effectiveSampleSize(xs);
    console.log(`  ${name.padEnd(12)} mean=${mean.toFixed(4)}  ESS=${ess.toFixed(0)}  (${(100 * ess / xs.length).toFixed(1)}% of ${xs.length})`);
  };
  console.log('\nparameter mixing (post-burn ESS):');
  essLine('piClass[0]', trace.piClass0);
  essLine('rhoChain', trace.rhoChain);
  essLine('rho[0]', trace.rho0);
  essLine('piField[0,0,0]', trace.pf000);
  essLine('#blocks', trace.nBlocks);
  console.log('');
}
main().catch((e) => { console.error(e); process.exit(1); });
