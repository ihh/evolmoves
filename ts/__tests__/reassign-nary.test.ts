/**
 * LF-5a — exact-oracle DB gate for the n-ary column reseat (`freeAndWeighColumn`,
 * ts/cluster/reassign.ts) with the dynamic-latent-field model (maxBlockSize > 2).
 *
 * The reseat is a single-site Gibbs update: it resamples column `i`'s block
 * membership from its conditional under the partition posterior
 *   π(C) ∝ exp[ crpLogDensity(blockSizes(C), α_z) + Σ_blocks blockLogLik(block) ].
 * If that conditional EXACTLY matches the enumerated π-conditional over the same
 * option set (⊥ ∪ {join each block of size < cap}), the sweep is π-invariant ⇒
 * detailed-balance-correct.  This is the rigorous DB proof with NO MC noise — it
 * checks the conditional itself, not a finite-sample histogram.  (At cap=2 the
 * gold MC stat test `_stat_column_crp_gibbs_invariance` already covers the Potts
 * sweep; this validates the genuine n-ary (size-3) reseat.)
 */
import {
  buildClusterContext, blockSizesFromSlot, blockMembersOf, blockClusterId,
} from '../cluster/cluster-likelihood';
import { crpLogDensity } from '../cluster/cap2-crp';
import { freeAndWeighColumn, seatColumn } from '../cluster/reassign';
import { makeLatentFieldModel } from '../cluster/covariation-model';
import { parseTreeAndMSA } from '../history';
import { Alphabet } from '../sequence';
import { MSAColumn } from '../msa';
import { logSumExp } from '../mathutil';
import { seededRNG } from '../rng';

const A4 = 4, KC = 2, L = 2;
const RHO = [0.55, 0.45], RHO_CHAIN = 0.7, ETA = 1.0, PI_CLASS = [0.6, 0.4];
const ALPHA_Z = 1.3, LOG_ALPHA_Z = Math.log(ALPHA_Z), MAX_BLK = 3;

function fieldFixture() {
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
  return { piField, S };
}

const ALPH4 = '0123'.split('') as Alphabet;
const NEWICK = '((B:0.22,C:0.30)I:0.18,A:0.25)R;';
const { piField, S } = fieldFixture();
const model = makeLatentFieldModel({ rho: RHO, piField, S, piClass: PI_CLASS, eta: ETA, rhoChain: RHO_CHAIN }, { maxBlockSize: MAX_BLK });

function setup() {
  const { history } = parseTreeAndMSA(NEWICK, new Map(Object.entries({ A: '013', B: '120', C: '231', I: '***', R: '***' })) as never, ALPH4);
  const ctx = buildClusterContext(history);
  const scorer = model.prepare(history, ctx, { sub: undefined as never, H: [] });
  return { history, ctx, scorer, cols: ctx.msa, hashes: ctx.msa.map((c) => ctx.colHash.get(c)!) };
}

/** Exact log π(partition) up to the partition-independent constant: CRP Ewens + Σ_blocks blockLogLik. */
function exactLogTarget(partition: Map<string, string>, ctx: ReturnType<typeof setup>['ctx'], scorer: ReturnType<typeof setup>['scorer']): number {
  let lik = 0;
  const done = new Set<string>();
  for (const col of ctx.msa) {
    const h = ctx.colHash.get(col)!;
    if (done.has(h)) continue;
    const members = blockMembersOf(partition.get(h) ?? h);
    lik += scorer.blockLogLik(members.map((m) => ctx.hashToCol.get(m)!));
    for (const m of members) done.add(m);
  }
  return crpLogDensity(blockSizesFromSlot(partition, ctx), ALPHA_Z) + lik;
}

/** Normalise a log-weight vector to probabilities. */
function softmax(logW: number[]): number[] {
  const Z = logSumExp(logW);
  return logW.map((l) => Math.exp(l - Z));
}

describe('LF-5a n-ary reseat conditional == exact π-conditional (DB-correct)', () => {
  const { ctx, scorer, cols, hashes } = setup();
  const [h0, h1, h2] = hashes;

  // (partition builder, target column) configs spanning singleton/pair/triple states.
  const triple = blockClusterId([h0, h1, h2]);
  const pair01 = blockClusterId([h0, h1]);
  const pair12 = blockClusterId([h1, h2]);
  const configs: { name: string; partition: Map<string, string>; colI: MSAColumn }[] = [
    { name: 'all-singleton, reseat col0', partition: new Map(), colI: cols[0] },
    { name: '{1,2} block, reseat singleton col0', partition: new Map([[h1, pair12], [h2, pair12]]), colI: cols[0] },
    { name: 'triple {0,1,2}, reseat col0 (frees to {1,2})', partition: new Map([[h0, triple], [h1, triple], [h2, triple]]), colI: cols[0] },
    { name: '{0,1} block + col2 singleton, reseat col2', partition: new Map([[h0, pair01], [h1, pair01]]), colI: cols[2] },
    { name: 'triple, reseat MIDDLE member col1', partition: new Map([[h0, triple], [h1, triple], [h2, triple]]), colI: cols[1] },
  ];

  for (const { name, partition, colI } of configs) {
    test(name, () => {
      const freed = new Map(partition);
      const { logW, cand } = freeAndWeighColumn(freed, colI, ctx.msa, scorer, ctx.colHash, ctx.hashToCol, LOG_ALPHA_Z, 1, 1, MAX_BLK);
      const hI = ctx.colHash.get(colI)!;
      // Build the resulting partition for each option and its exact log-target.
      const exactLog = cand.map((opt) => {
        const C = new Map(freed);
        if (opt !== null) { const nm = [...opt, hI]; const nc = blockClusterId(nm); for (const m of nm) C.set(m, nc); }
        return exactLogTarget(C, ctx, scorer);
      });
      const pReseat = softmax(logW), pExact = softmax(exactLog);
      expect(pReseat.length).toBeGreaterThan(1);                 // genuinely ≥2 options
      for (let o = 0; o < pReseat.length; o++) expect(pReseat[o]).toBeCloseTo(pExact[o], 10);
    });
  }

  test('the seat/commit path keeps every column in a valid (≤cap) block and forms n-ary blocks', () => {
    const partition = new Map<string, string>();
    const rng = seededRNG(20260629);
    let sawTriple = false;
    for (let s = 0; s < 12; s++) for (const colI of cols) {
      seatColumn(partition, colI, ctx.msa, scorer, ctx.colHash, ctx.hashToCol, LOG_ALPHA_Z, 1, 1, MAX_BLK, rng);
      const sizes = blockSizesFromSlot(partition, ctx);              // ids canonical (sorted-join of live members)
      for (const sz of sizes) expect(sz).toBeLessThanOrEqual(MAX_BLK);
      if (sizes.includes(3)) sawTriple = true;
    }
    expect(sawTriple).toBe(true);   // the sweep does reach the size-3 block (n-ary reachable)
  });
});
