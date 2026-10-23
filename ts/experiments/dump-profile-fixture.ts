/**
 * Dump a reattach-only profiling fixture (history/q/pi/config JSON) at a chosen (TAXA, LEN) so callgrind
 * (via rust/examples/reattach_profile) can measure how the intra-reattach cost split (up-down sweep vs
 * realign Forward) shifts with sequence length L vs taxon count N.  Reattach-only config (w_reattach_mtm=1,
 * likelihood attach β=0.1, K=4) so the profile is pure reattachMtm.  ungapped (aligned) protein rows.
 *   TAXA=4 LEN=600 OUT=/path/dir N=20 npx tsx ts/experiments/dump-profile-fixture.ts
 */
import '../wasm/node-preload';
import { parseTreeAndMSA, History } from '../history';
import { parseBranch } from '../tree';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const TAXA = Number(process.env.TAXA ?? 4);
const LEN = Number(process.env.LEN ?? 600);
const N = Number(process.env.N ?? 20);
const OUT = process.env.OUT ?? '/tmp/dump-profile';

const protAlpha: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');
function protGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(protAlpha));
  for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) { const v = 0.02 + ((i * 31 + j * 17) % 50) / 100; m.setRate(i, j, v); m.setRate(j, i, v); }
  m.setNegativeDiagonal();
  return m;
}
// caterpillar newick over TAXA leaves A,B,C,… with named internals + a root.
function caterpillar(n: number): string {
  const nm = (i: number) => String.fromCharCode(65 + i);
  let s = `(${nm(0)}:0.6,${nm(1)}:0.5)P0:0.4`;
  for (let i = 2; i < n - 1; i++) s = `(${s},${nm(i)}:${(0.5 + 0.1 * (i % 4)).toFixed(2)})P${i - 1}:0.4`;
  return `(${s},${nm(n - 1)}:0.8)R;`;
}
// GAPFRAC>0 sprinkles '-' into the aligned rows (per-leaf, deterministic) so internal nodes can go empty
// in some columns — exercises the O3A degenerate-host (seq_len==0) branch. 0 ⇒ the original ungapped rows.
const GAPFRAC = Number(process.env.GAPFRAC ?? 0);
function rows(n: number, len: number): [string, string][] {
  const out: [string, string][] = [];
  for (let i = 0; i < n; i++) {
    let r = '';
    for (let j = 0; j < len; j++) {
      const gap = GAPFRAC > 0 && (((i * 131 + j * 71 + ((i + 1) * (j + 1)) % 97) % 1000) / 1000) < GAPFRAC;
      r += gap ? '-' : protAlpha[(i * 7 + j * 3 + ((i * j) % 5)) % 20];
    }
    out.push([String.fromCharCode(65 + i), r]);
  }
  return out;
}
function serializeHistory(h: History): string {
  const edges: number[][] = []; const branchLength: [number, number, number][] = []; const pairwise: { lo: number; hi: number; pairs: number[][] }[] = [];
  for (const bk of h.tree) { const [lo, hi] = parseBranch(bk); edges.push([lo, hi]); branchLength.push([lo, hi, h.branchLength.get(bk)!]); const al = h.pairwise.get(lo, hi); pairwise.push({ lo, hi, pairs: al ? al.getPairs().map(([x, y]) => [x, y]) : [] }); }
  const seqLen: [number, number][] = []; for (const [nn, l] of h.seqLen) seqLen.push([nn, l]);
  const seqs: [number, number[]][] = []; for (const [nn, s] of h.seqs) seqs.push([nn, [...s]]);
  return JSON.stringify({ edges, branch_length: branchLength, seq_len: seqLen, seqs, pairwise });
}
const h0 = parseTreeAndMSA(caterpillar(TAXA), new Map(rows(TAXA, LEN)), protAlpha).history;
const rm = protGtr();
const A = rm.getSize(); const arr = rm.getMatrix().toArray() as number[][]; const q: number[] = [];
for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) q.push(arr[i][j]);
const pi = [...rm.getEqmProbs()];
const cfg = {
  lambda: 0.08, mu: 0.1, r: 0.4, seed: 12345, n: N,
  w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0,
  w_reattach_mtm: 1, reattach_attach_beta: 0.1, pendant_tries: 4, pendant_sigma: 1,
  w_nni: 0, w_nni_align: 0, realign_only_when_necessary: true, minimal_realign_envelope: false,
  max_internal_seq_len_ratio: 2, scale_bound: 0.1,
  indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
  // GAMMA=1 ⇒ +Γ (k=4, α=0.5) so mix is non-trivial — required to even reach the O3A degenerate branch.
  has_gamma: process.env.GAMMA === '1', gamma_k: process.env.GAMMA === '1' ? 4 : 0, gamma_alpha: process.env.GAMMA === '1' ? 0.5 : 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
  has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
};
mkdirSync(OUT, { recursive: true });
writeFileSync(join(OUT, 'history.json'), serializeHistory(h0));
writeFileSync(join(OUT, 'q.json'), JSON.stringify(q));
writeFileSync(join(OUT, 'pi.json'), JSON.stringify(pi));
writeFileSync(join(OUT, 'config.json'), JSON.stringify(cfg));
// eslint-disable-next-line no-console
console.log(`dumped TAXA=${TAXA} LEN=${LEN} N=${N} → ${OUT}`);
