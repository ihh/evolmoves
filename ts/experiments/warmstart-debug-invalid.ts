/**
 * Diagnose why viterbi-sl produces an invalid History on some families.
 * Loads one family, runs the viterbi-sl pipeline, prints isValidHistory warnings,
 * and checks colAssignments monotonicity (a residue must read left-to-right across
 * MSA columns) + per-column duplicate-residue sanity.
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/warmstart-debug-invalid.ts [famPath] [sto?0/1] [aligner]
 */
import * as fs from 'fs';
import { initialAlignmentPipeline } from '../fsa/pipeline';
import { isValidHistory } from '../history';
import { makeTKFLogLikelihood } from '../mcmc';
import { parseBranch } from '../tree';
import { denseRateMatrixFromJSON } from '../submat';
import { mersenneTwisterRNG } from '../rng';
import { selectPairs } from '../fsa/pair_selection';
import { viterbiSingleLinkageMSA } from '../fsa/viterbi_sl';
import { Real } from '../mathutil';

const FAM = process.argv[2] ?? '/home/yam/bio-datasets/data/balibase/bali3/in/BB11029';
const STO = (process.argv[3] ?? '0') === '1';
const ALIGNER = (process.argv[4] ?? 'viterbi-sl') as 'fsa' | 'viterbi-sl' | 'profile-nj';

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const code = new Map<string, number>(); (lg.alphabet as string).split('').forEach((c, i) => code.set(c, i));
const sub = denseRateMatrixFromJSON(lg);
const Qsub: Real[][] = sub.getMatrix().toArray() as Real[][];
const pi: Real[] = sub.getEqmProbs();
const lambda = 0.02, mu = 0.022, r = 0.6;

function encode(s: string): number[] | null { const o: number[] = []; for (const ch of s.toLowerCase()) { if (ch === '-' || ch === '.') continue; const c = code.get(ch); if (c !== undefined) o.push(c); } return o.length ? o : null; }
function load(): { sequences: number[][]; names: string[] } {
  const txt = fs.readFileSync(FAM, 'utf8'); const raw = new Map<string, string>();
  if (STO) { for (const l of txt.split('\n')) { if (!l || l.startsWith('#') || l.startsWith('//')) continue; const sp = l.indexOf(' '); if (sp < 0) continue; raw.set(l.slice(0, sp), (raw.get(l.slice(0, sp)) ?? '') + l.slice(sp).trim()); } }
  else { let nm = '', buf: string[] = []; const flush = () => { if (nm) raw.set(nm, buf.join('')); }; for (const l of txt.split('\n')) { if (l.startsWith('>')) { flush(); nm = l.slice(1).trim().split(/\s+/)[0]; buf = []; } else buf.push(l.trim()); } flush(); }
  const sequences: number[][] = [], names: string[] = [];
  for (const [nm, s] of raw) { const e = encode(s); if (e) { sequences.push(e); names.push(nm); } }
  return { sequences, names };
}

const { sequences, names } = load();
console.log(`${FAM.split('/').pop()}: ${sequences.length} seqs, lens [${sequences.map(s => s.length).join(', ')}], aligner=${ALIGNER}`);

// Inspect the raw colAssignments from the aligner (before BioNJ/Fitch).
if (ALIGNER === 'viterbi-sl') {
  const rng = mersenneTwisterRNG(7);
  const pairs = selectPairs({ nSeqs: sequences.length, rng, strategy: 'full' });
  const res = viterbiSingleLinkageMSA({ sequences, pairs, lambda, mu, r, Qsub, pi });
  console.log(`  nCols=${res.nCols}`);
  for (let s = 0; s < res.colAssignments.length; s++) {
    const ca = res.colAssignments[s];
    let mono = true, firstBad = -1;
    for (let k = 1; k < ca.length; k++) if (ca[k] <= ca[k - 1]) { mono = false; if (firstBad < 0) firstBad = k; }
    const unassigned = ca.filter(c => c < 0).length;
    console.log(`  seq ${s} (len ${ca.length}): monotonic=${mono}${firstBad >= 0 ? ` firstBad@${firstBad} (cols ...${ca.slice(Math.max(0, firstBad - 2), firstBad + 2).join(',')}...)` : ''}, unassigned=${unassigned}`);
  }
  // Per-column: any column with two residues from the same sequence?
  const colCount = new Map<number, Map<number, number>>();
  for (let s = 0; s < res.colAssignments.length; s++) for (const c of res.colAssignments[s]) { if (c < 0) continue; if (!colCount.has(c)) colCount.set(c, new Map()); const m = colCount.get(c)!; m.set(s, (m.get(s) ?? 0) + 1); }
  let dupCols = 0; for (const [, m] of colCount) for (const [, cnt] of m) if (cnt > 1) dupCols++;
  console.log(`  columns with a duplicated sequence-residue: ${dupCols}`);
}

const rng2 = mersenneTwisterRNG(7);
let h;
try { h = initialAlignmentPipeline({ sequences, names, params: { lambda, mu, r, Qsub, pi }, rng: rng2, gapFactor: 0.5, pairStrategy: 'full', aligner: ALIGNER }).history; }
catch (e) { console.log(`  pipeline THREW: ${(e as Error).message}`); process.exit(0); }
const warnings: string[] = [];
const ok = isValidHistory(h, { logger: (m) => warnings.push(m) });
console.log(`  isValidHistory=${ok}`);
for (const w of warnings.slice(0, 20)) console.log(`    ! ${w}`);

// Branch-length stats + logL (the n/a may be a non-finite logL, not an invalid history).
const bls = [...h.branchLength.values()].map(Number);
console.log(`  branch lengths: n=${bls.length}, min=${Math.min(...bls).toExponential(3)}, max=${Math.max(...bls).toExponential(3)}`);
const sub2 = denseRateMatrixFromJSON(lg);
const logTarget = makeTKFLogLikelihood({ sub: sub2, indel: { lambda, mu, r } });
const ll = await logTarget(h);
console.log(`  logL = ${ll}  (finite=${Number.isFinite(ll)})`);

// Which branches are "near-zero" and carry an indel (insertion/deletion across them in some column)?
const NEAR = 1e-6;
let nearZeroBranches = 0;
for (const [bk, bl] of h.branchLength) if (Number(bl) < NEAR) { nearZeroBranches++; const [a, b] = parseBranch(bk); console.log(`    near-zero branch (${a},${b}) len=${Number(bl).toExponential(3)}`); }
console.log(`  near-zero (<${NEAR}) branches: ${nearZeroBranches}`);
