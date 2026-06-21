/**
 * Warm-start benchmark on real protein families (PFam-seed + BAliBASE): does the
 * Viterbi-single-linkage / profile-NJ warm start give a higher INITIAL TKF92
 * log-likelihood than FSA?  Reports per-family logL for each aligner + warm-start
 * wall time, and an aggregate (wins vs FSA, mean Δ, mean time) reported SEPARATELY
 * for the PFam and BAliBASE splits.  All aligners run on the TS backend.
 * (Burn-in / total-time-to-burn-in is the follow-up.)
 *
 * `nPerDataset` is the number of scored families drawn from EACH of PFam and
 * BAliBASE (so the total is up to 2×nPerDataset).
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/warmstart-bench.ts [nPerDataset] [seed] [maxSeqs] [maxLen]
 */
import * as fs from 'fs';
import { initialAlignmentPipeline } from '../fsa/pipeline';
import { isValidHistory, History } from '../history';
import { makeTKFLogLikelihood } from '../mcmc';
import { TKF92Params } from '../tkf';
import { denseRateMatrixFromJSON } from '../submat';
import { mersenneTwisterRNG } from '../rng';
import { Real } from '../mathutil';

const NPER = Number(process.argv[2] ?? 16);   // families scored PER dataset (pfam, bali)
const SEED = Number(process.argv[3] ?? 1);
const MAXSEQ = Number(process.argv[4] ?? 8);
const MAXLEN = Number(process.argv[5] ?? 200);
const MINSEQ = 4, MINLEN = 30;

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const alph: string = lg.alphabet;                       // 20 lowercase AA
const code = new Map<string, number>(); alph.split('').forEach((c, i) => code.set(c, i));
const sub = denseRateMatrixFromJSON(lg);                // parses lg's structured subrate
const Qsub: Real[][] = (sub.getMatrix().toArray() as Real[][]);   // raw rate array for the pipeline
const pi: Real[] = sub.getEqmProbs();
const params: TKF92Params = { sub, indel: { lambda: 0.02, mu: 0.022, r: 0.6 } };
const logTarget = makeTKFLogLikelihood(params);
const lambda = 0.02, mu = 0.022, r = 0.6;

function encode(seq: string): number[] | null {
  const out: number[] = [];
  for (const ch of seq.toLowerCase()) { if (ch === '-' || ch === '.') continue; const c = code.get(ch); if (c === undefined) continue; out.push(c); }
  return out.length ? out : null;
}
/** FASTA → name→raw-sequence (already unaligned for BAliBASE in/). */
function parseFasta(txt: string): Map<string, string> {
  const m = new Map<string, string>(); let nm = '', buf: string[] = [];
  const flush = () => { if (nm) m.set(nm, buf.join('')); };
  for (const l of txt.split('\n')) { if (l.startsWith('>')) { flush(); nm = l.slice(1).trim().split(/\s+/)[0]; buf = []; } else buf.push(l.trim()); }
  flush(); return m;
}
/** Stockholm → name→aligned-row (we degap in encode). */
function parseSto(txt: string): Map<string, string> {
  const m = new Map<string, string>();
  for (const l of txt.split('\n')) { if (!l || l.startsWith('#') || l.startsWith('//')) continue; const sp = l.indexOf(' '); if (sp < 0) continue; const nm = l.slice(0, sp); const seq = l.slice(sp).trim(); m.set(nm, (m.get(nm) ?? '') + seq); }
  return m;
}
function loadFamily(path: string, sto: boolean): { sequences: number[][]; names: string[] } | null {
  let raw: Map<string, string>;
  try { raw = sto ? parseSto(fs.readFileSync(path, 'utf8')) : parseFasta(fs.readFileSync(path, 'utf8')); } catch { return null; }
  const sequences: number[][] = [], names: string[] = [];
  for (const [nm, s] of raw) { const e = encode(s); if (e) { sequences.push(e); names.push(nm); } }
  if (sequences.length < MINSEQ || sequences.length > MAXSEQ) return null;
  const lens = sequences.map(s => s.length);
  if (Math.min(...lens) < MINLEN || Math.max(...lens) > MAXLEN) return null;
  return { sequences, names };
}

(async () => {
  const rng = mersenneTwisterRNG(SEED);
  const pfamDir = '/home/yam/bio-datasets/data/pfam-seed';
  const baliDir = '/home/yam/bio-datasets/data/balibase/bali3/in';
  const pfam = fs.readdirSync(pfamDir).filter(f => f.endsWith('.sto')).map(f => ({ path: `${pfamDir}/${f}`, sto: true, id: f.replace('.sto', ''), ds: 'pfam' as const }));
  const bali = fs.existsSync(baliDir) ? fs.readdirSync(baliDir).filter(f => /^BB\d+$/.test(f)).map(f => ({ path: `${baliDir}/${f}`, sto: false, id: f, ds: 'bali' as const })) : [];
  // shuffle each dataset independently (Fisher-Yates with the seeded rng)
  const shuffle = <T,>(xs: T[]) => { for (let i = xs.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1));[xs[i], xs[j]] = [xs[j], xs[i]]; } return xs; };
  shuffle(pfam); shuffle(bali);

  console.log(`# warm-start benchmark: ${NPER} families PER dataset (PFam-seed, BAliBASE), seqs∈[${MINSEQ},${MAXSEQ}], len∈[${MINLEN},${MAXLEN}], LG+TKF92`);
  console.log(`# ds   family        n   meanL | fsa            viterbi-sl      profile-nj    (initial logL, warmStart ms)`);
  type Agg = Record<string, { ll: number[]; ms: number[]; wins: number }>;
  const mkAgg = (): Agg => ({ 'viterbi-sl': { ll: [], ms: [], wins: 0 }, 'profile-nj': { ll: [], ms: [], wins: 0 } });
  const aggByDs: Record<'pfam' | 'bali', { agg: Agg; fsaMs: number[]; n: number }> = {
    pfam: { agg: mkAgg(), fsaMs: [], n: 0 }, bali: { agg: mkAgg(), fsaMs: [], n: 0 },
  };
  for (const [dsName, fams] of [['bali', bali], ['pfam', pfam]] as const) {
    const slot = aggByDs[dsName]; let done = 0;
    for (const fam of fams) {
      if (done >= NPER) break;
      const loaded = loadFamily(fam.path, fam.sto); if (!loaded) continue;
      const { sequences, names } = loaded;
      const meanL = (sequences.reduce((s, x) => s + x.length, 0) / sequences.length).toFixed(0);
      const cells: Record<string, { ll: number; ms: number; ok: boolean }> = {};
      for (const aligner of ['fsa', 'viterbi-sl', 'profile-nj'] as const) {
        const t0 = process.hrtime.bigint(); let ll = NaN, ok = false;
        try { const res = initialAlignmentPipeline({ sequences, names, params: { lambda, mu, r, Qsub, pi }, rng: mersenneTwisterRNG(7), gapFactor: 0.5, pairStrategy: 'full', aligner }); const h: History = res.history; if (isValidHistory(h, { logger: () => {} })) { ll = await logTarget(h); ok = Number.isFinite(ll); } else if (process.env.WS_DEBUG) console.error(`${fam.id}/${aligner}: invalid history`); }
        catch (e) { if (process.env.WS_DEBUG) console.error(`${fam.id}/${aligner}: ${(e as Error).message}`); }
        cells[aligner] = { ll, ms: Number(process.hrtime.bigint() - t0) / 1e6, ok };
      }
      // require a valid FSA cell to score a family (Δ is defined vs FSA)
      if (!cells.fsa.ok) { if (process.env.WS_DEBUG) console.error(`${fam.id}: FSA invalid, skipping`); continue; }
      const fmt = (c: { ll: number; ms: number; ok: boolean }) => `${c.ok ? c.ll.toFixed(0).padStart(7) : '   n/a '} ${c.ms.toFixed(0).padStart(5)}ms`;
      console.log(`# ${dsName.padEnd(4)} ${fam.id.padEnd(12)} ${String(sequences.length).padStart(2)}  ${meanL.padStart(4)}  | ${fmt(cells.fsa)}  ${fmt(cells['viterbi-sl'])}  ${fmt(cells['profile-nj'])}`);
      slot.fsaMs.push(cells.fsa.ms);
      for (const a of ['viterbi-sl', 'profile-nj'] as const) if (cells[a].ok) { slot.agg[a].ll.push(cells[a].ll - cells.fsa.ll); slot.agg[a].ms.push(cells[a].ms); if (cells[a].ll > cells.fsa.ll) slot.agg[a].wins++; }
      slot.n++; done++;
    }
  }
  const mean = (xs: number[]) => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN;
  for (const dsName of ['pfam', 'bali'] as const) {
    const { agg, fsaMs, n } = aggByDs[dsName];
    console.log(`\n# === ${dsName.toUpperCase()} aggregate over ${n} families where FSA was valid ===`);
    console.log(`#   fsa        : mean warmStart ${mean(fsaMs).toFixed(0)} ms`);
    for (const a of ['viterbi-sl', 'profile-nj'] as const) console.log(`#   ${a.padEnd(11)}: beats FSA on ${agg[a].wins}/${agg[a].ll.length}  mean ΔlogL ${mean(agg[a].ll) >= 0 ? '+' : ''}${mean(agg[a].ll).toFixed(1)}  mean warmStart ${mean(agg[a].ms).toFixed(0)} ms`);
  }
})().catch(e => { console.error(e); process.exit(1); });
