/**
 * ATTACHMENT-LOCUS RATCHET (the anti-exaggeration gate for topology-move proposal quality).
 *
 * For each committed fixture (a REAL bali-phy accepted single-SPR move — bali-phy proposed AND accepted it,
 * so a good attachment provably exists at the after-topology edge), we froze the TRUE attachment-locus
 * posterior: per candidate edge (l,n), `truthEdge = logSumExp` of the EXACT pendant-alignment marginal
 * `deferredReattachWeightFromSplit` over a dense grid of (split u × pendant length l_mx × sampled midpoint
 * alignment).  That marginal is validated to machine precision vs brute-force enumeration
 * (`deferred-reattach-weight-{gapped,protein}.test.ts`), so the frozen truth is trustworthy.
 *
 * This test RE-SCORES the CHEAP, deterministic SURROGATE that reattachMTM's likelihood-weighted attachment
 * policy actually selects by — `scoreCarriedEdgeSub` (carried logSub at the geometric midpoint) — live from
 * the committed before-history, and measures its fidelity to the frozen truth:
 *   truthRank   the correct (accepted) edge's rank under the TRUE posterior (0 = best) — a sanity check on
 *               our TARGET likelihood (should be near the top: bali-phy accepted this move).
 *   surrRank    the correct edge's rank under the SURROGATE — PROPOSAL quality (does reattachMTM propose it?).
 *   spearman    edge rank-correlation surrogate↔truth over all candidate edges.
 *
 * The measured surrogate numbers are PINNED per fixture.  A surrogate change moves them ⇒ the pins break ⇒
 * an improvement must be re-pinned (upward), and the frozen truth makes exaggeration structurally visible.
 * Regenerate a fixture with `ts/experiments/gen-attach-fixture.ts` (see __data__/attach-locus/README.md);
 * then update the EXPECT entry with the printed numbers.
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA, History } from '../history';
import { enumerateAttachmentCandidates, neighboursOf, scoreCarriedEdgeSub } from '../mcmc-runner';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { makeBranchKey, Node } from '../tree';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';

const DATA = path.join(__dirname, '__data__/attach-locus');
const lg = JSON.parse(fs.readFileSync(path.join(__dirname, '__data__/lg.json'), 'utf8'));
const ext = extendedObservedAlphabet((lg.alphabet as string).split(''));
const dc = (c: string) => decodeResidue(c, ext, 'lenient');

function parseFasta(p: string): Map<string, string> {
  const rows = new Map<string, string>(); let nm = ''; let buf: string[] = [];
  const flush = () => { if (nm) rows.set(nm, buf.join('')); };
  for (const l of fs.readFileSync(p, 'utf8').split('\n')) { if (l.startsWith('>')) { flush(); nm = l.slice(1).trim(); buf = []; } else buf.push(l.trim()); } flush(); return rows;
}
function loadHist(stem: string): History {
  const nwk = fs.readFileSync(`${stem}.tree`, 'utf8').trim().replace(/'/g, '');
  return parseTreeAndMSA(nwk, parseFasta(`${stem}.fasta`), ext.alphabet, '-', dc).history;
}
function spearman(a: number[], b: number[]): number {
  const rank = (xs: number[]) => { const idx = xs.map((v, i) => [v, i] as const).sort((p, q) => p[0] - q[0]); const r = new Array(xs.length); idx.forEach(([, i], k) => r[i] = k); return r; };
  const ra = rank(a), rb = rank(b), n = a.length; if (n < 2) return NaN;
  const ma = (n - 1) / 2; let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) { num += (ra[i] - ma) * (rb[i] - ma); da += (ra[i] - ma) ** 2; db += (rb[i] - ma) ** 2; }
  return da && db ? num / Math.sqrt(da * db) : NaN;
}
const rankOf = (arr: number[], idx: number) => arr.map((v, i) => ({ v, i })).filter(o => o.v > -1e8).sort((a, b) => b.v - a.v).findIndex(o => o.i === idx);

// PINNED expected surrogate fidelity per fixture (filled from a generation run — see the header).
// tolerances: spearman ±0.08 (float/ordering); ranks are exact integers.
interface Expect { truthRank: number; surrRank: number; spearmanMin: number; }
const EXPECT: Record<string, Expect> = {
  // Measured from the frozen fixtures (LG, indel λ=0.02 μ=0.021 r=0.5).  truthRank/surrRank are exact
  // integers (rank of the bali-phy-accepted edge under the true marginal / the surrogate; 0 = top pick);
  // spearmanMin is the measured surrogate↔truth Spearman minus a small ordering tolerance.
  //
  // The set spans BOTH regimes so no efficacy claim can be over-stated:
  //   AGREEMENT (surrRank 0): 7,12,13,15,22,40,45 — the surrogate ranks the accepted edge top.
  //   SURROGATE MIS-RANK (truthRank 0, surrRank 1): 16 — the accepted edge IS the marginal-best but the
  //       surrogate ranks it 2nd (a score-quality miss; a full-likelihood score would fix it, sharpening won't).
  //   STOCHASTIC MOVE (truthRank = surrRank = 1): 25,30 — bali-phy accepted the 2nd-best edge (our OWN target
  //       agrees it is 2nd), so sharpening the proposal would LOWER its proposal prob, not raise it.
  //   OUTGROUP ANOMALY (truthRank 13, surrRank 8, negative Spearman): 35 — bali-phy moved the divergent
  //       outgroup LGB1_LUPLU to the edge our marginal ranks WORST. NB: the fixture truth is under FIXED
  //       LG+λ=0.02 while bali-phy sampled its own params, so this "miss" is likely a PARAMETER-landscape
  //       difference (outgroup placement is param-sensitive), not purely a proposal deficiency.
  'globins-7': { truthRank: 0, surrRank: 0, spearmanMin: 0.95 },
  'globins-12': { truthRank: 0, surrRank: 0, spearmanMin: 0.94 },
  'globins-13': { truthRank: 0, surrRank: 0, spearmanMin: 0.95 },
  'globins-15': { truthRank: 0, surrRank: 0, spearmanMin: 0.90 },
  'globins-16': { truthRank: 0, surrRank: 1, spearmanMin: 0.94 },
  'globins-22': { truthRank: 0, surrRank: 0, spearmanMin: 0.95 },
  'globins-25': { truthRank: 1, surrRank: 1, spearmanMin: 0.95 },
  'globins-30': { truthRank: 1, surrRank: 1, spearmanMin: 0.91 },
  'globins-35': { truthRank: 13, surrRank: 8, spearmanMin: -0.33 },
  'globins-40': { truthRank: 0, surrRank: 0, spearmanMin: 0.95 },
  'globins-45': { truthRank: 0, surrRank: 0, spearmanMin: 0.87 },
  // SYFA (BB11018-family, 12 taxa, ~485-residue DIVERGENT/gappy alignment) — the SECOND family, and a
  // qualitatively different regime.  Here the surrogate (substitution logSub) ranks the accepted edge TOP
  // (surrRank 0) but the true MARGINAL ranks it 6-14th, and surrogate↔marginal ANTI-CORRELATE
  // (Spearman ~0 to -0.5): the marginal's INDEL term dominates (~3000-4000 nat spread across edges vs the
  // surrogate's ~300) and favours minimal-displacement (indel-cheap) attachments, while bali-phy made a
  // real displacement.  ⚠ HEAVILY PARAMETER-CONFOUNDED: the indel spread is under FIXED LG+λ=0.02 while
  // bali-phy sampled its own indel params, so on this divergent family the fixed-param marginal is NOT a
  // clean oracle for bali-phy's move quality — it cleanly shows only that substitution ≠ marginal here.
  // See doc/findings/topology-mixing-gap-2026-07-13.md §6.
  'syfa-0': { truthRank: 14, surrRank: 0, spearmanMin: -0.05 },
  'syfa-5': { truthRank: 6, surrRank: 0, spearmanMin: -0.62 },
  'syfa-10': { truthRank: 6, surrRank: 0, spearmanMin: -0.62 },
  'syfa-15': { truthRank: 7, surrRank: 0, spearmanMin: -0.53 },
};

const fixtureFiles = fs.existsSync(DATA) ? fs.readdirSync(DATA).filter(f => f.endsWith('.fixture.json')) : [];

describe('attachment-locus ratchet (surrogate fidelity to the frozen true posterior)', () => {
  if (fixtureFiles.length === 0) { test.skip('no committed fixtures yet', () => { /* generate with gen-attach-fixture.ts */ }); return; }
  const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.02, mu: 0.021, r: 0.5 } };

  for (const f of fixtureFiles) {
    const fx = JSON.parse(fs.readFileSync(path.join(DATA, f), 'utf8'));
    test(`${fx.name}: surrogate tracks the true attachment posterior`, async () => {
      const before = loadHist(path.join(DATA, `${fx.name}.before`));
      const { j, x } = fx.prune;
      const cands = enumerateAttachmentCandidates(before.tree, j, x, neighboursOf(j as Node, before.tree), false);
      const frozenByEdge = new Map<string, number>(fx.edges.map((e: any) => [`${e.l},${e.n}`, e.truthEdge]));
      const surr: number[] = [], truth: number[] = []; let ci = -1;
      for (let k = 0; k < cands.length; k++) {
        const c = cands[k];
        const key = `${c.l},${c.n}`;
        const s = await scoreCarriedEdgeSub(params, before, j, x, c.i, c.l, c.n, c.targetBranch);
        surr.push(Number.isFinite(s) ? (s as number) : -1e9);
        truth.push(frozenByEdge.has(key) ? frozenByEdge.get(key)! : -1e9);
        if (c.targetBranch === makeBranchKey(...(fx.correctEdge.split(',').map(Number) as [number, number]))) ci = k;
      }
      // Restrict to edges present in BOTH the live enumeration and the frozen truth.
      const keep = surr.map((s, i) => (s > -1e8 && truth[i] > -1e8) ? i : -1).filter(i => i >= 0);
      const su = keep.map(i => surr[i]), tr = keep.map(i => truth[i]);
      const sp = spearman(su, tr);
      const truthRank = rankOf(truth, ci), surrRank = rankOf(surr, ci);
      // eslint-disable-next-line no-console
      console.log(`RATCHET ${fx.name}: nEdges=${keep.length} truthRank=${truthRank} surrRank=${surrRank} spearman=${sp.toFixed(3)}`);
      expect(ci).toBeGreaterThanOrEqual(0);            // correct edge present in the live enumeration
      expect(keep.length).toBeGreaterThanOrEqual(3);   // discriminating (not a cherry)
      const exp = EXPECT[fx.name];
      if (exp) {
        expect(truthRank).toBe(exp.truthRank);         // frozen truth ranking is stable
        expect(surrRank).toBe(exp.surrRank);           // surrogate proposal rank — pinned (ratchet)
        expect(sp).toBeGreaterThanOrEqual(exp.spearmanMin);
      }
    }, 120000);
  }
});
