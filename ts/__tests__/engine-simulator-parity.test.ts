/**
 * §I7 SimulateHistory parity — the Rust `engine_simulate_history` (port of `ts/simulator.ts`
 * `SimulateHistory`) draws the SAME random evolutionary history as TS on the same MT19937 seed,
 * BYTE-FOR-BYTE (every leaf sequence + every node's seqLen + every branch's pairwise alignment).
 *
 * The simulator is the ONLY new RNG consumer; it rides the already-bit-identical MersenneTwister
 * (`seededRNG === mersenneTwisterRNG` == Rust `MersenneTwister::new(seed)`).  The tree is passed to the
 * Rust side as an ORDERED edge list (the TS `tree` Set iteration order) so the BFS branch-visit order —
 * hence the rng draw order — matches TS exactly.  The M-emission `exp(Q·t)` rows come from `ReversibleExp`,
 * the SAME reversible-eigensolve wasm kernel TS `expBlocks` calls, so (for a reversible Q) they are
 * bit-identical.  Exercises: the root-length draw, the iid eqm root seq, the per-branch Forward+traceback,
 * the M-emission (`exp(Q·t)` row) + I-emission (eqm) residue draws — over varied indel rates + branch
 * lengths + alphabets (binary / DNA-JC69 / protein-LG).
 */
import '../wasm/node-preload';
import { parseNewick, GetTreeNodes, parseBranch, makeBranchKey, Node } from '../tree';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { buildBuiltInMatrix } from '../io/protein-matrices';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { SimulateHistory } from '../simulator';
import { seededRNG } from '../rng';
import { getWasmModuleSync } from '../wasm/wasm-loader';

type SimFn = (edgesJson: string, blJson: string, root: number, lambda: number, mu: number, r: number, q: Float64Array, pi: Float64Array, seed: number) => string;
const mod = getWasmModuleSync() as unknown as { engine_simulate_history?: SimFn } | null;

function binaryParams(indel: { lambda: number; mu: number; r: number }): TKF92Params {
  const m = createDummyAlphabetMapping(['0', '1'] as Alphabet);
  const M = new DenseRateMatrix(m, [1 / 3, 2 / 3]);
  M.setRate(0, 1, 2.0); M.setRate(1, 0, 1.0); M.setNegativeDiagonal();
  return { sub: M, indel };
}
function jc69Params(indel: { lambda: number; mu: number; r: number }): TKF92Params {
  const m = createDummyAlphabetMapping(['A', 'C', 'G', 'T'] as Alphabet);
  const M = new DenseRateMatrix(m, [0.25, 0.25, 0.25, 0.25]);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) M.setRate(i, j, 1 / 3);
  M.setNegativeDiagonal();
  return { sub: M, indel };
}
function lgParams(indel: { lambda: number; mu: number; r: number }): TKF92Params {
  return { sub: denseRateMatrixFromJSON(buildBuiltInMatrix('lg')), indel };
}

const CASES: { name: string; params: TKF92Params; newick: string; seed: number }[] = [
  { name: 'binary 6-leaf (λ=.12 μ=.15 r=.4)', params: binaryParams({ lambda: 0.12, mu: 0.15, r: 0.4 }),
    newick: '(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;', seed: 7 },
  { name: 'binary 6-leaf high-indel (λ=.3 μ=.35 r=.6)', params: binaryParams({ lambda: 0.3, mu: 0.35, r: 0.6 }),
    newick: '(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;', seed: 23 },
  { name: 'DNA JC69 4-leaf (λ=.1 μ=.13 r=.3)', params: jc69Params({ lambda: 0.1, mu: 0.13, r: 0.3 }),
    newick: '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;', seed: 42 },
  { name: 'DNA JC69 long branches (λ=.08 μ=.2 r=.5)', params: jc69Params({ lambda: 0.08, mu: 0.2, r: 0.5 }),
    newick: '((A:1.2,B:0.9)P:0.7,(C:1.5,D:0.6)Q:0.8)R;', seed: 99 },
  { name: 'protein LG 4-leaf (λ=.05 μ=.09 r=.4)', params: lgParams({ lambda: 0.05, mu: 0.09, r: 0.4 }),
    newick: '((A:0.4,B:0.5)P:0.3,(C:0.6,D:0.2)Q:0.35)R;', seed: 777 },
  { name: 'protein LG 6-leaf (λ=.07 μ=.11 r=.5)', params: lgParams({ lambda: 0.07, mu: 0.11, r: 0.5 }),
    newick: '(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;', seed: 2718 },
];

(mod && typeof mod.engine_simulate_history === 'function' ? describe : describe.skip)(
  '§I7 engine_simulate_history == TS SimulateHistory (byte-for-byte)', () => {
  for (const cse of CASES) {
    test(`${cse.name}`, () => {
      const { tree, branchLengths, nodeNames } = parseNewick(cse.newick);
      const nodeToName = new Map<Node, string>(); const nameToNode = new Map<string, Node>();
      nodeNames.forEach((nm, idx) => { nodeToName.set(idx, nm); nameToNode.set(nm, idx); });
      const root = Math.max(...GetTreeNodes(tree));
      const { lambda, mu, r } = cse.params.indel;

      // TS reference.
      const hTS = SimulateHistory(seededRNG(cse.seed), tree, branchLengths, root, { nodeToName, nameToNode }, cse.params);

      // Rust: pass the tree edges in the EXACT TS `tree` Set iteration order (so the BFS/rng order matches),
      // + the SAME q (row-major) / pi the TS params.sub uses (⇒ exp(Q·t) is the identical reversible kernel).
      const edges = [...tree].map((bk) => { const [lo, hi] = parseBranch(bk); return [lo, hi]; });
      const bl = [...branchLengths].map(([bk, l]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, l]; });
      const sub = cse.params.sub as unknown as { matrix: number[][]; getEqmProbs(): number[] };
      const q = Float64Array.from(sub.matrix.flat());
      const pi = Float64Array.from(sub.getEqmProbs());
      const out = mod!.engine_simulate_history!(JSON.stringify(edges), JSON.stringify(bl), root, lambda, mu, r, q, pi, cse.seed);
      expect(out.startsWith('{"err"')).toBe(false);
      const hd = JSON.parse(out) as {
        seq_len: [number, number][]; seqs: [number, number[]][]; pairwise: { lo: number; hi: number; pairs: [number, number][] }[];
      };

      // seqLen: every node matches.
      const rustSeqLen = new Map(hd.seq_len);
      let seqLenMis = 0;
      for (const n of GetTreeNodes(tree)) if (rustSeqLen.get(n) !== hTS.seqLen.get(n)) seqLenMis++;

      // leaf seqs: every leaf's sampled SymIndex sequence matches.
      const rustSeqs = new Map(hd.seqs.map(([n, s]) => [n, s]));
      let seqMis = 0;
      for (const [n, s] of hTS.seqs) {
        const rs = rustSeqs.get(n);
        if (!rs || JSON.stringify(rs) !== JSON.stringify(s)) seqMis++;
      }
      // Symmetric: Rust has exactly the same leaf node set.
      expect(rustSeqs.size).toBe(hTS.seqs.size);

      // pairwise: every branch's canonical lo→hi alignment matches.
      const rustPw = new Map(hd.pairwise.map((p) => [makeBranchKey(p.lo, p.hi), p.pairs]));
      let pwMis = 0;
      for (const bk of tree) {
        const [lo, hi] = parseBranch(bk);
        const tsPairs = hTS.pairwise.get(lo, hi)?.getPairs() ?? [];
        const rp = rustPw.get(bk) ?? [];
        if (JSON.stringify(rp) !== JSON.stringify(tsPairs)) pwMis++;
      }

      const totalLeafResidues = [...hTS.seqs.values()].reduce((a, s) => a + s.length, 0);
      // eslint-disable-next-line no-console
      console.log(`[sim ${cse.name}] seqLenMis=${seqLenMis} seqMis=${seqMis} pwMis=${pwMis} leafResidues=${totalLeafResidues} rootLen=${hTS.seqLen.get(root)}`);
      expect(seqLenMis).toBe(0);
      expect(seqMis).toBe(0);
      expect(pwMis).toBe(0);
      expect(totalLeafResidues).toBeGreaterThan(0); // non-vacuity: a real history was drawn
    });
  }
});
