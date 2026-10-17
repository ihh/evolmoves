/**
 * parse_newick tree-Set INSERTION-ORDER parity — `parse_newick(newick).ordered_edges` (exposed via the
 * wasm `engine_newick_ordered_edges`) must equal TS `[...parseNewick(newick).tree]` (the JS Set's
 * node-id insertion order) BRANCH-FOR-BRANCH, IN ORDER.  TS `tree` is a JS Set that preserves insertion
 * order; Rust `tree` is an order-less FxHashSet, so any order-sensitive consumer (the SimulateHistory BFS
 * — rng drawn per-branch in visit order) must iterate `ordered_edges`.  This #12-class gate unblocks
 * posterior-predictive (natively parsed sample trees must feed simulate the SAME branch order as TS).
 */
import '../wasm/node-preload';
import { parseNewick, parseBranch } from '../tree';
import { getWasmModuleSync } from '../wasm/wasm-loader';

const mod = getWasmModuleSync() as unknown as { engine_newick_ordered_edges?: (n: string) => string } | null;

describe('parse_newick ordered_edges == TS parseNewick tree-Set order (node-id insertion order)', () => {
  if (!mod || typeof mod.engine_newick_ordered_edges !== 'function') {
    test.skip('WASM engine_newick_ordered_edges unavailable — run `npm run build:wasm`', () => {});
    return;
  }
  const NEWICKS: { label: string; nwk: string }[] = [
    { label: 'balanced 4', nwk: '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;' },
    { label: 'caterpillar 5', nwk: '(A:0.1,(B:0.2,(C:0.3,(D:0.4,E:0.5)U:0.1)V:0.1)W:0.1)R;' },
    { label: 'protein 6 (unbalanced)', nwk: '(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;' },
    { label: 'unnamed internals', nwk: '((A:1,B:1):1,(C:1,D:1):1);' },
  ];
  for (const { label, nwk } of NEWICKS) {
    test(label, () => {
      const { tree } = parseNewick(nwk);
      const tsOrder = [...tree].map(bk => { const [lo, hi] = parseBranch(bk); return [lo, hi]; });
      const native = JSON.parse(mod.engine_newick_ordered_edges!(nwk)) as number[][];
      expect(native).toEqual(tsOrder); // SAME branches, SAME order
    });
  }
});
