/**
 * §I1/§X5 native move-weight wiring gate — the native `mcmc` runner can now SELECT the
 * nni / nniAlign / pruneGraftAlign(SPRA) / sliceBranch / slideNode / slideNodeAlign moves and set
 * `--expansion-prob` (previously `NativeRunConfig`/`run_mcmc_native` HARDCODED subtree_expansion_prob=0.5
 * + w_nni=w_nnia=0 + x5_json="").  The moves themselves are already `engine_move_chain`-gated vs TS
 * runMCMC (engine-logsub-parity §X5 + nni); this gate confirms the native binary's CLI-flag → config →
 * `run_mcmc_native` wiring reaches the engine with the right weights, via the established two-hop:
 * native binary out.sto == `engine_run_mcmc_native(cfg)` (both the SAME Rust `run_mcmc_native`) byte-for-byte.
 *
 * It unblocks the native `calibrate-weights` pilot (DEFAULT_PILOT_MOVE_WEIGHTS needs nni + SPRA +
 * subtreeExpansionProb=0.6, which the native runner could not express before this wiring).
 */
import '../wasm/node-preload';
import { describe, test, expect } from '@jest/globals';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { parseTreeAndMSA } from '../history';
import { GetTreeNodes } from '../tree';

const BIN = join(__dirname, '..', '..', 'rust', 'target', 'release', 'evolmoves');
const DNA = ['A', 'C', 'G', 'T'];
const JC69_Q = Float64Array.from([-1, 1 / 3, 1 / 3, 1 / 3, 1 / 3, -1, 1 / 3, 1 / 3, 1 / 3, 1 / 3, -1, 1 / 3, 1 / 3, 1 / 3, 1 / 3, -1]);
const JC69_PI = Float64Array.from([0.25, 0.25, 0.25, 0.25]);

const mod = getWasmModuleSync() as unknown as {
  engine_run_mcmc_native?: (historyJson: string, q: Float64Array, pi: Float64Array, configJson: string) => string;
  engine_parse_tree_and_msa?: (nwk: string, rowsJson: string, alphJson: string, gap: string) => string;
  engine_history_to_stockholm?: (hd: string, alphJson: string, namesJson: string, gap: string, star: string) => string;
} | null;

// The node-name array indexed by node id (parse the tree TS-side; the engine writer takes dense names).
function denseNames(nwk: string, rows: [string, string][]): string[] {
  const h = parseTreeAndMSA(nwk, new Map(rows), DNA).history;
  const maxId = Math.max(...GetTreeNodes(h.tree));
  const names = new Array<string>(maxId + 1).fill('');
  for (const [id, nm] of h.nodeName.nodeToName) if (id <= maxId) names[id] = nm;
  return names;
}

// Degree-3 root (R has 3 children P,C,D) so the native binary's suppressDegree2 (A1 CLI faithfulness) is a
// NO-OP ⇒ both tiers start from the SAME tree.  (A degree-2 root would be suppressed native-side but kept by
// engine_parse_tree_and_msa, diverging the start state — the other half of this gate's A1-era staleness.)
const NEWICK = '((A:0.35,B:0.4)P:0.25,C:0.5,D:0.6)R;';
const ROWS: [string, string][] = [['A', 'ACGTACGTAC'], ['B', 'ACGTTCGTAG'], ['C', 'AGGTACTTAC'], ['D', 'ACGATCGTAT']];

// Each case: the native CLI flags for the newly-wired moves + the matching engine_run_mcmc_native cfg
// weights.  Base weights are pinned EXPLICITLY (so the cfg mirrors the binary's eff_* mapping exactly:
// --weight-scale→w_tree_scale, --weight-slide→w_branch_slide, --weight-branch→w_align_branch,
// --weight-node→w_align_node, --weight-align→w_align_subtree, --weight-spr→w_prune_graft,
// --weight-spra-pendant-mtm→w_reattach_mtm).
interface MWCase {
  name: string;
  seed: number;
  n: number;
  flags: string[];           // extra move flags for the native binary
  cfgExtra: Record<string, number>; // the matching NativeRunConfig weight overrides
}
const BASE_FLAGS = [
  '--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '1', '--weight-node', '1',
  '--weight-align', '1', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0',
  // NEUTRALIZE the cross-class weights so the native binary's effective weights (w_i = C_class·m_i) equal the
  // RAW per-move weights the engine_run_mcmc_native cfg below uses.  Without this the native default
  // C_topology=3 (A1 CLI faithfulness) would 3× the nni/SPRA/slide weights vs the cfg's raw values (a stale-test
  // divergence A1 introduced — this gate compares vs a raw-weight cfg, not the TS CLI).
  '--class-weight-alignment', '1', '--class-weight-topology', '1', '--class-weight-branch-length', '1', '--class-weight-param', '1',
];
const BASE_CFG = {
  lambda: 0.05, mu: 0.06, r: 0.4,
  w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 1, w_align_node: 1, w_align_subtree: 1,
  w_prune_graft: 0, w_reattach_mtm: 0,
};
const CASES: MWCase[] = [
  // The calibrate-weights pilot shape: nni + SPRA + subtreeExpansionProb 0.6.
  { name: 'nni + SPRA + expansion-prob 0.6', seed: 7, n: 40,
    flags: ['--weight-nni', '1', '--weight-spra', '1', '--expansion-prob', '0.6'],
    cfgExtra: { w_nni: 1, w_prune_graft_align: 1, subtree_expansion_prob: 0.6 } },
  // nniAlign (realigning NNI).
  { name: 'nniAlign', seed: 11, n: 40,
    flags: ['--weight-nnia', '1'],
    cfgExtra: { w_nni_align: 1 } },
  // sliceBranch + slideNode + slideNodeAlign.
  { name: 'sliceBranch + slideNode + slideNodeAlign', seed: 19, n: 40,
    flags: ['--weight-slice-branch', '1', '--weight-slide-node', '1', '--weight-slide-node-align', '1'],
    cfgExtra: { w_slice_branch: 1, w_slide_node: 1, w_slide_node_align: 1 } },
];

const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm) && existsSync(BIN);

(ready ? describe : describe.skip)(`§X5 native move-weight wiring (bin ${existsSync(BIN) ? 'ok' : 'MISSING'})`, () => {
  for (const c of CASES) {
    test(`${c.name}: native binary mcmc == engine_run_mcmc_native (byte-for-byte)`, () => {
      const dir = mkdtempSync(join(tmpdir(), 'evm-mw-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', 'jc69',
        '--iterations', String(c.n), '--seed', String(c.seed), ...BASE_FLAGS, ...c.flags]);
      const outNative = readFileSync(stoOut, 'utf8');

      const histJson = mod!.engine_parse_tree_and_msa!(NEWICK, JSON.stringify(ROWS), JSON.stringify(DNA), '-');
      expect(histJson.startsWith('{"err"')).toBe(false);
      const cfg = { ...BASE_CFG, seed: c.seed, n: c.n, ...c.cfgExtra };
      const outJson = mod!.engine_run_mcmc_native!(histJson, JC69_Q, JC69_PI, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const fh = (JSON.parse(outJson) as { final_history: { edges: unknown; branch_length: unknown; seq_len: unknown; seqs: unknown; pairwise: [number, number, unknown][] } }).final_history;
      const hd = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(hd), JSON.stringify(DNA), JSON.stringify(denseNames(NEWICK, ROWS)), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);

      expect(outNative).toBe(outRef); // byte-for-byte: the native flag→config→run_mcmc_native wiring is exact
      expect(outNative).toContain('# STOCKHOLM 1.0');
    }, 60000);
  }
});
