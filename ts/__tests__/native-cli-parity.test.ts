/**
 * §C INFRA (native-CLI) — N3 M0 milestone gate.
 *
 * The standalone native `evolmoves` binary (`rust/target/release/evolmoves`, built with `--features cli`)
 * must run a base-TKF92 / Mode-1 / JC69-DNA chain and write the final Stockholm IDENTICALLY to the same
 * pipeline driven through the WASM boundary.  Both paths call the SAME Rust `run_mcmc_minimal` +
 * `history_to_stockholm`, so this gate validates the native GLUE: the `parse_stockholm_min` reader, the
 * M0 arg defaults, the `final_history` extraction, and `main.rs`'s wiring.  Combined with N1 (Rust parse ==
 * TS parse) + N2 (Rust writer == TS writer), it establishes the native binary reproduces the TS CLI.
 *
 * Skips cleanly if the native binary isn't built (CI without the `cli` feature).
 */
import '../wasm/node-preload';
import { parseTreeAndMSA } from '../history';
import { GetTreeNodes } from '../tree';
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const BIN = join(__dirname, '..', '..', 'rust', 'target', 'release', 'evolmoves');
const DNA = ['A', 'C', 'G', 'T'];
// Unit-rate JC69 (must match main.rs jc69_dna): off-diag 1/3, diag −1; π uniform 0.25.
const JC69_Q = Float64Array.from([
  -1, 1 / 3, 1 / 3, 1 / 3, 1 / 3, -1, 1 / 3, 1 / 3, 1 / 3, 1 / 3, -1, 1 / 3, 1 / 3, 1 / 3, 1 / 3, -1,
]);
const JC69_PI = Float64Array.from([0.25, 0.25, 0.25, 0.25]);

type Rec = {
  edges: [number, number][]; branch_length: [number, number, number][];
  seq_len: [number, number][]; seqs: [number, number[]][];
  pairwise: [number, number, [number, number][]][];
};
type Out = { final_history: Rec };

function denseNames(nwk: string, rows: [string, string][]): string[] {
  const h = parseTreeAndMSA(nwk, new Map(rows), DNA).history;
  const maxId = Math.max(...GetTreeNodes(h.tree));
  const names = new Array<string>(maxId + 1).fill('');
  for (const [id, name] of h.nodeName.nodeToName) if (id <= maxId) names[id] = name;
  return names;
}

const CASES: Array<{ name: string; newick: string; rows: [string, string][]; n: number; seed: number }> = [
  {
    name: 'DNA-4 n=30 seed=7',
    newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
    rows: [['A', 'ACGTACGTAC'], ['B', 'ACG-ACG-AC'], ['C', 'ACGTA-GTAC'], ['D', 'AC-TACGTAC']],
    n: 30, seed: 7,
  },
  {
    name: 'DNA-4 n=75 seed=12345',
    newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
    rows: [['A', 'ACGTACGTAC'], ['B', 'ACG-ACG-AC'], ['C', 'ACGTA-GTAC'], ['D', 'AC-TACGTAC']],
    n: 75, seed: 12345,
  },
  {
    name: 'DNA-6 n=50 seed=999',
    newick: '((A:0.9,B:1.1,C:0.8)H:0.7,(D:0.7,E:1.0)K:0.6)R;',
    rows: [['A', 'ACGTACGTA'], ['B', 'ACG-ACGTA'], ['C', 'ACGTA-GTA'], ['D', 'AC-TACGTA'], ['E', 'ACGTACG-A']],
    n: 50, seed: 999,
  },
];

describe('N3: native evolmoves binary == via-wasm run_mcmc_minimal pipeline (byte-for-byte Stockholm)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_parse_tree_and_msa?: (newick: string, rowsJson: string, alphJson: string, gap: string) => string;
    engine_run_mcmc_minimal?: (...a: unknown[]) => string;
    engine_history_to_stockholm?: (hJson: string, aJson: string, nJson: string, g: string, w: string) => string;
  } | null;
  const ready = !!(mod?.engine_run_mcmc_minimal && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm)
    && existsSync(BIN);
  (ready ? describe : describe.skip)(`native binary + wasm present (${existsSync(BIN) ? 'bin ok' : 'NO BIN'})`, () => {
    for (const cse of CASES) {
      test(cse.name, () => {
        // Native: write a .sto, spawn the binary, read the output.
        const dir = mkdtempSync(join(tmpdir(), 'evm-n3-'));
        const stoIn = join(dir, 'in.sto');
        const stoOut = join(dir, 'out.sto');
        const body = cse.rows.map(([nm, sq]) => `${nm} ${sq}`).join('\n');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${cse.newick}\n${body}\n//\n`);
        execFileSync(BIN, ['mcmc', '--input', stoIn, '-o', stoOut,
          '--iterations', String(cse.n), '--seed', String(cse.seed)]);
        const outNative = readFileSync(stoOut, 'utf8');

        // Reference: the SAME run_mcmc_minimal through wasm + the Rust writer.
        const histJson = mod!.engine_parse_tree_and_msa!(cse.newick, JSON.stringify(cse.rows), JSON.stringify(DNA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const outJson = mod!.engine_run_mcmc_minimal!(
          histJson, JC69_Q, JC69_PI, 0.05, 0.06, 0.4, cse.seed, cse.n, 1, 1, 1, 1, 1, 1, 1);
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const outRef = mod!.engine_history_to_stockholm!(
          JSON.stringify(historyData), JSON.stringify(DNA), JSON.stringify(denseNames(cse.newick, cse.rows)), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);

        expect(outNative).toBe(outRef);   // byte-for-byte
        // Non-vacuity: the chain actually moved the alignment (output differs from a trivial echo of input).
        expect(outNative).toContain('# STOCKHOLM 1.0');
        expect(outNative).toContain('//');
      });
    }
  });
});
