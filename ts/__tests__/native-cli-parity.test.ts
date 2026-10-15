/**
 * §C INFRA (native-CLI) — N3 M0 milestone gate + N9 model-selection extension.
 *
 * The standalone native `evolmoves` binary (`rust/target/release/evolmoves`, built with `--features cli`)
 * must run a chain and write the final Stockholm IDENTICALLY to the same pipeline driven through the WASM
 * boundary.  Both paths call the SAME Rust `run_mcmc_minimal` + `history_to_stockholm`, so this gate
 * validates the native GLUE: the `parse_stockholm_min` reader, `-m` model selection, the M0 arg defaults,
 * the `final_history` extraction, and `main.rs`'s wiring.  Combined with N1/N2/N8 (parse / writer / protein
 * matrices all == TS) it establishes the native binary reproduces the TS CLI.  Also a native-vs-wasm engine
 * bit-identity check (different build targets).  Skips cleanly if the native binary isn't built.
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
const PAML_AA = 'ARNDCQEGHILKMFPSTWYV'.split('');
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

type Mod = {
  engine_parse_tree_and_msa?: (newick: string, rowsJson: string, alphJson: string, gap: string) => string;
  engine_run_mcmc_minimal?: (...a: unknown[]) => string;
  engine_run_mcmc_minimal_gamma?: (...a: unknown[]) => string;
  engine_run_mcmc_minimal_mix?: (...a: unknown[]) => string;
  engine_history_to_stockholm?: (hJson: string, aJson: string, nJson: string, g: string, w: string) => string;
  engine_builtin_protein_matrix?: (name: string) => string;
};

function denseNames(nwk: string, rows: [string, string][], alphabet: string[]): string[] {
  const h = parseTreeAndMSA(nwk, new Map(rows), alphabet).history;
  const maxId = Math.max(...GetTreeNodes(h.tree));
  const names = new Array<string>(maxId + 1).fill('');
  for (const [id, name] of h.nodeName.nodeToName) if (id <= maxId) names[id] = name;
  return names;
}

/** Resolve a model name → (alphabet, q, π), matching main.rs model_spec (via the Rust builders). */
function resolveModel(mod: Mod, model: string): { alphabet: string[]; q: Float64Array; pi: Float64Array } {
  if (model === 'jc69') return { alphabet: DNA, q: JC69_Q, pi: JC69_PI };
  const json = mod.engine_builtin_protein_matrix!(model);
  const [q, pi] = JSON.parse(json) as [number[], number[]];
  return { alphabet: PAML_AA, q: Float64Array.from(q), pi: Float64Array.from(pi) };
}

// Move weights in run_mcmc_minimal arg order: [scale, slide, branch, node, align, spr, reattachMtm].
// The native binary's DEFAULTS (main.rs, matching TS options-spec): scale 2 / slide 3 / branch 3 /
// node 3 / align 5 / spr 0 / reattachMtm 4.  A case's optional `weights` overrides them AND is passed to
// the binary via the matching --weight-* flags (testing the flag→arg wiring).
const WDEFAULT: number[] = [2, 3, 3, 3, 5, 0, 4];
const WFLAGS = ['--weight-scale', '--weight-slide', '--weight-branch', '--weight-node', '--weight-align', '--weight-spr', '--weight-spra-pendant-mtm'];

const CASES: Array<{ name: string; model: string; newick: string; rows: [string, string][]; n: number; seed: number; weights?: number[]; sampleIndel?: boolean; blPriorRate?: number; gammaK?: number; invariable?: boolean }> = [
  {
    name: 'DNA-4 jc69 n=30 seed=7', model: 'jc69',
    newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
    rows: [['A', 'ACGTACGTAC'], ['B', 'ACG-ACG-AC'], ['C', 'ACGTA-GTAC'], ['D', 'AC-TACGTAC']],
    n: 30, seed: 7,
  },
  {
    name: 'DNA-4 jc69 n=75 seed=12345', model: 'jc69',
    newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
    rows: [['A', 'ACGTACGTAC'], ['B', 'ACG-ACG-AC'], ['C', 'ACGTA-GTAC'], ['D', 'AC-TACGTAC']],
    n: 75, seed: 12345,
  },
  {
    // Binary 5-leaf tree (reattachMtm + the other topology moves assume binary trees — a multifurcating
    // internal node is unsupported input; the native binary should reject it cleanly, a §B6/N6 item).
    name: 'DNA-5 jc69 n=50 seed=999', model: 'jc69',
    newick: '(((A:0.9,B:1.1)X:0.5,C:0.8)H:0.7,(D:0.7,E:1.0)K:0.6)R;',
    rows: [['A', 'ACGTACGTA'], ['B', 'ACG-ACGTA'], ['C', 'ACGTA-GTA'], ['D', 'AC-TACGTA'], ['E', 'ACGTACG-A']],
    n: 50, seed: 999,
  },
  {
    name: 'protein-4 LG n=40 seed=321', model: 'lg',
    newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
    rows: [['A', 'ACDEFGHIK'], ['B', 'AC-EFAGIK'], ['C', 'ADDE-FHIK'], ['D', 'ACE-FGHIK']],
    n: 40, seed: 321,
  },
  {
    // Custom --weight-* flags (tests the flag→arg wiring): topology-heavy, no realign.
    name: 'DNA-4 jc69 custom weights n=40 seed=55', model: 'jc69',
    newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
    rows: [['A', 'ACGTACGTAC'], ['B', 'ACG-ACG-AC'], ['C', 'ACGTA-GTAC'], ['D', 'AC-TACGTAC']],
    n: 40, seed: 55, weights: [1, 1, 0, 0, 0, 2, 3],
  },
  {
    // --sample-indel (TKF92 λ/μ/r resampling): indel move ON (prior rate h = 1/λ = 20, weights 1).
    name: 'DNA-4 jc69 --sample-indel n=60 seed=88', model: 'jc69',
    newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
    rows: [['A', 'ACGTACGTAC'], ['B', 'ACG-ACG-AC'], ['C', 'ACGTA-GTAC'], ['D', 'AC-TACGTAC']],
    n: 60, seed: 88, sampleIndel: true,
  },
  {
    // --bl-prior-rate (iid Exp branch-length prior folded into the accept).
    name: 'DNA-4 jc69 --bl-prior-rate 10 n=50 seed=202', model: 'jc69',
    newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
    rows: [['A', 'ACGTACGTAC'], ['B', 'ACG-ACG-AC'], ['C', 'ACGTA-GTAC'], ['D', 'AC-TACGTAC']],
    n: 50, seed: 202, blPriorRate: 10,
  },
  {
    // --gamma 4 (discretised-Γ rate mixture; α drawn in a sampleInitial phase + resampled by alphaSlide).
    name: 'DNA-4 jc69 --gamma 4 n=60 seed=131', model: 'jc69',
    newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
    rows: [['A', 'ACGTACGTAC'], ['B', 'ACG-ACG-AC'], ['C', 'ACGTA-GTAC'], ['D', 'AC-TACGTAC']],
    n: 60, seed: 131, gammaK: 4,
  },
  {
    name: 'protein-4 LG --gamma 4 n=40 seed=717', model: 'lg',
    newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
    rows: [['A', 'ACDEFGHIK'], ['B', 'AC-EFAGIK'], ['C', 'ADDE-FHIK'], ['D', 'ACE-FGHIK']],
    n: 40, seed: 717, gammaK: 4,
  },
  {
    // --invariable (the +I invariant-sites class; p_inv drawn from Beta(1,1) in sampleInitial).
    name: 'DNA-4 jc69 --invariable n=60 seed=246', model: 'jc69',
    newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
    rows: [['A', 'ACGTACGTAC'], ['B', 'ACG-ACG-AC'], ['C', 'ACGTA-GTAC'], ['D', 'AC-TACGTAC']],
    n: 60, seed: 246, invariable: true,
  },
  {
    // --gamma 4 --invariable (+Γ+I; α then p_inv drawn in CLI registration order).
    name: 'protein-4 LG --gamma 4 --invariable n=40 seed=802', model: 'lg',
    newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
    rows: [['A', 'ACDEFGHIK'], ['B', 'AC-EFAGIK'], ['C', 'ADDE-FHIK'], ['D', 'ACE-FGHIK']],
    n: 40, seed: 802, gammaK: 4, invariable: true,
  },
];

describe('N3/N9: native evolmoves binary == via-wasm run_mcmc_minimal pipeline (byte-for-byte Stockholm)', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ready = !!(mod?.engine_run_mcmc_minimal && mod.engine_run_mcmc_minimal_gamma && mod.engine_run_mcmc_minimal_mix
    && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm && mod.engine_builtin_protein_matrix) && existsSync(BIN);
  (ready ? describe : describe.skip)(`native binary + wasm present (${existsSync(BIN) ? 'bin ok' : 'NO BIN'})`, () => {
    for (const cse of CASES) {
      test(cse.name, () => {
        const { alphabet, q, pi } = resolveModel(mod!, cse.model);
        // Native: write a .sto, spawn the binary (with -m), read the output.
        const dir = mkdtempSync(join(tmpdir(), 'evm-n3-'));
        const stoIn = join(dir, 'in.sto');
        const stoOut = join(dir, 'out.sto');
        const body = cse.rows.map(([nm, sq]) => `${nm} ${sq}`).join('\n');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${cse.newick}\n${body}\n//\n`);
        const w = cse.weights ?? WDEFAULT;
        const wArgs = cse.weights ? cse.weights.flatMap((v, i) => [WFLAGS[i], String(v)]) : [];
        if (cse.sampleIndel) wArgs.push('--sample-indel');
        if (cse.blPriorRate) wArgs.push('--bl-prior-rate', String(cse.blPriorRate));
        if (cse.gammaK) wArgs.push('--gamma', String(cse.gammaK));
        if (cse.invariable) wArgs.push('--invariable');
        execFileSync(BIN, ['mcmc', '--input', stoIn, '-o', stoOut, '-m', cse.model,
          '--iterations', String(cse.n), '--seed', String(cse.seed), ...wArgs]);
        const outNative = readFileSync(stoOut, 'utf8');

        // Reference: the SAME run_mcmc_minimal{,_gamma} through wasm + the Rust writer (same weights + cfg).
        // --sample-indel ⇒ prior rate h = 1/λ (λ=0.05, main.rs LAMBDA), per-axis weights 1; else h=0 (off).
        // --gamma K ⇒ the gamma entry (K, wGammaAlpha 1, σ 0.3, Exp α-prior rate 1 — main.rs's hardcoded
        // TS defaults); the α is drawn in a sampleInitial phase, so this validates the main.rs --gamma wiring.
        const indelH = cse.sampleIndel ? 1 / 0.05 : 0;
        const histJson = mod!.engine_parse_tree_and_msa!(cse.newick, JSON.stringify(cse.rows), JSON.stringify(alphabet), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        // +I (and +Γ+I) ⇒ the general mix entry (main.rs routes has_gamma||invariable → run_mcmc_minimal_mix);
        // +Γ-only ⇒ the gamma entry (== mix has_gamma-only corner, the committed reference); else base.
        const outJson = cse.invariable
          ? mod!.engine_run_mcmc_minimal_mix!(
              histJson, q, pi, 0.05, 0.06, 0.4, cse.seed, cse.n, w[0], w[1], w[2], w[3], w[4], w[5], w[6],
              indelH, 1, 1, 1, cse.blPriorRate ?? 0,
              (cse.gammaK ?? 0) >= 2, cse.gammaK ?? 4, 1, 0.3, 1,
              true, 1, 0.5, 1, 1)
          : cse.gammaK
            ? mod!.engine_run_mcmc_minimal_gamma!(
                histJson, q, pi, 0.05, 0.06, 0.4, cse.seed, cse.n, w[0], w[1], w[2], w[3], w[4], w[5], w[6],
                indelH, 1, 1, 1, cse.blPriorRate ?? 0, cse.gammaK, 1, 0.3, 1)
            : mod!.engine_run_mcmc_minimal!(
                histJson, q, pi, 0.05, 0.06, 0.4, cse.seed, cse.n, w[0], w[1], w[2], w[3], w[4], w[5], w[6],
                indelH, 1, 1, 1, cse.blPriorRate ?? 0);
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const outRef = mod!.engine_history_to_stockholm!(
          JSON.stringify(historyData), JSON.stringify(alphabet), JSON.stringify(denseNames(cse.newick, cse.rows, alphabet)), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);

        expect(outNative).toBe(outRef);   // byte-for-byte
        expect(outNative).toContain('# STOCKHOLM 1.0');
        expect(outNative).toContain('//');
      });
    }
  });
});
