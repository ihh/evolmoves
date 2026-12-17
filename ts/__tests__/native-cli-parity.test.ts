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
import { parseTreeAndMSA, parseStockholm, serializeHistoryData, GetPairwiseAlignmentMap, suppressDegree2Nodes } from '../history';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { treeHeight, totalTreeLength, totalAlignmentLength } from '../diagnostics';
import { GetTreeNodes, parseBranch, canonicalRoot } from '../tree';
import { foregroundBranchSet } from '../substmodels/branch-omega';
import { resolveClades } from '../timetree/monophyly';
import { parsePartition, categoryProportions } from '../substmodels/partition-rate';
import { restoreFixedLeafRows } from '../evolbrew/build-run';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { mixtureParamsFromRateMatrix } from '../substmodels/cmixture';
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { gtrParamsFromRateMatrix } from '../substmodels/gtr';
import { denseRateMatrixFromJSON, blockyRateMatrixFromJSON } from '../submat';
import { buildBuiltInMatrix } from '../io/protein-matrices';
import { tokenizeCodonRow } from '../substmodels/codon';
import { nucFreqsFromCodonEqm } from '../substmodels/mutsel';
import { defaultOmegaGrid } from '../substmodels/codon-site-omega';
import { loadMixDomD3f1 } from '../io/mixdom-d3f1';
import { MIXDOM_D3F1_RAW } from '../io/mixdom-d3f1.data';
import { parseSamplingDate } from '../io/decimal-year';
import { betaLadder } from '../posterior/stepping-stone';
import { loadModel } from '../evolbrew/build-run';
import { DenseRateMatrix } from '../submat';
import { execFileSync, spawnSync } from 'node:child_process';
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
  engine_suppress_degree2_nodes?: (historyJson: string) => string;
  engine_run_mcmc_minimal?: (...a: unknown[]) => string;
  engine_run_mcmc_minimal_gamma?: (...a: unknown[]) => string;
  engine_run_mcmc_minimal_mix?: (...a: unknown[]) => string;
  engine_run_mcmc_native?: (historyJson: string, q: Float64Array, pi: Float64Array, configJson: string) => string;
  /** Needed by the F4.4 stepping-stone cell: the statistic is `log p_sub`, re-peeled per sampled history. */
  engine_log_sub?: (historyJson: string, q: Float64Array, pi: Float64Array, obsOff: Uint32Array, obsFlat: Uint32Array) => number;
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

const CASES: Array<{ name: string; model: string; newick: string; rows: [string, string][]; n: number; seed: number; weights?: number[]; sampleIndel?: boolean; blPriorRate?: number; gammaK?: number; invariable?: boolean; gtr?: boolean; gtrExchW?: number; raser?: boolean; raserSampleAlpha?: boolean }> = [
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
  {
    // --gtr (GTR block-Gibbs, freq move; exch frozen): seed = gtrParamsFromRateMatrix(LG Q) via the Rust
    // port in main.rs, which must match the authoritative TS gtrParamsFromRateMatrix byte-for-byte.
    name: 'protein-4 LG --gtr n=50 seed=909', model: 'lg',
    newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
    rows: [['A', 'ACDEFGHIK'], ['B', 'AC-EFAGIK'], ['C', 'ADDE-FHIK'], ['D', 'ACE-FGHIK']],
    n: 50, seed: 909, gtr: true,
  },
  {
    // --gtr --weight-gtr-exch 1 (both freq + exch block-Gibbs moves active).
    name: 'protein-4 LG --gtr --weight-gtr-exch 1 n=40 seed=1010', model: 'lg',
    newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
    rows: [['A', 'ACDEFGHIK'], ['B', 'AC-EFAGIK'], ['C', 'ADDE-FHIK'], ['D', 'ACE-FGHIK']],
    n: 40, seed: 1010, gtr: true, gtrExchW: 1,
  },
  {
    // --sample-raser (RASER covarion ν on protein): base_q from the -m model, ν=1 fixed init + log-RW slide.
    // treeScale+branchSlide only (weights) to match the §N7-RASER engine gate.
    name: 'protein-4 LG --sample-raser n=50 seed=313', model: 'lg',
    newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
    rows: [['A', 'ACDEFGHIK'], ['B', 'AC-EFAGIK'], ['C', 'ADDE-FHIK'], ['D', 'ACE-FGHIK']],
    n: 50, seed: 313, raser: true, weights: [1, 1, 0, 0, 0, 0, 0],
  },
  {
    // --sample-raser --sample-raser-alpha (ν + Γ-shape α both sampled).
    name: 'protein-4 LG --sample-raser --sample-raser-alpha n=40 seed=414', model: 'lg',
    newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
    rows: [['A', 'ACDEFGHIK'], ['B', 'AC-EFAGIK'], ['C', 'ADDE-FHIK'], ['D', 'ACE-FGHIK']],
    n: 40, seed: 414, raser: true, raserSampleAlpha: true, weights: [1, 1, 0, 0, 0, 0, 0],
  },
];

describe('N3/N9: native evolmoves binary == via-wasm run_mcmc_minimal pipeline (byte-for-byte Stockholm)', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ready = !!(mod?.engine_run_mcmc_minimal && mod.engine_run_mcmc_minimal_gamma && mod.engine_run_mcmc_minimal_mix
    && mod.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm && mod.engine_builtin_protein_matrix) && existsSync(BIN);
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
        // The native binary applies the DEFAULT cross-class weighting (C_topology=3), but the wasm
        // reference shims (run_mcmc_minimal*) take RAW effective weights.  Neutralize C to 1 on the
        // native side so this gate stays a pure native-binary == engine consistency check (the C=3
        // DEFAULT is covered end-to-end by native-cli-suppress-degree2 vs the TS CLI).
        const wArgs = ['--class-weight-topology', '1', ...(cse.weights ? cse.weights.flatMap((v, i) => [WFLAGS[i], String(v)]) : [])];
        if (cse.sampleIndel) wArgs.push('--sample-indel');
        if (cse.blPriorRate) wArgs.push('--bl-prior-rate', String(cse.blPriorRate));
        if (cse.gammaK) wArgs.push('--gamma', String(cse.gammaK));
        if (cse.invariable) wArgs.push('--invariable');
        if (cse.gtr) { wArgs.push('--gtr'); if (cse.gtrExchW) wArgs.push('--weight-gtr-exch', String(cse.gtrExchW)); }
        if (cse.raser) { wArgs.push('--sample-raser'); if (cse.raserSampleAlpha) wArgs.push('--sample-raser-alpha'); }
        execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', cse.model,
          '--iterations', String(cse.n), '--seed', String(cse.seed), ...wArgs]);
        const outNative = readFileSync(stoOut, 'utf8');

        // Reference: the SAME run_mcmc_minimal{,_gamma} through wasm + the Rust writer (same weights + cfg).
        // --sample-indel ⇒ prior rate h = 1/λ (λ=0.05, main.rs LAMBDA), per-axis weights 1; else h=0 (off).
        // --gamma K ⇒ the gamma entry (K, wGammaAlpha 1, σ 0.3, Exp α-prior rate 1 — main.rs's hardcoded
        // TS defaults); the α is drawn in a sampleInitial phase, so this validates the main.rs --gamma wiring.
        const indelH = cse.sampleIndel ? 1 / 0.05 : 0;
        let histJson = mod!.engine_parse_tree_and_msa!(cse.newick, JSON.stringify(cse.rows), JSON.stringify(alphabet), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        // Mirror the native binary's Mode-1 CLI ingest: parse → suppressDegree2Nodes → run.  All N3 fixtures
        // are rooted-binary (degree-2 root), so this is non-trivial; without it the reference would keep the
        // degree-2 root while the binary suppresses it, and the chains would diverge.
        histJson = mod!.engine_suppress_degree2_nodes!(histJson);
        expect(histJson.startsWith('{"err"')).toBe(false);
        // --gtr ⇒ the config-struct entry engine_run_mcmc_native; the reference GTR seed is the AUTHORITATIVE
        // TS gtrParamsFromRateMatrix(model Q) (the binary computes its own Rust seed, so a byte-match proves
        // the Rust gtr_params_from_rate_matrix == TS byte-for-byte).  Else +I/+Γ+I ⇒ mix; +Γ-only ⇒ gamma; else base.
        let outJson: string;
        if (cse.raser) {
          const { q: rq, pi: rpi } = resolveModel(mod!, cse.model);
          const cfg = {
            lambda: 0.05, mu: 0.06, r: 0.4, seed: cse.seed, n: cse.n,
            w_tree_scale: w[0], w_branch_slide: w[1], w_align_branch: w[2], w_align_node: w[3],
            w_align_subtree: w[4], w_prune_graft: w[5], w_reattach_mtm: w[6],
            indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
            has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
            has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
            gtr: null, gy94: null,
            raser: {
              base_q: Array.from(rq), base_pi: Array.from(rpi), m: 4,
              nu: 1.0, alpha: 1.0, sample_alpha: cse.raserSampleAlpha ?? false, sigma: 0.3,
              w_nu: 1.0, w_alpha: cse.raserSampleAlpha ? 1.0 : 0.0,
              nu_shape: 1.0, nu_rate: 1.0, alpha_shape: 2.0, alpha_rate: 1.0,
            },
          };
          outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        } else if (cse.gtr) {
          const rm = denseRateMatrixFromJSON(buildBuiltInMatrix(cse.model as 'lg'));
          const { exchangeabilities, frequencies } = gtrParamsFromRateMatrix(rm);
          const cfg = {
            lambda: 0.05, mu: 0.06, r: 0.4, seed: cse.seed, n: cse.n,
            w_tree_scale: w[0], w_branch_slide: w[1], w_align_branch: w[2], w_align_node: w[3],
            w_align_subtree: w[4], w_prune_graft: w[5], w_reattach_mtm: w[6],
            reattach_attach_beta: 0.1, // the native mcmc --reattach-attach likelihood default (reattachMtm active)
            indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
            has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
            has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
            gtr: { exch: exchangeabilities, freq: frequencies, normalize: true, w_freq: 1, freq_k: 4, freq_s: 80, a_pi: 1, w_exch: cse.gtrExchW ?? 0, exch_k: 8, a_rho: 1, b_rho: 1 },
          };
          outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        } else if (cse.invariable) {
          outJson = mod!.engine_run_mcmc_minimal_mix!(
            histJson, q, pi, 0.05, 0.06, 0.4, cse.seed, cse.n, w[0], w[1], w[2], w[3], w[4], w[5], w[6],
            indelH, 1, 1, 1, cse.blPriorRate ?? 0,
            (cse.gammaK ?? 0) >= 2, cse.gammaK ?? 4, 1, 0.3, 1,
            true, 1, 0.5, 1, 1);
        } else if (cse.gammaK) {
          outJson = mod!.engine_run_mcmc_minimal_gamma!(
            histJson, q, pi, 0.05, 0.06, 0.4, cse.seed, cse.n, w[0], w[1], w[2], w[3], w[4], w[5], w[6],
            indelH, 1, 1, 1, cse.blPriorRate ?? 0, cse.gammaK, 1, 0.3, 1);
        } else {
          outJson = mod!.engine_run_mcmc_minimal!(
            histJson, q, pi, 0.05, 0.06, 0.4, cse.seed, cse.n, w[0], w[1], w[2], w[3], w[4], w[5], w[6],
            indelH, 1, 1, 1, cse.blPriorRate ?? 0);
        }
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

// N-stripmeta: the native binary strips BEAST/FigTree `[&…]` bracket comments from the `#=GF NH` tree
// (parse_stockholm_min → strip_newick_metadata, mirroring TS parseStockholm's stripNewickMetadata at
// ts/history.ts:535) BEFORE parse_newick folds them into leaf names.  A silent-wrong-answer fix: without
// stripping, a `#=GF NH` tree carrying `[&kind=…]` leaf comments parses `A[&kind=x]` as the leaf name ⇒
// name mismatch vs the alignment rows ⇒ wrong (or failed) run.  The gate: the native binary on a BRACKETED
// tree produces output BYTE-FOR-BYTE identical to the SAME tree with the brackets removed (stripping makes
// them the same clean tree ⇒ identical chain), and the bracket-free run is unchanged (no-op on clean input).
describe('N-stripmeta: native binary strips [&…] newick metadata (bracketed tree == bracket-free)', () => {
  const ready = existsSync(BIN);
  (ready ? describe : describe.skip)(`native binary present (${ready ? 'bin ok' : 'NO BIN'})`, () => {
    const clean = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
    const bracketed = '((A[&kind=Asia]:0.35,B[&kind=Europe]:0.4)P:0.25,(C:0.5,D[&rate=1.2]:0.6)Q[&prob=0.9]:0.2)R;';
    const rows: [string, string][] = [['A', 'ACGT'], ['B', 'ACGA'], ['C', 'AGGT'], ['D', 'ACGT']];
    const body = rows.map(([n, s]) => `${n} ${s}`).join('\n');
    const run = (nwk: string, tag: string): string => {
      const dir = mkdtempSync(join(tmpdir(), `evm-strip-${tag}-`));
      const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${nwk}\n${body}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', 'jc69', '--iterations', '40', '--seed', '12321']);
      return readFileSync(stoOut, 'utf8');
    };
    test('bracketed-tree Stockholm runs byte-for-byte identically to the bracket-free tree', () => {
      const outClean = run(clean, 'clean');
      const outBracketed = run(bracketed, 'bracketed');
      expect(outBracketed).toBe(outClean);           // strip ⇒ same clean tree ⇒ identical chain + output
      expect(outClean).toContain('# STOCKHOLM 1.0');  // sanity: a real run happened
    });
  });
});

// N-trace (I1-WIRE): the native binary's `--trace` TSV emission == the engine's thinned recording.  Two
// assertions: (1) native `--trace` output == a reference TSV built from engine_run_mcmc_native (the SAME
// run_mcmc_native path, via wasm) with record_trace, BYTE-FOR-BYTE — validates the native TSV emission +
// the float formatting (Rust `{}` == JS `String(num)`); (2) a direct TS cross-check that the engine's
// per-sample treeHeight/totalTreeLength/alignmentLength == the TS diagnostics fns on the native FINAL
// history (parsed from -o), tying the Rust stat ports to ts/diagnostics.  Covers thin + burn-in.
describe('N-trace (I1-WIRE): native --trace TSV == engine thinned recording', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ready = !!(mod && mod.engine_run_mcmc_native && mod.engine_parse_tree_and_msa) && existsSync(BIN);
  (ready ? describe : describe.skip)(`native + wasm present (${existsSync(BIN) ? 'bin ok' : 'NO BIN'})`, () => {
    const NTR = [
      { name: 'DNA-4 jc69 (thin=10,burn=0)', newick: '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;',
        rows: [['A', 'ACGTACGT'], ['B', 'ACGTACGA'], ['C', 'AGGTACGT'], ['D', 'ACGTTCGT']] as [string, string][], n: 60, seed: 4242, thin: 10, burn: 0 },
      { name: 'DNA-4 jc69 (thin=5,burn=20)', newick: '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;',
        rows: [['A', 'ACGTACGT'], ['B', 'ACGTACGA'], ['C', 'AGGTACGT'], ['D', 'ACGTTCGT']] as [string, string][], n: 60, seed: 99, thin: 5, burn: 20 },
    ];
    for (const c of NTR) {
      test(c.name, () => {
        const { q, pi } = resolveModel(mod!, 'jc69');
        const dir = mkdtempSync(join(tmpdir(), 'evm-ntr-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto'), tracePath = join(dir, 'trace.tsv');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${c.newick}\n${c.rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        // Explicit move weights so the native defaults (scale=2/slide=3/…) match the reference cfg (all 1);
        // the flag→cfg mapping is scale→tree_scale, slide→branch_slide, branch→align_branch, node→align_node,
        // align→align_subtree, spr→prune_graft, spra-pendant-mtm→reattach_mtm.
        execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', 'jc69', '--iterations', String(c.n), '--seed', String(c.seed),
          '--trace', tracePath, '--thinning', String(c.thin), '--burn-in', String(c.burn),
          '--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '1', '--weight-node', '1', '--weight-align', '1', '--weight-spr', '1', '--weight-spra-pendant-mtm', '1', '--class-weight-topology', '1']);
        const nativeTrace = readFileSync(tracePath, 'utf8');

        // Reference: the SAME run via engine_run_mcmc_native (wasm) with record_trace ⇒ the thinned stat arrays.
        const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(c.newick, JSON.stringify(c.rows), JSON.stringify(DNA), '-'));
        expect(histJson.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: c.seed, n: c.n,
          w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 1, w_align_node: 1, w_align_subtree: 1, w_prune_graft: 1, w_reattach_mtm: 1,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: '', record_trace: true, thinning: c.thin, burn_in: c.burn,
        };
        const out = JSON.parse(mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg))) as {
          thinned_iters: number[]; log_likelihood_thinned: number[]; thinned_tree_height: number[];
          thinned_total_tree_length: number[]; thinned_alignment_length: number[];
        };
        let ref = 'iteration\tlog_likelihood\ttree_height\ttotal_tree_length\talignment_length\ttree_distance\talignment_distance\twall_clock_ms\n';
        for (let i = 0; i < out.thinned_iters.length; i++) {
          ref += [out.thinned_iters[i] + 1, out.log_likelihood_thinned[i], out.thinned_tree_height[i], out.thinned_total_tree_length[i], out.thinned_alignment_length[i], 0, 0, 0].join('\t') + '\n';
        }
        expect(nativeTrace).toBe(ref);               // two-hop: native TSV == engine thinned recording, byte-for-byte (validates the Rust `{}` float formatting == JS String)
        expect(out.thinned_iters.length).toBeGreaterThan(0);

        // Direct TS cross-check: the native FINAL history (out.sto) under ts/diagnostics == the LAST trace row
        // (n is a multiple of thin ⇒ the last thinned sample IS the final history).
        const h = parseStockholm(readFileSync(stoOut, 'utf8'), DNA).history;
        const last = out.thinned_iters.length - 1;
        expect(String(treeHeight(h))).toBe(String(out.thinned_tree_height[last]));     // float max (order-independent) ⇒ exact
        expect(totalAlignmentLength(h)).toBe(out.thinned_alignment_length[last]);       // integer column count
        expect(totalTreeLength(h)).toBeCloseTo(out.thinned_total_tree_length[last], 9); // sum: TS Map-order vs Rust canonical ⇒ ~ULP
      });
    }
  });
});

// N9-codon (GY94-b): the native binary `-m <codon.json> --sample-gy-omega` END-TO-END == the via-wasm
// engine_run_mcmc_native pipeline (byte-for-byte Stockholm).  Exercises the codon model-JSON loader, the
// 3-char codon tokenizer in parse_tree_and_msa, the Gy94ModelWire build, and the --sample-gy-omega wiring.
// treeScale+branchSlide only (no align/topology) — matches the §N7-GY94 engine gate + avoids the known
// codon-realign-kernel path.  The binary computes its OWN codon freqs (from the model file) + tokenizes
// the codon .sto via its OWN parse; the reference feeds the SAME model freqs + engine_parse_tree_and_msa,
// so a byte match proves the binary's loader + tokenizer + GY94 wiring reproduce the pipeline.
describe('N9-codon: native -m ecm-rest.json --sample-gy-omega == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ecmPath = join(__dirname, '__data__', 'ecm-rest.json');
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm)
    && existsSync(BIN) && existsSync(ecmPath);
  (ready ? describe : describe.skip)('native binary + wasm + ecm-rest.json present', () => {
    const ecm = JSON.parse(readFileSync(ecmPath, 'utf8')) as { alphabet: string[]; rootprob: Record<string, number> };
    const alphabet = ecm.alphabet;
    const freqs = alphabet.map((c) => ecm.rootprob[c]);
    const newick = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
    const codonRows: [string, string][] = [
      ['A', 'TTTGGGAAACCCGAT'], ['B', 'TTCGGAAAGCCCGAC'], ['C', 'TTAGGGAATCCGGAT'], ['D', 'CTTGGGAAACCAGAA'],
    ];
    const SEED = 77, N = 40;
    test('codon-4 GY94 ω chain (treeScale+branchSlide+ωSlide)', () => {
      const dir = mkdtempSync(join(tmpdir(), 'evm-codon-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${codonRows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', ecmPath, '--iterations', String(N), '--seed', String(SEED),
        '--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '0', '--weight-node', '0',
        '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0', '--sample-gy-omega']);
      const outNative = readFileSync(stoOut, 'utf8');

      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(codonRows), JSON.stringify(alphabet), '-'));
      expect(histJson.startsWith('{"err"')).toBe(false);
      const cfg = {
        lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
        w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
        indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
        has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
        has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
        gtr: null,
        gy94: { omega: 0.4, kappa: 2, codon_freqs: freqs, normalize: true, w_omega: 1, w_kappa: 1, sample_kappa: false, sigma: 0.3, omega_shape: 1, omega_rate: 1, kappa_shape: 2, kappa_rate: 1 },
      };
      const dummyQ = new Float64Array(alphabet.length * alphabet.length);
      const pi = Float64Array.from(freqs);
      const outJson = mod!.engine_run_mcmc_native!(histJson, dummyQ, pi, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const out = JSON.parse(outJson) as Out;
      const fh = out.final_history;
      const historyData = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      // Dense id→name array from a codon-tokenized parse of the input tree.
      const hTs = parseTreeAndMSA(newick, new Map(codonRows), alphabet, '-', undefined, (r) => tokenizeCodonRow(r)).history;
      const maxId = Math.max(...GetTreeNodes(hTs.tree));
      const names = new Array<string>(maxId + 1).fill('');
      for (const [id, name] of hTs.nodeName.nodeToName) if (id <= maxId) names[id] = name;
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(alphabet), JSON.stringify(names), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);

      expect(outNative).toBe(outRef);   // byte-for-byte
      expect(outNative).toContain('# STOCKHOLM 1.0');
      expect(outNative).toContain('//');
    });
  });
});

// N9-codon-mutsel (MutSel): the native binary `-m <codon.json> --sample-mutsel` END-TO-END == the via-wasm
// engine_run_mcmc_native pipeline (byte-for-byte Stockholm).  Exercises the codon model-JSON loader, the
// 3-char codon tokenizer, the MutSelModelWire build (per-AA fitness fixed-init all-0 + HKY κ), AND the
// native-side nuc_freqs_from_codon_eqm default (no --mutsel-nuc-freqs) — the reference feeds the SAME φ via
// the byte-identical TS nucFreqsFromCodonEqm, so a byte match proves the binary's φ derivation + fitness
// wiring reproduce the pipeline.  treeScale+branchSlide+fitnessSlide only (no κ sample ⇒ default w_kappa=0).
describe('N9-codon-mutsel: native -m ecm-rest.json --sample-mutsel == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ecmPath = join(__dirname, '__data__', 'ecm-rest.json');
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm)
    && existsSync(BIN) && existsSync(ecmPath);
  (ready ? describe : describe.skip)('native binary + wasm + ecm-rest.json present', () => {
    const ecm = JSON.parse(readFileSync(ecmPath, 'utf8')) as { alphabet: string[]; rootprob: Record<string, number> };
    const alphabet = ecm.alphabet;
    const freqs = alphabet.map((c) => ecm.rootprob[c]);
    const newick = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
    const codonRows: [string, string][] = [
      ['A', 'TTTGGGAAACCCGAT'], ['B', 'TTCGGAAAGCCCGAC'], ['C', 'TTAGGGAATCCGGAT'], ['D', 'CTTGGGAAACCAGAA'],
    ];
    const SEED = 89, N = 40;
    test('codon-4 MutSel per-AA fitness chain (treeScale+branchSlide+fitnessSlide)', () => {
      const dir = mkdtempSync(join(tmpdir(), 'evm-mutsel-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${codonRows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', ecmPath, '--iterations', String(N), '--seed', String(SEED),
        '--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '0', '--weight-node', '0',
        '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0', '--sample-mutsel']);
      const outNative = readFileSync(stoOut, 'utf8');

      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(codonRows), JSON.stringify(alphabet), '-'));
      expect(histJson.startsWith('{"err"')).toBe(false);
      const phi = nucFreqsFromCodonEqm(freqs);   // byte-identical to the binary's nuc_freqs_from_codon_eqm(pi)
      const cfg = {
        lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
        w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
        indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
        has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
        has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
        gtr: null, gy94: null, raser: null,
        mutsel: {
          fitness: new Array(20).fill(0), free_indices: Array.from({ length: 20 }, (_, k) => k).filter((k) => k !== 0),
          kappa: 2, nuc_freqs: phi, codon_mode: false, sample_kappa: false, normalize: true,
          sigma_fitness: 0.5, sigma_kappa: 0.3, w_fitness: 1, w_kappa: 0,
          fitness_prior_sd: 2, kappa_shape: 2, kappa_rate: 1,
        },
      };
      const dummyQ = new Float64Array(alphabet.length * alphabet.length);
      const pi = Float64Array.from(freqs);
      const outJson = mod!.engine_run_mcmc_native!(histJson, dummyQ, pi, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const out = JSON.parse(outJson) as Out;
      const fh = out.final_history;
      const historyData = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      const hTs = parseTreeAndMSA(newick, new Map(codonRows), alphabet, '-', undefined, (r) => tokenizeCodonRow(r)).history;
      const maxId = Math.max(...GetTreeNodes(hTs.tree));
      const names = new Array<string>(maxId + 1).fill('');
      for (const [id, name] of hTs.nodeName.nodeToName) if (id <= maxId) names[id] = name;
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(alphabet), JSON.stringify(names), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);

      expect(outNative).toBe(outRef);   // byte-for-byte
      expect(outNative).toContain('# STOCKHOLM 1.0');
      expect(outNative).toContain('//');
    });
  });
});

// N9-codon-site-omega (FUBAR): the native binary `-m <codon.json> --sample-site-omega` END-TO-END == the
// via-wasm engine_run_mcmc_native pipeline (byte-for-byte Stockholm).  Exercises the codon model-JSON
// loader, the 3-char tokenizer, the SiteOmegaWire build (default_omega_grid(4), κ=2, codon_freqs from the
// model, z-map empty, uniform weights, leaf_names from the parsed node→name map — the coord-key
// name-primary canonicalization), and the two Gibbs ops (reassign + weight).  treeScale+branchSlide only.
describe('N9-codon-site-omega: native -m ecm-rest.json --sample-site-omega == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ecmPath = join(__dirname, '__data__', 'ecm-rest.json');
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm)
    && existsSync(BIN) && existsSync(ecmPath);
  (ready ? describe : describe.skip)('native binary + wasm + ecm-rest.json present', () => {
    const ecm = JSON.parse(readFileSync(ecmPath, 'utf8')) as { alphabet: string[]; rootprob: Record<string, number> };
    const alphabet = ecm.alphabet;
    const freqs = alphabet.map((c) => ecm.rootprob[c]);
    const newick = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
    const codonRows: [string, string][] = [
      ['A', 'TTTGGGAAACCCGAT'], ['B', 'TTCGGAAAGCCCGAC'], ['C', 'TTAGGGAATCCGGAT'], ['D', 'CTTGGGAAACCAGAA'],
    ];
    const SEED = 313, N = 40;
    test('codon-4 FUBAR site-ω chain (treeScale+branchSlide+reassign+weight)', () => {
      const dir = mkdtempSync(join(tmpdir(), 'evm-siteomega-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${codonRows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', ecmPath, '--iterations', String(N), '--seed', String(SEED),
        '--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '0', '--weight-node', '0',
        '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0', '--sample-site-omega']);
      const outNative = readFileSync(stoOut, 'utf8');

      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(codonRows), JSON.stringify(alphabet), '-'));
      expect(histJson.startsWith('{"err"')).toBe(false);
      // Reference leaf_names from the TS codon parse (same newick ⇒ same node ids ⇒ same name-primary keys).
      const hTs = parseTreeAndMSA(newick, new Map(codonRows), alphabet, '-', undefined, (r) => tokenizeCodonRow(r)).history;
      const cfg = {
        lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
        w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
        indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
        has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
        has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
        gtr: null, gy94: null, raser: null, mutsel: null,
        site_omega: {
          grid_omegas: defaultOmegaGrid(4), kappa: 2, codon_freqs: freqs, normalize: true,
          z_map: [], weights: new Array(4).fill(0.25), delta: 1,
          leaf_names: [...hTs.nodeName.nodeToName.entries()],
          w_reassign: 1, w_weight: 1, subsample: 1,
        },
      };
      const dummyQ = new Float64Array(alphabet.length * alphabet.length);
      const pi = Float64Array.from(freqs);
      const outJson = mod!.engine_run_mcmc_native!(histJson, dummyQ, pi, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const out = JSON.parse(outJson) as Out;
      const fh = out.final_history;
      const historyData = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      const maxId = Math.max(...GetTreeNodes(hTs.tree));
      const names = new Array<string>(maxId + 1).fill('');
      for (const [id, name] of hTs.nodeName.nodeToName) if (id <= maxId) names[id] = name;
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(alphabet), JSON.stringify(names), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);

      expect(outNative).toBe(outRef);   // byte-for-byte
      expect(outNative).toContain('# STOCKHOLM 1.0');
      expect(outNative).toContain('//');
    });
  });
});

// N9-codon-mutsel-sites (MutSel-CAT): the native binary `-m <codon.json> --sample-mutsel-sites 2`
// END-TO-END == the via-wasm engine_run_mcmc_native pipeline (byte-for-byte Stockholm).  Exercises the
// codon loader, 3-char tokenizer, the MutSelSitesWire build (K=2 zero-init 20-aa profiles, free_indices
// 1..19, nuc_freqs from the ported nuc_freqs_from_codon_eqm default, leaf_names from the parsed node→name
// map), and the three ops (reassign + weight + fitness slide).  treeScale+branchSlide only.
describe('N9-codon-mutsel-sites: native -m ecm-rest.json --sample-mutsel-sites 2 == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ecmPath = join(__dirname, '__data__', 'ecm-rest.json');
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm)
    && existsSync(BIN) && existsSync(ecmPath);
  (ready ? describe : describe.skip)('native binary + wasm + ecm-rest.json present', () => {
    const ecm = JSON.parse(readFileSync(ecmPath, 'utf8')) as { alphabet: string[]; rootprob: Record<string, number> };
    const alphabet = ecm.alphabet;
    const freqs = alphabet.map((c) => ecm.rootprob[c]);
    const newick = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
    const codonRows: [string, string][] = [
      ['A', 'TTTGGGAAACCCGAT'], ['B', 'TTCGGAAAGCCCGAC'], ['C', 'TTAGGGAATCCGGAT'], ['D', 'CTTGGGAAACCAGAA'],
    ];
    const SEED = 833, N = 40;
    test('codon-4 MutSel-CAT chain (treeScale+branchSlide+reassign+weight+fitness)', () => {
      const dir = mkdtempSync(join(tmpdir(), 'evm-mss-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${codonRows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', ecmPath, '--iterations', String(N), '--seed', String(SEED),
        '--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '0', '--weight-node', '0',
        '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0', '--sample-mutsel-sites', '2']);
      const outNative = readFileSync(stoOut, 'utf8');

      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(codonRows), JSON.stringify(alphabet), '-'));
      expect(histJson.startsWith('{"err"')).toBe(false);
      const hTs = parseTreeAndMSA(newick, new Map(codonRows), alphabet, '-', undefined, (r) => tokenizeCodonRow(r)).history;
      const nuc = nucFreqsFromCodonEqm(freqs);   // byte-identical to the binary's nuc_freqs_from_codon_eqm(pi)
      const zeros20 = new Array(20).fill(0);
      const cfg = {
        lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
        w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
        indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
        has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
        has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
        gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null,
        mutsel_sites: {
          profiles: [zeros20, zeros20.slice()], free_indices: Array.from({ length: 20 }, (_, k) => k).filter((k) => k !== 0),
          kappa: 2, nuc_freqs: nuc, normalize: true, z_map: [], weights: [0.5, 0.5], delta: 1, fitness_prior_sd: 2,
          leaf_names: [...hTs.nodeName.nodeToName.entries()],
          sigma_fitness: 0.5, w_reassign: 1, w_weight: 1, w_fitness: 1,
        },
      };
      const dummyQ = new Float64Array(alphabet.length * alphabet.length);
      const pi = Float64Array.from(freqs);
      const outJson = mod!.engine_run_mcmc_native!(histJson, dummyQ, pi, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const out = JSON.parse(outJson) as Out;
      const fh = out.final_history;
      const historyData = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      const maxId = Math.max(...GetTreeNodes(hTs.tree));
      const names = new Array<string>(maxId + 1).fill('');
      for (const [id, name] of hTs.nodeName.nodeToName) if (id <= maxId) names[id] = name;
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(alphabet), JSON.stringify(names), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);

      expect(outNative).toBe(outRef);   // byte-for-byte
      expect(outNative).toContain('# STOCKHOLM 1.0');
      expect(outNative).toContain('//');
    });
  });
});

// N9-codon-branch-omega (PAML two-ratio): the native binary `-m <codon.json> --branch-omega A,B`
// END-TO-END == the via-wasm engine_run_mcmc_native pipeline (byte-for-byte Stockholm).  Exercises the
// codon loader, 3-char tokenizer, the native foreground-clade resolver (branch_omega_foreground_set:
// taxa→node ids→mrca→stem edge against canonical_root), the BranchOmegaWire build (C=2 [0.4,1.0], κ=2,
// σ=[0.3,0.3]), and the per-class ω slides.  treeScale+branchSlide only; topology forced off (fixed-topology).
describe('N9-codon-branch-omega: native -m ecm-rest.json --branch-omega A,B == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ecmPath = join(__dirname, '__data__', 'ecm-rest.json');
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm)
    && existsSync(BIN) && existsSync(ecmPath);
  (ready ? describe : describe.skip)('native binary + wasm + ecm-rest.json present', () => {
    const ecm = JSON.parse(readFileSync(ecmPath, 'utf8')) as { alphabet: string[]; rootprob: Record<string, number> };
    const alphabet = ecm.alphabet;
    const freqs = alphabet.map((c) => ecm.rootprob[c]);
    const newick = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
    const codonRows: [string, string][] = [
      ['A', 'TTTGGGAAACCCGAT'], ['B', 'TTCGGAAAGCCCGAC'], ['C', 'TTAGGGAATCCGGAT'], ['D', 'CTTGGGAAACCAGAA'],
    ];
    const SEED = 555, N = 40;
    test('codon-4 branch-ω chain (treeScale+branchSlide+ω-slides, foreground A,B stem)', () => {
      const dir = mkdtempSync(join(tmpdir(), 'evm-bo-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${codonRows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', ecmPath, '--iterations', String(N), '--seed', String(SEED),
        '--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '0', '--weight-node', '0',
        '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0', '--branch-omega', 'A,B']);
      const outNative = readFileSync(stoOut, 'utf8');

      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(codonRows), JSON.stringify(alphabet), '-'));
      expect(histJson.startsWith('{"err"')).toBe(false);
      const hTs = parseTreeAndMSA(newick, new Map(codonRows), alphabet, '-', undefined, (r) => tokenizeCodonRow(r)).history;
      // Reference foreground pairs: the SAME canonical-root foregroundBranchSet the native binary ports.
      const root = canonicalRoot(hTs.tree);
      const leafSet = resolveClades([{ taxa: ['A', 'B'] }], hTs)[0];
      const fgPairs = [...foregroundBranchSet(leafSet, hTs.tree, root, 'stem')].map((bk) => parseBranch(bk) as [number, number]);
      const cfg = {
        lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
        w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
        indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
        has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
        has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
        gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
        branch_omega: {
          grid_omegas: [0.4, 1.0], kappa: 2, codon_freqs: freqs, normalize: true,
          fg_set: fgPairs, omega_shape: 1, omega_rate: 1, sigma: [0.3, 0.3], w_omega: 1,
        },
      };
      const dummyQ = new Float64Array(alphabet.length * alphabet.length);
      const pi = Float64Array.from(freqs);
      const outJson = mod!.engine_run_mcmc_native!(histJson, dummyQ, pi, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const out = JSON.parse(outJson) as Out;
      const fh = out.final_history;
      const historyData = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      const maxId = Math.max(...GetTreeNodes(hTs.tree));
      const names = new Array<string>(maxId + 1).fill('');
      for (const [id, name] of hTs.nodeName.nodeToName) if (id <= maxId) names[id] = name;
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(alphabet), JSON.stringify(names), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);

      expect(outNative).toBe(outRef);   // byte-for-byte (the native fg resolver == TS foregroundBranchSet)
      expect(outNative).toContain('# STOCKHOLM 1.0');
      expect(outNative).toContain('//');
    });
  });
});

// N9-codon-branch-site-omega (Yang-Nielsen model A): the native binary `-m <codon.json>
// --branch-site-omega A,B` END-TO-END == the via-wasm engine_run_mcmc_native pipeline (byte-for-byte
// Stockholm).  Exercises the codon loader, 3-char tokenizer, the SHARED native foreground-clade resolver,
// the BranchSiteOmegaWire build (4-class site×branch, [ω0,ω2]=[0.4,2.0], κ=2, z-map empty), the four moves
// (reassign + weight + ω0 + ω2 slides), and the FIXED alignment+topology forcing (all realign/topology
// movers off — moving=false).  treeScale+branchSlide + the 4 branch-site moves only.
describe('N9-codon-branch-site-omega: native -m ecm-rest.json --branch-site-omega A,B == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ecmPath = join(__dirname, '__data__', 'ecm-rest.json');
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm)
    && existsSync(BIN) && existsSync(ecmPath);
  (ready ? describe : describe.skip)('native binary + wasm + ecm-rest.json present', () => {
    const ecm = JSON.parse(readFileSync(ecmPath, 'utf8')) as { alphabet: string[]; rootprob: Record<string, number> };
    const alphabet = ecm.alphabet;
    const freqs = alphabet.map((c) => ecm.rootprob[c]);
    const newick = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
    const codonRows: [string, string][] = [
      ['A', 'TTTGGGAAACCCGAT'], ['B', 'TTCGGAAAGCCCGAC'], ['C', 'TTAGGGAATCCGGAT'], ['D', 'CTTGGGAAACCAGAA'],
    ];
    const SEED = 717, N = 40;
    test('codon-4 branch-site-ω chain (treeScale+branchSlide+reassign+weight+ω0+ω2, foreground A,B stem)', () => {
      const dir = mkdtempSync(join(tmpdir(), 'evm-bso-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${codonRows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', ecmPath, '--iterations', String(N), '--seed', String(SEED),
        '--weight-scale', '1', '--weight-slide', '1', '--branch-site-omega', 'A,B']);
      const outNative = readFileSync(stoOut, 'utf8');

      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(codonRows), JSON.stringify(alphabet), '-'));
      expect(histJson.startsWith('{"err"')).toBe(false);
      const hTs = parseTreeAndMSA(newick, new Map(codonRows), alphabet, '-', undefined, (r) => tokenizeCodonRow(r)).history;
      const root = canonicalRoot(hTs.tree);
      const leafSet = resolveClades([{ taxa: ['A', 'B'] }], hTs)[0];
      const fgPairs = [...foregroundBranchSet(leafSet, hTs.tree, root, 'stem')].map((bk) => parseBranch(bk) as [number, number]);
      const cfg = {
        lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
        // all realign/topology movers off (the native binary forces them off for branch-site-ω fixed-align+topo).
        w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
        indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
        has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
        has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
        gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null, branch_omega: null,
        branch_site_omega: {
          kappa: 2, codon_freqs: freqs, normalize: true, fg_set: fgPairs, omega0: 0.4, omega2: 2.0,
          z_map: [], weights: [0.25, 0.25, 0.25, 0.25], delta: 1,
          omega0_shape: 1, omega0_rate: 1, omega2_shape: 1, omega2_rate: 1,
          leaf_names: [...hTs.nodeName.nodeToName.entries()],
          sigma0: 0.3, sigma2: 0.3, w_reassign: 1, w_weight: 1, w_omega0: 1, w_omega2: 1, subsample: 1, moving: false,
        },
      };
      const dummyQ = new Float64Array(alphabet.length * alphabet.length);
      const pi = Float64Array.from(freqs);
      const outJson = mod!.engine_run_mcmc_native!(histJson, dummyQ, pi, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const out = JSON.parse(outJson) as Out;
      const fh = out.final_history;
      const historyData = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      const maxId = Math.max(...GetTreeNodes(hTs.tree));
      const names = new Array<string>(maxId + 1).fill('');
      for (const [id, name] of hTs.nodeName.nodeToName) if (id <= maxId) names[id] = name;
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(alphabet), JSON.stringify(names), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);

      expect(outNative).toBe(outRef);   // byte-for-byte
      expect(outNative).toContain('# STOCKHOLM 1.0');
      expect(outNative).toContain('//');
    });
  });
});

// N9-partition (partitioned relative-rate): the native binary `-m jc69 --partition codon` END-TO-END ==
// the via-wasm engine_run_mcmc_native pipeline (byte-for-byte Stockholm).  Exercises the native
// partition_labels resolver (parsePartition over the BUILT MSA, in build_msa column order), the
// per-category relative-rate slide, and the FIXED alignment+topology forcing.  Rate-sensitive ungapped DNA
// fixture (internal `*` rows ⇒ all columns span all nodes).  treeScale+branchSlide+rateSlide only.
describe('N9-partition: native -m jc69 --partition codon == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm) && existsSync(BIN);
  (ready ? describe : describe.skip)('native binary + wasm present', () => {
    const newick = '((A:0.4,B:0.5)P:0.3,(C:0.6,D:0.2)Q:0.35)R;';
    const rows: [string, string][] = [
      ['A', 'ACGTACGTAACGT'], ['B', 'ACATTCGAACAGT'], ['C', 'AGGTACGTCACGA'], ['D', 'ACGTTCGTAACGT'],
      ['P', '*************'], ['Q', '*************'], ['R', '*************'],
    ];
    const SEED = 3301, N = 40;
    test('DNA-4 rate-sensitive, codon partition (treeScale+branchSlide+rateSlide)', () => {
      const dir = mkdtempSync(join(tmpdir(), 'evm-part-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', 'jc69', '--iterations', String(N), '--seed', String(SEED),
        '--weight-scale', '1', '--weight-slide', '1', '--partition', 'codon']);
      const outNative = readFileSync(stoOut, 'utf8');

      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(DNA), '-'));
      expect(histJson.startsWith('{"err"')).toBe(false);
      const hTs = parseTreeAndMSA(newick, new Map(rows), DNA).history;
      const ctx = buildClusterContext(hTs);
      const { labels } = parsePartition('codon', ctx.msa.length);   // same build_msa column count ⇒ same labels
      const K = Math.max(...labels) + 1;
      const p = categoryProportions(labels, K);
      const cfg = {
        lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
        w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
        indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
        has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
        has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
        gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null, branch_omega: null, branch_site_omega: null,
        partition: {
          labels, p, q: [...p], unlinked: false, base_q: Array.from(JC69_Q), base_pi: Array.from(JC69_PI),
          freqs: [], exch: [], delta: 1, a_freq: 1, a_exch: 1, normalize: true,
          rate_kappa: 500, freq_kappa: 300, exch_kappa: 300, w_rate: 1, w_freq: 0, w_exch: 0,  // native defaults
        },
      };
      const outJson = mod!.engine_run_mcmc_native!(histJson, JC69_Q, JC69_PI, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const out = JSON.parse(outJson) as Out;
      const fh = out.final_history;
      const historyData = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      const names = denseNames(newick, rows, DNA);
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(DNA), JSON.stringify(names), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);

      expect(outNative).toBe(outRef);   // byte-for-byte (the native partition_labels == TS parsePartition)
      expect(outNative).toContain('# STOCKHOLM 1.0');
      expect(outNative).toContain('//');
    });
  });
});

// N9-cat (CAT / PhyloBayes DP mixture): the native binary `-m lg --sample-cat` END-TO-END == the via-wasm
// engine_run_mcmc_native pipeline (byte-for-byte Stockholm).  Exercises the CatWire build (one seeded class
// = the LG eqm, Neal Alg-8 reassign + α slice + profile RW, leaf_names coord-key) + the topology-off forcing
// (CAT keeps alignment but topology is opt-in).  align moves passed off explicitly (fixed-alignment slice);
// treeScale+branchSlide + the CAT moves only.  N=120 so the DP opens classes.
describe('N9-cat: native -m lg --sample-cat == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm && mod.engine_builtin_protein_matrix) && existsSync(BIN);
  (ready ? describe : describe.skip)('native binary + wasm present', () => {
    const newick = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
    const rows: [string, string][] = [
      ['A', 'ACDEFGHIKL'], ['B', 'AC-EFAGIKL'], ['C', 'ADDE-FHIKL'], ['D', 'ACE-FGHIKL'],
    ];
    const SEED = 71717, N = 120;
    test('protein-4 LG, CAT-Poisson DP (treeScale+branchSlide+reassign+α+profile)', () => {
      const { pi } = resolveModel(mod!, 'lg');
      const baseEqm = Array.from(pi);
      const dir = mkdtempSync(join(tmpdir(), 'evm-cat-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
        '--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '0', '--weight-node', '0', '--weight-align', '0', '--sample-cat']);
      const outNative = readFileSync(stoOut, 'utf8');

      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-'));
      expect(histJson.startsWith('{"err"')).toBe(false);
      const hTs = parseTreeAndMSA(newick, new Map(rows), PAML_AA).history;
      const cfg = {
        lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
        w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
        indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
        has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
        has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
        gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null, branch_omega: null, branch_site_omega: null, partition: null,
        cat: {
          z_map: [], profiles: [baseEqm], alpha_z: 1, rho: [], base_eqm: baseEqm,
          a_pi: 1, alpha_shape: 1, alpha_rate: 1, a_rho: 1, normalize: true,
          leaf_names: [...hTs.nodeName.nodeToName.entries()],
          aux_classes: 3, subsample: 1, profile_kappa: 500, rho_kappa: 500, slice_width: 1,
          w_reassign: 1, w_alpha: 1, w_profile: 1, w_rho: 0,
        },
      };
      const { q } = resolveModel(mod!, 'lg');
      const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const out = JSON.parse(outJson) as Out;
      const fh = out.final_history;
      const historyData = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      const names = denseNames(newick, rows, PAML_AA);
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);

      expect(outNative).toBe(outRef);   // byte-for-byte (the native CAT wiring == via-wasm)
      expect(outNative).toContain('# STOCKHOLM 1.0');
      expect(outNative).toContain('//');
    });
  });
});

// N9-cmixture (C-mixture / LG+C profile mixture): the native binary `-m lg-c10.json --sample-cmixture`
// END-TO-END == the via-wasm engine_run_mcmc_native pipeline (byte-for-byte Stockholm).  Exercises the NEW
// native load_cmixture_model_file (the mixtureParamsFromRateMatrix port: per-class π^(c) = rootprob, shared
// ρ = class-0's extracted exchangeabilities) + the Holmes-Rubin block-Gibbs wiring + the fixed-align/topo
// forcing.  The reference seeds from denseRateMatrixFromJSON(lg-c10) → mixtureParamsFromRateMatrix, so this
// case really does feed TS's seed to one side and the native loader's to the other.
//
// ⛔ BUT A BYTE MATCH HERE DOES **NOT** PROVE THE LOADER REPRODUCES IT — an earlier revision of this comment
// claimed it did, and this case passed for months while `load_cmixture_model_file` pushed the RAW file
// `weight` where TS pushes `blocky.getClassWeight(c)` (8 of lg-c10's 10 classes off by 1-3 ULP; a DEFAULT
// `--sample-cmixture` run diverged native-vs-TS at iteration 12).  The reason is the ASSERTION, not the
// wiring: it compares the output Stockholm only, and a 1-ULP weight perturbs `ln w` by ~1e-16 — ~0.01 ULP of
// a logL of ~76 — so it flips an accept only on a rounding boundary and almost never changes `-o`.  The
// surface that sees it is `--trace --thinning 1`:
// `ts/__tests__/native-cli-cmixture-class-weight-seed.test.ts` +
// `doc/findings/rust-port-cmixture-class-weight-seed-1ulp-2026-10-30.md`.
// Lowercase 20-aa alignment matching the model's alphabet.
describe('N9-cmixture: native -m lg-c10.json --sample-cmixture == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const lgc10Path = join(__dirname, '__data__', 'lg-c10.json');
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm)
    && existsSync(BIN) && existsSync(lgc10Path);
  (ready ? describe : describe.skip)('native binary + wasm + lg-c10.json present', () => {
    const modelJson = JSON.parse(readFileSync(lgc10Path, 'utf8')) as { alphabet: string };
    const alphabet = modelJson.alphabet.split(''); // 20 lowercase aa, the model's order
    const newick = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
    // rows use the model's lowercase-aa alphabet (a few columns, some gaps).
    const rows: [string, string][] = [
      ['A', 'arndcqeghi'], ['B', 'ar-dcqeghi'], ['C', 'arnd-qeghi'], ['D', 'arndcqe-hi'],
    ];
    const SEED = 4287, N = 60;
    test('protein-4 LG+C10, C-mixture block-Gibbs (treeScale+branchSlide+weight+profile)', () => {
      const blocky = blockyRateMatrixFromJSON(JSON.parse(readFileSync(lgc10Path, 'utf8')));
      const { weights, frequencies, exchangeabilities } = mixtureParamsFromRateMatrix(blocky);
      const A = alphabet.length, C = weights.length;
      // reshape the flat per-class frequencies into C × A for the wire.
      const freqCA: number[][] = Array.from({ length: C }, (_, c) => frequencies.slice(c * A, (c + 1) * A));
      const dir = mkdtempSync(join(tmpdir(), 'evm-cmix-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', lgc10Path, '--iterations', String(N), '--seed', String(SEED),
        '--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '0', '--weight-node', '0', '--weight-align', '0',
        // ★ B3 step 5 — `--weight-spra-pendant-mtm 0` is now REQUIRED here.  The native CLI used to list
        // `sample_cmixture` in `fixed_topology` and zero reattachMtm for us; the widening lifted that, so the
        // CLI hop would run reattachMtm at the DEFAULT weight 4 × C_topology while the hand-built wasm `cfg`
        // below sets `w_reattach_mtm: 0` — a legitimate disagreement between the two hops, not a regression.
        // This gate's job is the cmixture LOADER + block-Gibbs wiring, so match the cfg rather than widen it;
        // cmixture × the align/topology movers is gated AGAINST TS (a stronger check than this two-hop) in
        // `native-cli-cmixture-moves.test.ts`.
        '--weight-spra-pendant-mtm', '0',
        '--sample-cmixture', '--weight-cmixture-weights', '1', '--weight-cmixture-profiles', '1']);
      const outNative = readFileSync(stoOut, 'utf8');

      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(alphabet), '-'));
      expect(histJson.startsWith('{"err"')).toBe(false);
      const hTs = parseTreeAndMSA(newick, new Map(rows), alphabet).history;
      const cfg = {
        lambda: 0.01, mu: 0.01 * 1.1, r: 0.66, seed: SEED, n: N, // #135: lg-c10 FILE indel (read_model_indel_fields: λ=insrate, μ=λ·1.1 guard, r=insextprob) — not the built-in 0.05/0.06/0.4
        w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
        indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
        has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
        has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
        gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null, branch_omega: null, branch_site_omega: null, partition: null, cat: null,
        cmixture: {
          weights, frequencies: freqCA, exchangeabilities, normalize: true, a: A,
          alpha_w: 1, a_pi: 1, a_rho: 1, b_rho: 1,
          w_weight: 1, w_profile: 1, w_exch: 0, profile_k: 4, profile_s: 80, exch_k: 8,  // native defaults
        },
      };
      const dummyQ = new Float64Array(A * A);
      const pi = Float64Array.from(freqCA[0]);
      const outJson = mod!.engine_run_mcmc_native!(histJson, dummyQ, pi, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const out = JSON.parse(outJson) as Out;
      const fh = out.final_history;
      const historyData = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      const maxId = Math.max(...GetTreeNodes(hTs.tree));
      const names = new Array<string>(maxId + 1).fill('');
      for (const [id, name] of hTs.nodeName.nodeToName) if (id <= maxId) names[id] = name;
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(alphabet), JSON.stringify(names), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);

      // byte-for-byte on the HISTORY.  See the ⛔ note above: this does NOT by itself establish that the
      // native lg-c10 loader equals TS `mixtureParamsFromRateMatrix` — the trace gate does that.
      expect(outNative).toBe(outRef);
      expect(outNative).toContain('# STOCKHOLM 1.0');
      expect(outNative).toContain('//');
    });
  });
});

// N9-electric-monk-GAPPED (§A2 gaps-as-missing ingest): the native binary `--electric-monk` on a GAPPED
// fixed MSA must produce the SAME chain as the TS gaps-as-missing ingest (build-run.ts fixedAlignmentHistory
// + decodeResidue gapsAsMissing).  BEFORE the native-parse fix this diverged (gaps parsed as ABSENT ⇒
// non-rectangular history ⇒ wrong Felsenstein columns).  The reference is built via the AUTHORITATIVE TS
// path: parseTreeAndMSA with a decodeResidue(gapsAsMissing=true) decodeChar (gap → extended-alphabet
// wildcard index A) → a fixedAlignmentHistory replica (every node present in every column, seqLen=width,
// identity pairwise) → serializeHistoryData → wasm engine_run_mcmc_native with indel_off + gaps_as_missing
// (which builds the A→{0..A-1} wildcard obs-table).  Byte-for-byte vs the native `--electric-monk -o`.
describe('N9-electric-monk-GAPPED: native --electric-monk gaps-as-missing == TS fixedAlignmentHistory via-wasm', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_history_to_stockholm && mod.engine_builtin_protein_matrix) && existsSync(BIN);
  // Build the TS gaps-as-missing fixed-alignment History for (newick, gapped rows, base alphabet), then its
  // engine-input JSON.  Mirrors ts/evolbrew/build-run.ts: decodeResidue(gapsAsMissing) + fixedAlignmentHistory.
  const buildRef = (newick: string, rows: [string, string][], base: string[]): string => {
    const ext = extendedObservedAlphabet(base);
    const decodeChar = (c: string) => decodeResidue(c, ext, 'lenient', true); // gap → ext.wildcardIndex (= A)
    // Mode-1 CLI ingest suppresses the degree-2 root BEFORE the fixed-alignment build (native main.rs:
    // parse → suppress → run_mcmc_native builds fixedAlignmentHistory on the suppressed tree).
    const h0 = suppressDegree2Nodes(parseTreeAndMSA(newick, new Map(rows), ext.alphabet, '-', decodeChar).history);
    // fixedAlignmentHistory (build-run.ts:82-97): every node present in every column at position=col ⇒
    // identity pairwise + seqLen=width for ALL nodes.
    const nodes = [...GetTreeNodes(h0.tree)];
    const width = h0.seqs.values().next().value?.length ?? 0;
    const msa = Array.from({ length: width }, (_, col) => new Map(nodes.map(node => [node, col])));
    const hFixed = { ...h0, pairwise: GetPairwiseAlignmentMap(msa, h0.tree), seqLen: new Map(nodes.map(node => [node, width])) };
    return serializeHistoryData(hFixed);
  };
  // The engine builds the IUPAC obs-table from cfg.alphabet (obs_expansion_table_csr, byte-identical to TS);
  // the reference seqs carry the SAME extended-alphabet wildcard index (extendedObservedAlphabet, N=14 DNA).
  const emGappedCfg = (model: 'jc69' | 'lg', base: string[], seed: number, n: number) => ({
    lambda: 0.05, mu: 0.06, r: 0.4, seed, n,
    w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 1, w_reattach_mtm: 0,
    indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
    has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
    has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
    gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
    branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null,
    // pruneGraft (--weight-spr 1) is a topology move that uses the attach policy; the native mcmc
    // defaults to likelihood β=0.1 (--reattach-attach), so the reference must set it too (serde default 0.0=uniform).
    reattach_attach_beta: 0.1,
    indel_off: true, gaps_as_missing: true, alphabet: base,
  });
  (ready ? describe : describe.skip)('native binary + wasm present', () => {
    const cases: Array<{ name: string; model: 'jc69' | 'lg'; base: string[]; names: string[]; newick: string; rows: [string, string][]; seed: number; n: number }> = [
      { name: 'DNA-4 jc69 gapped', model: 'jc69', base: DNA, names: DNA, newick: '((A:0.5,B:0.6)P:0.4,(C:0.7,D:0.8)Q:0.3)R;',
        rows: [['A', 'ACG-TAC'], ['B', 'A-GTTAC'], ['C', 'ACGT-AC'], ['D', '-CGTAAC']], seed: 4242, n: 80 },
      { name: 'protein-4 LG gapped', model: 'lg', base: PAML_AA, names: PAML_AA, newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
        rows: [['A', 'ACDE-GHIKL'], ['B', 'AD-EFGAIKL'], ['C', 'ACDEWGHI-M'], ['D', '-CNEFGHIKL']], seed: 71077, n: 80 },
      // UNGAPPED protein-4 (the old N9-electric-monk fixture, folded in): with no gaps the wildcard is unused,
      // but fixedAlignmentHistory still applies (every internal node present every column) — the CORRECT EM
      // behaviour, which the old base-parse reference did not model.  Validates EM ungapped via the true path.
      { name: 'protein-4 LG ungapped', model: 'lg', base: PAML_AA, names: PAML_AA, newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
        rows: [['A', 'ACDEFGHIKL'], ['B', 'ADDEFGAIKL'], ['C', 'ACDEWGHIKM'], ['D', 'ACNEFGHIKL']], seed: 71077, n: 120 },
    ];
    for (const c of cases) {
      test(`${c.name}: --electric-monk gaps-as-missing byte-for-byte vs TS fixedAlignmentHistory`, () => {
        const { q, pi } = resolveModel(mod!, c.model);
        const dir = mkdtempSync(join(tmpdir(), 'evm-emg-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${c.newick}\n${c.rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', c.model, '--iterations', String(c.n), '--seed', String(c.seed),
          '--weight-scale', '1', '--weight-slide', '1', '--weight-spr', '1', '--class-weight-topology', '1', '--electric-monk']);
        const outNative = readFileSync(stoOut, 'utf8');

        const histJson = buildRef(c.newick, c.rows, c.base);
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(emGappedCfg(c.model, c.base, c.seed, c.n)));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = { edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs, pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })) };
        const names = denseNames(c.newick, c.rows, c.names);
        const outRefRaw = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(c.names), JSON.stringify(names), '-', '*');
        expect(outRefRaw.startsWith('{"err"')).toBe(false);
        // ★ 2026-10-28 (owner-composition sweep) — the REFERENCE must apply TS's gaps-as-missing OUTPUT
        // fix-up, which the raw writer does not: under gaps-as-missing a fixed gap is stored as a WILDCARD
        // observation, so `engine_history_to_stockholm` prints it as the wildcard `*` while the TS CLI
        // writes each leaf's ORIGINAL input row back out (`restoreFixedLeafRows`, external-tester #40).
        // The native binary now ports that (`io::restore_fixed_leaf_rows`), so the raw writer is no longer
        // the native's output path — this gate's `expected` side was the LESS faithful one.  Applying the
        // real TS function here makes the reference the one the TS CLI would emit (and keeps the native vs
        // wasm comparison intact: both now go through the same post-processing).
        const outRef = restoreFixedLeafRows(outRefRaw, new Map(c.rows));
        expect(outNative).toBe(outRef);   // byte-for-byte: native gaps-as-missing parse == TS fixedAlignmentHistory
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }
    test('ragged-rows input exits 1 with a clean rectangular-precondition error', () => {
      const dir = mkdtempSync(join(tmpdir(), 'evm-emr-'));
      const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto');
      // row B is 1 char shorter ⇒ ragged ⇒ fixed-alignment precondition fails.
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ((A:0.5,B:0.6)P:0.4,(C:0.7,D:0.8)Q:0.3)R;\nA ACG-T\nB A-GT\nC ACGT-\nD -CGTA\n//\n`);
      let failed = false, stderr = '';
      try {
        execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', 'jc69', '--iterations', '10', '--seed', '1', '--electric-monk'], { stdio: ['ignore', 'ignore', 'pipe'] });
      } catch (e) { failed = true; stderr = String((e as { stderr?: Buffer }).stderr ?? ''); }
      expect(failed).toBe(true);                        // non-zero exit
      expect(stderr.toLowerCase()).toContain('rectangular'); // clean precondition message
    });
  });
});

// N9-mixfrag (indel Override): the native binary `-m lg --mixfrag` END-TO-END == the via-wasm
// engine_run_mcmc_native pipeline (byte-for-byte Stockholm).  Exercises the MixFrag IndelFactor::Override wire
// (NativeRunConfig.mixfrag, no `sample`) + the default bundled F=2 Pfam mixture + the realigning moves KEPT
// (MixFrag, unlike Electric Monk, keeps alignBranch/Node/Subtree/reattachMtm).  GAPPED protein (gaps score as
// indels under the mixture — the native gaps-as-absent parse is the correct MixFrag ingest).
describe('N9-mixfrag: native -m lg --mixfrag == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm && mod.engine_builtin_protein_matrix) && existsSync(BIN);
  (ready ? describe : describe.skip)('native binary + wasm present', () => {
    const newick = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
    // gapped 4-taxon protein (indels present ⇒ the MixFrag override is exercised on real gap regions).
    const rows: [string, string][] = [
      ['A', 'ACDEFG-HIKL'], ['B', 'AD-EFGAIKL-'], ['C', 'ACDEWGHI-KM'], ['D', 'ACNEFG-HIKL'],
    ];
    const SEED = 24680, N = 80;
    // default bundled F=2 Pfam mixture (substmodels/mixfrag.ts MIXFRAG_F2_PFAM).
    const EXTS = [0.4139631, 0.8603085];
    const WEIGHTS = [0.7008607, 0.2991393];
    test('protein-4 LG, mixfrag fixed (treeScale+branchSlide+alignBranch+Node+Subtree+reattachMtm)', () => {
      const { q, pi } = resolveModel(mod!, 'lg');
      const dir = mkdtempSync(join(tmpdir(), 'evm-mf-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
        '--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '1', '--weight-node', '1', '--weight-align', '1',
        '--weight-spra-pendant-mtm', '1', '--class-weight-topology', '1', '--mixfrag']);
      const outNative = readFileSync(stoOut, 'utf8');

      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-'));
      expect(histJson.startsWith('{"err"')).toBe(false);
      const cfg = {
        lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
        w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 1, w_align_node: 1, w_align_subtree: 1, w_prune_graft: 0, w_reattach_mtm: 1,
        indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
        has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
        has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
        gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
        branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false,
        mixfrag: { exts: EXTS, weights: WEIGHTS },
      };
      const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const out = JSON.parse(outJson) as Out;
      const fh = out.final_history;
      const historyData = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      const names = denseNames(newick, rows, PAML_AA);
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);

      expect(outNative).toBe(outRef);   // byte-for-byte (MixFrag indel Override + realigning moves kept)
      expect(outNative).toContain('# STOCKHOLM 1.0');
      expect(outNative).toContain('//');
    });
  });
});

// N9-mixdom (owns BOTH factors): the native binary `-m lg --mixdom` / `--sample-mixdom` END-TO-END == the
// via-wasm engine_run_mcmc_native pipeline (byte-for-byte Stockholm).  Exercises the bundled Rust d3f1 asset
// (mixdom_d3f1_term_wire) + the NativeRunConfig.mixdom_term wire + the fixed-topology forcing (reattach+pg off,
// align KEPT).  The reference wire is the AUTHORITATIVE TS CLI wire, and it is PER-PATH, because the TS
// reference has two producers for this model that differ by 1 ULP
// (`doc/findings/rust-port-mixdom-exch-roundtrip-2026-10-31.md`):
//   * `--mixdom`        — no `mixdom.*` slot is set, `mixDomParamsFromSlots` returns `base` UNCHANGED, so TS's
//                         Q is `mixDomParamsFromRaw`'s single multiplication `Q[a][b]=sExch[a][b]·pi[b]` ⇒ the
//                         wire's `exch` is the RAW `sExch` (which `build_gtr_q` turns back into that one
//                         multiplication).
//   * `--sample-mixdom` — TS seeds the slots via `mixDomSlotsFromParams` → `extractExchFlat` (`Q[a][b]/pi[b]`)
//                         and rebuilds through `buildGtrRateMatrix`, so TS itself round-trips ⇒ the wire must
//                         carry that round-trip.
// ⚠ This file previously used the round-trip for BOTH, which pinned the WRONG wire for plain `--mixdom`; it
// still passed because at N=60 a 1-ULP `cur_ll` shift flips no accept, so `-o` stayed byte-identical.  The
// gate that can SEE it is `native-cli-mixdom-exch-parity.test.ts` (native vs the TS CLI, per-iteration trace).
describe('N9-mixdom: native -m lg --mixdom / --sample-mixdom == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm && mod.engine_builtin_protein_matrix) && existsSync(BIN);
  (ready ? describe : describe.skip)('native binary + wasm present', () => {
    const newick = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
    // 4-taxon protein (PAML 20-aa residues; gaps exercise the per-domain TKF92 indel).
    const rows: [string, string][] = [
      ['A', 'ACDEFG-HIKL'], ['B', 'AD-EFGAIKL-'], ['C', 'ACDEWGHI-KM'], ['D', 'ACNEFG-HIKL'],
    ];
    // The authoritative d3f1 wire — `exch` is PER-PATH (see the describe header): RAW `sExch` for plain
    // `--mixdom` (TS never round-trips there), the `extractExchFlat` round-trip for `--sample-mixdom`.
    const names = denseNames(newick, rows, PAML_AA);
    const leafNamePairs: Array<[number, string]> = names.map((nm, i) => [i, nm] as [number, string]).filter(([, nm]) => nm !== '');
    const d3f1Wire = (train: boolean) => {
      const p = loadMixDomD3f1();
      const A = p.domains[0].rateMatrix.getSize();
      const domains = p.domains.map((dom, d) => {
        const M = dom.rateMatrix.getMatrix(), piD = dom.rateMatrix.getEqmProbs();
        const S = MIXDOM_D3F1_RAW.sExch[d] as readonly (readonly number[])[];
        const exch: number[] = [];
        for (let a = 0; a < A; a++) for (let b = a + 1; b < A; b++) {
          // train ⇒ extractExchFlat (TS seeds slots and rebuilds); else the RAW sExch (TS uses it directly).
          exch.push(train ? (M.get([a, b]) as number) / piD[b] : S[a][b]);
        }
        return { ins_rate: dom.insRate, del_rate: dom.delRate, exch, freq: [...piD], ext: dom.extMatrix.flat(), frag: [...dom.fragDist] };
      });
      const w: Record<string, unknown> = {
        kappa_main: p.kappaMain, dom_dist: [...p.domDist], domains, leaf_names: leafNamePairs, w_resample: 1,
      };
      if (train) Object.assign(w, { w_freq: 1, w_exch: 1, w_indel_kappa: 1, w_indel_rate: 1, w_nu: 1, w_kappa_main: 1 });
      return w;
    };
    const baseCfg = (seed: number, n: number) => ({
      lambda: 0.05, mu: 0.06, r: 0.4, seed, n,
      w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 1, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
      indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
      has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
      has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
      gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
      branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null,
    });
    const run = (flag: string, train: boolean, seed: number, n: number) => {
      const { q, pi } = resolveModel(mod!, 'lg');
      const dir = mkdtempSync(join(tmpdir(), 'evm-md-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([nm, s]) => `${nm} ${s}`).join('\n')}\n//\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(n), '--seed', String(seed),
        '--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '1', '--weight-node', '0', '--weight-align', '0',
        '--weight-spra-pendant-mtm', '0', flag]);
      const outNative = readFileSync(stoOut, 'utf8');

      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-'));
      expect(histJson.startsWith('{"err"')).toBe(false);
      const cfg = { ...baseCfg(seed, n), mixdom_term: d3f1Wire(train) };
      const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const out = JSON.parse(outJson) as Out;
      const fh = out.final_history;
      const historyData = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);
      expect(outNative).toBe(outRef);   // byte-for-byte (d3f1 wire + MixDom ordered/train, fixed-topology)
      expect(outNative).toContain('# STOCKHOLM 1.0');
      expect(outNative).toContain('//');
    };
    test('protein-4 LG, --mixdom ordered (treeScale+branchSlide+alignBranch+resampleOrdering)', () => run('--mixdom', false, 20260601, 60));
    test('protein-4 LG, --sample-mixdom train (N=120, 6 param moves)', () => run('--sample-mixdom', true, 20260602, 120));
  });
});

// N9-trait (§A5 additive factor): the native binary `-m lg --trait-ctmc us,uk,china --trait-data <tsv>
// --trait-bssvs` END-TO-END == the via-wasm engine_run_mcmc_native pipeline (byte-for-byte Stockholm).
// Exercises the per-leaf trait-TSV ingest (name→node via parse_tree_and_msa ids, label→index via the
// --trait-ctmc position) + the NativeRunConfig.trait_json wire + the ADDITIVE factor (no forcing; trait only
// ADDS the 4 term-ops).  FLAT default init (exch/freq/rate omitted ⇒ engine defaults), matching the TS CLI.
describe('N9-trait: native --trait-ctmc --trait-data == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as Mod | null;
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm && mod.engine_builtin_protein_matrix) && existsSync(BIN);
  (ready ? describe : describe.skip)('native binary + wasm present', () => {
    const newick = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
    const rows: [string, string][] = [['A', 'ACDEFGHIKL'], ['B', 'AC-EFAGIKL'], ['C', 'ADDE-FHIKL'], ['D', 'ACE-FGHIKL']];
    const STATES = ['us', 'uk', 'china'], D = 3, nExch = 3;
    const demeOf: Record<string, string> = { A: 'us', B: 'uk', C: 'china', D: 'us' };
    const SEED = 51515, N = 120;
    test('protein-4 LG + trait CTMC (treeScale+branchSlide+exch/freq/rate/indicator)', () => {
      const { q, pi } = resolveModel(mod!, 'lg');
      const dir = mkdtempSync(join(tmpdir(), 'evm-trait-'));
      const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto'), tsv = join(dir, 'demes.tsv');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      writeFileSync(tsv, `# taxon\tdeme\n${rows.map(([n]) => `${n}\t${demeOf[n]}`).join('\n')}\n`);
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
        '--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '0', '--weight-node', '0', '--weight-align', '0',
        '--weight-spra-pendant-mtm', '0', '--trait-ctmc', STATES.join(','), '--trait-data', tsv, '--trait-bssvs']);
      const outNative = readFileSync(stoOut, 'utf8');

      // Reference wire: the SAME TraitCfg the native builds — leaf_trait = (node_id, state index), FLAT init
      // (exch/freq/rate omitted ⇒ engine defaults), poisson_mean=D-1, indicators all-on (--trait-bssvs), w_*=1.
      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-'));
      expect(histJson.startsWith('{"err"')).toBe(false);
      const hTs = parseTreeAndMSA(newick, new Map(rows), PAML_AA).history;
      const leafTrait: [number, number][] = rows.map(([n]) => [hTs.nodeName.nameToNode.get(n)!, STATES.indexOf(demeOf[n])]);
      const traitJson = JSON.stringify({
        d: D, leaf_trait: leafTrait, poisson_mean: D - 1, indicators: new Array<number>(nExch).fill(1),
        w_exch: 1, w_freq: 1, w_rate: 1, w_bssvs: 1,
      });
      const cfg = {
        lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
        w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
        indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
        has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
        has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
        gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
        branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
        trait_json: traitJson,
      };
      const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const out = JSON.parse(outJson) as Out;
      const fh = out.final_history;
      const historyData = {
        edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
        pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
      };
      const names = denseNames(newick, rows, PAML_AA);
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
      expect(outRef.startsWith('{"err"')).toBe(false);
      expect(outNative).toBe(outRef);   // byte-for-byte (trait-TSV ingest + additive trait factor)
      expect(outNative).toContain('# STOCKHOLM 1.0');
      expect(outNative).toContain('//');
    });
  });
});

// N9-mode2 (dated time-tree): the native binary `-m lg --time-tree [--strict-clock]` END-TO-END == the
// via-wasm engine_run_mcmc_native pipeline (byte-for-byte Stockholm).  Exercises the native warm-start
// DERIVATION (derive_mode2_wire_from_data: node ages + per-edge clock rates + root + fixed-Ne coalescent +
// strict|UCLN clock) + the Mode-1-move forcing (treeScale/branchSlide/pruneGraft/reattachMtm zeroed; only the
// dated moves inside the Mode2Wire run).  The reference builds the SAME wire via engine_derive_mode2_wire (the
// shared derivation), so a byte-match proves the binary wires the derivation + mode2_json correctly; the
// §N7-Mode2-derive direct-value gate separately pins engine_derive_mode2_wire == the TS derivation.
describe('N9-mode2: native --time-tree == via-wasm engine_run_mcmc_native', () => {
  const mod = getWasmModuleSync() as unknown as (Mod & {
    engine_derive_mode2_wire?: (h: string, dates: string, strict: boolean, cm: number, cs: number, ne: number, sb: number, tp: string, paramsJson: string) => string;
  }) | null;
  const ready = !!(mod?.engine_run_mcmc_native && mod.engine_derive_mode2_wire && mod.engine_parse_tree_and_msa
    && mod.engine_history_to_stockholm && mod.engine_builtin_protein_matrix) && existsSync(BIN);
  (ready ? describe : describe.skip)('native binary + wasm present', () => {
    const newick = '(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;';
    const rows: [string, string][] = [
      ['A', 'ACDEFGHIKL'], ['B', 'ACDEWGHIKL'], ['C', 'ANDEFGHIKL'], ['D', 'ACDEFGHIKM'], ['E', 'ADDEFGHIKL'], ['F', 'ACDEFGAIKL'],
    ];
    const SEED = 606060, N = 40;
    for (const strict of [false, true]) {
      test(`protein-6 LG, ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-m2-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--time-tree', '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, '', strict, NaN, NaN, NaN, 0.1, '', '');
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (warm-start derivation + Mode-2 dated chain)
        expect(outNative).toContain('# STOCKHOLM 1.0');
        expect(outNative).toContain('//');
      });
    }

    // N9-yule: the native `--yule` tree-prior SELECTOR (implies --time-tree) end-to-end == the via-wasm
    // engine_run_mcmc_native with the SAME derived Yule wire (engine_derive_mode2_wire tree_prior='yule' →
    // tree_prior_overlay, the one source the binary uses).  Exercises the Yule λ DRAW (sample_initial_yule_lambda)
    // + the Yule tree_prior_log_density arm through the binary — a byte-match proves the overlay + draw + scoring.
    for (const strict of [false, true]) {
      test(`protein-6 LG, Yule prior, ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-yule-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--yule', '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        // tree_prior='yule' + the three Yule defaults (--yule-lambda-prior/-root-prior/--weight-yule-lambda all 1).
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, '', strict, NaN, NaN, NaN, 0.1, 'yule',
          JSON.stringify({ yule_lambda_prior: 1, yule_root_prior: 1, yule_weight: 1 }));
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (Yule overlay + λ draw + dated chain)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }

    // N9-crbd: the native `--birth-death` tree-prior selector (implies --time-tree) end-to-end == the via-wasm
    // engine_run_mcmc_native with the SAME derived crBD wire (engine_derive_mode2_wire tree_prior='birth_death').
    // Exercises the crBD d/ε DRAWS (sample_initial_bd — d then ε) + the BirthDeath tree_prior_log_density arm
    // + the two Metropolis slides (σ adapted at iter 99) through the binary.  The params JSON must match main.rs
    // (priors+weights from --bd-* defaults all 1; conditionOnSurvival=true / σ=0.3 / initial d=1 / ε=0.5 are the
    // birthDeathTerm defaults, not CLI-exposed).
    for (const strict of [false, true]) {
      test(`protein-6 LG, birth-death prior, ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-crbd-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--birth-death', '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, '', strict, NaN, NaN, NaN, 0.1, 'birth_death',
          JSON.stringify({ bd_diversification_prior: 1, bd_rho: 1, bd_root_prior: 1, bd_condition_on_survival: true,
            bd_slide_sigma: 0.3, bd_initial_diversification: 1, bd_initial_turnover: 0.5, bd_diversification_weight: 1, bd_turnover_weight: 1 }));
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (crBD overlay + d/ε draws + dated chain)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }

    // N9-growth-exp: the native `--growth-coalescent-exp` selector (implies --time-tree) end-to-end == the
    // via-wasm engine_run_mcmc_native with the SAME derived growth_exp wire.  Exercises the Ne0 reciprocal-Exp
    // + g clamp-Box-Muller DRAWS (sample_initial_growth_exp) + the GrowthExp arm (Ne0 Gibbs + g slide) through
    // the binary.  initial Ne0=1 / g=0 / σ=0.3 are growthCoalescentExpTerm defaults (registry passes only
    // neHyperRate/growthRateSd + the two weights).
    for (const strict of [false, true]) {
      test(`protein-6 LG, growth-exp prior, ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-gexp-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--growth-coalescent-exp', '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, '', strict, NaN, NaN, NaN, 0.1, 'growth_exp',
          JSON.stringify({ growth_ne_hyper_rate: 1, growth_rate_sd: 1, growth_slide_sigma: 0.3, growth_initial_ne0: 1,
            growth_initial_rate: 0, growth_ne0_weight: 1, growth_rate_weight: 1 }));
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (growth_exp overlay + Ne0/g draws + dated chain)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }

    // N9-growth-logistic: the native `--growth-coalescent-logistic` selector end-to-end == via-wasm with the
    // SAME derived growth_logistic wire.  Exercises the N0/K reciprocal-Exp + g clamp-Box-Muller DRAWS
    // (sample_initial_growth_logistic) + the GrowthLogistic arm (N0/K/g slides) through the binary.
    for (const strict of [false, true]) {
      test(`protein-6 LG, growth-logistic prior, ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-glog-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--growth-coalescent-logistic', '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, '', strict, NaN, NaN, NaN, 0.1, 'growth_logistic',
          JSON.stringify({ growth_n0_hyper_rate: 1, growth_k_hyper_rate: 1, growth_rate_sd: 1, growth_slide_sigma: 0.3,
            growth_initial_n0: 1, growth_initial_k: 2, growth_initial_rate: 0, growth_n0_weight: 1, growth_k_weight: 1, growth_rate_weight: 1 }));
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (growth_logistic overlay + N0/K/g draws + dated chain)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }

    // N9-dates: the native `--dates <tsv>` tip-date ingest (the serial/heterochronous coalescent — dated tips
    // give distinct leaf AGES, so the warm-start derivation + the chain run serially).  Exercises the binary's
    // TSV parse (skip empty/#, strip \r, 2 tab-cols, name→node) + the decimal-year coercion (parse_sampling_date
    // — BARE DECIMAL years AND YYYY[-MM[-DD]] CALENDAR strings).  The reference parses the SAME dates via TS
    // parseSamplingDate → (node, decimal-year) pairs passed as engine_derive_mode2_wire's dates_json, so a
    // byte-match proves the Rust decimal_year port == TS parseSamplingDate + the node mapping is faithful.
    for (const strict of [false, true]) {
      test(`protein-6 LG, --dates serial coalescent, ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-dates-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto'), datesPath = join(dir, 'dates.tsv');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        // Mix bare-decimal + calendar forms to exercise both parse_sampling_date branches; a #-comment + blank line.
        const dateStr: Record<string, string> = { A: '2000.0', B: '2001.5', C: '2002-07-01', D: '2003', E: '2004-06', F: '2005.25' };
        writeFileSync(datesPath, `# tip sampling dates\nA\t${dateStr.A}\n\nB\t${dateStr.B}\nC\t${dateStr.C}\nD\t${dateStr.D}\nE\t${dateStr.E}\nF\t${dateStr.F}\n`);
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--time-tree', '--dates', datesPath, '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        // Reference node ids via the SAME parser the binary uses; dates via TS parseSamplingDate (the authority).
        const nameToNode = parseTreeAndMSA(newick, new Map(rows), PAML_AA).history.nodeName.nameToNode;
        const datePairs = rows.map(([name]) => {
          const r = parseSamplingDate(dateStr[name]);
          if (!('value' in r)) throw new Error(`bad date for ${name}: ${JSON.stringify(r)}`);
          return [nameToNode.get(name)!, r.value];
        });
        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, JSON.stringify(datePairs), strict, NaN, NaN, NaN, 0.1, '', '');
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (--dates TSV parse + decimal-year coercion + node map)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }

    // N9-fbd: the native `--fbd --dates` selector (serially-sampled fossilised birth-death, r=1) end-to-end ==
    // via-wasm with the SAME derived fbd wire + the SAME dated tips.  Exercises the d/ε/ψ DRAWS
    // (sample_initial_fbd — d,ε,ψ) + the Fbd arm (d/ε/ψ slides) with REAL serial tips (distinct dates) through
    // the binary.  initial d=1/ε=0.5/ψ=0.5/σ=0.3/r=1 are fbdTerm defaults.
    for (const strict of [false, true]) {
      test(`protein-6 LG, FBD prior (serial tips), ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-fbd-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto'), datesPath = join(dir, 'dates.tsv');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        // Distinct dates ⇒ serial tips (so ψ is exercised); A youngest .. F oldest.
        const dateStr: Record<string, string> = { A: '2005.0', B: '2004.8', C: '2004.6', D: '2004.4', E: '2004.2', F: '2004.0' };
        writeFileSync(datesPath, rows.map(([n]) => `${n}\t${dateStr[n]}`).join('\n') + '\n');
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--fbd', '--dates', datesPath, '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const nameToNode = parseTreeAndMSA(newick, new Map(rows), PAML_AA).history.nodeName.nameToNode;
        const datePairs = rows.map(([name]) => {
          const r = parseSamplingDate(dateStr[name]);
          if (!('value' in r)) throw new Error(`bad date for ${name}`);
          return [nameToNode.get(name)!, r.value];
        });
        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, JSON.stringify(datePairs), strict, NaN, NaN, NaN, 0.1, 'fbd',
          JSON.stringify({ fbd_diversification_prior: 1, fbd_serial_rate_prior: 1, fbd_rho: 1, fbd_root_prior: 1,
            fbd_removal_prob: 1, fbd_initial_serial_rate: 0.5, fbd_diversification_weight: 1, fbd_turnover_weight: 1,
            fbd_serial_rate_weight: 1, fbd_sa_weight: 0 }));
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (fbd overlay + d/ε/ψ draws + serial tips + dated chain)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }

    // N9-bdsky: the native `--bdsky --dates` selector (birth-death skyline, L=3, ρ=0.5 serial+extant) end-to-end
    // == via-wasm with the SAME derived bdsky wire + dated tips.  Exercises the R_e[]/δ/s DRAWS
    // (sample_initial_bdsky — L LogNormal R_e then δ then s) + the Bdsky arm (R_e/δ/s slides) + the L-placeholder
    // overlay through the binary.  The params JSON must match main.rs (re_log_mean=0 / initial Re=1/δ=1/s=0.5/
    // σ=0.3 / conditionOnSampling=true are bdskyTerm defaults).
    for (const strict of [false, true]) {
      test(`protein-6 LG, BDSKY prior (L=3, serial tips), ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-bdsky-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto'), datesPath = join(dir, 'dates.tsv');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        const dateStr: Record<string, string> = { A: '2005.0', B: '2004.8', C: '2004.6', D: '2004.4', E: '2004.2', F: '2004.0' };
        writeFileSync(datesPath, rows.map(([n]) => `${n}\t${dateStr[n]}`).join('\n') + '\n');
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--bdsky', '--bdsky-intervals', '3', '--bdsky-rho', '0.5', '--dates', datesPath,
          '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const nameToNode = parseTreeAndMSA(newick, new Map(rows), PAML_AA).history.nodeName.nameToNode;
        const datePairs = rows.map(([name]) => {
          const r = parseSamplingDate(dateStr[name]);
          if (!('value' in r)) throw new Error(`bad date for ${name}`);
          return [nameToNode.get(name)!, r.value];
        });
        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, JSON.stringify(datePairs), strict, NaN, NaN, NaN, 0.1, 'bdsky',
          JSON.stringify({ bdsky_intervals: 3, bdsky_change_times: [], bdsky_rho: 0.5, bdsky_re_log_mean: 0, bdsky_re_log_sd: 1,
            bdsky_delta_prior: 1, bdsky_root_prior: 1, bdsky_slide_sigma: 0.3, bdsky_initial_re: 1, bdsky_initial_delta: 1,
            bdsky_initial_s: 0.5, bdsky_condition_on_sampling: true, bdsky_re_weight: 1, bdsky_delta_weight: 1, bdsky_s_weight: 1 }));
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (bdsky overlay + R_e[]/δ/s draws + serial tips)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }

    // N9-bdsir: the native `--bdsir --dates` selector (birth-death SIR, RK4-pinned R_e, L=5, ρ=0.5) end-to-end
    // == via-wasm with the SAME derived bdsir wire + dated tips.  Exercises the R_0/δ/s DRAWS (sample_initial_bdsir)
    // + the Bdsir RK4-pinned arm through the binary.  ln(N) for nLogMean via DetMath (bit-identical to TS Util.log).
    // sampleN=false (default); the --bdsir-sample-n native gate is DEFERRED-BY-NAME.
    for (const strict of [false, true]) {
      test(`protein-6 LG, BDSIR prior (RK4-pinned, serial tips), ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-bdsir-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto'), datesPath = join(dir, 'dates.tsv');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        const dateStr: Record<string, string> = { A: '2005.0', B: '2004.8', C: '2004.6', D: '2004.4', E: '2004.2', F: '2004.0' };
        writeFileSync(datesPath, rows.map(([n]) => `${n}\t${dateStr[n]}`).join('\n') + '\n');
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--bdsir', '--bdsir-intervals', '5', '--bdsir-rho', '0.5', '--dates', datesPath,
          '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const nameToNode = parseTreeAndMSA(newick, new Map(rows), PAML_AA).history.nodeName.nameToNode;
        const datePairs = rows.map(([name]) => {
          const r = parseSamplingDate(dateStr[name]);
          if (!('value' in r)) throw new Error(`bad date for ${name}`);
          return [nameToNode.get(name)!, r.value];
        });
        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, JSON.stringify(datePairs), strict, NaN, NaN, NaN, 0.1, 'bdsir',
          JSON.stringify({ bdsir_intervals: 5, bdsir_rho: 0.5, bdsir_population: 1000, bdsir_sample_n: false,
            bdsir_r0_log_mean: Math.log(2), bdsir_r0_log_sd: 0.5, bdsir_delta_prior: 1, bdsir_n_log_mean: Math.log(1000),
            bdsir_n_log_sd: 1, bdsir_root_prior: 1, bdsir_slide_sigma: 0.3, bdsir_initial_r0: 2, bdsir_initial_delta: 1,
            bdsir_initial_s: 0.5, bdsir_r0_weight: 1, bdsir_delta_weight: 1, bdsir_s_weight: 1, bdsir_n_weight: 1 }));
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (bdsir overlay + R_0/δ/s draws + RK4-pinned + serial tips)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }

    // N9-phydyn: the native `--phydyn --dates` selector (SIR coalescent, valid-origin construction) end-to-end
    // == via-wasm with the SAME derived phydyn wire + dated tips.  Exercises sample_initial_phydyn (R_0/γ/origin
    // draws + the deterministic valid-origin bump) + the Phydyn RK4-pinned arm through the binary.
    for (const strict of [false, true]) {
      test(`protein-6 LG, PhyDyn prior (SIR coalescent, serial tips), ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-phydyn-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto'), datesPath = join(dir, 'dates.tsv');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        const dateStr: Record<string, string> = { A: '2005.0', B: '2004.8', C: '2004.6', D: '2004.4', E: '2004.2', F: '2004.0' };
        writeFileSync(datesPath, rows.map(([n]) => `${n}\t${dateStr[n]}`).join('\n') + '\n');
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--phydyn', '--phydyn-population', '1000', '--dates', datesPath,
          '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const nameToNode = parseTreeAndMSA(newick, new Map(rows), PAML_AA).history.nodeName.nameToNode;
        const datePairs = rows.map(([name]) => {
          const r = parseSamplingDate(dateStr[name]);
          if (!('value' in r)) throw new Error(`bad date for ${name}`);
          return [nameToNode.get(name)!, r.value];
        });
        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, JSON.stringify(datePairs), strict, NaN, NaN, NaN, 0.1, 'phydyn',
          JSON.stringify({ phydyn_population: 1000, phydyn_sample_n: false, phydyn_substeps: -1, phydyn_r0_log_mean: Math.log(2),
            phydyn_r0_log_sd: 0.5, phydyn_gamma_prior: 1, phydyn_origin_prior: 1, phydyn_n_log_mean: Math.log(1000),
            phydyn_n_log_sd: 1, phydyn_slide_sigma: 0.3, phydyn_r0_weight: 1, phydyn_gamma_weight: 1, phydyn_origin_weight: 1, phydyn_n_weight: 1 }));
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (phydyn overlay + R_0/γ/origin draws + valid-origin + serial)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }

    // N9-epiinf: the native `--epiinf --dates` selector (the EXACT stochastic-epidemic tree density,
    // Vaughan 2019; v1 linear BD-sampling limit, ρ=0.5 ⇒ extant + serial tips) end-to-end == via-wasm with
    // the SAME derived epiinf wire + dated tips.  Exercises sample_initial_epiinf (R_e/δ/s prior draws, NO
    // origin construction — origin = root age) + the EpiInf RK4-master-eq arm through the binary.
    for (const strict of [false, true]) {
      test(`protein-6 LG, EpiInf prior (stochastic-epidemic density, ρ=0.5 extant+serial), ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-epiinf-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto'), datesPath = join(dir, 'dates.tsv');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        const dateStr: Record<string, string> = { A: '2005.0', B: '2004.8', C: '2004.6', D: '2004.4', E: '2004.2', F: '2004.0' };
        writeFileSync(datesPath, rows.map(([n]) => `${n}\t${dateStr[n]}`).join('\n') + '\n');
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--epiinf', '--epiinf-rho', '0.5', '--dates', datesPath,
          '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const nameToNode = parseTreeAndMSA(newick, new Map(rows), PAML_AA).history.nodeName.nameToNode;
        const datePairs = rows.map(([name]) => {
          const r = parseSamplingDate(dateStr[name]);
          if (!('value' in r)) throw new Error(`bad date for ${name}`);
          return [nameToNode.get(name)!, r.value];
        });
        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, JSON.stringify(datePairs), strict, NaN, NaN, NaN, 0.1, 'epiinf',
          JSON.stringify({ epiinf_rho: 0.5, epiinf_substeps: 100, epiinf_re_log_mean: Math.log(2), epiinf_re_log_sd: 0.5,
            epiinf_delta_prior: 1, epiinf_root_prior: 1, epiinf_slide_sigma: 0.3, epiinf_initial_re: 0, epiinf_initial_delta: 0,
            epiinf_initial_s: 0, epiinf_re_weight: 1, epiinf_delta_weight: 1, epiinf_s_weight: 1 }));
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (epiinf overlay + R_e/δ/s draws, origin = root age)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }

    // N9-bdmm: the native `--bdmm --bdmm-deme-data --dates` selector (multi-type birth-death-migration, the
    // FIRST STRUCTURED tree prior) end-to-end == via-wasm with the SAME overlay-derived wire.  Exercises the
    // per-leaf TYPE ingest (--bdmm-deme-data TSV → sorted-unique type set → bdmm_leaf_types, resolved the SAME
    // way in both paths) + sample_initial_bdmm (Re/δ/s/mig draws) through the binary.  K=2 (A,B,C→x; D,E,F→y);
    // the protein-6 newick is binary-rooted (root has 2 children) ⇒ the BDMM density's degree-2-root guard
    // passes without insertBinaryRoot (the native reroot of arbitrary input is a named N5/N6 follow-up).
    for (const strict of [false, true]) {
      test(`protein-6 LG, BDMM prior (multi-type birth-death-migration, K=2), ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-bdmm-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto'), datesPath = join(dir, 'dates.tsv'), demePath = join(dir, 'demes.tsv');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        const dateStr: Record<string, string> = { A: '2005.0', B: '2004.8', C: '2004.6', D: '2004.4', E: '2004.2', F: '2004.0' };
        writeFileSync(datesPath, rows.map(([n]) => `${n}\t${dateStr[n]}`).join('\n') + '\n');
        const demeStr: Record<string, string> = { A: 'x', B: 'x', C: 'x', D: 'y', E: 'y', F: 'y' };
        writeFileSync(demePath, rows.map(([n]) => `${n}\t${demeStr[n]}`).join('\n') + '\n');
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--bdmm', '--bdmm-deme-data', demePath, '--bdmm-rho', '0.5', '--dates', datesPath,
          '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const nameToNode = parseTreeAndMSA(newick, new Map(rows), PAML_AA).history.nodeName.nameToNode;
        const datePairs = rows.map(([name]) => {
          const r = parseSamplingDate(dateStr[name]);
          if (!('value' in r)) throw new Error(`bad date for ${name}`);
          return [nameToNode.get(name)!, r.value];
        });
        // Resolve bdmm_leaf_types the SAME way as main.rs: name→node (nameToNode), label→index into the
        // sorted-unique type set (['x','y'] ⇒ x=0, y=1).
        const types = [...new Set(rows.map(([n]) => demeStr[n]))].sort();
        const K = types.length;
        const leafTypes = rows.map(([name]) => [nameToNode.get(name)!, types.indexOf(demeStr[name])]);
        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, JSON.stringify(datePairs), strict, NaN, NaN, NaN, 0.1, 'bdmm',
          JSON.stringify({ bdmm_k: K, bdmm_intervals: 1, bdmm_change_times: [], bdmm_rho: Array.from({ length: K }, () => 0.5),
            bdmm_re_log_mean: 0, bdmm_re_log_sd: 1, bdmm_delta_prior: 1, bdmm_mig_prior: 1, bdmm_root_prior: 1,
            bdmm_origin_freq_alpha: 1, bdmm_skyline_delta: false, bdmm_skyline_s: false, bdmm_skyline_mig: false,
            bdmm_sample_origin_freq: false, bdmm_slide_sigma: 0.3, bdmm_mig_sigma: 0.4, bdmm_origin_freq_conc: 200,
            bdmm_leaf_types: leafTypes, bdmm_re_weight: 1, bdmm_delta_weight: 1, bdmm_s_weight: 1, bdmm_mig_weight: 1, bdmm_origin_freq_weight: 1 }));
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (bdmm overlay + per-leaf-type ingest + Re/δ/s/mig draws)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }

    // N9-masco: the native `--masco --masco-deme-data --dates` selector (structured coalescent), the SECOND
    // structured prior, end-to-end == via-wasm with the SAME overlay-derived wire.  Exercises the per-leaf
    // deme ingest + the DETERMINISTIC ne0/mig0 init (no --masco-ne/-migration ⇒ ne0=[1,1], mig0=[0.1,0.1] —
    // the overlay forwards them pre-tiled) through the binary; the chain moves via the Ne/mig slides.  K=2.
    for (const strict of [false, true]) {
      test(`protein-6 LG, MASCO prior (structured coalescent, K=2), ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-masco-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto'), datesPath = join(dir, 'dates.tsv'), demePath = join(dir, 'demes.tsv');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        const dateStr: Record<string, string> = { A: '2005.0', B: '2004.8', C: '2004.6', D: '2004.4', E: '2004.2', F: '2004.0' };
        writeFileSync(datesPath, rows.map(([n]) => `${n}\t${dateStr[n]}`).join('\n') + '\n');
        const demeStr: Record<string, string> = { A: 'x', B: 'x', C: 'x', D: 'y', E: 'y', F: 'y' };
        writeFileSync(demePath, rows.map(([n]) => `${n}\t${demeStr[n]}`).join('\n') + '\n');
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--masco', '--masco-deme-data', demePath, '--dates', datesPath,
          '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const nameToNode = parseTreeAndMSA(newick, new Map(rows), PAML_AA).history.nodeName.nameToNode;
        const datePairs = rows.map(([name]) => {
          const r = parseSamplingDate(dateStr[name]);
          if (!('value' in r)) throw new Error(`bad date for ${name}`);
          return [nameToNode.get(name)!, r.value];
        });
        const demes = [...new Set(rows.map(([n]) => demeStr[n]))].sort();
        const K = demes.length, nOff = K * (K - 1);
        const leafDemeArr = rows.map(([name]) => [nameToNode.get(name)!, demes.indexOf(demeStr[name])]);
        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, JSON.stringify(datePairs), strict, NaN, NaN, NaN, 0.1, 'masco',
          JSON.stringify({ masco_k: K, masco_ne: Array.from({ length: K }, () => 1), masco_migration: Array.from({ length: nOff }, () => 0.1),
            masco_intervals: 1, masco_change_times: [], masco_leaf_demes: leafDemeArr, masco_ne_hyper_rate: 1, masco_mig_prior_rate: 1,
            masco_nsub: 16, masco_ne_sigma: 0.4, masco_mig_sigma: 0.4, masco_ne_weight: 1, masco_mig_weight: 1 }));
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (masco overlay + per-leaf-deme ingest + deterministic init + Ne/mig slides)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }

    // N9-seir: the native `--seir-phydyn --seir-phydyn-deme-data --dates` selector (structured-SIR coalescent),
    // the THIRD structured prior — completing the Mode-2 tree-prior SELECTOR family for the native CLI.  End-to-end
    // == via-wasm with the SAME overlay-derived wire.  Exercises the per-leaf deme ingest + sample_initial_seir
    // (R0/γ/origin/mig draws + the valid-origin construction) + the per-deme population (default 1000) through
    // the binary.  K=2 (A,B,C→x; D,E,F→y).
    for (const strict of [false, true]) {
      test(`protein-6 LG, SEIR-PhyDyn prior (structured-SIR coalescent, K=2), ${strict ? 'strict' : 'UCLN'} clock dated chain`, () => {
        const { q, pi } = resolveModel(mod!, 'lg');
        const dir = mkdtempSync(join(tmpdir(), 'evm-seir-'));
        const stoIn = join(dir, 'in.sto'), stoOut = join(dir, 'out.sto'), datesPath = join(dir, 'dates.tsv'), demePath = join(dir, 'demes.tsv');
        writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${newick}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
        const dateStr: Record<string, string> = { A: '2005.0', B: '2004.8', C: '2004.6', D: '2004.4', E: '2004.2', F: '2004.0' };
        writeFileSync(datesPath, rows.map(([n]) => `${n}\t${dateStr[n]}`).join('\n') + '\n');
        const demeStr: Record<string, string> = { A: 'x', B: 'x', C: 'x', D: 'y', E: 'y', F: 'y' };
        writeFileSync(demePath, rows.map(([n]) => `${n}\t${demeStr[n]}`).join('\n') + '\n');
        const args = ['mcmc', '--input', stoIn, '-o', stoOut, '-m', 'lg', '--iterations', String(N), '--seed', String(SEED),
          '--seir-phydyn', '--seir-phydyn-deme-data', demePath, '--dates', datesPath,
          '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0', '--weight-node', '0',
          '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
        if (strict) args.push('--strict-clock');
        execFileSync(BIN, ['--reproducible', ...args]);
        const outNative = readFileSync(stoOut, 'utf8');

        const nameToNode = parseTreeAndMSA(newick, new Map(rows), PAML_AA).history.nodeName.nameToNode;
        const datePairs = rows.map(([name]) => {
          const r = parseSamplingDate(dateStr[name]);
          if (!('value' in r)) throw new Error(`bad date for ${name}`);
          return [nameToNode.get(name)!, r.value];
        });
        const demes = [...new Set(rows.map(([n]) => demeStr[n]))].sort();
        const K = demes.length;
        const leafDemeArr = rows.map(([name]) => [nameToNode.get(name)!, demes.indexOf(demeStr[name])]);
        const histJson = mod!.engine_parse_tree_and_msa!(newick, JSON.stringify(rows), JSON.stringify(PAML_AA), '-');
        expect(histJson.startsWith('{"err"')).toBe(false);
        const mode2Json = mod!.engine_derive_mode2_wire!(histJson, JSON.stringify(datePairs), strict, NaN, NaN, NaN, 0.1, 'seir',
          JSON.stringify({ seir_k: K, seir_n: Array.from({ length: K }, () => 1000), seir_leaf_demes: leafDemeArr,
            seir_r0_log_mean: Math.log(2), seir_r0_log_sd: 0.5, seir_gamma_prior: 1, seir_origin_prior: 1, seir_mig_prior: 1,
            seir_sample_n: false, seir_substeps: -1, seir_r0_weight: 1, seir_gamma_weight: 1, seir_origin_weight: 1,
            seir_mig_weight: 1, seir_n_weight: 1 }));
        expect(mode2Json.startsWith('{"err"')).toBe(false);
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: SEED, n: N,
          w_tree_scale: 0, w_branch_slide: 0, w_align_branch: 0, w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
          indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
          has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
          has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
          gtr: null, gy94: null, raser: null, mutsel: null, site_omega: null, mutsel_sites: null,
          branch_omega: null, branch_site_omega: null, partition: null, cat: null, cmixture: null, indel_off: false, mixfrag: null, mixdom_term: null,
          trait_json: '', mode2_json: mode2Json,
        };
        const outJson = mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg));
        expect(outJson.startsWith('{"err"')).toBe(false);
        const out = JSON.parse(outJson) as Out;
        const fh = out.final_history;
        const historyData = {
          edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs,
          pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
        };
        const names = denseNames(newick, rows, PAML_AA);
        const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(PAML_AA), JSON.stringify(names), '-', '*');
        expect(outRef.startsWith('{"err"')).toBe(false);
        expect(outNative).toBe(outRef);   // byte-for-byte (seir overlay + per-leaf-deme ingest + R0/γ/origin/mig draws + valid-origin)
        expect(outNative).toContain('# STOCKHOLM 1.0');
      });
    }
  });
});

// ============================================================================
// N-marginal-likelihood (F4.4 2b): the native `marginal-likelihood` subcommand == the SAME stepping-stone
// pipeline driven through wasm (engine_run_mcmc_native per rung + stepping_stone_estimate).  Both sides are
// Rust (the subcommand calls the EXACT fns the wasm two-hop drives), so a byte-match validates the native
// binary's flag→config→ladder-loop wiring (seed=base+k·1000003, n=burn+iters, β=betaLadder[k], the β>0
// divide-back / β=0 untempered recovery, the estimator + bootstrap).  The numeric core itself is separately
// gated bit-identical vs TS runSteppingStone by engine-logsub-parity "P2 F4.4 2b".
// ============================================================================
describe('N-marginal-likelihood: native subcommand == wasm stepping-stone (engine_run_mcmc_native + estimator)', () => {
  const mod = getWasmModuleSync() as Mod | null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const ss = mod as any;
  const ready = !!(mod && mod.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && ss && ss.stepping_stone_estimate) && existsSync(BIN);
  (ready ? describe : describe.skip)(`native binary + wasm present (${existsSync(BIN) ? 'bin ok' : 'NO BIN'})`, () => {
    test('K=4 jc69: logML / logIncrements / logSE / betas byte-identical (native binary vs wasm)', () => {
      const nwk = '((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);';
      const rows: [string, string][] = [['A', 'ACGTACGTAC'], ['B', 'ACGTACGTTC'], ['C', 'AGGTACGTAC'], ['D', 'ACGTACCTAC']];
      const K = 4, ALPHA = 0.3, ITERS = 30, BURN = 10, THIN = 1, SEED = 20260610, BOOT = 50, BL = 10;
      const BOOT_SEED = (SEED + 0x12345) >>> 0;
      // --- native binary ---
      const dir = mkdtempSync(join(tmpdir(), 'evm-ml-'));
      const sto = join(dir, 'ml.sto');
      writeFileSync(sto, `# STOCKHOLM 1.0\n#=GF NH ${nwk}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      // ⛔ RE-BASELINED 2026-12-16, TWICE, and both repairs are the designed signal rather than a tweak.
      // (a) `--json`: the native used to print JSON unconditionally; now the flag is honoured, so this
      //     cell must ASK for it (`native-cli-marginal-likelihood-cross-tier` pins the plain form).
      // (b) the MOVE WEIGHTS: the wasm leg below drives `w_tree_scale: 1, w_branch_slide: 1` and
      //     nothing else, while the native's defaults became `--weight-align 5 --weight-spr 1
      //     --weight-spra 1 --weight-scale 2 --weight-branch 3` when those flags were wired.  ✔ This
      //     cell was therefore ALREADY RED before today's work (native −34.08 vs wasm −113.65, 79.6
      //     nats apart) — the wiring commit never re-ran it.  The weights are now PINNED on the native
      //     side to the chain the wasm leg builds, because this cell's subject is the LADDER LOOP (the
      //     seed formula, n, β, the β>0 divide-back / β=0 recovery, the estimator + bootstrap), not the
      //     move defaults; those are owned by `native-cli-marginal-likelihood-chain` (the defaults) and
      //     `-cross-tier` (the resulting log p(D) against the REFERENCE).
      const native = JSON.parse(execFileSync(BIN, ['--reproducible', 'marginal-likelihood', '-i', sto, '-m', 'jc69',
        '--mcmc-k', String(K), '--mcmc-alpha', String(ALPHA), '--iters-per-rung', String(ITERS),
        '--burnin-per-rung', String(BURN), '--thinning', String(THIN), '--seed', String(SEED),
        '--bootstrap', String(BOOT), '--bl-prior-rate', String(BL),
        '--weight-scale', '1', '--weight-branch', '1',
        '--weight-align', '0', '--weight-spr', '0', '--weight-spra', '0',
        '--json', '-q'], { encoding: 'utf8' })) as {
          logMarginalLikelihood: number; logSE: number; logIncrements: number[]; betas: number[];
        };
      // --- wasm two-hop: the SAME engine_run_mcmc_native per rung + the SAME estimator ---
      const { alphabet, q, pi } = resolveModel(mod!, 'jc69');
      // ⛔⛔ NO `engine_suppress_degree2_nodes` HERE — it was, and that is EXACTLY why this two-hop
      // cell was green through the ~47-nat port-debt I-1 divergence: the native suppressed, so this
      // reference leg was made to suppress TOO, and the two agreed on a tree neither the user nor
      // the REFERENCE CLI supplies.  A two-hop gate is only as right as the leg it is matched to.
      const histJson = mod!.engine_parse_tree_and_msa!(nwk, JSON.stringify(rows), JSON.stringify(alphabet), '-');
      const betas = betaLadder(K, ALPHA);
      const perRung: number[][] = [];
      for (let k = 0; k <= K; k++) {
        const cfg = {
          lambda: 0.05, mu: 0.06, r: 0.4, seed: (SEED + k * 1_000_003) >>> 0, n: BURN + ITERS,
          w_tree_scale: 1, w_branch_slide: 1, bl_prior_rate: BL, beta_power: betas[k],
          record_trace: true, thinning: THIN, burn_in: BURN, alphabet,
        };
        const out = JSON.parse(mod!.engine_run_mcmc_native!(histJson, q, pi, JSON.stringify(cfg))) as {
          log_likelihood_thinned: number[];
          sampled_histories: { edges: unknown; branch_length: unknown; seq_len: unknown; seqs: unknown;
                               pairwise: [number, number, number[][]][] }[];
        };
        // ⛔⛔ THE STATISTIC IS `log p_sub`, re-peeled per sampled history — NOT the recorded total
        //    divided by β, which is what this leg used to do.  β became the SUBSTITUTION
        //    temperature on 2026-12-16 (owner decision), so the recorded series is now
        //    `β·logSub + logIndel` and dividing it by β recovers NOTHING.
        //    ★ This is the SECOND time this leg has had to be re-matched to the subject it
        //    compares against (the first was the `engine_suppress_degree2_nodes` removal), and the
        //    lesson is the same: a two-hop gate is only as right as the leg it is matched to, so a
        //    change to the driver must be mirrored HERE in the same commit or the cell silently
        //    certifies the old behaviour.
        //    ⚠ `HistoryRecord` → `HistoryData` is a field copy except `pairwise`, which is a TUPLE
        //      on the wire and a STRUCT in `engine_log_sub`'s input — the one transform
        //      `run.rs::to_history_data` performs.
        perRung.push(out.sampled_histories.map((rec) => mod!.engine_log_sub!(
          JSON.stringify({
            edges: rec.edges, branch_length: rec.branch_length, seq_len: rec.seq_len, seqs: rec.seqs,
            pairwise: rec.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })),
          }), q, pi, new Uint32Array(0), new Uint32Array(0))));
      }
      const flat = new Float64Array(perRung.flat());
      const lens = new Uint32Array(perRung.map((r) => r.length));
      const wasm = JSON.parse(ss.stepping_stone_estimate(flat, lens, new Float64Array(betas), BOOT, BOOT_SEED)) as {
        logMarginalLikelihood: number; logSE: number; logIncrements: number[];
      };
      // eslint-disable-next-line no-console
      console.log(`[native-ml] native logML=${native.logMarginalLikelihood.toFixed(6)} wasm=${wasm.logMarginalLikelihood.toFixed(6)} logSE=${native.logSE.toFixed(6)} dML=${Math.abs(native.logMarginalLikelihood - wasm.logMarginalLikelihood).toExponential(2)}`);
      expect(native.betas).toEqual(betas);                                   // the native ladder == betaLadder
      expect(native.logMarginalLikelihood).toBe(wasm.logMarginalLikelihood); // the native loop == the wasm loop (byte)
      expect(native.logSE).toBe(wasm.logSE);                                 // bootstrap byte-identical
      expect(native.logIncrements.length).toBe(K);
      for (let k = 0; k < K; k++) expect(native.logIncrements[k]).toBe(wasm.logIncrements[k]);
      expect(Number.isFinite(native.logMarginalLikelihood)).toBe(true);
    });

    // A2: the up-front guards.  TS (`ts/cli/evolmoves.ts` marginal-likelihood action) refuses `-K < 1`
    // AND `--num-iter-per-rung <= 0`; the native binary was missing the SECOND one (it silently ran each
    // rung for `n = burnin` only, i.e. an EMPTY post-burn-in sample window fed to the estimator).
    // `--bl-prior-rate <= 0` is a DELIBERATE native-stricter refusal (TS has no guard, but the engine
    // encodes `bl_prior_rate <= 0` as "no branch-length prior", so native cannot reproduce TS's
    // `ln(rate)` garbage — refusing beats silently scoring a different target).
    const mkMlIn = () => {
      const d = mkdtempSync(join(tmpdir(), 'evm-mlguard-'));
      const p = join(d, 'ml.sto');
      writeFileSync(p, '# STOCKHOLM 1.0\n#=GF NH ((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);\nA ACGTACGTAC\nB ACGTACGTTC\nC AGGTACGTAC\nD ACGTACCTAC\n//\n');
      return p;
    };
    // clap rejects a repeated flag (exit 2), so each case supplies the FULL flag set (no overriding).
    const mlStatus = (k: string, iters: string, bl: string): { status: number; stderr: string } => {
      const r = spawnSync(BIN, ['--reproducible', 'marginal-likelihood', '-i', mkMlIn(), '-m', 'jc69',
        '--mcmc-k', k, '--iters-per-rung', iters, '--burnin-per-rung', '2', '--bootstrap', '0',
        '--bl-prior-rate', bl, '-q'], { encoding: 'utf-8', timeout: 120000 });
      return { status: r.status ?? -1, stderr: r.stderr ?? '' };
    };
    test('--iters-per-rung 0 is refused (exit 1) — the TS `--num-iter-per-rung must be > 0` guard', () => {
      const r = mlStatus('2', '0', '1');
      expect(r.status).toBe(1);
      expect(r.stderr.toLowerCase()).toContain('iters-per-rung');
    });
    test('--mcmc-k 0 is refused (exit 1) — the TS `-K must be >= 1` guard', () => {
      const r = mlStatus('0', '5', '1');
      expect(r.status).toBe(1);
      expect(r.stderr.toLowerCase()).toContain('mcmc-k');
    });
    test('--bl-prior-rate 0 is refused (exit 1) — deliberate native-stricter (engine sentinel)', () => {
      const r = mlStatus('2', '5', '0');
      expect(r.status).toBe(1);
      expect(r.stderr.toLowerCase()).toContain('bl-prior-rate');
    });
    test('the same flags with VALID values still succeed (the guards are not over-broad)', () => {
      const r = mlStatus('2', '5', '1');
      expect(r.status).toBe(0);
    });
  });
});

// N-beta-power (F4.4): the native `mcmc --beta-power β` single-rung tempering flag (the chain targets
// p(D|θ)^β·p(θ)).  The betaPower engine logic is gated bit-identical by engine-logsub-parity "P2 F4.4";
// this confirms the native flag → NativeRunConfig.beta_power wiring + the [0,1] validation.
describe('N-beta-power: native `mcmc --beta-power` flag (validation + non-vacuity + β=1 no-op)', () => {
  const ready = existsSync(BIN);
  (ready ? describe : describe.skip)(`native binary present (${ready ? 'bin ok' : 'NO BIN'})`, () => {
    const nwk = '((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);';
    const body = [['A', 'ACGTACGTAC'], ['B', 'ACGTACGTTC'], ['C', 'AGGTACGTAC'], ['D', 'ACGTACCTAC']]
      .map(([n, s]) => `${n} ${s}`).join('\n');
    const mkIn = () => { const d = mkdtempSync(join(tmpdir(), 'evm-bp-')); const p = join(d, 'in.sto'); writeFileSync(p, `# STOCKHOLM 1.0\n#=GF NH ${nwk}\n${body}\n//\n`); return [d, p] as const; };
    const run = (dir: string, beta: string | null, seed = 7) => {
      const out = join(dir, `o${beta ?? 'def'}.sto`);
      const args = ['mcmc', '--input', join(dir, 'in.sto'), '-o', out, '-m', 'jc69', '--iterations', '60', '--seed', String(seed)];
      if (beta !== null) args.push('--beta-power', beta);
      execFileSync(BIN, ['--reproducible', ...args]);
      return readFileSync(out, 'utf8');
    };
    test('--beta-power 1.5 is rejected (exit 1, [0,1] message)', () => {
      const [, p] = mkIn();
      let err: unknown;
      try { execFileSync(BIN, ['--reproducible', 'mcmc', '--input', p, '-o', join(tmpdir(), 'x.sto'), '-m', 'jc69', '--iterations', '10', '--beta-power', '1.5'], { encoding: 'utf8', stdio: 'pipe' }); }
      catch (e) { err = e; }
      expect(err).toBeDefined();
      const msg = String((err as { stderr?: Buffer }).stderr ?? (err as Error).message);
      expect(msg).toMatch(/beta-power must be in \[0, 1\]/);
    });
    test('β=0.5 differs from β=1.0 (non-vacuous) and β=1.0 == default (no-op)', () => {
      const [dir] = mkIn();
      const b05 = run(dir, '0.5'), b10 = run(dir, '1.0'), bdef = run(dir, null);
      expect(b05).not.toBe(b10);   // tempering actually changes the chain
      expect(b10).toBe(bdef);      // --beta-power 1.0 is byte-identical to the default
    });
  });
});

// N-loadmodel-dense (loadModel): a DENSE single-matrix model FILE carries its own indel rates
// (insrate/delrate/insextprob) + a #163 unit-rate-rescaled Q (TS build-run.ts loadModel).  The native
// `mcmc -m <dense.json>` must USE them (not the hardcoded λ=0.05/μ=0.06/r=0.4).  Gate: native mcmc -m
// dense.json == the SAME via wasm engine_run_mcmc_native fed TS loadModel's rescaled Q/π + λ/μ/r (both
// Rust engines; byte-for-byte Stockholm).  The dense Q is reversible HKY (uniform π, symmetric exch) so
// the §27c reversibility release gate passes; insrate 0.1 / delrate 0.15 / insextprob 0.6 differ from the
// hardcoded defaults so the gate is non-vacuous (a wrong-rates native run would diverge).
describe('N-loadmodel-dense: native `mcmc -m <dense.json>` == wasm engine_run_mcmc_native(TS loadModel Q/π/rates)', () => {
  const mod = getWasmModuleSync() as Mod | null;
  const ready = !!(mod && mod.engine_run_mcmc_native && mod.engine_parse_tree_and_msa && mod.engine_history_to_stockholm) && existsSync(BIN);
  (ready ? describe : describe.skip)(`native binary + wasm present (${existsSync(BIN) ? 'bin ok' : 'NO BIN'})`, () => {
    test('dense DNA model file: file rates (0.1/0.15/0.6) + rescaled Q used, byte-identical to TS loadModel', () => {
      const dense = {
        alphabet: 'ACGT',
        subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
        rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 },
        insrate: 0.1, delrate: 0.15, insextprob: 0.6,
      };
      const nwk = '((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);';
      const rows: [string, string][] = [['A', 'ACGTACGTAC'], ['B', 'ACGTACGTTC'], ['C', 'AGGTACGTAC'], ['D', 'ACGTACCTAC']];
      const alphabet = ['A', 'C', 'G', 'T'];
      const N = 40, SEED = 3;
      const dir = mkdtempSync(join(tmpdir(), 'evm-lm-'));
      const mj = join(dir, 'dense.json'); writeFileSync(mj, JSON.stringify(dense));
      const stoIn = join(dir, 'in.sto'); writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${nwk}\n${rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
      const stoOut = join(dir, 'out.sto');
      // --- native binary: default move weights (no --weight flags), the dense model file ---
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', mj, '--iterations', String(N), '--seed', String(SEED), '--class-weight-topology', '1']);
      const outNative = readFileSync(stoOut, 'utf8');
      // --- reference: TS loadModel(dense.json) → rescaled Q/π + λ/μ/r; the SAME engine via wasm ---
      const { params } = loadModel(mj);
      const sub = params.sub as DenseRateMatrix;
      const pi = sub.getEqmProbs(); const k = pi.length; const M = sub.getMatrix();
      const q = new Float64Array(k * k);
      for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) q[i * k + j] = M.get([i, j]) as number;
      const w = WDEFAULT;
      const histJson = mod!.engine_suppress_degree2_nodes!(mod!.engine_parse_tree_and_msa!(nwk, JSON.stringify(rows), JSON.stringify(alphabet), '-'));
      const cfg = {
        lambda: params.indel.lambda, mu: params.indel.mu, r: params.indel.r, seed: SEED, n: N,
        w_tree_scale: w[0], w_branch_slide: w[1], w_align_branch: w[2], w_align_node: w[3],
        w_align_subtree: w[4], w_prune_graft: w[5], w_reattach_mtm: w[6],
        reattach_attach_beta: 0.1, // the native mcmc --reattach-attach likelihood default (reattachMtm active, w[6]=4)
      };
      const outJson = mod!.engine_run_mcmc_native!(histJson, q, new Float64Array(pi), JSON.stringify(cfg));
      expect(outJson.startsWith('{"err"')).toBe(false);
      const fh = (JSON.parse(outJson) as Out).final_history;
      const historyData = { edges: fh.edges, branch_length: fh.branch_length, seq_len: fh.seq_len, seqs: fh.seqs, pairwise: fh.pairwise.map(([lo, hi, pairs]) => ({ lo, hi, pairs })) };
      const outRef = mod!.engine_history_to_stockholm!(JSON.stringify(historyData), JSON.stringify(alphabet), JSON.stringify(denseNames(nwk, rows, alphabet)), '-', '*');
      // eslint-disable-next-line no-console
      console.log(`[loadmodel-dense] λ=${params.indel.lambda} μ=${params.indel.mu} r=${params.indel.r}; native==ref: ${outNative === outRef}`);
      expect(params.indel).toEqual({ lambda: 0.1, mu: 0.15, r: 0.6 }); // file rates loaded (non-vacuous)
      expect(outNative).toBe(outRef);                                   // native loadModel == TS loadModel (byte)
      expect(outNative).toContain('# STOCKHOLM 1.0');
    });
  });
});
