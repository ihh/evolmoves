/**
 * INC-O0b — cross-engine per-move trajectory-hash gate (Phase-2 gate-opener).
 *
 * native == wasm per-move is bit-identical BY CONSTRUCTION (both the native binary and the wasm export
 * compile the SAME `engine_move_chain_inner` + share the detm/libm seam, [[native-wasm-bit-identity]]) —
 * but it was never TESTED: the native-cli gates compare only FINAL Stockholm, and `engine_move_chain_runs_
 * natively` is a native-only smoke test.  This gate closes that: the native binary's `--trajectory-hash`
 * folds the WHOLE per-move trajectory (`move_type ‖ log_hr.to_bits() ‖ accepted`, in order) + the final MT
 * stream position into a deterministic FNV-1a digest; the wasm `engine_run_mcmc_native_trajectory_hash`
 * export computes the SAME digest (the shared Rust `trajectory_fnv1a`) over a RUN WITH THE MATCHED CONFIG.
 * Equal hex ⇒ native == wasm for every move; a mismatch is a REAL per-move divergence (e.g. a future
 * throughput-tier reassociation leaking into the audit build — exactly what INC-O3 must not do), never a
 * float-formatting artifact (to_bits folds ±∞/NaN as fixed patterns, unlike serde_json's null).
 *
 * The config match is inherited from native-cli-parity: the native binary builds its NativeRunConfig from
 * the SAME flags this test's cfg JSON mirrors, and native-cli-parity's GTR/raser cases already assert the
 * two produce byte-identical final Stockholm — so for those fixtures a digest mismatch is unambiguously a
 * per-move engine divergence.  base/+Γ construct the NativeRunConfig here; their digest match is itself the
 * config-correctness check.  C_topology is neutralized to 1 on the native side (the cfg shims take raw
 * effective weights) so the two chains are the same run.
 */
import '../wasm/node-preload';
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { gtrParamsFromRateMatrix } from '../substmodels/gtr';
import { denseRateMatrixFromJSON, alphabetFromModelJSON } from '../submat';
import { buildBuiltInMatrix } from '../io/protein-matrices';
import { loadModel } from '../evolbrew/build-run';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const BIN = join(__dirname, '..', '..', 'rust', 'target', 'release', 'evolmoves');
const ECM = join(__dirname, '__data__', 'ecm-rest.json');
const DNA = ['A', 'C', 'G', 'T'];
const PAML_AA = 'ARNDCQEGHILKMFPSTWYV'.split('');
const JC69_Q = Float64Array.from([-1, 1 / 3, 1 / 3, 1 / 3, 1 / 3, -1, 1 / 3, 1 / 3, 1 / 3, 1 / 3, -1, 1 / 3, 1 / 3, 1 / 3, 1 / 3, -1]);
const JC69_PI = Float64Array.from([0.25, 0.25, 0.25, 0.25]);

type Mod = {
  engine_parse_tree_and_msa?: (newick: string, rowsJson: string, alphJson: string, gap: string) => string;
  engine_suppress_degree2_nodes?: (historyJson: string) => string;
  engine_run_mcmc_native_trajectory_hash?: (historyJson: string, q: Float64Array, pi: Float64Array, configJson: string) => string;
  engine_builtin_protein_matrix?: (name: string) => string;
};

type Resolved = { alphabet: string[]; q: Float64Array; pi: Float64Array; indel?: [number, number, number] };

function resolveModel(mod: Mod, model: string): Resolved {
  if (model === 'jc69') return { alphabet: DNA, q: JC69_Q, pi: JC69_PI };
  if (model === 'codon-ecm') {
    // The native binary builds its base generator for `-m ecm-rest.json` via loadModel (the
    // #163-unit-rate-rescaled ECM Q from `subrate` + the model's OWN indel rates) — exactly what the
    // Rust `load_codon_model_file`→`load_model_dense_json` now also builds.  Use loadModel so the wasm
    // cfg's q/pi/indel MATCH the native binary BY CONSTRUCTION (the align-proposal base `scorer_q`,
    // the codon_freqs, and λ/μ/r are all the model's), so a hash mismatch is an unambiguous engine divergence.
    const { params } = loadModel(ECM);
    const alphabet = alphabetFromModelJSON(JSON.parse(readFileSync(ECM, 'utf8')).alphabet) as string[];
    const dim = params.sub.getSize();
    const arr = params.sub.getMatrix().toArray() as number[][];
    const q = new Float64Array(dim * dim);
    for (let i = 0; i < dim; i++) for (let j = 0; j < dim; j++) q[i * dim + j] = arr[i][j];
    return { alphabet, q, pi: Float64Array.from(params.sub.getEqmProbs()), indel: [params.indel.lambda, params.indel.mu, params.indel.r] };
  }
  const [q, pi] = JSON.parse(mod.engine_builtin_protein_matrix!(model)) as [number[], number[]];
  return { alphabet: PAML_AA, q: Float64Array.from(q), pi: Float64Array.from(pi) };
}

// run_mcmc_minimal weight order: [scale, slide, branch, node, align, spr, reattachMtm]; native binary defaults.
const WDEFAULT: number[] = [2, 3, 3, 3, 5, 0, 4];
const WFLAGS = ['--weight-scale', '--weight-slide', '--weight-branch', '--weight-node', '--weight-align', '--weight-spr', '--weight-spra-pendant-mtm'];

type Case = { name: string; model: string; newick: string; rows: [string, string][]; n: number; seed: number;
  weights?: number[]; gammaK?: number; gtr?: boolean; raser?: boolean; gyOmega?: boolean };

// Subset of native-cli-parity's fixtures: base DNA-4 (all 7 moves + reattachMtm likelihood attach), protein
// base + +Γ (mixture), GTR (substitution owner: freq+exch block-Gibbs), raser (ν/α term-ops).
const CASES: Case[] = [
  { name: 'DNA-4 jc69 n=40 seed=7 (all moves)', model: 'jc69', newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
    rows: [['A', 'ACGTACGTAC'], ['B', 'ACG-ACG-AC'], ['C', 'ACGTA-GTAC'], ['D', 'AC-TACGTAC']], n: 40, seed: 7 },
  { name: 'protein-4 LG n=40 seed=321', model: 'lg', newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
    rows: [['A', 'ACDEFGHIK'], ['B', 'AC-EFAGIK'], ['C', 'ADDE-FHIK'], ['D', 'ACE-FGHIK']], n: 40, seed: 321 },
  { name: 'protein-4 LG --gamma 4 n=40 seed=717', model: 'lg', newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
    rows: [['A', 'ACDEFGHIK'], ['B', 'AC-EFAGIK'], ['C', 'ADDE-FHIK'], ['D', 'ACE-FGHIK']], n: 40, seed: 717, gammaK: 4 },
  { name: 'protein-4 LG --gtr n=50 seed=909', model: 'lg', newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
    rows: [['A', 'ACDEFGHIK'], ['B', 'AC-EFAGIK'], ['C', 'ADDE-FHIK'], ['D', 'ACE-FGHIK']], n: 50, seed: 909, gtr: true },
  { name: 'protein-4 LG --sample-raser n=50 seed=313', model: 'lg', newick: '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
    rows: [['A', 'ACDEFGHIK'], ['B', 'AC-EFAGIK'], ['C', 'ADDE-FHIK'], ['D', 'ACE-FGHIK']], n: 50, seed: 313, raser: true, weights: [1, 1, 0, 0, 0, 0, 0] },
  // CODON ecm-rest + --sample-gy-omega × reattachMtm (K=4): the align-PROPOSAL base generator is the ECM
  // model Q (a sub factorOverride ⇒ the realign proposal scores under `params.sub`, NOT the sampled GY94),
  // so the native binary MUST load the FULL ECM Q + the model's indel rates (the #132-class fix:
  // load_codon_model_file previously returned a dummy ZERO Q + None indel ⇒ native's realign proposal ran
  // under exp(0)=I + the modelless default λ/μ/r, diverging from the TS CLI).  WDEFAULT weights fire
  // reattachMtm K=4 (≥ kStar(6)=3 ⇒ the carried-CLV edge-peel realign path) at a 61-state alphabet — the
  // exact path the native-vs-TS bit-identity bug lived in.  Matched by construction (loadModel on both sides).
  { name: 'codon ecm-rest --sample-gy-omega n=60 seed=42 (reattachMtm K=4)', model: 'codon-ecm',
    newick: '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;',
    rows: [['A', 'TTTGGGAAACCCGAT'], ['B', 'TTCGGAAAGCCCGAC'], ['C', 'TTAGGGAATCCGGAT'], ['D', 'CTTGGGAAACCAGAA']],
    n: 60, seed: 42, gyOmega: true },
];

// INC-O3c: a 6-taxon × 120-column protein fixture whose edge-peel work proxy (120·a=2400) crosses the native
// EDGE_PEEL_PAR_MIN_WORK threshold (2048), so the NATIVE binary AUTO-SELECTS the rayon-parallel edge-peel
// (the smaller fixtures above stay sequential).  Native-parallel must be per-move-identical to single-threaded
// wasm — the direct cross-tier proof the parallelisation is bit-neutral AND that the production auto-threshold
// path works.  Deterministic rows (a sparse gap pattern so columns vary); all exactly 120 chars (aligned).
function bigProteinCase(): Case {
  const AA = 'ACDEFGHIKLMNPQRSTVWY';
  const rows: [string, string][] = [];
  for (let i = 0; i < 6; i++) {
    let r = '';
    for (let j = 0; j < 120; j++) {
      r += (i * 131 + j * 71 + ((i + 1) * (j + 3)) % 97) % 1000 < 60 ? '-' : AA[(i * 7 + j * 3 + (i * j) % 5) % 20];
    }
    rows.push([String.fromCharCode(65 + i), r]);
  }
  return {
    name: 'protein-6 len120 n=24 seed=55 (native auto rayon-parallel edge-peel ≥ work threshold)', model: 'lg',
    newick: '(((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R:0.4,(E:0.7,F:0.9)S:0.6)T;', rows, n: 24, seed: 55,
  };
}
CASES.push(bigProteinCase());

/** Build the NativeRunConfig the native binary assembles from the matched flags (raw effective weights). */
function buildCfg(mod: Mod, cse: Case): { cfg: Record<string, unknown>; q: Float64Array; pi: Float64Array } {
  const w = cse.weights ?? WDEFAULT;
  const { q, pi, indel } = resolveModel(mod, cse.model);
  // Codon --sample-gy-omega uses the model's OWN TKF92 indel rates (loadModel: insrate/delrate→μ/insextprob),
  // NOT the native modelless default (0.05/0.06/0.4) — mirror the binary (resolve_model_with_rates returns Some).
  const [lam, muR, rR] = indel ?? [0.05, 0.06, 0.4];
  const base: Record<string, unknown> = {
    lambda: lam, mu: muR, r: rR, seed: cse.seed, n: cse.n,
    w_tree_scale: w[0], w_branch_slide: w[1], w_align_branch: w[2], w_align_node: w[3],
    w_align_subtree: w[4], w_prune_graft: w[5], w_reattach_mtm: w[6],
    reattach_attach_beta: 0.1, // native mcmc default: --reattach-attach likelihood β=0.1
    indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
    has_gamma: !!cse.gammaK, gamma_k: cse.gammaK ?? 0, w_gamma_alpha: cse.gammaK ? 1 : 0,
    gamma_alpha_sigma: cse.gammaK ? 0.3 : 0, gamma_alpha_prior_rate: cse.gammaK ? 1 : 0,
    has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
    gtr: null, raser: null, mutsel: null, gy94: null,
  };
  if (cse.gtr) {
    const rm = denseRateMatrixFromJSON(buildBuiltInMatrix(cse.model as 'lg'));
    const { exchangeabilities, frequencies } = gtrParamsFromRateMatrix(rm);
    base.gtr = { exch: exchangeabilities, freq: frequencies, normalize: true, w_freq: 1, freq_k: 4, freq_s: 80, a_pi: 1, w_exch: 0, exch_k: 8, a_rho: 1, b_rho: 1 };
  }
  if (cse.raser) {
    base.raser = { base_q: Array.from(q), base_pi: Array.from(pi), m: 4, nu: 1.0, alpha: 1.0, sample_alpha: false, sigma: 0.3,
      w_nu: 1.0, w_alpha: 0.0, nu_shape: 1.0, nu_rate: 1.0, alpha_shape: 2.0, alpha_rate: 1.0 };
  }
  if (cse.gyOmega) {
    // Mirror the native Gy94ModelWire for --sample-gy-omega (commands/mcmc.rs): ω/κ fixed init 0.4/2,
    // codon_freqs = the model eqm (= pi), σ 0.3, ω~Γ(1,1)/κ~Γ(2,1); κ NOT sampled (sample_kappa false,
    // w_kappa default 1.0 is moot).  The resident GY94 is rebuilt from these; `q` (the base ECM Q) is scorer_q.
    base.gy94 = { omega: 0.4, kappa: 2.0, codon_freqs: Array.from(pi), normalize: true, w_omega: 1.0, w_kappa: 1.0,
      sample_kappa: false, sigma: 0.3, omega_shape: 1.0, omega_rate: 1.0, kappa_shape: 2.0, kappa_rate: 1.0 };
  }
  return { cfg: base, q, pi };
}

/** The native binary's `-m` argument for a Case (a built-in name, or the ecm-rest.json path for codon). */
function modelArg(cse: Case): string { return cse.model === 'codon-ecm' ? ECM : cse.model; }

/** The matched native-binary flags (mirror native-cli-parity's wArgs). */
function nativeFlags(cse: Case): string[] {
  const args = ['--class-weight-topology', '1'];
  if (cse.weights) args.push(...cse.weights.flatMap((v, i) => [WFLAGS[i], String(v)]));
  if (cse.gammaK) args.push('--gamma', String(cse.gammaK));
  if (cse.gtr) args.push('--gtr');
  if (cse.raser) args.push('--sample-raser');
  if (cse.gyOmega) args.push('--sample-gy-omega');
  return args;
}

const mod = getWasmModuleSync() as unknown as Mod | null;
const ready = !!(mod?.engine_run_mcmc_native_trajectory_hash && mod.engine_parse_tree_and_msa
  && mod.engine_suppress_degree2_nodes && mod.engine_builtin_protein_matrix) && existsSync(BIN);

(ready ? describe : describe.skip)(`INC-O0b native==wasm per-move trajectory hash (${existsSync(BIN) ? 'bin ok' : 'NO BIN'})`, () => {
  for (const cse of CASES) {
    test(cse.name, () => {
      const dir = mkdtempSync(join(tmpdir(), 'evm-traj-'));
      const stoIn = join(dir, 'in.sto');
      const stoOut = join(dir, 'out.sto');
      const hashFile = join(dir, 'traj.hex');
      const body = cse.rows.map(([nm, sq]) => `${nm} ${sq}`).join('\n');
      writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${cse.newick}\n${body}\n//\n`);

      // (1) Native binary → write the trajectory digest.
      execFileSync(BIN, ['--reproducible', 'mcmc', '--input', stoIn, '-o', stoOut, '-m', modelArg(cse),
        '--iterations', String(cse.n), '--seed', String(cse.seed), ...nativeFlags(cse), '--trajectory-hash', hashFile]);
      const nativeHex = readFileSync(hashFile, 'utf8').trim();
      expect(nativeHex).toMatch(/^[0-9a-f]{16}$/);

      // (2) Wasm → the SAME digest over run_mcmc_native with the matched config.  Mirror the binary's
      //     Mode-1 ingest: parse → suppressDegree2Nodes (all fixtures are rooted-binary) → run.
      const alphabet = resolveModel(mod!, cse.model).alphabet;
      let histJson = mod!.engine_parse_tree_and_msa!(cse.newick, JSON.stringify(cse.rows), JSON.stringify(alphabet), '-');
      expect(histJson.startsWith('{"err"')).toBe(false);
      histJson = mod!.engine_suppress_degree2_nodes!(histJson);
      expect(histJson.startsWith('{"err"')).toBe(false);
      const { cfg, q, pi } = buildCfg(mod!, cse);
      const wasmHex = mod!.engine_run_mcmc_native_trajectory_hash!(histJson, q, pi, JSON.stringify(cfg));
      expect(wasmHex.startsWith('{"err"')).toBe(false);

      // (3) native == wasm per-move (the whole trajectory collapses to one scalar across both build targets).
      expect(nativeHex).toBe(wasmHex);
    }, 60000);
  }
});
