//! calibrate-weights (I7) — native port of `ts/calibrate-weights.ts` + the `ts/cli/evolmoves.ts`
//! `calibrate-weights` handler.  Tune the cross-class TOPOLOGY move-weight `C_topology` by TOPOLOGY
//! trace-ESS over a grid of pilot chains, BYTE-FOR-BYTE identical to the TS CLI.
//!
//! The pilot chain is `DEFAULT_PILOT_MOVE_WEIGHTS` ({alignSubtree:1, alignBranch:3, alignNode:3,
//! pruneGraftAlign:1, pruneGraft:0, nni:1, branchSlide:1, treeScale:1}, subtreeExpansionProb:0.6) with
//! `classWeights:{topology:g}`.  TS applies classWeights as the plain per-move product `w_i = m_i·C_class`
//! (mcmc-runner.ts:4082), so we reproduce it EXACTLY by pre-multiplying the TOPOLOGY-class moves'
//! weights (pruneGraftAlign/pruneGraft/nni) by `g` and handing the effective vector to the
//! already-bit-identical `run_mcmc_native` (NativeRunConfig's per-move weights).
//!
//! Objective = topology trace-ESS (long-term mixing), frozen-guarded (a ≤1-distinct-topology chain scores
//! 0); ESJD (windowed RF²) + topology acceptance% are DIAGNOSTIC columns.  Fixtures come from a reference
//! alignment (BioNJ warm-start) or a forward model simulation (random tree → simulate → BioNJ warm-start).

use crate::numerics::detm::DetMath;
use crate::engine::{
    build_msa_columns, calib_bionj_history_data, calib_topo_bipartitions, run_mcmc_native, HistoryData,
    NativeRunConfig,
};
use crate::numerics::rng::MersenneTwister;
use crate::runner::AcceptanceSummary;
use crate::analysis::simulator::simulate_history_capped;
use crate::analysis::trace_diag::{distinct_topology_count_sigs, topo_dist, topology_trace_ess, HistSig};
use crate::tree::{make_branch_key, BranchKey, Node};
use rustc_hash::{FxHashMap, FxHashSet};

/// A ready-to-run calibration fixture: a BioNJ warm-start start state (as canonical `HistoryData`) + its
/// model (dense Q as flat row-major + A×A rows + π + indel rates).
pub struct CalibFixture {
    pub name: String,
    pub data: HistoryData,
    pub q_flat: Vec<f64>,
    pub q_rows: Vec<Vec<f64>>,
    pub pi: Vec<f64>,
    pub lambda: f64,
    pub mu: f64,
    pub r: f64,
}

/// One grid point's averaged pilot outcome (port of `CalibGridPoint`).
#[derive(Clone)]
pub struct GridPoint {
    pub topology_weight: f64,
    pub topo_ess: f64,
    pub topo_esjd: f64,
    pub topo_accept: f64,
    pub frozen_frac: f64,
}

pub struct CalibResult {
    pub ranked: Vec<GridPoint>,
    pub best_idx: usize,
    pub optimum_at_edge: bool,
    pub n_fixtures: usize,
    pub iterations: usize,
    pub reps: usize,
}

/// The TOPOLOGY-class move NAMES (TS `TOPOLOGY_MOVES` = MODE1 ∪ MODE2_NATIVE, mcmc-runner.ts:1684/1693),
/// used BOTH to attribute the acceptance% diagnostic AND to pick which pilot move weights get the ×`g`
/// classWeight multiplier.  Keys match `runner::builtin_move_name`.
const TOPOLOGY_MOVE_NAMES: &[&str] = &[
    "pruneGraftAlign", "pruneGraft", "nniAlign", "nni", "slideNode", "slideNodeAlign", "reattachMtm",
    "batchReattach", "tkfdpTopology", "timeValidSlide", "timeValidSlideMtm",
];

// ---------------------------------------------------------------------------------------------
// Fixture builders
// ---------------------------------------------------------------------------------------------

/// Port of `encodeAlignedRows` (ts/calibrate-weights.ts): gapped rows (name → string) → the
/// (names, sequences, colAssignments, nCols) triple.  Skips gap `-`/`.` and any char not in `alphabet`
/// (X/*/ambiguity, like TS).  `alphabet` is single-char tokens (DNA/protein).
fn encode_aligned_rows(
    rows: &[(String, String)],
    alphabet: &[String],
) -> (Vec<String>, Vec<Vec<u32>>, Vec<Vec<u32>>, u32) {
    let mut sym_to_idx: FxHashMap<char, u32> = FxHashMap::default();
    for (i, a) in alphabet.iter().enumerate() {
        if let Some(c) = a.chars().next() {
            sym_to_idx.insert(c, i as u32);
        }
    }
    let mut names = Vec::new();
    let mut sequences = Vec::new();
    let mut col_assignments = Vec::new();
    let mut n_cols: u32 = 0;
    for (name, row) in rows {
        let chars: Vec<char> = row.chars().collect();
        if chars.len() as u32 > n_cols {
            n_cols = chars.len() as u32;
        }
        let mut residues: Vec<u32> = Vec::new();
        let mut cols: Vec<u32> = Vec::new();
        for (k, &c) in chars.iter().enumerate() {
            if c == '-' || c == '.' {
                continue;
            }
            match sym_to_idx.get(&c) {
                Some(&idx) => {
                    residues.push(idx);
                    cols.push(k as u32);
                }
                None => continue, // unknown / ambiguity char — skipped in the guide (TS parity)
            }
        }
        names.push(name.clone());
        sequences.push(residues);
        col_assignments.push(cols);
    }
    (names, sequences, col_assignments, n_cols)
}

/// Port of `referenceFixture`: an aligned reference (name → gapped row) → a BioNJ-warm-start fixture.
/// Requires ≥3 sequences (a non-trivial topology).
#[allow(clippy::too_many_arguments)]
pub fn reference_fixture(
    name: &str,
    rows: &[(String, String)],
    alphabet: &[String],
    q_flat: &[f64],
    q_rows: &[Vec<f64>],
    pi: &[f64],
    lambda: f64,
    mu: f64,
    r: f64,
) -> Result<CalibFixture, String> {
    let (names, sequences, col_assignments, n_cols) = encode_aligned_rows(rows, alphabet);
    if names.len() < 3 {
        return Err(format!("referenceFixture({name}): need >= 3 sequences for a non-trivial topology"));
    }
    let data = calib_bionj_history_data(&sequences, &col_assignments, n_cols, &names, lambda, mu, r, q_rows, pi);
    Ok(CalibFixture {
        name: name.to_string(),
        data,
        q_flat: q_flat.to_vec(),
        q_rows: q_rows.to_vec(),
        pi: pi.to_vec(),
        lambda,
        mu,
        r,
    })
}

/// Port of `randomBifurcatingTree` (ts/calibrate-weights.ts): a random unrooted bifurcating tree on
/// `n_leaves` (leaves 0..n-1, internals n..2n-2, root = 2n-2).  Returns the edges in tree-Set INSERTION
/// order as canonical `[lo,hi]` (== TS `for (const bk of tree) parseBranch(bk)`; the order `simulate_history`
/// + the Exp-branch-length loop iterate), the per-id node names (`L{i}` leaves, `I{i-n}` internals), and the
/// root.  Draw order: per merge, `floor(rng()*len)` twice (with splice).
fn random_bifurcating_tree(rng: &mut MersenneTwister, n_leaves: usize) -> (Vec<[Node; 2]>, Vec<String>, Node) {
    let mut active: Vec<Node> = (0..n_leaves as Node).collect();
    let mut ordered: Vec<[Node; 2]> = Vec::new();
    let mut next_internal = n_leaves as Node;
    while active.len() > 1 {
        let i = (rng.random() * active.len() as f64).floor() as usize;
        let ni = active.remove(i);
        let j = (rng.random() * active.len() as f64).floor() as usize;
        let nj = active.remove(j);
        let parent = next_internal;
        next_internal += 1;
        // tree.add(makeBranchKey(ni,parent)); tree.add(makeBranchKey(nj,parent)) — insertion order,
        // canonical [lo,hi] (parseBranch of the packed key).
        ordered.push(canon_edge(ni, parent));
        ordered.push(canon_edge(nj, parent));
        active.push(parent);
    }
    let root = active[0];
    let n_internal = next_internal as usize;
    let mut names: Vec<String> = vec![String::new(); n_internal];
    for i in 0..n_leaves {
        names[i] = format!("L{i}");
    }
    for i in n_leaves..n_internal {
        names[i] = format!("I{}", i - n_leaves);
    }
    (ordered, names, root)
}

#[inline]
fn canon_edge(a: Node, b: Node) -> [Node; 2] {
    if a < b {
        [a, b]
    } else {
        [b, a]
    }
}

/// Port of `leafRowsFromHistory`: recover the aligned (gapped) leaf rows from a simulated `HistoryData`.
/// Leaves = the nodes present in `seqs` (the simulator stores only leaf sequences), sorted ascending;
/// each row walks the MSA columns emitting `alphabet[seq[cursor++]]` on presence else `-`.
fn leaf_rows_from_history(
    truth: &HistoryData,
    alphabet: &[String],
    names_by_id: &[String],
) -> Vec<(String, String)> {
    let cols = build_msa_columns(truth);
    let seq_of: FxHashMap<Node, &Vec<u32>> = truth.seqs.iter().map(|(n, s)| (*n, s)).collect();
    let mut leaves: Vec<Node> = truth.seqs.iter().map(|(n, _)| *n).collect();
    leaves.sort_unstable();
    let mut rows = Vec::with_capacity(leaves.len());
    for leaf in leaves {
        let name = names_by_id
            .get(leaf as usize)
            .cloned()
            .unwrap_or_else(|| format!("L{leaf}"));
        let seq = seq_of[&leaf];
        let mut cursor = 0usize;
        let mut out = String::with_capacity(cols.len());
        for col in &cols {
            let present = col.iter().any(|&(n, _)| n == leaf);
            if present {
                out.push_str(&alphabet[seq[cursor] as usize]);
                cursor += 1;
            } else {
                out.push('-');
            }
        }
        rows.push((name, out));
    }
    rows
}

/// Port of `simulateFixture`: random tree + i.i.d. Exp(1/branchScale) branch lengths → `SimulateHistory` →
/// BioNJ-warm-start the simulated leaves.  Threads ONE `rng` (randomBifurcatingTree → Exp loop →
/// simulate) exactly as TS (one continuous stream).
#[allow(clippy::too_many_arguments)]
pub fn simulate_fixture(
    name: &str,
    n_leaves: usize,
    alphabet: &[String],
    q_flat: &[f64],
    q_rows: &[Vec<f64>],
    pi: &[f64],
    lambda: f64,
    mu: f64,
    r: f64,
    rng: &mut MersenneTwister,
    branch_scale: f64,
    max_seq_length: usize,
) -> Result<CalibFixture, String> {
    if n_leaves < 3 {
        return Err(format!("simulateFixture({name}): need >= 3 leaves"));
    }
    let (edges, names_by_id, root) = random_bifurcating_tree(rng, n_leaves);
    // Exp(1/branchScale) via `-branchScale * ln(1 - rng())`, iterating edges in tree-insertion order.
    let mut bl: FxHashMap<BranchKey, f64> = FxHashMap::default();
    for e in &edges {
        let u = rng.random();
        bl.insert(make_branch_key(e[0], e[1]), -branch_scale * (1.0 - u).dln());
    }
    // max_attempts = 1000 == TS SimulateHistory default `maxResampleAttempts` (ts/simulator.ts:381).
    let truth =
        simulate_history_capped(rng, &edges, &bl, root, lambda, mu, r, q_flat, pi, Some(max_seq_length), 1000);
    let rows = leaf_rows_from_history(&truth, alphabet, &names_by_id);
    reference_fixture(name, &rows, alphabet, q_flat, q_rows, pi, lambda, mu, r)
}

// ---------------------------------------------------------------------------------------------
// Pilot chain + metrics
// ---------------------------------------------------------------------------------------------

/// Run one pilot chain for grid point `g` on fixture `fx` with `seed`, returning
/// `(topoESS_guarded, topoESJD, accepted, proposed, frozen)`.
fn run_pilot(fx: &CalibFixture, g: f64, iterations: usize, seed: u32) -> (f64, f64, u32, u32, bool) {
    let burn_in = (iterations as f64 * 0.2).floor() as usize;
    // Effective weights w_i = m_i · C_class: alignment / branchLength classes ×1; topology ×g.
    let cfg = NativeRunConfig {
        lambda: fx.lambda,
        mu: fx.mu,
        r: fx.r,
        seed,
        n: iterations,
        w_align_subtree: 1.0,
        w_align_branch: 3.0,
        w_align_node: 3.0,
        w_prune_graft_align: g, // pruneGraftAlign m_i=1 × C_topology=g
        w_prune_graft: 0.0,     // pruneGraft m_i=0 × g = 0
        w_nni: g,               // nni m_i=1 × C_topology=g
        w_branch_slide: 1.0,
        w_tree_scale: 1.0,
        subtree_expansion_prob: 0.6,
        record_trace: true,
        thinning: 1,
        burn_in,
        alphabet: Vec::new(), // no gaps-as-missing ⇒ obs-table not built ⇒ alphabet unused
        beta_power: 1.0, // F4.4: Default::default() gives 0.0 (f64) which would ZERO the likelihood; the
                         // untempered chain needs β=1 (the serde default is nrc_one=1.0, but `..Default`
                         // uses the derive's f64 default — this MUST be set explicitly).
        // S30/S31/S35 footgun fields — derive-Default gives the wrong type-zeros (band_width 0 ⇒ NaN forward;
        // caps 0; realign_only false), so set them to the serde defaults (= the pre-wiring hardcodes).  A chain
        // runs here, so this is load-bearing (calibrate-weights uses the default reattachMtm/align move set).
        band_width: f64::INFINITY, local_envelope: false, minimal_realign_envelope: false, realign_only_when_necessary: true,
        scale_bound: 0.1, max_internal_seq_len_ratio: 2.0, max_seq_length: f64::INFINITY, max_branch_length: f64::INFINITY,
        pendant_tries: 4, pendant_sigma: 0.0, slide_reach: f64::INFINITY, slide_decay: 1.0, slice_width: 1.0, slice_steps: 10,
        w_batch_reattach: 0.0, bmtr_candidates: 32, bmtr_external: "carried".to_string(), bmtr_reach: f64::INFINITY,
        bmtr_realign: true, bmtr_beta: 0.1,
        ..Default::default()
    };
    let out = run_mcmc_native(&fx.data, &fx.q_flat, &fx.pi, cfg);
    let sigs: Vec<HistSig> = out
        .sampled_histories
        .iter()
        .map(|rec| HistSig { topo: calib_topo_bipartitions(&rec.edges), aln: FxHashSet::default() })
        .collect();
    let n = sigs.len();
    let distinct = distinct_topology_count_sigs(&sigs);
    let frozen = distinct <= 1;
    // topologyTraceESS: distanceTraceESS over RF, opts.maxLag = floor(N/3) (distance_trace_ess clamps
    // max(2, min(maxLag, N/2)) identically to TS).
    let ess = topology_trace_ess(&sigs, n / 3);
    let ess_val = if frozen { 0.0 } else { ess };
    let esjd = if n >= 2 { windowed_rf_esjd(&sigs, 8) } else { 0.0 };
    let (acc, prop) = topology_acceptance(&out.acceptance);
    (ess_val, esjd, acc, prop, frozen)
}

/// Port of `computeWindowedMSD(samples, {weights:[1,0,0], window}).rfSq` → its mean (the topology ESJD
/// diagnostic): for each `t`, the mean over the backward window `[t-window, t)` of squared RF distance;
/// `esjd = mean_t rfSq[t]` (rfSq[t]=0 where the window is empty, e.g. t=0).
fn windowed_rf_esjd(sigs: &[HistSig], window: usize) -> f64 {
    let n = sigs.len();
    let mut sum_rfsq = 0.0f64;
    for t in 0..n {
        let lo = t.saturating_sub(window);
        let mut c_rf = 0.0f64;
        let mut cnt = 0usize;
        for s in lo..t {
            let rf = topo_dist(&sigs[t].topo, &sigs[s].topo); // raw split-symdiff count == rfFromSig
            c_rf += rf * rf;
            cnt += 1;
        }
        if cnt > 0 {
            sum_rfsq += c_rf / cnt as f64;
        }
    }
    sum_rfsq / n as f64
}

/// Sum `[accepted, proposed]` over every TOPOLOGY-class builtin present in the acceptance counts
/// (port of `topologyAcceptance`).
fn topology_acceptance(acc: &AcceptanceSummary) -> (u32, u32) {
    let mut accepted = 0u32;
    let mut proposed = 0u32;
    for name in TOPOLOGY_MOVE_NAMES {
        if let Some(c) = acc.builtin.get(*name) {
            accepted += c[0];
            proposed += c[1];
        }
    }
    (accepted, proposed)
}

/// Port of `calibrateWeights`: the grid loop over `C_topology` × fixtures × reps (seed PAIRED across grid
/// points as `seed0 + fi*100000 + rep*1000`), scoring each pilot by topology trace-ESS (frozen ⇒ 0), then
/// ranking grid points best-objective-first.
pub fn calibrate(fixtures: &[CalibFixture], grid: &[f64], iterations: usize, reps: usize, seed0: u32) -> CalibResult {
    let mut ranked: Vec<GridPoint> = Vec::with_capacity(grid.len());
    for &g in grid {
        let mut esjd_sum = 0.0f64;
        let mut ess_sum = 0.0f64;
        let mut acc_acc = 0u32;
        let mut acc_prop = 0u32;
        let mut frozen_sum = 0usize;
        let mut n = 0usize;
        for (fi, fx) in fixtures.iter().enumerate() {
            for rep in 0..reps {
                let seed = seed0 + (fi as u32) * 100000 + (rep as u32) * 1000;
                let (ess_val, esjd, acc, prop, frozen) = run_pilot(fx, g, iterations, seed);
                esjd_sum += esjd;
                ess_sum += ess_val;
                frozen_sum += if frozen { 1 } else { 0 };
                acc_acc += acc;
                acc_prop += prop;
                n += 1;
            }
        }
        ranked.push(GridPoint {
            topology_weight: g,
            topo_ess: ess_sum / n as f64,
            topo_esjd: esjd_sum / n as f64,
            topo_accept: if acc_prop > 0 { acc_acc as f64 / acc_prop as f64 } else { 0.0 },
            frozen_frac: frozen_sum as f64 / n as f64,
        });
    }
    // Objective = topology trace-ESS; stable descending sort (TS Array.sort b.ess - a.ess, which V8
    // implements stably for the grid sizes here).
    let mut order: Vec<usize> = (0..ranked.len()).collect();
    order.sort_by(|&a, &b| {
        ranked[b].topo_ess.partial_cmp(&ranked[a].topo_ess).unwrap_or(std::cmp::Ordering::Equal)
    });
    let ranked_sorted: Vec<GridPoint> = order.into_iter().map(|i| ranked[i].clone()).collect();
    let grid_max = grid.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let best_weight = ranked_sorted[0].topology_weight;
    let optimum_at_edge = best_weight == grid_max && grid.len() > 1;
    CalibResult {
        ranked: ranked_sorted,
        best_idx: 0,
        optimum_at_edge,
        n_fixtures: fixtures.len(),
        iterations,
        reps,
    }
}

// ---------------------------------------------------------------------------------------------
// Rendering (byte-for-byte vs the TS CLI stdout + the --emit-weights JSON)
// ---------------------------------------------------------------------------------------------

/// `toFixed(d)` == JS `Number.prototype.toFixed` for the non-negative finite values here.
fn to_fixed(x: f64, d: usize) -> String {
    format!("{:.*}", d, x)
}

/// Left-pad to width `w` with spaces (JS `padStart`).
fn pad_start(s: &str, w: usize) -> String {
    if s.len() >= w {
        s.to_string()
    } else {
        format!("{}{}", " ".repeat(w - s.len()), s)
    }
}

/// JS `Number.toString()` for a finite value: integers print without a decimal point (`2`), non-integers
/// in the shortest round-trip form.  Used for `best.topologyWeight` in the stdout + the emit-JSON.
fn js_number(x: f64) -> String {
    if x == x.trunc() && x.abs() < 1e15 {
        format!("{}", x as i64)
    } else {
        let mut s = format!("{x}");
        if s.contains('e') {
            // Rust default exponential differs from JS; the grid values never hit this range.
            s = format!("{x:.15}");
        }
        s
    }
}

/// The stdout ranked table + "Best:" line + optional edge warning, byte-for-byte as the TS CLI
/// (ts/cli/evolmoves.ts:2938).
pub fn render_table(res: &CalibResult) -> String {
    let mut out = String::new();
    out.push_str("\nC_topology   topoESS   (esjd)   accept%   frozen%\n");
    for p in &res.ranked {
        out.push_str(&format!(
            "{}   {}   {}   {}   {}\n",
            pad_start(&to_fixed(p.topology_weight, 2), 9),
            pad_start(&to_fixed(p.topo_ess, 1), 6),
            pad_start(&to_fixed(p.topo_esjd, 3), 6),
            pad_start(&to_fixed(p.topo_accept * 100.0, 1), 6),
            pad_start(&to_fixed(p.frozen_frac * 100.0, 0), 6),
        ));
    }
    let best = &res.ranked[res.best_idx];
    out.push_str(&format!(
        "\nBest: C_topology = {} (topology trace-ESS {})\n",
        js_number(best.topology_weight),
        to_fixed(best.topo_ess, 1)
    ));
    if res.optimum_at_edge {
        out.push_str("WARNING: optimum at the grid edge — widen --grid to confirm the peak.\n");
    }
    out
}

/// The `--emit-weights` JSON (port of `calibratedWeightsArtifact` + `JSON.stringify(..., null, 2) + '\n'`).
/// Key order: classWeights, moveWeights, objective, note.  moveWeights = DEFAULT_PILOT_MOVE_WEIGHTS.
pub fn render_emit_weights(res: &CalibResult) -> String {
    let best = &res.ranked[res.best_idx];
    let note = format!(
        "Calibrated by topology trace-ESS over {} fixture(s), {} iters × {} reps. Best C_topology={} (topoESS {}, esjd {}).{}",
        res.n_fixtures,
        res.iterations,
        res.reps,
        js_number(best.topology_weight),
        to_fixed(best.topo_ess, 1),
        to_fixed(best.topo_esjd, 3),
        if res.optimum_at_edge { " WARNING: optimum at grid edge — widen the grid." } else { "" },
    );
    let note_json = json_string(&note);
    let w = js_number(best.topology_weight);
    // 2-space indent, JS JSON.stringify key/number formatting.
    format!(
        "{{\n  \"classWeights\": {{\n    \"topology\": {w}\n  }},\n  \"moveWeights\": {{\n    \"alignSubtree\": 1,\n    \"alignBranch\": 3,\n    \"alignNode\": 3,\n    \"pruneGraftAlign\": 1,\n    \"pruneGraft\": 0,\n    \"nni\": 1,\n    \"branchSlide\": 1,\n    \"treeScale\": 1\n  }},\n  \"objective\": \"topology-ess\",\n  \"note\": {note_json}\n}}\n"
    )
}

/// JSON-encode a string (JS `JSON.stringify` of a string): wrap in quotes, escape `\` `"` and control chars.
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
