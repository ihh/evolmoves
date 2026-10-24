//! F2.7 ModelFinder-style model-selection sweep — native-CLI port of `ts/model-finder.ts`.
//!
//! A selection UTILITY (not a sampler): for a FIXED alignment, fit a menu of substitution models × rate
//! schemes on ONE shared BioNJ guide tree (`crate::engine::mf_build_guide`), and rank them by an
//! information criterion (AIC/AICc/BIC).  BYTE-FOR-BYTE identical to the TS CLI `model-finder` subcommand.
//!
//! This module is the PURE orchestration (menu, golden-section coordinate descent, mixture likelihood
//! assembly, IC, sweep, render); the guide-tree build + the per-column Felsenstein peel live in
//! `crate::engine` (they need the private `History`/`build_msa`/`build_felsenstein_params` machinery).
//!
//! Float-op order is the byte-identity hazard: `golden_min` reproduces TS `goldenMin` site-for-site; the
//! mixture `logSumExp` folds gamma categories in order (k=0..K-1) then the +I class, matching TS; exp/log
//! route through `crate::numerics::detm::DetMath` (fdlibm == TS `Util.exp`/`Util.log`).  Numeric formatting uses
//! Rust `{:.3}` == JS `.toFixed(3)` for IC-scale values (the pp/consensus/score-msa precedent).

use crate::numerics::detm::DetMath;
use crate::engine::{mf_build_guide, MfGuide};

// ============================================================================
// Small numeric helpers (ports of logSumExp2 / logSumExpArr)
// ============================================================================

fn log_sum_exp2(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).dexp() + (b - m).dexp()).dln()
}

// ============================================================================
// Information criteria
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Ic {
    Aic,
    Aicc,
    Bic,
}

impl Ic {
    fn upper(self) -> &'static str {
        match self {
            Ic::Aic => "AIC",
            Ic::Aicc => "AICC",
            Ic::Bic => "BIC",
        }
    }
    fn lower(self) -> &'static str {
        match self {
            Ic::Aic => "aic",
            Ic::Aicc => "aicc",
            Ic::Bic => "bic",
        }
    }
    pub fn parse(s: &str) -> Result<Ic, String> {
        match s {
            "aic" => Ok(Ic::Aic),
            "aicc" => Ok(Ic::Aicc),
            "bic" => Ok(Ic::Bic),
            _ => Err(format!("model-finder: unknown information criterion '{s}' (aic|aicc|bic)")),
        }
    }
}

/// `AIC = 2k − 2lnL`; `AICc = AIC + 2k(k+1)/(n−k−1)` (→AIC if n−k−1 ≤ 0); `BIC = k·ln(n) − 2lnL`.
fn compute_ic(ic: Ic, log_l: f64, k: usize, n: usize) -> f64 {
    let kf = k as f64;
    let nf = n as f64;
    let aic = 2.0 * kf - 2.0 * log_l;
    match ic {
        Ic::Aic => aic,
        Ic::Aicc => {
            let denom = nf - kf - 1.0;
            if denom > 0.0 {
                aic + (2.0 * kf * (kf + 1.0)) / denom
            } else {
                aic
            }
        }
        Ic::Bic => kf * nf.dln() - 2.0 * log_l,
    }
}

// ============================================================================
// Sequence type + alignment parsing
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SeqType {
    Nucleotide,
    AminoAcid,
}

impl SeqType {
    fn display(self) -> &'static str {
        match self {
            SeqType::Nucleotide => "nucleotide",
            SeqType::AminoAcid => "amino-acid",
        }
    }
    pub fn parse(s: &str) -> Result<SeqType, String> {
        match s {
            "nucleotide" => Ok(SeqType::Nucleotide),
            "amino-acid" => Ok(SeqType::AminoAcid),
            _ => Err(format!("model-finder: unknown --seq-type '{s}' (nucleotide|amino-acid)")),
        }
    }
}

const DNA_ALPHABET: [char; 4] = ['A', 'C', 'G', 'T'];
/// PAML amino-acid order, LOWERCASE (TS `pamlToJSON` emits `arndcqeghilkmfpstwyv`).
const AA_ALPHABET: [char; 20] = [
    'a', 'r', 'n', 'd', 'c', 'q', 'e', 'g', 'h', 'i', 'l', 'k', 'm', 'f', 'p', 's', 't', 'w', 'y', 'v',
];

/// Gap / blank / unknown cells skipped when reading a column (TS `isGap`: central gaps + ' ' + '?').
fn is_gap(ch: char) -> bool {
    matches!(ch, '-' | '.' | '~' | ' ' | '?')
}

/// Detect nucleotide vs amino-acid from residue content (port of `detectSeqType`).
fn detect_seq_type(rows: &[(String, String)]) -> SeqType {
    let nuc = ['A', 'C', 'G', 'T', 'U', 'N'];
    let mut total = 0usize;
    let mut nuc_count = 0usize;
    for (_, row) in rows {
        for raw in row.chars() {
            if is_gap(raw) {
                continue;
            }
            let c = raw.to_ascii_uppercase();
            total += 1;
            if nuc.contains(&c) {
                nuc_count += 1;
            }
        }
    }
    if total == 0 {
        return SeqType::Nucleotide;
    }
    if (nuc_count as f64) / (total as f64) >= 0.95 {
        SeqType::Nucleotide
    } else {
        SeqType::AminoAcid
    }
}

struct ParsedAlignment {
    names: Vec<String>,
    sequences: Vec<Vec<u32>>,
    col_assignments: Vec<Vec<u32>>,
    n_cols: u32,
    seq_type: SeqType,
}

/// Encode one gapped row → (ungapped residue indices, per-residue column index).  Unknown/ambiguous
/// residues are skipped (treated as gaps).  Port of `encodeRow`.
fn encode_row(row: &str, sym_to_idx: &std::collections::HashMap<char, u32>, is_nucleotide: bool) -> (Vec<u32>, Vec<u32>) {
    let mut residues = Vec::new();
    let mut cols = Vec::new();
    for (c, raw) in row.chars().enumerate() {
        if is_gap(raw) {
            continue;
        }
        let mut key = if is_nucleotide { raw.to_ascii_uppercase() } else { raw.to_ascii_lowercase() };
        if is_nucleotide && key == 'U' {
            key = 'T';
        }
        match sym_to_idx.get(&key) {
            Some(&idx) => {
                residues.push(idx);
                cols.push(c as u32);
            }
            None => continue,
        }
    }
    (residues, cols)
}

fn parse_alignment(rows: &[(String, String)], seq_type: SeqType) -> ParsedAlignment {
    let is_nucleotide = seq_type == SeqType::Nucleotide;
    let alphabet: Vec<char> = if is_nucleotide { DNA_ALPHABET.to_vec() } else { AA_ALPHABET.to_vec() };
    let mut sym_to_idx: std::collections::HashMap<char, u32> = std::collections::HashMap::new();
    for (i, &s) in alphabet.iter().enumerate() {
        sym_to_idx.insert(s, i as u32);
    }
    let mut names = Vec::new();
    let mut sequences = Vec::new();
    let mut col_assignments = Vec::new();
    let mut n_cols: u32 = 0;
    for (name, row) in rows {
        let (residues, cols) = encode_row(row, &sym_to_idx, is_nucleotide);
        names.push(name.clone());
        sequences.push(residues);
        col_assignments.push(cols);
        if row.chars().count() as u32 > n_cols {
            n_cols = row.chars().count() as u32;
        }
    }
    ParsedAlignment { names, sequences, col_assignments, n_cols, seq_type }
}

/// DNA base-frequency counts → simplex with a Laplace pseudocount (port of `empiricalNucFreqs`).
fn empirical_nuc_freqs(p: &ParsedAlignment) -> Vec<f64> {
    let mut counts = [1.0f64; 4];
    for seq in &p.sequences {
        for &s in seq {
            counts[s as usize] += 1.0;
        }
    }
    let tot: f64 = counts.iter().sum();
    counts.iter().map(|&c| c / tot).collect()
}

// ============================================================================
// Rate-matrix builders
// ============================================================================

/// A change is a TRANSITION iff both purine (A,G) or both pyrimidine (C,T,U) — port of
/// `isNucleotideTransition`.
fn is_nucleotide_transition(a: char, b: char) -> bool {
    let purine = |n: char| n == 'A' || n == 'G';
    let pyrimidine = |n: char| n == 'C' || n == 'T' || n == 'U';
    (purine(a) && purine(b)) || (pyrimidine(a) && pyrimidine(b))
}

/// Reversible 4×4 nucleotide `Q_ij = π_j·(transition?κ:1)`, unit-rate normalised, negative diagonal —
/// port of `buildNucleotideRateMatrix(kappa, freqs, DNA, normalize=true)`.  Returns `(q_row_major, pi)`.
fn build_nucleotide_rate_matrix(kappa: f64, freqs: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = 4usize;
    let freq_sum: f64 = freqs.iter().sum();
    let pi: Vec<f64> = freqs.iter().map(|&f| f / freq_sum).collect();
    let s_of = |i: usize, j: usize| -> f64 {
        if is_nucleotide_transition(DNA_ALPHABET[i], DNA_ALPHABET[j]) {
            kappa
        } else {
            1.0
        }
    };
    let mut q = vec![0.0f64; n * n];
    let mut mean_rate = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let rate = pi[j] * s_of(i, j);
            q[i * n + j] = rate;
            mean_rate += pi[i] * rate;
        }
    }
    if mean_rate > 0.0 {
        let inv = 1.0 / mean_rate;
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                q[i * n + j] = pi[j] * s_of(i, j) * inv;
            }
        }
    }
    // setNegativeDiagonal (j ascending — matches TS DenseRateMatrix).
    for i in 0..n {
        let mut diag = 0.0f64;
        for j in 0..n {
            if j != i {
                diag -= q[i * n + j];
            }
        }
        q[i * n + i] = diag;
    }
    (q, pi)
}

// ============================================================================
// Base-model menu
// ============================================================================

const NUC_MENU: [&str; 4] = ["JC69", "K80", "HKY85", "GTR"];
const PROTEIN_MENU: [&str; 4] = ["lg", "wag", "jtt", "dayhoff"];
const PROTEIN_DISPLAY: [(&str, &str); 4] = [("lg", "LG"), ("wag", "WAG"), ("jtt", "JTT"), ("dayhoff", "Dayhoff")];

#[derive(Clone)]
enum BaseKind {
    Jc69,
    K80,
    Hky85,
    Gtr,
    /// Fixed empirical protein matrix (q_row_major, pi).
    Protein(Vec<f64>, Vec<f64>),
}

#[derive(Clone)]
struct FreeParam {
    name: &'static str,
    /// `true` ⇒ optimise log(value) (positive scalars); `false` ⇒ optimise the value directly (bounded).
    logpos: bool,
    init: f64,
    lo: f64,
    hi: f64,
}

#[derive(Clone)]
struct BaseModelSpec {
    name: String,
    kind: BaseKind,
    params: Vec<FreeParam>,
    k_subst: usize,
    /// DNA empirical frequencies (for HKY/GTR); unused for JC69/K80/protein.
    emp: Vec<f64>,
}

impl BaseModelSpec {
    /// Build `(q_row_major, pi)` from the fitted param values — port of each spec's `buildQ`.
    fn build_q(&self, vals: &std::collections::HashMap<&'static str, f64>) -> (Vec<f64>, Vec<f64>) {
        let uniform = vec![0.25, 0.25, 0.25, 0.25];
        match &self.kind {
            BaseKind::Jc69 => build_nucleotide_rate_matrix(1.0, &uniform),
            BaseKind::K80 => build_nucleotide_rate_matrix(vals["kappa"], &uniform),
            BaseKind::Hky85 => build_nucleotide_rate_matrix(vals["kappa"], &self.emp),
            BaseKind::Gtr => {
                let exch = vec![vals["eAC"], vals["eAG"], vals["eAT"], vals["eCG"], vals["eCT"], 1.0];
                let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &self.emp, true);
                (q, self.emp.clone())
            }
            BaseKind::Protein(q, pi) => (q.clone(), pi.clone()),
        }
    }
}

fn nuc_base_specs(p: &ParsedAlignment, models: &[String]) -> Vec<BaseModelSpec> {
    let emp = empirical_nuc_freqs(p);
    let want = |m: &str| models.iter().any(|x| x.eq_ignore_ascii_case(m));
    let mut specs = Vec::new();
    if want("JC69") {
        specs.push(BaseModelSpec { name: "JC69".into(), kind: BaseKind::Jc69, params: vec![], k_subst: 0, emp: emp.clone() });
    }
    if want("K80") {
        specs.push(BaseModelSpec {
            name: "K80".into(), kind: BaseKind::K80, k_subst: 1, emp: emp.clone(),
            params: vec![FreeParam { name: "kappa", logpos: true, init: 2.0, lo: 0.05, hi: 50.0 }],
        });
    }
    if want("HKY85") {
        specs.push(BaseModelSpec {
            name: "HKY85".into(), kind: BaseKind::Hky85, k_subst: 1 + 3, emp: emp.clone(),
            params: vec![FreeParam { name: "kappa", logpos: true, init: 2.0, lo: 0.05, hi: 50.0 }],
        });
    }
    if want("GTR") {
        specs.push(BaseModelSpec {
            name: "GTR".into(), kind: BaseKind::Gtr, k_subst: 5 + 3, emp: emp.clone(),
            params: vec![
                FreeParam { name: "eAC", logpos: true, init: 1.0, lo: 0.01, hi: 100.0 },
                FreeParam { name: "eAG", logpos: true, init: 3.0, lo: 0.01, hi: 100.0 },
                FreeParam { name: "eAT", logpos: true, init: 1.0, lo: 0.01, hi: 100.0 },
                FreeParam { name: "eCG", logpos: true, init: 1.0, lo: 0.01, hi: 100.0 },
                FreeParam { name: "eCT", logpos: true, init: 3.0, lo: 0.01, hi: 100.0 },
            ],
        });
    }
    specs
}

fn protein_base_specs(models: &[String]) -> Result<Vec<BaseModelSpec>, String> {
    let mut specs = Vec::new();
    for &m in &PROTEIN_MENU {
        let disp = PROTEIN_DISPLAY.iter().find(|&&(k, _)| k == m).map(|&(_, d)| d).unwrap();
        let wanted = models.iter().any(|x| x.eq_ignore_ascii_case(disp) || x.to_ascii_lowercase() == m);
        if !wanted {
            continue;
        }
        let (q, pi) = crate::models::protein_matrices::built_in_matrix(m)?;
        specs.push(BaseModelSpec { name: disp.to_string(), kind: BaseKind::Protein(q, pi), params: vec![], k_subst: 0, emp: vec![] });
    }
    Ok(specs)
}

// ============================================================================
// Golden-section line search
// ============================================================================

/// `GOLDEN = (√5 − 1)/2` — the golden ratio reciprocal (sqrt is IEEE-exact ⇒ matches TS).
fn golden() -> f64 {
    (5.0f64.sqrt() - 1.0) / 2.0
}

/// Minimise `f` over `t ∈ [lo, hi]` by golden-section search — port of `goldenMin` (arithmetic
/// site-for-site; `iters` evaluations after the two initial probes).
fn golden_min<F: FnMut(f64) -> f64>(mut f: F, lo: f64, hi: f64, iters: usize) -> (f64, f64) {
    let g = golden();
    let mut a = lo;
    let mut b = hi;
    let mut c = b - g * (b - a);
    let mut d = a + g * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..iters {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - g * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + g * (b - a);
            fd = f(d);
        }
    }
    if fc < fd {
        (c, fc)
    } else {
        (d, fd)
    }
}

fn param_from_t(pp: &FreeParam, t: f64) -> f64 {
    if pp.logpos {
        t.dexp()
    } else {
        t
    }
}
fn param_bounds(pp: &FreeParam) -> (f64, f64) {
    if pp.logpos {
        (pp.lo.dln(), pp.hi.dln())
    } else {
        (pp.lo, pp.hi)
    }
}

// ============================================================================
// Mixture likelihood under the shared guide tree
// ============================================================================

/// Per-column invariable-site (rate-0) logL from the constant-column table + logPi (port of
/// `invariableColumnLogL`): `-∞` if varying (`-1`), `0` if unconstrained (`-2`), else `logPi[s]`.
fn invariable_column_logl(const_col: &[i32], log_pi: &[f64]) -> Vec<f64> {
    const_col
        .iter()
        .map(|&s| {
            if s == -1 {
                f64::NEG_INFINITY
            } else if s == -2 {
                0.0
            } else {
                log_pi[s as usize]
            }
        })
        .collect()
}

/// Full mixture logL over K discretised-Γ categories (+Γ) and an optional invariable class (+I) — port
/// of `mixtureLogL`.  `gamma_alpha = None` ⇒ a single rate-1 category.
#[allow(clippy::too_many_arguments)]
fn mixture_logl(
    guide: &MfGuide, const_col: &[i32], q_row_major: &[f64], pi: &[f64], tree_scale: f64,
    gamma_alpha: Option<f64>, p_inv: f64, gamma_cats: usize,
) -> f64 {
    let rates: Vec<f64> = match gamma_alpha {
        None => vec![1.0],
        Some(a) => crate::numerics::gamma::yang_gamma_rates(gamma_cats, a),
    };
    let k = rates.len();
    let log_wcat = (1.0 / k as f64).dln();
    let n_col = guide.n_cols();
    let per_cat: Vec<Vec<f64>> = rates.iter().map(|&r| guide.per_column_log_sub(q_row_major, pi, tree_scale * r)).collect();
    let (inv_ll, log_pinv, log_var) = if p_inv > 0.0 {
        let log_pi: Vec<f64> = pi.iter().map(|&pp| pp.dln()).collect();
        (Some(invariable_column_logl(const_col, &log_pi)), p_inv.dln(), (1.0 - p_inv).dln())
    } else {
        (None, f64::NEG_INFINITY, 0.0)
    };
    let mut total = 0.0f64;
    for c in 0..n_col {
        let mut gamma_mix = f64::NEG_INFINITY;
        for cat in per_cat.iter() {
            gamma_mix = log_sum_exp2(gamma_mix, log_wcat + cat[c]);
        }
        let col_ll = match &inv_ll {
            Some(inv) => log_sum_exp2(log_pinv + inv[c], log_var + gamma_mix),
            None => gamma_mix,
        };
        total += col_ll;
    }
    total
}

// ============================================================================
// Fit one (base model × rate scheme) candidate
// ============================================================================

struct FitResult {
    log_l: f64,
    k: usize,
    params: Vec<(String, f64)>,
}

fn fit_candidate(base: &BaseModelSpec, scheme: &str, guide: &MfGuide, const_col: &[i32], gamma_cats: usize) -> FitResult {
    let has_gamma = scheme.contains("+G");
    let has_inv = scheme.contains("+I");

    // Full free-parameter list: base params + shared tree-scale (always) + α (+Γ) + p_inv (+I).
    let mut free: Vec<FreeParam> = base.params.clone();
    free.push(FreeParam { name: "treeScale", logpos: true, init: 1.0, lo: 0.02, hi: 50.0 });
    if has_gamma {
        free.push(FreeParam { name: "gammaAlpha", logpos: true, init: 1.0, lo: 0.02, hi: 50.0 });
    }
    if has_inv {
        free.push(FreeParam { name: "pInv", logpos: false, init: 0.2, lo: 0.0, hi: 0.95 });
    }

    let mut vals: std::collections::HashMap<&'static str, f64> = std::collections::HashMap::new();
    for pp in &free {
        vals.insert(pp.name, pp.init);
    }

    let eval_ll = |vals: &std::collections::HashMap<&'static str, f64>| -> f64 {
        let (q, pi) = base.build_q(vals);
        mixture_logl(
            guide, const_col, &q, &pi, vals["treeScale"],
            if has_gamma { Some(vals["gammaAlpha"]) } else { None },
            if has_inv { vals["pInv"] } else { 0.0 },
            gamma_cats,
        )
    };

    // Coordinate-descent with a golden-section line search per coordinate (maxSweeps=6, 16 golden steps).
    let mut best_ll = eval_ll(&vals);
    let max_sweeps = 6;
    for _ in 0..max_sweeps {
        let mut improved = 0;
        for pp in &free {
            let (tlo, thi) = param_bounds(pp);
            let line = |t: f64| -> f64 {
                let mut trial = vals.clone();
                trial.insert(pp.name, param_from_t(pp, t));
                -eval_ll(&trial) // minimise −logL
            };
            let (t_best, f_best) = golden_min(line, tlo, thi, 16);
            let new_ll = -f_best;
            if new_ll > best_ll + 1e-4 {
                vals.insert(pp.name, param_from_t(pp, t_best));
                best_ll = new_ll;
                improved += 1;
            }
        }
        if improved == 0 {
            break;
        }
    }

    let mut k = base.k_subst;
    if has_gamma {
        k += 1;
    }
    if has_inv {
        k += 1;
    }

    // Reported params in TS key order: base params, then treeScale, gammaAlpha, pInv.
    let mut reported: Vec<(String, f64)> = Vec::new();
    for pp in &base.params {
        reported.push((pp.name.to_string(), vals[pp.name]));
    }
    reported.push(("treeScale".to_string(), vals["treeScale"]));
    if has_gamma {
        reported.push(("gammaAlpha".to_string(), vals["gammaAlpha"]));
    }
    if has_inv {
        reported.push(("pInv".to_string(), vals["pInv"]));
    }

    FitResult { log_l: best_ll, k, params: reported }
}

// ============================================================================
// Sweep
// ============================================================================

const DEFAULT_SCHEMES: [&str; 4] = ["", "+G", "+I", "+I+G"];

#[derive(Clone)]
pub struct ModelFit {
    pub name: String,
    pub base_model: String,
    pub rate_scheme: String,
    pub log_l: f64,
    pub k: usize,
    pub ic: f64,
    pub delta_ic: f64,
    pub params: Vec<(String, f64)>,
}

pub struct ModelFinderResult {
    pub ranked: Vec<ModelFit>,
    pub ic: Ic,
    pub n: usize,
    pub seq_type: SeqType,
    pub n_taxa: usize,
}

pub struct ModelFinderOptions {
    pub models: Option<Vec<String>>,
    pub rate_schemes: Option<Vec<String>>,
    pub ic: Ic,
    pub seq_type: Option<SeqType>,
    pub gamma_categories: Option<usize>,
}

struct SweepPrep {
    base_specs: Vec<BaseModelSpec>,
    guide: MfGuide,
    const_col: Vec<i32>,
    schemes: Vec<String>,
    gamma_cats: usize,
    ic: Ic,
    seq_type: SeqType,
    n_taxa: usize,
    col_input_columns_cache: Vec<usize>, // for the partition path (per guide-MSA column → input column)
}

fn prepare_sweep(rows: &[(String, String)], opts: &ModelFinderOptions) -> Result<SweepPrep, String> {
    if rows.len() < 3 {
        return Err(format!("modelFinder: need at least 3 sequences to fit a tree, got {}", rows.len()));
    }
    let gamma_cats = opts.gamma_categories.unwrap_or(4);
    let seq_type = opts.seq_type.unwrap_or_else(|| detect_seq_type(rows));
    let schemes: Vec<String> = opts
        .rate_schemes
        .clone()
        .unwrap_or_else(|| DEFAULT_SCHEMES.iter().map(|s| s.to_string()).collect());

    let parsed = parse_alignment(rows, seq_type);

    // Base-model menu + the reference generator for the shared guide tree.
    let (base_specs, ref_q, ref_pi): (Vec<BaseModelSpec>, Vec<f64>, Vec<f64>) = if seq_type == SeqType::Nucleotide {
        let models = opts.models.clone().unwrap_or_else(|| NUC_MENU.iter().map(|s| s.to_string()).collect());
        let specs = nuc_base_specs(&parsed, &models);
        let (q, pi) = build_nucleotide_rate_matrix(1.0, &[0.25, 0.25, 0.25, 0.25]);
        (specs, q, pi)
    } else {
        let models = opts
            .models
            .clone()
            .unwrap_or_else(|| PROTEIN_DISPLAY.iter().map(|&(_, d)| d.to_string()).collect());
        let specs = protein_base_specs(&models)?;
        let (q, pi) = crate::models::protein_matrices::built_in_matrix("lg")?;
        (specs, q, pi)
    };
    if base_specs.is_empty() {
        return Err(format!("modelFinder: no base models selected for a {} alignment (check --models).", seq_type.display()));
    }

    // Shared BioNJ guide tree (indel defaults λ=μ=0.03, r=0.5; the reference Q cancels from the ranking).
    let a = ref_pi.len();
    let qsub_rows: Vec<Vec<f64>> = (0..a).map(|i| ref_q[i * a..(i + 1) * a].to_vec()).collect();
    let guide = mf_build_guide(
        &parsed.sequences, &parsed.col_assignments, parsed.n_cols, &parsed.names, 0.03, 0.03, 0.5, &qsub_rows, &ref_pi,
    );
    let n_taxa = parsed.names.len();
    let const_col = guide.constant_column_table(n_taxa);
    let col_input_columns_cache = guide.col_input_columns(n_taxa, &parsed.col_assignments).unwrap_or_default();

    Ok(SweepPrep { base_specs, guide, const_col, schemes, gamma_cats, ic: opts.ic, seq_type, n_taxa, col_input_columns_cache })
}

/// Fit + rank the full menu over a subset of guide-MSA columns (`col_subset` = indices into the guide
/// MSA; `None` = the whole guide MSA).  `const_col_sub` is the parallel constant-column slice.
fn run_sweep(prep: &SweepPrep, col_subset: Option<&[usize]>, const_col_sub: &[i32]) -> ModelFinderResult {
    // When a subset is given, score the candidate against only those columns.  The shared `per_column_log_sub`
    // returns ALL columns; we sum the subset here (preserving `col_subset` order = the TS `cols` order).
    let n = const_col_sub.len();
    let mut fits: Vec<ModelFit> = Vec::new();
    for base in &prep.base_specs {
        for scheme in &prep.schemes {
            let fit = if col_subset.is_none() {
                fit_candidate(base, scheme, &prep.guide, &prep.const_col, prep.gamma_cats)
            } else {
                fit_candidate_subset(base, scheme, &prep.guide, col_subset.unwrap(), const_col_sub, prep.gamma_cats)
            };
            let ic_val = compute_ic(prep.ic, fit.log_l, fit.k, n);
            fits.push(ModelFit {
                name: format!("{}{}", base.name, scheme),
                base_model: base.name.clone(),
                rate_scheme: scheme.clone(),
                log_l: fit.log_l,
                k: fit.k,
                ic: ic_val,
                delta_ic: 0.0,
                params: fit.params,
            });
        }
    }
    // Stable sort by IC (TS `fits.sort((a,b)=>a.ic-b.ic)` — stable ⇒ ties keep menu order).
    fits.sort_by(|a, b| a.ic.partial_cmp(&b.ic).unwrap_or(std::cmp::Ordering::Equal));
    let best_ic = fits[0].ic;
    for f in &mut fits {
        f.delta_ic = f.ic - best_ic;
    }
    ModelFinderResult { ranked: fits, ic: prep.ic, n, seq_type: prep.seq_type, n_taxa: prep.n_taxa }
}

/// Partition-path candidate fit: like `fit_candidate` but the mixture is summed over `col_subset` only.
fn fit_candidate_subset(
    base: &BaseModelSpec, scheme: &str, guide: &MfGuide, col_subset: &[usize], const_col_sub: &[i32], gamma_cats: usize,
) -> FitResult {
    let has_gamma = scheme.contains("+G");
    let has_inv = scheme.contains("+I");
    let mut free: Vec<FreeParam> = base.params.clone();
    free.push(FreeParam { name: "treeScale", logpos: true, init: 1.0, lo: 0.02, hi: 50.0 });
    if has_gamma {
        free.push(FreeParam { name: "gammaAlpha", logpos: true, init: 1.0, lo: 0.02, hi: 50.0 });
    }
    if has_inv {
        free.push(FreeParam { name: "pInv", logpos: false, init: 0.2, lo: 0.0, hi: 0.95 });
    }
    let mut vals: std::collections::HashMap<&'static str, f64> = std::collections::HashMap::new();
    for pp in &free {
        vals.insert(pp.name, pp.init);
    }
    let eval_ll = |vals: &std::collections::HashMap<&'static str, f64>| -> f64 {
        let (q, pi) = base.build_q(vals);
        mixture_logl_subset(
            guide, col_subset, const_col_sub, &q, &pi, vals["treeScale"],
            if has_gamma { Some(vals["gammaAlpha"]) } else { None },
            if has_inv { vals["pInv"] } else { 0.0 },
            gamma_cats,
        )
    };
    let mut best_ll = eval_ll(&vals);
    for _ in 0..6 {
        let mut improved = 0;
        for pp in &free {
            let (tlo, thi) = param_bounds(pp);
            let line = |t: f64| -> f64 {
                let mut trial = vals.clone();
                trial.insert(pp.name, param_from_t(pp, t));
                -eval_ll(&trial)
            };
            let (t_best, f_best) = golden_min(line, tlo, thi, 16);
            let new_ll = -f_best;
            if new_ll > best_ll + 1e-4 {
                vals.insert(pp.name, param_from_t(pp, t_best));
                best_ll = new_ll;
                improved += 1;
            }
        }
        if improved == 0 {
            break;
        }
    }
    let mut k = base.k_subst;
    if has_gamma {
        k += 1;
    }
    if has_inv {
        k += 1;
    }
    let mut reported: Vec<(String, f64)> = Vec::new();
    for pp in &base.params {
        reported.push((pp.name.to_string(), vals[pp.name]));
    }
    reported.push(("treeScale".to_string(), vals["treeScale"]));
    if has_gamma {
        reported.push(("gammaAlpha".to_string(), vals["gammaAlpha"]));
    }
    if has_inv {
        reported.push(("pInv".to_string(), vals["pInv"]));
    }
    FitResult { log_l: best_ll, k, params: reported }
}

#[allow(clippy::too_many_arguments)]
fn mixture_logl_subset(
    guide: &MfGuide, col_subset: &[usize], const_col_sub: &[i32], q_row_major: &[f64], pi: &[f64],
    tree_scale: f64, gamma_alpha: Option<f64>, p_inv: f64, gamma_cats: usize,
) -> f64 {
    let rates: Vec<f64> = match gamma_alpha {
        None => vec![1.0],
        Some(a) => crate::numerics::gamma::yang_gamma_rates(gamma_cats, a),
    };
    let k = rates.len();
    let log_wcat = (1.0 / k as f64).dln();
    // Per-category full-column vectors; subset-indexed in the loop (TS runs the peel over the same guide).
    let per_cat: Vec<Vec<f64>> = rates.iter().map(|&r| guide.per_column_log_sub(q_row_major, pi, tree_scale * r)).collect();
    let (inv_ll, log_pinv, log_var) = if p_inv > 0.0 {
        let log_pi: Vec<f64> = pi.iter().map(|&pp| pp.dln()).collect();
        (Some(invariable_column_logl(const_col_sub, &log_pi)), p_inv.dln(), (1.0 - p_inv).dln())
    } else {
        (None, f64::NEG_INFINITY, 0.0)
    };
    let mut total = 0.0f64;
    for (j, &gc) in col_subset.iter().enumerate() {
        let mut gamma_mix = f64::NEG_INFINITY;
        for cat in per_cat.iter() {
            gamma_mix = log_sum_exp2(gamma_mix, log_wcat + cat[gc]);
        }
        let col_ll = match &inv_ll {
            Some(inv) => log_sum_exp2(log_pinv + inv[j], log_var + gamma_mix),
            None => gamma_mix,
        };
        total += col_ll;
    }
    total
}

pub fn model_finder(rows: &[(String, String)], opts: &ModelFinderOptions) -> Result<ModelFinderResult, String> {
    let prep = prepare_sweep(rows, opts)?;
    Ok(run_sweep(&prep, None, &prep.const_col))
}

// ============================================================================
// Per-partition sweep
// ============================================================================

pub struct PartitionFit {
    pub name: String,
    pub n_sites: usize,
    pub result: ModelFinderResult,
}

pub struct PartitionModelFinderResult {
    pub partitions: Vec<PartitionFit>,
    pub ic: Ic,
    pub seq_type: SeqType,
    pub n_taxa: usize,
    pub combined_log_l: f64,
    pub combined_k: usize,
    pub combined_ic: f64,
    pub n_total_sites: usize,
}

/// Port of TS `parsePartition` + `contiguify` — returns `(labels, names)` over `n_cols` input columns.
fn parse_partition_named(spec: &str, n_cols: usize) -> Result<(Vec<usize>, Vec<String>), String> {
    let s = spec.trim();
    let (raw_labels, raw_names): (Vec<i64>, Vec<String>) = if s == "codon" || s == "codon-position" || s == "codon123" {
        let names = vec!["pos1".to_string(), "pos2".to_string(), "pos3".to_string()];
        let labels: Vec<i64> = (0..n_cols).map(|i| (i % 3) as i64).collect();
        (labels, names)
    } else {
        let mut name_to_idx: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
        let mut ordered_names: Vec<String> = Vec::new();
        let mut labels: Vec<i64> = vec![-1; n_cols];
        for part in s.split(',') {
            let t = part.trim();
            if t.is_empty() {
                continue;
            }
            let (range, name) = t
                .split_once(':')
                .ok_or_else(|| format!("parsePartition: bad range spec '{t}' (expected 'lo-hi:name', e.g. '1-100:A')"))?;
            let (lo_s, hi_s) = range
                .split_once('-')
                .ok_or_else(|| format!("parsePartition: bad range spec '{t}' (expected 'lo-hi:name', e.g. '1-100:A')"))?;
            let lo: i64 = lo_s.trim().parse().map_err(|_| format!("parsePartition: bad range '{t}' (need 1 ≤ lo ≤ hi)"))?;
            let hi: i64 = hi_s.trim().parse().map_err(|_| format!("parsePartition: bad range '{t}' (need 1 ≤ lo ≤ hi)"))?;
            let name = name.trim().to_string();
            if lo < 1 || hi < lo {
                return Err(format!("parsePartition: bad range '{t}' (need 1 ≤ lo ≤ hi)"));
            }
            if name.is_empty() {
                return Err(format!("parsePartition: empty category name in '{t}'"));
            }
            let idx = *name_to_idx.entry(name.clone()).or_insert_with(|| {
                ordered_names.push(name.clone());
                (ordered_names.len() - 1) as i64
            });
            for c in lo..=hi {
                if (c as usize) <= n_cols {
                    labels[(c - 1) as usize] = idx;
                }
            }
        }
        let mut rest_idx: i64 = -1;
        for v in labels.iter_mut() {
            if *v == -1 {
                if rest_idx == -1 {
                    rest_idx = ordered_names.len() as i64;
                    ordered_names.push("rest".to_string());
                }
                *v = rest_idx;
            }
        }
        if ordered_names.is_empty() {
            return Err(format!("parsePartition: no categories parsed from '{spec}'"));
        }
        (labels, ordered_names)
    };
    // contiguify: used = sorted unique labels; remap to 0..; names[c] (fallback catN).
    let mut used: Vec<i64> = raw_labels.clone();
    used.sort_unstable();
    used.dedup();
    let mut remap: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
    for (i, &c) in used.iter().enumerate() {
        remap.insert(c, i);
    }
    let labels: Vec<usize> = raw_labels.iter().map(|c| remap[c]).collect();
    let names: Vec<String> = used
        .iter()
        .map(|&c| raw_names.get(c as usize).cloned().unwrap_or_else(|| format!("cat{c}")))
        .collect();
    Ok((labels, names))
}

pub fn model_finder_partitioned(
    rows: &[(String, String)], partition_spec: &str, opts: &ModelFinderOptions,
) -> Result<PartitionModelFinderResult, String> {
    let prep = prepare_sweep(rows, opts)?;
    let n_cols_input = {
        // Input alignment width = the parsed nCols (max row length); recovered via the guide's input-column
        // map's max + 1 is NOT reliable, so recompute from rows like parseAlignment does.
        rows.iter().map(|(_, r)| r.chars().count()).max().unwrap_or(0)
    };
    let (labels, names) = parse_partition_named(partition_spec, n_cols_input)?;
    let k = names.len();

    // Assign each guide-MSA column to a category via its input column.
    let mut col_cat: Vec<usize> = Vec::with_capacity(prep.guide.n_cols());
    for c in 0..prep.guide.n_cols() {
        let input_col = prep.col_input_columns_cache[c];
        col_cat.push(labels[input_col]);
    }
    // Group guide-MSA column indices by category (preserving order ⇒ the single-partition reduction is exact).
    let mut idx_by_cat: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (c, &cat) in col_cat.iter().enumerate() {
        idx_by_cat[cat].push(c);
    }

    let mut partitions: Vec<PartitionFit> = Vec::new();
    let (mut combined_log_l, mut combined_k, mut combined_ic, mut n_total_sites) = (0.0f64, 0usize, 0.0f64, 0usize);
    for (cat, idx) in idx_by_cat.iter().enumerate() {
        if idx.is_empty() {
            continue;
        }
        let cat_const_col: Vec<i32> = idx.iter().map(|&c| prep.const_col[c]).collect();
        let result = run_sweep(&prep, Some(idx), &cat_const_col);
        let best = &result.ranked[0];
        combined_log_l += best.log_l;
        combined_k += best.k;
        combined_ic += best.ic;
        n_total_sites += idx.len();
        partitions.push(PartitionFit { name: names[cat].clone(), n_sites: idx.len(), result });
    }
    if partitions.is_empty() {
        return Err("modelFinderPartitioned: no partition category has any reconstructed columns".into());
    }
    Ok(PartitionModelFinderResult {
        partitions,
        ic: prep.ic,
        seq_type: prep.seq_type,
        n_taxa: prep.n_taxa,
        combined_log_l,
        combined_k,
        combined_ic,
        n_total_sites,
    })
}

// ============================================================================
// Rendering (byte-for-byte vs the TS CLI)
// ============================================================================

pub fn render_model_finder_table(res: &ModelFinderResult) -> String {
    let ic_name = res.ic.upper();
    let mut lines: Vec<String> = Vec::new();
    lines.push(format!(
        "ModelFinder sweep — {} {} sequences, {} sites; ranked by {}",
        res.n_taxa,
        res.seq_type.display(),
        res.n,
        ic_name
    ));
    lines.push(String::new());
    lines.push(["rank", "model", "k", "lnL", ic_name, &format!("d{ic_name}")].join("\t"));
    for (i, f) in res.ranked.iter().enumerate() {
        lines.push(format!(
            "{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}",
            i + 1,
            f.name,
            f.k,
            f.log_l,
            f.ic,
            f.delta_ic
        ));
    }
    lines.push(String::new());
    let b = &res.ranked[0];
    lines.push(format!(
        "Best model: {}  ({} = {:.3}, lnL = {:.3}, k = {})",
        b.name, ic_name, b.ic, b.log_l, b.k
    ));
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

pub fn render_model_finder_tsv(res: &ModelFinderResult) -> String {
    let ic_name = res.ic.upper();
    let mut lines: Vec<String> = Vec::new();
    lines.push(["rank", "model", "k", "lnL", ic_name, &format!("d{ic_name}")].join("\t"));
    for (i, f) in res.ranked.iter().enumerate() {
        lines.push(format!("{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}", i + 1, f.name, f.k, f.log_l, f.ic, f.delta_ic));
    }
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

pub fn render_partitioned(res: &PartitionModelFinderResult) -> String {
    let ic_name = res.ic.upper();
    let mut lines: Vec<String> = Vec::new();
    lines.push(format!(
        "Per-partition ModelFinder sweep — {} {} sequences, {} partition(s), {} sites total; ranked by {}",
        res.n_taxa,
        res.seq_type.display(),
        res.partitions.len(),
        res.n_total_sites,
        ic_name
    ));
    for part in &res.partitions {
        lines.push(String::new());
        lines.push(format!("── Partition '{}' ({} sites) ──", part.name, part.n_sites));
        lines.push(["rank", "model", "k", "lnL", ic_name, &format!("d{ic_name}")].join("\t"));
        for (i, f) in part.result.ranked.iter().enumerate() {
            lines.push(format!("{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}", i + 1, f.name, f.k, f.log_l, f.ic, f.delta_ic));
        }
        let b = &part.result.ranked[0];
        lines.push(format!(
            "Best for '{}': {}  ({} = {:.3}, lnL = {:.3}, k = {})",
            part.name, b.name, ic_name, b.ic, b.log_l, b.k
        ));
    }
    lines.push(String::new());
    let combined: Vec<String> = res.partitions.iter().map(|p| format!("{}={}", p.name, p.result.ranked[0].name)).collect();
    lines.push(format!("Combined model: {}", combined.join(", ")));
    lines.push(format!(
        "Combined {} = {:.3}  (Σk = {}, ΣlnL = {:.3})",
        ic_name, res.combined_ic, res.combined_k, res.combined_log_l
    ));
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

pub fn render_partitioned_tsv(res: &PartitionModelFinderResult) -> String {
    let ic_name = res.ic.upper();
    let mut lines: Vec<String> = Vec::new();
    lines.push(["partition", "rank", "model", "k", "lnL", ic_name, &format!("d{ic_name}")].join("\t"));
    for part in &res.partitions {
        for (i, f) in part.result.ranked.iter().enumerate() {
            lines.push(format!(
                "{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}",
                part.name,
                i + 1,
                f.name,
                f.k,
                f.log_l,
                f.ic,
                f.delta_ic
            ));
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

/// JSON hint for the winning model — `JSON.stringify(winnerModelHint(res), null, 2) + '\n'`.
fn params_json(params: &[(String, f64)]) -> String {
    // Object key order = insertion order (TS `Record` preserves it); values are JS numbers.
    let mut entries: Vec<String> = Vec::new();
    for (k, v) in params {
        entries.push(format!("    \"{}\": {}", k, js_number(*v)));
    }
    if entries.is_empty() {
        "{}".to_string()
    } else {
        format!("{{\n{}\n  }}", entries.join(",\n"))
    }
}

/// JS `JSON.stringify` number formatting: the shortest round-tripping decimal (`Number.prototype.toString`).
/// Rust `{}` on f64 already emits the shortest round-tripping representation (Ryū / grisu), matching JS for
/// finite values; integers print without a decimal point (`1`), matching JS.
fn js_number(x: f64) -> String {
    if x == x.trunc() && x.is_finite() && x.abs() < 1e21 {
        format!("{}", x as i64)
    } else {
        format!("{x}")
    }
}

pub fn winner_hint_json(res: &ModelFinderResult) -> String {
    let b = &res.ranked[0];
    format!(
        "{{\n  \"model\": \"{}\",\n  \"baseModel\": \"{}\",\n  \"rateScheme\": \"{}\",\n  \"seqType\": \"{}\",\n  \"params\": {},\n  \"note\": \"Fitted on a fixed BioNJ guide tree; re-optimise under joint tree+alignment MCMC for final inference.\"\n}}\n",
        json_escape(&b.name),
        json_escape(&b.base_model),
        json_escape(&b.rate_scheme),
        res.seq_type.display(),
        params_json(&b.params),
    )
}

pub fn partitioned_winner_hint_json(res: &PartitionModelFinderResult) -> String {
    let mut parts: Vec<String> = Vec::new();
    for p in &res.partitions {
        let b = &p.result.ranked[0];
        parts.push(format!(
            "    {{\n      \"partition\": \"{}\",\n      \"nSites\": {},\n      \"model\": \"{}\",\n      \"baseModel\": \"{}\",\n      \"rateScheme\": \"{}\",\n      \"seqType\": \"{}\",\n      \"params\": {},\n      \"note\": \"Fitted on a fixed BioNJ guide tree; re-optimise under joint tree+alignment MCMC for final inference.\"\n    }}",
            json_escape(&p.name),
            p.n_sites,
            json_escape(&b.name),
            json_escape(&b.base_model),
            json_escape(&b.rate_scheme),
            res.seq_type.display(),
            params_json_indent(&b.params, "      "),
        ));
    }
    format!(
        "{{\n  \"seqType\": \"{}\",\n  \"ic\": \"{}\",\n  \"partitions\": [\n{}\n  ],\n  \"combined\": {{\n    \"ic\": {},\n    \"k\": {},\n    \"logL\": {},\n    \"nSites\": {}\n  }},\n  \"note\": \"Per-partition selection on a fixed shared BioNJ guide tree; re-optimise under joint tree+alignment MCMC for final inference.\"\n}}\n",
        res.seq_type.display(),
        res.ic.lower(),
        parts.join(",\n"),
        js_number(res.combined_ic),
        res.combined_k,
        js_number(res.combined_log_l),
        res.n_total_sites,
    )
}

fn params_json_indent(params: &[(String, f64)], indent: &str) -> String {
    let mut entries: Vec<String> = Vec::new();
    for (k, v) in params {
        entries.push(format!("{indent}  \"{}\": {}", k, js_number(*v)));
    }
    if entries.is_empty() {
        "{}".to_string()
    } else {
        format!("{{\n{}\n{indent}}}", entries.join(",\n"))
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out
}
