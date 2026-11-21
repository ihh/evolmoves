//! GOLDEN FIXTURES, the `kernel` family — frozen HIGH-PRECISION references, so a kernel defect that
//! BOTH tiers share has an instrument that can see it.
//!
//! ## Why this family exists at all
//! Every CLI-level correctness gate in this repo is DIFFERENTIAL: it spawns the TypeScript CLI and
//! compares bytes.  TypeScript reaches the engine over wasm, so a KERNEL defect is shared by both
//! legs and the comparison is blind to it BY CONSTRUCTION.  Three such defects shipped while a full
//! gate suite was green:
//!
//! * **#189** — the de-symmetrisation `P_ij = (1/√π_i)·P_sym_ij·√π_j` amplifies absolute round-off by
//!   `1/√π_min`.  A sampled CAT profile component at `3.3e-61` produced `exp(Q·t)` entries of `8.4e13`
//!   — not probabilities — a per-column log of `+32` nats, and a chain reporting `logL = +4817` that
//!   exited 0.
//! * **#191** — `nalgebra::symmetric_eigen` at A=61 on the real ECM codon generator: ~1e-6 relative
//!   error against LAPACK on the same algebra, at ORDINARY `π` and ORDINARY `t`.
//! * **the `+I` zero generator** — an identically-ZERO rate matrix read through the generic reversible
//!   eigensolve; the `√π` multiply-divide round-trip gave a log-transition diagonal of `−1.11e-16`
//!   where `0` is EXACT.
//!
//! ⛔ **A `mcmc`-family golden cannot catch this class either.**  A golden freezes whatever the engine
//! said, so a wrong-but-stable engine mints a wrong-but-stable golden — the T4.2 design says as much
//! itself ("a golden has zero statistical power about correctness").  The missing instrument is an
//! **ABSOLUTE** reference: a value computed by an implementation that shares NO code with the engine,
//! to precision far beyond f64.  That is what a `kernel` cell freezes.
//!
//! ## The unit is a KERNEL VALUE, not a chain
//! The `mcmc` family's four layers (`trajectory-digest` / `trace.tsv` / `out.sto` / `move-stats.tsv`)
//! are the output of a whole MCMC chain; no high-precision reference can produce them without
//! re-implementing the engine, which would be a second unaudited implementation.  But every one of the
//! three defects above was a **single kernel value at named inputs**, so that is the unit here.  The
//! probe runs IN PROCESS — this family spawns nothing at all, which makes its TypeScript-independence
//! strictly stronger than the `mcmc` family's (which at least spawns a binary).
//!
//! ## Tolerance discipline
//! * Where the true answer is **exactly representable**, [`Bound::Exact`] asserts the engine's BITS
//!   against the oracle's, with **no tolerance** (`exp(0·t) = I`; `yang_gamma_rates(1, α) = [1.0]`).
//! * Otherwise [`Bound::Derived`] names a formula implemented in [`bound_allowed`] — **the fixture
//!   carries no tolerance number**, only the oracle-supplied INPUTS to the derivation (e.g. `‖S‖₂`).
//!   A frozen tolerance is a magic constant; a recomputed one stays a derivation, and the argument for
//!   it lives in `derivation.bound_argument` (words, so a reviewer checks the argument) next to the
//!   formula's own doc comment.
//! * Every verify — **including a passing one** — reports `worst <frac> of bound`, so degradation is
//!   visible before it crosses rather than flipping silently from pass to fail.
//! * ⛔ **EVERY entry is compared.**  No threshold, no subsetting, no relative-to-the-row-maximum
//!   metric.  That mis-metric (a `1e-6 × max|P|` cut that let an entry at `1.2e-05` count as "big"
//!   while contributing nothing to a peel sum) was load-bearing for a false severity claim, and the
//!   lesson is a design rule here: the metric for a transition matrix is the **absolute** entrywise
//!   error, because a peel consumes `Σ_j P_ij·L_j` and an entry contributes in proportion to its
//!   MAGNITUDE.
//!
//! ## Provenance: the `gate_at_mint` rule CANNOT be copied, and saying so is the point
//! `Minted::gate_at_mint` on an `mcmc` cell encodes *"the freeze TRANSCRIBES existing evidence, it
//! never creates it"*.  A high-precision cell **creates** evidence no gate had — that is its entire
//! reason to exist — so naming an unrelated gate to satisfy the field would be a lie of exactly the
//! shape this repo keeps finding.  The rule's PURPOSE (*the cell must not be the sole author of its own
//! authority*) is preserved instead by a mandatory [`Derivation`]:
//!
//! 1. a committed `generator` script, whose **sha256 is recomputed in Rust at mint AND at load**, so
//!    the value is REPRODUCIBLE rather than asserted and an edited generator makes the cell
//!    `GOLDEN UNTRUSTED` (the frozen-bytes tamper-gate mechanism);
//! 2. `method` + `dps` — one line saying what was computed and how;
//! 3. `dps_hi` + `dps_hi_disagreements`, which **must be empty**: the same value recomputed at higher
//!    precision, with the generator required to emit every entry where the two digit strings differ.
//!    That turns "high precision" from a label into a CHECKED property of the artifacts;
//! 4. a mandatory `independent_cross_check` — a SECOND, algorithmically different high-precision
//!    route, with its own disagreement list, likewise required empty;
//! 5. `bound_argument` — the derivation in words;
//! 6. `invariants` — structural properties asserted on the FROZEN value using **neither the engine nor
//!    the oracle** (`exp(Q·t)` entries in `[0,1]`, rows summing to 1, …).  ★ That one check alone would
//!    have caught #189's `8.4e13` entry.
//!
//! `minted.motivated_by` survives with a DIFFERENT meaning from `gate_at_mint`: the gate or finding
//! that MOTIVATED the cell.  It is **context, not authority**.
//!
//! ⛔ **The honest limit.**  For an `mcmc` cell the mint-time re-check is a FULL re-verification (Rust
//! recomputes the native bytes and compares them to the TS bytes it was handed).  Here it is a set of
//! **necessary conditions**: Rust cannot re-derive a 60-digit reference.  That is a real weakening, and
//! it is exactly why `independent_cross_check` is MANDATORY rather than nice-to-have — a second,
//! algorithmically different route is what substitutes for the re-derivation Rust cannot perform.
//!
//! ## Two new verdicts, because the correct responses are OPPOSITE
//! * [`super::golden::Verdict::EngineInaccurate`] — *the answer is WRONG, measured against something
//!   that is not the engine.*  Response: **never** regen.  There is no legitimate re-baseline of a
//!   mathematical truth; the only correct responses are to fix the engine, or to widen the bound WITH A
//!   NEW DERIVATION (which is itself a question change ⇒ `FIXTURE STALE` next run, the right signal).
//!   Reusing `EngineChanged` would put a wrong answer one `--reason` away from being blessed.
//! * [`super::golden::Verdict::KnownDefect`] / [`super::golden::Verdict::KnownDefectResolved`] — a cell
//!   may DECLARE that the engine is outside its bound today, naming the tracked item.  Such a cell is
//!   printed and COUNTED on every run (never silently green) and the moment the engine comes back
//!   INSIDE the bound the tier goes RED until the declaration is removed (never silently rotting).
//!   That bidirectional assertion is what keeps "red by design" from being the thing that gets
//!   regenerated away.
//!
//! `WriteMode::Regen` is refused outright for this family: unlike an engine output, a 60-digit value
//! has no "intentional re-baseline".  The only legitimate edit is a re-MINT from a changed generator.

use crate::cli::build_info::BuildInfo;
use crate::cli::golden::{CellSpec, Verdict};
use crate::numerics::sha256::{sha256_hex, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

/// `u = 2⁻⁵³`, the f64 unit round-off (half an `f64::EPSILON`).  Every derived bound is written in
/// terms of this, never in terms of a decimal literal.
pub const U: f64 = f64::EPSILON * 0.5;

/// The schema version of a `kernel` cell file.  Deliberately `2` while the `mcmc` cells stay at `1`:
/// this family's file SHAPE is different (an oracle + a derivation instead of frozen artifact bytes),
/// and the `mcmc` cells are byte-untouched by this increment, so there is nothing to migrate.
pub const KERNEL_SCHEMA: u32 = 2;

// ───────────────────────────────────────────────────────── the QUESTION: a probe + its params

/// A kernel cell's QUESTION, declared in `INDEX.json` as `CellSpec::probe`.
///
/// PURE DATA dispatched by tag — `probe` is a key into [`probe_impl`]'s registry of pure `fn`s, never a
/// stored closure, so every parameter is a readable field that round-trips through JSON.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct ProbeSpec {
    /// One of [`PROBE_KINDS`].
    pub probe: String,
    /// The probe's inputs, as plain JSON (`{"generator": {...}, "t": 0.3}`).
    pub params: serde_json::Value,
}

/// What a probe returns: one flat vector of f64 in a fixed, documented order, plus the labels that let
/// a failure name the entry, plus the bound inputs Rust can compute for ITSELF.
pub struct ProbeValue {
    pub values: Vec<f64>,
    pub labels: Vec<String>,
    pub shape: Vec<usize>,
    pub aux: ProbeAux,
}

/// Bound inputs computed IN RUST from pure arithmetic — never frozen, so they cannot be understated or
/// inflated in the fixture.
#[derive(Clone, Debug, Default)]
pub struct ProbeAux {
    pub n: usize,
    /// `‖Q‖_∞ = max_i Σ_j |Q_ij|`.
    pub q_inf_norm: f64,
    /// `‖S‖_∞ = max_i Σ_j |S_ij|` for the symmetrised `S = D^{½} Q D^{−½}`.  For a symmetric `S`,
    /// `‖S‖₂ ≤ ‖S‖_∞`, so this is an UPPER bound on the oracle's frozen `‖S‖₂` — which is what makes
    /// an INFLATED frozen norm (one that would widen the bound, i.e. weaken the test) refusable.
    pub s_inf_norm: f64,
    /// `max |value|` over the probe's own output — the scale an absolute bound term is measured in.
    pub scale: f64,
}

pub type ProbeFn = fn(&Path, &serde_json::Value) -> Result<ProbeValue, String>;

/// Every registered probe tag.  A cell naming anything else is refused at load.
pub const PROBE_KINDS: [&str; 5] = [
    "reversible-expm",
    "reversible-log-expm",
    "rate-matrix",
    "gamma-rates",
    "tkf91-joint-log",
];

/// The registry: a pure `fn` per tag, matched on `&str`.  No closure is ever stored.
pub fn probe_impl(kind: &str) -> Option<ProbeFn> {
    match kind {
        "reversible-expm" => Some(probe_reversible_expm),
        "reversible-log-expm" => Some(probe_reversible_log_expm),
        "rate-matrix" => Some(probe_rate_matrix),
        "gamma-rates" => Some(probe_gamma_rates),
        "tkf91-joint-log" => Some(probe_tkf91_joint_log),
        _ => None,
    }
}

// ───────────────────────────────────────────────────────── generator resolution (pure data)

fn jnum(v: &serde_json::Value, key: &str) -> Result<f64, String> {
    v.get(key)
        .and_then(|x| x.as_f64())
        .ok_or_else(|| format!("probe params: missing/non-numeric {key:?}"))
}

fn jvec(v: &serde_json::Value, key: &str) -> Result<Vec<f64>, String> {
    let a = v.get(key).and_then(|x| x.as_array()).ok_or_else(|| format!("probe params: missing array {key:?}"))?;
    a.iter()
        .map(|x| x.as_f64().ok_or_else(|| format!("probe params: {key} has a non-numeric entry")))
        .collect()
}

/// `(n, Q row-major, π)` for a declared generator.  Tagged pure data; `model-file` is resolved
/// relative to the GOLDEN ROOT so a cell never points outside the frozen tree (a golden that pointed
/// at `ts/__tests__/__data__/` would silently change question if that file were edited — and that
/// directory is the one Phase 4 deletes).
pub fn resolve_generator(root: &Path, g: &serde_json::Value) -> Result<(usize, Vec<f64>, Vec<f64>), String> {
    let kind = g.get("kind").and_then(|x| x.as_str()).ok_or("generator: missing \"kind\"")?;
    match kind {
        "model-file" => {
            let f = g.get("file").and_then(|x| x.as_str()).ok_or("generator model-file: missing \"file\"")?;
            let p = root.join(f);
            let text = std::fs::read_to_string(&p).map_err(|e| format!("generator model-file {}: {e}", p.display()))?;
            let (alph, q, pi, _l, _m, _r) = crate::io::load_model_dense_json(&text)?;
            Ok((alph.len(), q, pi))
        }
        "gtr" => {
            let pi = jvec(g, "pi")?;
            let exch = jvec(g, "exch")?;
            let norm = g.get("normalize").and_then(|x| x.as_bool()).unwrap_or(true);
            let n = pi.len();
            if exch.len() != n * (n - 1) / 2 {
                return Err(format!("generator gtr: exch has {} entries, expected {}", exch.len(), n * (n - 1) / 2));
            }
            Ok((n, crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, norm), pi))
        }
        "cat-poisson" => {
            let pi = jvec(g, "pi")?;
            let n = pi.len();
            let exch = vec![1.0f64; n * (n - 1) / 2];
            Ok((n, crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true), pi))
        }
        // An identically-ZERO generator: the `+I` invariant class, as TS folded it.
        "zero" => {
            let pi = jvec(g, "pi")?;
            let n = pi.len();
            Ok((n, vec![0.0f64; n * n], pi))
        }
        other => Err(format!("generator: unknown kind {other:?}")),
    }
}

fn norms(n: usize, q: &[f64], pi: &[f64]) -> (f64, f64) {
    let mut qinf = 0.0f64;
    for i in 0..n {
        let mut rs = 0.0f64;
        for j in 0..n {
            rs += q[i * n + j].abs();
        }
        qinf = qinf.max(rs);
    }
    // ‖S‖_∞ with S_ij = √(π_i)·Q_ij/√(π_j).
    let dh: Vec<f64> = pi.iter().map(|&p| p.max(0.0).sqrt()).collect();
    let dih: Vec<f64> = dh.iter().map(|&x| if x > 0.0 { 1.0 / x } else { 0.0 }).collect();
    let mut sinf = 0.0f64;
    for i in 0..n {
        let mut rs = 0.0f64;
        for j in 0..n {
            rs += (dh[i] * q[i * n + j] * dih[j]).abs();
        }
        sinf = sinf.max(rs);
    }
    (qinf, sinf)
}

// ───────────────────────────────────────────────────────── the probes

fn expm_values(root: &Path, params: &serde_json::Value, log_space: bool) -> Result<ProbeValue, String> {
    let g = params.get("generator").ok_or("probe params: missing \"generator\"")?;
    let t = jnum(params, "t")?;
    let (n, q, pi) = resolve_generator(root, g)?;
    // THE PRODUCTION ACCESSOR — the per-run memoised eigendecomposition the engine's hot peels use,
    // not a bespoke re-spelling of it.
    let re = crate::numerics::matexp::reversible_exp_cached(&q, n, &pi);
    let p = if log_space { re.log_exp_at(t) } else { re.exp_at(t) };
    let mut values = Vec::with_capacity(n * n);
    let mut labels = Vec::with_capacity(n * n);
    let tag = if log_space { "logP" } else { "P" };
    for i in 0..n {
        for j in 0..n {
            values.push(p[(i, j)]);
            labels.push(format!("{tag}[{i}][{j}]"));
        }
    }
    let (qinf, sinf) = norms(n, &q, &pi);
    let scale = values.iter().copied().filter(|v| v.is_finite()).fold(0.0f64, |a, b| a.max(b.abs()));
    Ok(ProbeValue { values, labels, shape: vec![n, n], aux: ProbeAux { n, q_inf_norm: qinf, s_inf_norm: sinf, scale } })
}

/// `exp(Q·t)` over the production reversible path, every one of the `n²` entries.
fn probe_reversible_expm(root: &Path, params: &serde_json::Value) -> Result<ProbeValue, String> {
    expm_values(root, params, false)
}

/// `ln(max(exp(Q·t)_ij, 0))` — the log-transition matrix the Felsenstein pruning consumes directly, and
/// the exact shape in which the `+I` zero-generator defect was reported (a diagonal of `−1.11e-16`).
fn probe_reversible_log_expm(root: &Path, params: &serde_json::Value) -> Result<ProbeValue, String> {
    expm_values(root, params, true)
}

/// The generator itself: `Q` row-major followed by `π`.  BISECTS the `expm` pipeline — if this passes
/// and an `expm-*` cell fails, the error is in the exponential, not in the construction.
fn probe_rate_matrix(root: &Path, params: &serde_json::Value) -> Result<ProbeValue, String> {
    let g = params.get("generator").ok_or("probe params: missing \"generator\"")?;
    let (n, q, pi) = resolve_generator(root, g)?;
    let mut values = Vec::with_capacity(n * n + n);
    let mut labels = Vec::with_capacity(n * n + n);
    for i in 0..n {
        for j in 0..n {
            values.push(q[i * n + j]);
            labels.push(format!("Q[{i}][{j}]"));
        }
    }
    for i in 0..n {
        values.push(pi[i]);
        labels.push(format!("pi[{i}]"));
    }
    let (qinf, sinf) = norms(n, &q, &pi);
    let scale = q.iter().copied().fold(0.0f64, |a, b| a.max(b.abs()));
    Ok(ProbeValue { values, labels, shape: vec![n, n], aux: ProbeAux { n, q_inf_norm: qinf, s_inf_norm: sinf, scale } })
}

/// The `k` Yang-1994 discretised-Γ rates at shape `alpha`.
fn probe_gamma_rates(_root: &Path, params: &serde_json::Value) -> Result<ProbeValue, String> {
    let k = jnum(params, "k")? as usize;
    let alpha = jnum(params, "alpha")?;
    let r = crate::numerics::gamma::yang_gamma_rates(k, alpha);
    let labels = (0..r.len()).map(|i| format!("r[{i}]")).collect();
    let scale = r.iter().copied().fold(0.0f64, |a, b| a.max(b.abs()));
    Ok(ProbeValue { values: r, labels, shape: vec![k], aux: ProbeAux { n: k, scale, ..Default::default() } })
}

/// The 5×5 log-space TKF91 JOINT pair-HMM transition matrix (SMIDE order) — where `log γ`'s
/// cancellation lives, and the matrix every gap probability on every branch is built from.
fn probe_tkf91_joint_log(_root: &Path, params: &serde_json::Value) -> Result<ProbeValue, String> {
    let lambda = jnum(params, "lambda")?;
    let mu = jnum(params, "mu")?;
    let t = jnum(params, "t")?;
    let m = crate::kernels::tkf92::tkf91_joint_log_transition(lambda, mu, t);
    const ROWS: [&str; 5] = ["S", "M", "I", "D", "E"];
    let mut values = Vec::with_capacity(25);
    let mut labels = Vec::with_capacity(25);
    for i in 0..5 {
        for j in 0..5 {
            values.push(m[i][j]);
            labels.push(format!("T[{}][{}]", ROWS[i], ROWS[j]));
        }
    }
    let scale = values.iter().copied().filter(|v| v.is_finite()).fold(0.0f64, |a, b| a.max(b.abs()));
    Ok(ProbeValue { values, labels, shape: vec![5, 5], aux: ProbeAux { n: 5, scale, ..Default::default() } })
}

// ───────────────────────────────────────────────────────── the BOUND: two variants, no frozen number

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "kind")]
pub enum Bound {
    /// No tolerance at all: the engine's BITS must equal the oracle's.  `why` must say why the true
    /// answer is exactly representable — the variant carries no number, by construction.
    #[serde(rename = "exact")]
    Exact { why: String },
    /// The allowance is DERIVED in [`bound_allowed`], keyed by `formula`.  The fixture supplies only the
    /// oracle-computed INPUTS (`oracle.bound_inputs`); every coefficient and the formula itself live in
    /// Rust source, next to the test that reads them, with the argument in
    /// `derivation.bound_argument`.
    #[serde(rename = "derived")]
    Derived { formula: String },
}

/// Every registered bound formula.
pub const BOUND_FORMULAS: [&str; 4] = [
    "expm-backward-stable",
    "rate-matrix-construction",
    "gamma-bisection",
    "tkf-log-assembly",
];

/// The formula each tag EVALUATES, written once, in ASCII, immediately above the `match` that
/// implements it — and asserted to appear VERBATIM in every cell's `derivation.bound_argument` by
/// `kernel_bound_prose_states_the_formula_the_code_evaluates` (`rust/tests/golden_kernel.rs`).
///
/// ★ This exists because the prose DRIFTED from the code once already: every `expm` cell's written
/// derivation claimed a THREE-term bound (`… + n·(asym/2)·t`) that [`bound_allowed`] never computed
/// and `ProbeAux` had no field for — the [[hand-maintained-list-drift-class]] applied to a bound's
/// own audit trail, inside the mechanism built to stop a chosen tolerance
/// (`doc/findings/absolute-reference-tier-2026-11-19.md` §7.1).  The prose is generated OUTSIDE this
/// crate (by the committed mpmath generator) and frozen into the cells, so there is no type that can
/// tie the two together; a gate over the frozen artifacts is the link.  It is NOT a tolerance: the
/// numbers live in the `match` below, this is the SHAPE they are claimed to have.
pub const BOUND_FORMULA_EXPR: [(&str, &str); 4] = [
    ("expm-backward-stable", "bound = n*eps*(1 + ||S||_2*t) + (n+2)*eps*||Q||_inf*t"),
    ("rate-matrix-construction", "bound = (n+2)*eps*|truth| + n*eps*scale"),
    ("gamma-bisection", "bound = (tol + delta_p/alpha + (k+3)*eps)*|r_k|"),
    ("tkf-log-assembly", "bound = c1*eps*log_mag_max + c2*eps"),
];

/// The per-entry allowance.
///
/// # The derivations
///
/// **`expm-backward-stable`** (a transition matrix; ABSOLUTE, entry-independent)
/// ```text
/// bound = n·u·(1 + ‖S‖₂·t)  +  (n+2)·u·‖Q‖_∞·t
/// ```
/// *Term 1.* Backward stability of the symmetric eigensolve gives `‖ΔS‖₂ ≤ p(n)·u·‖S‖₂`, so
/// `‖exp((S+ΔS)t) − exp(St)‖ ≤ ‖exp(St)‖·(e^{‖ΔS‖t} − 1) ≈ p(n)·u·‖S‖₂·t`; the two orthogonal matmuls
/// add `n·u·‖U‖² = n·u`; `‖exp(St)‖₂ = 1`; take `p(n) = n`.
/// *Term 2.* The engine builds `Q` in f64 from exact inputs (one division by an `n`-term sum), so
/// `‖ΔQ‖/‖Q‖ ≤ (n+2)·u`, and the same perturbation argument gives `(n+2)·u·‖Q‖_∞·t`.  This term is
/// what makes the cell a bound on the whole model-JSON → `exp(Q·t)` pipeline rather than on the
/// exponential alone; the `rate-matrix-*` cells bisect the two.
/// `‖S‖₂` is an ORACLE output (frozen, and REFUSED if it exceeds the Rust-computed `‖S‖_∞`, which
/// would inflate the bound); `‖Q‖_∞` is computed in Rust.  **CALIBRATION, measured:** LAPACK and
/// scipy's Padé both sit at 0.015–0.12 of term 1 on every fixture in this family, so the bound has an
/// order of magnitude of headroom and is not knife-edge.
/// ⛔ **There is NO third term for the input asymmetry, and that is a DECISION, not an omission.**
/// `ReversibleExp::new` force-averages `S`'s off-diagonals and a model file's `subrate` is reversible
/// only to f64, so the engine exponentiates a generator perturbed by `asym/2`
/// (`asym = max|S_ij − S_ji|`), which would justify a term `n·(asym/2)·t`.  It is folded into term 1
/// instead, for three measured reasons: `asym` is EXACTLY 0 for a `build_gtr_q` generator and
/// 6.1e-17 (LG08) / 7.1e-17 (ECM) for a model file, so the term is ≤ **4.2%** of the allowance
/// anywhere here and 0% on the gtr fixtures; term 1's `p(n) = n` is a conservative stand-in whose
/// slack is measured (a good implementation uses ≤ 12% of term 1, leaving ~88% unused); and folding
/// leaves the bound TIGHTER, so it can only cause a false FAIL, never a false PASS, while naming it
/// would erode the family's headline separation for a term that changes no verdict.  ⚠ No figure for
/// that separation is quoted here on purpose: the two that used to be
/// (`worst green 0.401` / `closest declared defect 1.686×`) BOTH went stale the moment #193/#194
/// fixed three declared cells, so the authority is the live print from
/// [`the_bound_separates_good_implementations_from_the_declared_defects`].  `sym_asym` and the
/// symmetrised-eigen route's deviation ride along as `Oracle::diagnostics` — the EVIDENCE that the
/// folded residual is the size claimed.  ⚠ Keep this paragraph, the ASCII shape in
/// [`BOUND_FORMULA_EXPR`] and the generator's `BOUND_ARGUMENTS` prose saying the SAME thing: an
/// earlier draft documented the third term it never implemented, which is §7.1 of
/// `doc/findings/absolute-reference-tier-2026-11-19.md`.
///
/// **`rate-matrix-construction`** (per entry)
/// ```text
/// bound = (n+2)·u·|truth|  +  n·u·scale
/// ```
/// An off-diagonal is one JSON read plus at most one division by `rate = −Σ_i π_i Q_ii` (an `n`-term
/// sum): `(n+2)·u` RELATIVE.  The diagonal is an `n`-term sum of those, whose ABSOLUTE error is
/// `n·u·scale` — which is why the absolute term is present at all: a purely relative bound is wrong for
/// the 3134 exactly-zero ECM off-diagonals, whose relative error is undefined.
///
/// **`gamma-bisection`** (per entry; absolute, assembled from three RELATIVE terms)
/// ```text
/// bound = (tol + δ_P/α + (k+3)·u)·|r_k|,   tol = 1e-14,  δ_P = 1e-15
/// ```
/// ⚠ **RE-DERIVED 2026-11-21 for the stop condition #194 shipped.**  The predecessor
/// (`tol·(1 + α|r_k|)/α + (k+2)·u·|r_k|`) was a bound on an ABSOLUTE bracket
/// (`|hi − lo| < 1e-14·(1 + |mid|)`) that `inv_reg_lower_inc_gamma` no longer uses — i.e. a statement
/// about a program that no longer exists.  Neither coefficient is chosen; both are tolerances the
/// shipped code DECLARES.
/// *Term 1.* The stop is `|hi − lo| < tol·lo` and the return value is the bracket MIDPOINT, so the
/// returned `x` differs from the root of the COMPUTED `P` by at most `(hi−lo)/2 < (tol/2)·x` — a
/// RELATIVE error, with `α` cancelling out of it entirely.  (Kept as the full `tol`, not `tol/2`: the
/// same conservative convention the predecessor used.)
/// *Term 2.* The bisection brackets the root of the COMPUTED `P`, and `reg_lower_inc_gamma` declares
/// its own convergence test at `1e-15` (`term < sum·1e-15` for the series, `|δ − 1| < 1e-15` for the
/// Lentz continued fraction).  A relative error `δ` in `P` displaces the root by `δ/s` with
/// `s = d(log P)/d(log x)`, and `P(a,x) ≈ xᵃ/Γ(a+1)` gives `s → a` at the small quantiles — so the
/// amplification is `1/α`, INHERENT to the inverse problem rather than an artefact of the bracket
/// (`inv_reg_lower_inc_gamma`'s own doc comment states exactly this).
/// *Term 3.* The division `r = x/α` plus the mean renormalisation (a `k`-term sum and two divisions).
/// **★ MEASURED, so the `1/α` simplification is not taken on faith:** the true sensitivity is
/// `s_k < α` at every quantile and as low as `0.40·α` at `α = 2`, so term 2 is understated by up to 5×
/// there — but term 1 dominates, so the WHOLE bound is understated by at most **1.20×** over the five
/// cells (1.03/1.09/1.20/1.19/1.16 at `α` = 0.05/0.1/0.5/1/2) against a measured margin of ≥ 2.2×, and
/// `δ_P = 1e-15` is itself ~20–45× the few ULP the series actually achieves — a conservatism in the
/// SAME direction and larger.  ⚠ The bound still states what the shipped routine PROMISES, not what a
/// perfect one could deliver; what #194 changed is that the promise is now uniformly relative instead
/// of degenerating at small `α`.
///
/// **`tkf-log-assembly`** (ABSOLUTE on each log-probability, because the consumer ADDS it)
/// ```text
/// bound = 36·u·log_mag_max + 16·u
/// ```
/// ⚠ **RE-DERIVED 2026-11-21.**  The predecessor was `8·u·(1 + κ_γ)`, `κ_γ = (1−γ)/γ = 2/(λt)` — the
/// condition number of `γ = 1 − μβ/(λ(1−α))` w.r.t. a relative perturbation of its subtrahend,
/// MEASURED at 572.9 (`t = 0.35`) and 201.5 (`t = 1`) at the production rates and carried as
/// `diagnostics.cancelling_form_kappa_gamma`.  (⚠ The retired prose said `≈ 1e4 even at t = 1`, which
/// was wrong by 50× in its own terms — `2/(0.01·1) = 200`.  Quoted figures in this family are read off
/// a diagnostic or a live verify for exactly that reason.)  **#193 deleted that subtraction:** both f64 tiers now compute
/// `log γ = log α + log S − log D − log(1−α)` with `S = d·φ(λt) + λ·φ(−dt)`, `φ(x) = eˣ − 1 − x`, a sum
/// of two NON-NEGATIVE terms, so there is no cancellation left to condition.  The new derivation is
/// therefore a FLOP COUNT, not a condition number, because the reformulated assembly is `O(u)`
/// uniformly.
/// Every entry is a recursive sum of at most `m = 6` primitive logs (the deepest is the D row:
/// `log γ` / `log(1−γ)` is itself a 4-term sum and the entry adds `log κ` and one of
/// `log α` / `log(1−α)`).  For a recursive sum, `|Σ̂ − Σ| ≤ Σ|e_i| + (m−1)·u·Σ|x_i|`:
/// (a) each log's own rounding is ≤ 1 ulp of its RESULT ≤ `u·|x_i|` ⇒ `m·u·log_mag_max`;
/// (b) each log's ARGUMENT carries a handful of flops' relative error, which enters the log
/// ABSOLUTELY ⇒ `16·u` in total across the six (an `expm1`; `D = d + λ·e1`; the two `φ`s inside `S`;
/// `κ = λ/μ`) — that is the second coefficient;
/// (c) the summation adds `(m−1)·u·Σ|x_i| ≤ 5·u·m·log_mag_max = 30·u·log_mag_max`.
/// Hence `36 = m + (m−1)·m`.  `log_mag_max` is an ORACLE output: the largest `|ln|` the assembly
/// touches, over the full INTERMEDIATE list and not over the frozen answers — measured, `|log S| = 18.8`
/// at `t = 0.35` where no ENTRY exceeds 6.4, so a max over the answers alone would understate the
/// dominant term by 3×.  ⚠ `Σ|x_i| ≤ m·log_mag_max` is measurably pessimistic (the real ratio is ~1.7
/// on these cells, not 6), so the bound is ~3.5× looser than a per-entry accounting; one scalar per
/// cell is checkable, whereas a per-entry term list would couple the fixture to the engine's assembly
/// order.  The slack is reported rather than hidden — every verify prints `worst <frac> of bound`.
pub fn bound_allowed(
    formula: &str,
    inputs: &BTreeMap<String, f64>,
    aux: &ProbeAux,
    truth: f64,
) -> Result<f64, String> {
    let need = |k: &str| -> Result<f64, String> {
        inputs.get(k).copied().ok_or_else(|| format!("bound {formula:?}: missing input {k:?}"))
    };
    match formula {
        "expm-backward-stable" => {
            let n = need("n")?;
            let s_norm = need("s_norm")?;
            let t = need("t")?.abs();
            Ok(n * U * (1.0 + s_norm * t) + (n + 2.0) * U * aux.q_inf_norm * t)
        }
        "rate-matrix-construction" => {
            let n = need("n")?;
            Ok((n + 2.0) * U * truth.abs() + n * U * aux.scale)
        }
        "gamma-bisection" => {
            let k = need("k")?;
            let alpha = need("alpha")?;
            if !(alpha > 0.0) {
                return Err("bound gamma-bisection: alpha must be positive".into());
            }
            // `inv_reg_lower_inc_gamma`'s own declared RELATIVE stop (`|hi − lo| < 1e-14·lo`) …
            const TOL: f64 = 1e-14;
            // … and `reg_lower_inc_gamma`'s own declared convergence test, amplified by 1/α.
            const DELTA_P: f64 = 1e-15;
            Ok((TOL + DELTA_P / alpha + (k + 3.0) * U) * truth.abs())
        }
        "tkf-log-assembly" => {
            let l = need("log_mag_max")?.abs();
            Ok(36.0 * U * l + 16.0 * U)
        }
        other => Err(format!("unknown bound formula {other:?} (registered: {})", BOUND_FORMULAS.join(", "))),
    }
}

// ───────────────────────────────────────────────────────── the frozen ANSWER

/// An entry where two independently computed high-precision routes disagreed at the frozen digit
/// count.  The generator is REQUIRED to emit these; the loader REFUSES a cell whose lists are
/// non-empty.  Emitting the list (rather than a boolean, or a second identical copy of the digits) is
/// what makes "cross-checked at higher precision" a property the artifacts can be checked against.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct Disagreement {
    pub index: usize,
    pub label: String,
    pub what: String,
    pub a: String,
    pub b: String,
}

/// ONE independent high-precision route, and the entries at which it disagreed with the primary.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct CrossCheckRun {
    /// The algorithmically different route, named as a COMPUTATION rather than a gate.
    pub method: String,
    pub dps: u32,
    /// The significant-digit count at which agreement is asserted.  At least one run must be at
    /// [`REQUIRED_CROSS_CHECK_SIG_DIGITS`], so a weak run cannot satisfy the mandate on its own.
    pub sig_digits: u32,
    pub disagreements: Vec<Disagreement>,
}

/// The high-precision reference, frozen THREE ways.
///
/// Parsing a 25-digit decimal to f64 rounds, at up to 0.5 ULP — so the oracle is frozen as
/// `values_dec` (reproducible, human-readable, re-derivable), `values_hex` (the correctly-rounded f64
/// bits, so an `Exact` cell asserts BITS with no tolerance at all), and `round_residual_ulp` (the
/// oracle's own rounding as an explicit, inspectable term rather than slack hidden inside the bound).
/// With those three every comparison is f64 arithmetic and no arbitrary-precision crate is needed at
/// verify time — which matters, because the lib IS the wasm build and a `[dependencies]` entry would
/// become a FIFTH `BuildInfo::float_deps` in a block whose purpose is to enumerate what can move a
/// float.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct Oracle {
    pub method: String,
    pub dps: u32,
    pub labels: Vec<String>,
    pub shape: Vec<usize>,
    pub values_dec: Vec<String>,
    pub values_hex: Vec<String>,
    pub round_residual_ulp: Vec<f64>,
    pub bound: Bound,
    #[serde(default)]
    pub bound_inputs: BTreeMap<String, f64>,
    pub dps_hi: u32,
    pub dps_hi_disagreements: Vec<Disagreement>,
    /// Every independent high-precision route the generator ran, each with its own disagreement list.
    /// ALL must be empty and at least one must be at [`REQUIRED_CROSS_CHECK_SIG_DIGITS`].
    pub cross_checks: Vec<CrossCheckRun>,
    /// Measured quantities that are NOT part of pass/fail and NOT inputs to the bound, kept because
    /// they calibrate the derivation (e.g. `sym_asym`, the model file's own f64 non-reversibility, and
    /// `sym_eigen_worst_abs_dev`, the symmetrised-eigen route's deviation — flat in dps, which is the
    /// evidence that the input asymmetry rather than precision is what limits that route).
    #[serde(default)]
    pub diagnostics: BTreeMap<String, f64>,
    /// Structural invariant tags, asserted on the FROZEN value by [`check_invariant`] — using neither
    /// the engine nor the oracle, so they catch a wrong reference with a third instrument.
    pub invariants: Vec<String>,
}

impl Oracle {
    /// The oracle's truth as f64, from `values_hex` (the correctly-rounded bits).
    pub fn truth(&self) -> Vec<f64> {
        self.values_hex.iter().map(|h| f64::from_bits(u64::from_str_radix(h, 16).unwrap_or(u64::MAX))).collect()
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct Derivation {
    /// The committed generator, repo-relative.  Its sha256 is RECOMPUTED IN RUST at mint and at load.
    pub generator: String,
    pub generator_sha256: String,
    /// The generation-time toolchain (`mpmath x.y.z, python a.b.c`).  DIAGNOSTIC.
    pub tool: String,
    /// The DERIVATION of the bound, in words, so a reviewer checks the argument rather than the number.
    pub bound_argument: String,
}

/// A DECLARED, tracked failure: the engine is outside this cell's bound today, on purpose, named.
///
/// ★ The declaration is SCOPED, and that is what keeps a known-defect cell from going weak: any entry
/// OUTSIDE the declared scope that exceeds the bound is still a hard [`Verdict::EngineInaccurate`].
/// So a cell whose defect is three diagonal entries still asserts the other 397 at full strength.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct KnownDefect {
    pub id: String,
    /// Where the item is tracked.  A known-failing cell must not be anonymous.
    pub tracked_as: String,
    pub note: String,
    /// The entry labels the declaration covers.  Mutually exclusive with `whole_value`.
    #[serde(default)]
    pub labels: Vec<String>,
    /// `true` when the defect is a property of the WHOLE computation (e.g. an eigensolve that
    /// perturbs every entry), so an entry list would be a 3721-line enumeration of one fact.  Must be
    /// set EXPLICITLY — an empty `labels` alone is an omission, not a decision.
    #[serde(default)]
    pub whole_value: bool,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct KernelMinted {
    pub date: String,
    /// `"high-precision"` — the only accepted value for this family.  A `Regen` is refused outright:
    /// a 60-digit value has no "intentional re-baseline".
    pub oracle: String,
    pub git_sha: String,
    /// The gate or finding that MOTIVATED this cell.  ⚠ CONTEXT, NOT AUTHORITY — unlike an `mcmc`
    /// cell's `gate_at_mint`, this does not certify the value; the [`Derivation`] does.
    pub motivated_by: String,
    /// Independent computations corroborating this cell, each naming a COMPUTATION rather than a gate.
    pub cross_checks: Vec<String>,
    /// `mcmc`-family cells whose kernels this cell puts independent arithmetic under.  ⛔ It does NOT
    /// promote their `trust`: an MCMC chain's trust is not a function of its kernels' trust (the chain
    /// also depends on the RNG stream, move dispatch, Hastings algebra and history surgery, none of
    /// which a kernel cell touches).  What it buys is a countable coverage statement.
    #[serde(default)]
    pub covers: Vec<String>,
    pub note: String,
}

/// What the ENGINE measured at mint.  ★ DIAGNOSTIC, deliberately EXCLUDED from pass/fail — the same
/// treatment, and for the same reason, as `BuildInfo`: an accuracy IMPROVEMENT moves every one of these
/// numbers, and a tier that reddens on an improvement invites the mass regen the freeze exists to
/// prevent.  Its job is to give the second ratio (`measured / at_mint`) for free.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct EngineAtMint {
    /// `None` ⇒ the fraction is NOT FINITE, which happens exactly when a [`Bound::Exact`] cell's
    /// engine value differs at all (the allowance is zero, so any error is infinitely many times it).
    /// Recorded as `null` rather than as a capped number: capping would state a false magnitude, and
    /// `f64::INFINITY` is not representable in JSON.
    pub worst_fraction_of_bound: Option<f64>,
    pub worst_index: usize,
    pub worst_label: String,
    pub worst_abs_error: f64,
    pub worst_allowed: f64,
    pub build: BuildInfo,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct KernelCell {
    pub schema: u32,
    pub id: String,
    pub question: KernelQuestion,
    pub oracle: Oracle,
    pub derivation: Derivation,
    #[serde(default)]
    pub known_defect: Option<KnownDefect>,
    pub minted: KernelMinted,
    pub engine_at_mint: EngineAtMint,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct KernelQuestion {
    pub probe: String,
    pub params: serde_json::Value,
    pub oracle_method: String,
    pub dps: u32,
    pub bound: Bound,
    /// sha256 over the canonical bundle of the five fields above.
    pub question_digest: String,
}

/// sha256 over `probe ‖ params(canonical) ‖ oracle_method ‖ dps ‖ bound`.
///
/// The "question" a kernel cell answers is wider than an `mcmc` cell's: changing the ORACLE METHOD or
/// the BOUND changes what is being asked just as much as changing `t` does, so both are inside the
/// digest.  ⚠ Deliberately a SEPARATE function from [`crate::cli::golden::input_digest`] rather than a
/// generalisation of it: generalising would move the four committed `mcmc` cells' digests, turning them
/// all `FIXTURE STALE` at a moment when re-minting them requires the TypeScript reference — i.e. it
/// would break a green tier to satisfy a cosmetic shape preference.
pub fn kernel_question_digest(probe: &str, params: &serde_json::Value, oracle_method: &str, dps: u32, bound: &Bound) -> String {
    let mut h = Sha256::new();
    h.update(b"evolmoves-golden-kernel/1\n");
    h.update(b"probe\n");
    h.update(probe.as_bytes());
    h.update(b"\nparams\n");
    h.update(canonical_json(params).as_bytes());
    h.update(b"\noracle_method\n");
    h.update(oracle_method.as_bytes());
    h.update(b"\ndps\n");
    h.update(dps.to_string().as_bytes());
    h.update(b"\nbound\n");
    h.update(canonical_json(&serde_json::to_value(bound).unwrap_or(serde_json::Value::Null)).as_bytes());
    h.update(b"\n");
    h.hex()
}

/// Key-sorted, whitespace-free JSON, so a re-ordered object is not a question change but a changed
/// VALUE is.  Floats go through `serde_json`'s `float_roundtrip` writer, which is load-bearing for the
/// same reason it is at the wasm boundary: the default parser can be 1 ULP off, which would be 0.5–1
/// ULP of unexplained slack in every bound.
fn canonical_json(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let body: Vec<String> = keys
                .iter()
                .map(|k| format!("{}:{}", serde_json::to_string(k).unwrap_or_default(), canonical_json(&m[*k])))
                .collect();
            format!("{{{}}}", body.join(","))
        }
        serde_json::Value::Array(a) => {
            let body: Vec<String> = a.iter().map(canonical_json).collect();
            format!("[{}]", body.join(","))
        }
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

// ───────────────────────────────────────────────────────── trust, derived rather than asserted

/// The trust level a cell is ENTITLED to claim.  `"high-precision"` requires BOTH checks that earn it,
/// so the strongest level is the one a cell can least easily assert — which is the right direction.
pub fn required_trust(oracle: &str, cross_checks: &[String], d: Option<&Derivation>, dps: u32, dps_hi: u32, cross: &CrossCheckRun) -> &'static str {
    if oracle == "high-precision" && d.is_some() && dps_hi > dps && !cross.method.trim().is_empty() {
        "high-precision"
    } else if cross_checks.iter().any(|c| c == "ts-only") {
        "single-oracle"
    } else {
        "independent"
    }
}

// ───────────────────────────────────────────────────────── structural invariants on the FROZEN value

/// Every registered invariant tag.
pub const INVARIANT_TAGS: [&str; 10] = [
    "stochastic",
    "rows-sum-1",
    "identity",
    "log-identity",
    "rows-sum-0",
    "offdiag-nonneg",
    "detailed-balance",
    "log-probs-nonpositive",
    "mean-1",
    "k1-exactly-one",
];

/// Assert a structural property of the mathematical object on the FROZEN oracle value — using NEITHER
/// the engine NOR the oracle's own arithmetic.  This is the third instrument, and the cheapest: the
/// `stochastic` check alone would have caught #189's `8.4e13` entry.
pub fn check_invariant(tag: &str, truth: &[f64], shape: &[usize]) -> Result<(), String> {
    let n = shape.first().copied().unwrap_or(0);
    let sq = n * n;
    match tag {
        // EXACT: a correctly-rounded transition probability cannot leave [0,1] (a true value of
        // 1 − 1e-70 rounds to exactly 1.0, a true 0 to exactly 0.0), so there is no tolerance here.
        "stochastic" => {
            for (i, &v) in truth.iter().take(sq).enumerate() {
                if !(0.0..=1.0).contains(&v) {
                    return Err(format!("stochastic: entry {i} = {v:e} is outside [0,1]"));
                }
            }
            Ok(())
        }
        "rows-sum-1" => {
            for i in 0..n {
                let s: f64 = (0..n).map(|j| truth[i * n + j]).sum();
                let allow = (n as f64) * U;
                if (s - 1.0).abs() > allow {
                    return Err(format!("rows-sum-1: row {i} sums to {s:.17e} (|Δ| = {:.3e} > n·u = {allow:.3e})", (s - 1.0).abs()));
                }
            }
            Ok(())
        }
        "identity" => {
            for i in 0..n {
                for j in 0..n {
                    let want: f64 = if i == j { 1.0 } else { 0.0 };
                    let got = truth[i * n + j];
                    if got.to_bits() != want.to_bits() {
                        return Err(format!("identity: entry [{i}][{j}] = {got:e}, expected exactly {want}"));
                    }
                }
            }
            Ok(())
        }
        "log-identity" => {
            for i in 0..n {
                for j in 0..n {
                    let want = if i == j { 0.0 } else { f64::NEG_INFINITY };
                    let got = truth[i * n + j];
                    if got.to_bits() != want.to_bits() {
                        return Err(format!("log-identity: entry [{i}][{j}] = {got:e}, expected exactly {want}"));
                    }
                }
            }
            Ok(())
        }
        "rows-sum-0" => {
            let scale = truth.iter().take(sq).copied().fold(0.0f64, |a, b| a.max(b.abs()));
            for i in 0..n {
                let s: f64 = (0..n).map(|j| truth[i * n + j]).sum();
                let allow = (n as f64) * U * scale.max(1.0);
                if s.abs() > allow {
                    return Err(format!("rows-sum-0: row {i} sums to {s:.3e} (> n·u·scale = {allow:.3e})"));
                }
            }
            Ok(())
        }
        "offdiag-nonneg" => {
            for i in 0..n {
                for j in 0..n {
                    if i != j && truth[i * n + j] < 0.0 {
                        return Err(format!("offdiag-nonneg: Q[{i}][{j}] = {:e} < 0", truth[i * n + j]));
                    }
                }
            }
            Ok(())
        }
        // `π_i Q_ij == π_j Q_ji`; requires the probe to emit π after Q (the `rate-matrix` layout).
        "detailed-balance" => {
            if truth.len() < sq + n {
                return Err("detailed-balance: the frozen value does not carry π after Q".into());
            }
            let pi = &truth[sq..sq + n];
            let scale = truth.iter().take(sq).copied().fold(0.0f64, |a, b| a.max(b.abs()));
            let mut worst = 0.0f64;
            for i in 0..n {
                for j in (i + 1)..n {
                    worst = worst.max((pi[i] * truth[i * n + j] - pi[j] * truth[j * n + i]).abs());
                }
            }
            let allow = 4.0 * U * scale.max(1.0);
            if worst > allow {
                return Err(format!("detailed-balance: worst |π_i Q_ij − π_j Q_ji| = {worst:.3e} (> 4·u·scale = {allow:.3e})"));
            }
            Ok(())
        }
        // EXACT: a log-probability cannot be positive.  `-inf` (a structural zero) passes; `+0.0`
        // passes (a probability of exactly 1); anything above zero is not a log-probability at all.
        "log-probs-nonpositive" => {
            for (i, &v) in truth.iter().enumerate() {
                if v.is_nan() || v > 0.0 {
                    return Err(format!("log-probs-nonpositive: entry {i} = {v:e} is not <= 0"));
                }
            }
            Ok(())
        }
        "mean-1" => {
            let k = truth.len() as f64;
            let s: f64 = truth.iter().sum();
            let allow = k * U;
            if (s / k - 1.0).abs() > allow {
                return Err(format!("mean-1: mean is {:.17e} (|Δ| = {:.3e} > k·u = {allow:.3e})", s / k, (s / k - 1.0).abs()));
            }
            Ok(())
        }
        "k1-exactly-one" => {
            if truth.len() != 1 || truth[0].to_bits() != 1.0f64.to_bits() {
                return Err(format!("k1-exactly-one: value is {truth:?}, expected exactly [1.0]"));
            }
            Ok(())
        }
        other => Err(format!("unknown invariant tag {other:?} (registered: {})", INVARIANT_TAGS.join(", "))),
    }
}

// ───────────────────────────────────────────────────────── the generator's output bundle

/// What `scripts/golden/reference/kernel_oracles.py` writes: a complete ANSWER plus its provenance,
/// ready for [`write_kernel_cell`] to re-check and freeze.  Deserialised, never hand-written.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct OracleBundle {
    pub id: String,
    pub probe: String,
    pub params: serde_json::Value,
    #[serde(default)]
    pub note: String,
    #[serde(default)]
    pub covers: Vec<String>,
    #[serde(default)]
    pub known_defect: Option<KnownDefect>,
    pub oracle: Oracle,
    pub derivation: Derivation,
}

// ───────────────────────────────────────────────────────── loading, with every trust gate

/// The digit count at which at least one cross-check run must assert agreement.  A CONSTANT of the
/// family, not a per-cell knob, so a cell cannot satisfy the cross-check mandate with a weak run.
pub const REQUIRED_CROSS_CHECK_SIG_DIGITS: u32 = 25;

/// Load a kernel cell AND apply every trust gate.  Returns [`Verdict::GoldenUntrusted`] rather than a
/// cell when the fixture is not eligible to be believed.
///
/// ⛔ Note what is checked HERE rather than only at mint: the generator sha256, the
/// `values_dec`/`values_hex` consistency, the structural invariants, the empty disagreement lists and
/// the derived trust level.  Running them on EVERY verify is strictly stronger than running them once,
/// and it is the mechanism by which an edited reference value is refused.
pub fn load_kernel_cell(root: &Path, repo_root: &Path, spec: &CellSpec) -> Result<KernelCell, Verdict> {
    let p = root.join(&spec.file);
    let txt = std::fs::read_to_string(&p).map_err(|e| Verdict::IndexDesync {
        detail: format!(
            "cell '{}' is listed in INDEX.json but its file {} cannot be read: {e}",
            spec.id,
            p.display()
        ),
    })?;
    let cell: KernelCell = serde_json::from_str(&txt).map_err(|e| Verdict::GoldenUntrusted {
        id: spec.id.clone(),
        reason: format!("the kernel cell file {} does not parse: {e}", p.display()),
    })?;
    let bad = |reason: String| Verdict::GoldenUntrusted { id: spec.id.clone(), reason };
    if cell.id != spec.id {
        return Err(bad(format!("the file declares id {:?} but the index says {:?}", cell.id, spec.id)));
    }
    if cell.schema != KERNEL_SCHEMA {
        return Err(bad(format!("schema is {}, expected {KERNEL_SCHEMA}", cell.schema)));
    }
    // ── the ORACLE KIND gate.  `high-precision` is the only accepted value: `WriteMode::Regen` is
    // refused for this family, because unlike an engine output a 60-digit value has no "intentional
    // re-baseline" — the only legitimate edit is a re-MINT from a changed generator.
    if cell.minted.oracle != "high-precision" {
        return Err(bad(format!(
            "minted.oracle is {:?}; the kernel family accepts only \"high-precision\".  There is no \
             legitimate re-baseline of a mathematical truth, so `regen` does not apply here",
            cell.minted.oracle
        )));
    }
    if !PROBE_KINDS.contains(&cell.question.probe.as_str()) {
        return Err(bad(format!(
            "unknown probe {:?} (registered: {})",
            cell.question.probe,
            PROBE_KINDS.join(", ")
        )));
    }
    // ── the DERIVATION gate: the cell must not be the sole author of its own authority.
    let d = &cell.derivation;
    if d.generator.trim().is_empty() {
        return Err(bad("derivation.generator is empty — a high-precision cell must name the committed \
                        script that produced it, so the value is REPRODUCIBLE rather than asserted"
            .into()));
    }
    let gen_path = repo_root.join(&d.generator);
    let gen_bytes = std::fs::read(&gen_path).map_err(|e| {
        Verdict::GoldenUntrusted {
            id: spec.id.clone(),
            reason: format!(
                "derivation.generator {:?} cannot be read ({e}) — the generator IS the audit trail; \
                 without it nobody can regenerate and check these numbers",
                gen_path.display()
            ),
        }
    })?;
    let here = sha256_hex(&gen_bytes);
    if here != d.generator_sha256 {
        return Err(bad(format!(
            "derivation.generator_sha256 does not match {} on disk ({}… declared, {}… actual) — the \
             generator has been edited since this value was derived, so the value is no longer \
             reproducible from it.  Re-run the generator and re-mint",
            d.generator,
            &d.generator_sha256[..12.min(d.generator_sha256.len())],
            &here[..12]
        )));
    }
    if d.bound_argument.trim().is_empty() {
        return Err(bad("derivation.bound_argument is empty — a bound must come with its DERIVATION in \
                        words, so a reviewer checks the argument rather than the number"
            .into()));
    }
    let o = &cell.oracle;
    if o.invariants.is_empty() {
        return Err(bad("oracle.invariants is empty — the frozen value must declare structural \
                        properties that can be asserted with NEITHER the engine NOR the oracle"
            .into()));
    }
    if o.dps_hi <= o.dps {
        return Err(bad(format!(
            "oracle.dps_hi ({}) must exceed oracle.dps ({}) — the higher-precision recomputation is \
             what turns \"high precision\" from a label into a checked property",
            o.dps_hi, o.dps
        )));
    }
    if !o.dps_hi_disagreements.is_empty() {
        return Err(bad(format!(
            "oracle.dps_hi_disagreements has {} entr{} — the reference is NOT stable at higher \
             precision, so it is not a reference.  First: {:?}",
            o.dps_hi_disagreements.len(),
            if o.dps_hi_disagreements.len() == 1 { "y" } else { "ies" },
            o.dps_hi_disagreements[0]
        )));
    }
    if o.cross_checks.is_empty() {
        return Err(bad("oracle.cross_checks is empty — a SECOND, algorithmically different \
                        high-precision route is MANDATORY here, because Rust cannot re-derive the \
                        oracle and that second route is what substitutes for the re-derivation"
            .into()));
    }
    for r in &o.cross_checks {
        if r.method.trim().is_empty() {
            return Err(bad("a cross-check run has a blank `method` — it must name the independent \
                            COMPUTATION, not a gate"
                .into()));
        }
        if !r.disagreements.is_empty() {
            return Err(bad(format!(
                "cross-check {:?} has {} disagreement(s) — the two independent routes do not agree at \
                 {} significant digits, so the frozen value is not cross-checked.  First: {:?}",
                r.method,
                r.disagreements.len(),
                r.sig_digits,
                r.disagreements[0]
            )));
        }
    }
    if !o.cross_checks.iter().any(|r| r.sig_digits >= REQUIRED_CROSS_CHECK_SIG_DIGITS) {
        return Err(bad(format!(
            "no cross-check run asserts agreement at {REQUIRED_CROSS_CHECK_SIG_DIGITS} significant \
             digits (strongest: {}) — a weak run cannot satisfy the cross-check mandate",
            o.cross_checks.iter().map(|r| r.sig_digits).max().unwrap_or(0)
        )));
    }
    // ── the ARTIFACT-CONSISTENCY gate: all three representations must describe one value.
    let n = o.values_dec.len();
    if n == 0 {
        return Err(bad("oracle.values_dec is empty — there is nothing frozen".into()));
    }
    if o.values_hex.len() != n || o.round_residual_ulp.len() != n || o.labels.len() != n {
        return Err(bad(format!(
            "oracle arrays disagree in length: values_dec {n}, values_hex {}, round_residual_ulp {}, \
             labels {}",
            o.values_hex.len(),
            o.round_residual_ulp.len(),
            o.labels.len()
        )));
    }
    let expect: usize = o.shape.iter().product();
    if o.shape.len() == 2 && n != expect && n != expect + o.shape[0] {
        return Err(bad(format!(
            "oracle.shape {:?} implies {expect} (or {expect}+{} for a Q‖π layout) values, but {n} are \
             frozen",
            o.shape, o.shape[0]
        )));
    }
    let truth = o.truth();
    for i in 0..n {
        // The 25-digit decimal must round to EXACTLY the frozen bits.  This is a real check on the
        // "correctly rounded" claim, and the reason `values_dec` is frozen at all: it is the
        // reproducible, re-derivable form, and `values_hex` is the comparison operand.
        let parsed: f64 = match o.values_dec[i].trim().parse() {
            Ok(v) => v,
            Err(e) => return Err(bad(format!("values_dec[{i}] = {:?} does not parse: {e}", o.values_dec[i]))),
        };
        if parsed.to_bits() != truth[i].to_bits() {
            return Err(bad(format!(
                "values_dec[{i}] ({}) rounds to 0x{:016x} but values_hex[{i}] is 0x{} — the two frozen \
                 representations of entry {:?} describe DIFFERENT doubles",
                o.values_dec[i],
                parsed.to_bits(),
                o.values_hex[i],
                o.labels[i]
            )));
        }
        // A correctly-rounded double is within half an ULP of the truth.  A larger residual means the
        // oracle's own rounding is wrong, which would silently eat part of the bound.
        if o.round_residual_ulp[i].abs() > 0.5 + 1e-6 {
            return Err(bad(format!(
                "round_residual_ulp[{i}] = {} for entry {:?}: |residual| > 0.5 ULP means `values_hex` is \
                 not the correctly-rounded double of `values_dec`",
                o.round_residual_ulp[i], o.labels[i]
            )));
        }
    }
    // ── the STRUCTURAL-INVARIANT gate, asserted with neither the engine nor the oracle.
    for tag in &o.invariants {
        if let Err(e) = check_invariant(tag, &truth, &o.shape) {
            return Err(bad(format!(
                "the FROZEN reference violates its own declared invariant {tag:?}: {e}.  A reference \
                 that is not a valid instance of the mathematical object cannot certify anything — \
                 this check uses neither the engine nor the oracle, which is why it can catch a wrong \
                 reference"
            )));
        }
    }
    // ── the BOUND gate.
    match &cell.oracle.bound {
        Bound::Exact { why } => {
            if why.trim().is_empty() {
                return Err(bad("Bound::Exact has a blank `why` — an exact assertion must say why the \
                                true answer is exactly representable"
                    .into()));
            }
        }
        Bound::Derived { formula } => {
            if !BOUND_FORMULAS.contains(&formula.as_str()) {
                return Err(bad(format!(
                    "unknown bound formula {formula:?} (registered: {})",
                    BOUND_FORMULAS.join(", ")
                )));
            }
        }
    }
    // ── the TRUST gate: the declared level must be the one the cell is ENTITLED to.
    let want = required_trust(
        &cell.minted.oracle,
        &cell.minted.cross_checks,
        Some(&cell.derivation),
        o.dps,
        o.dps_hi,
        &o.cross_checks[0],
    );
    if spec.trust != want {
        return Err(bad(format!(
            "the index declares trust {:?} but this cell is entitled to {want:?} — the trust level is \
             DERIVED from the oracle kind and the checks actually present, so the strongest level is \
             the one a cell can least easily claim",
            spec.trust
        )));
    }
    // ── a KNOWN DEFECT must not be anonymous.
    if let Some(k) = &cell.known_defect {
        if k.tracked_as.trim().is_empty() || k.id.trim().is_empty() {
            return Err(bad("known_defect must carry both an `id` and a `tracked_as` — a declared \
                            failure that names nothing is indistinguishable from a rotting fixture"
                .into()));
        }
        if k.labels.is_empty() == !k.whole_value {
            return Err(bad(format!(
                "known_defect must declare EXACTLY ONE scope: a non-empty `labels` list, or \
                 `whole_value: true` (it has labels={} and whole_value={}).  An empty scope is an \
                 omission rather than a decision, and a scoped declaration is what keeps the \
                 UNDECLARED entries asserted at full strength",
                k.labels.len(),
                k.whole_value
            )));
        }
        for l in &k.labels {
            if !o.labels.iter().any(|x| x == l) {
                return Err(bad(format!(
                    "known_defect declares label {l:?}, which is not an entry of this probe's output — \
                     a declaration that matches nothing silently covers nothing"
                )));
            }
        }
    }
    Ok(cell)
}

// ───────────────────────────────────────────────────────── comparing the engine to the reference

/// The per-entry comparison result, worst-first.
pub struct KernelComparison {
    pub worst_fraction: f64,
    pub worst_index: usize,
    pub worst_label: String,
    pub worst_abs_error: f64,
    pub worst_allowed: f64,
    pub worst_truth: f64,
    pub worst_engine: f64,
    pub n_compared: usize,
    /// The worst fraction over entries NOT covered by a `known_defect` scope, with its label.  A
    /// declared defect never excuses an undeclared entry.
    pub worst_undeclared_fraction: f64,
    pub worst_undeclared_index: usize,
    pub worst_undeclared_label: String,
    pub worst_undeclared_abs_error: f64,
    pub worst_undeclared_allowed: f64,
    pub worst_undeclared_engine: f64,
    pub worst_undeclared_truth: f64,
    /// Every entry over the bound, by label, capped — so a refusal names what to declare rather than
    /// only the single worst.
    pub over_bound: Vec<String>,
}

/// Compare EVERY entry of the engine's probe output against the frozen reference.
///
/// ⛔ No threshold, no subsetting, no relative-to-the-row-maximum metric — see the module docs.  The
/// returned `worst_fraction` is `max_e |engine_e − truth_e| / allowed_e`, reported on every run so
/// degradation shows as "now at 0.47 of bound" instead of flipping silently.
pub fn compare_to_oracle(cell: &KernelCell, got: &ProbeValue) -> Result<KernelComparison, String> {
    let o = &cell.oracle;
    let truth = o.truth();
    if got.values.len() != truth.len() {
        return Err(format!(
            "the probe returned {} values but {} are frozen — the probe's output SHAPE changed, which \
             is a question change, not an accuracy question",
            got.values.len(),
            truth.len()
        ));
    }
    let declared: &[String] = cell
        .known_defect
        .as_ref()
        .filter(|k| !k.whole_value)
        .map(|k| k.labels.as_slice())
        .unwrap_or(&[]);
    let whole = cell.known_defect.as_ref().is_some_and(|k| k.whole_value);
    let mut c = KernelComparison {
        worst_fraction: 0.0,
        worst_index: 0,
        worst_label: String::new(),
        worst_abs_error: 0.0,
        worst_allowed: 0.0,
        worst_truth: 0.0,
        worst_engine: 0.0,
        n_compared: truth.len(),
        worst_undeclared_fraction: 0.0,
        worst_undeclared_index: 0,
        worst_undeclared_label: String::new(),
        worst_undeclared_abs_error: 0.0,
        worst_undeclared_allowed: 0.0,
        worst_undeclared_engine: 0.0,
        worst_undeclared_truth: 0.0,
        over_bound: Vec::new(),
    };
    for i in 0..truth.len() {
        let g = got.values[i];
        let w = truth[i];
        // ±∞ is a STRUCTURAL value here (a log-space zero), so it must match EXACTLY; a finite engine
        // value where the truth is −∞ (or vice versa) is an infinite error, never a small one.
        let (err, allowed) = if w.is_nan() || g.is_nan() {
            (f64::INFINITY, 0.0)
        } else if w.is_infinite() || g.is_infinite() {
            if w.to_bits() == g.to_bits() {
                (0.0, 0.0)
            } else {
                (f64::INFINITY, 0.0)
            }
        } else {
            let e = (g - w).abs();
            let a = match &o.bound {
                Bound::Exact { .. } => 0.0,
                Bound::Derived { formula } => bound_allowed(formula, &o.bound_inputs, &got.aux, w)?,
            };
            (e, a)
        };
        let frac = if err == 0.0 {
            0.0
        } else if allowed > 0.0 {
            err / allowed
        } else {
            f64::INFINITY
        };
        let label = o.labels.get(i).cloned().unwrap_or_default();
        if frac > c.worst_fraction || (c.worst_label.is_empty() && i == 0) {
            c.worst_fraction = frac;
            c.worst_index = i;
            c.worst_label = label.clone();
            c.worst_abs_error = err;
            c.worst_allowed = allowed;
            c.worst_truth = w;
            c.worst_engine = g;
        }
        let covered = whole || declared.iter().any(|d| d == &label);
        if !covered && frac > c.worst_undeclared_fraction {
            c.worst_undeclared_fraction = frac;
            c.worst_undeclared_index = i;
            c.worst_undeclared_label = label.clone();
            c.worst_undeclared_abs_error = err;
            c.worst_undeclared_allowed = allowed;
            c.worst_undeclared_engine = g;
            c.worst_undeclared_truth = w;
        }
        if frac > 1.0 && c.over_bound.len() < 24 {
            c.over_bound.push(format!("{label} ({frac:.3e}×)"));
        }
    }
    Ok(c)
}

/// Verify one kernel cell.  Returns the verdict AND a one-line report, which is printed on a PASS as
/// well as a failure.
pub fn verify_kernel_cell(root: &Path, repo_root: &Path, spec: &CellSpec) -> (Verdict, String) {
    let cell = match load_kernel_cell(root, repo_root, spec) {
        Ok(c) => c,
        Err(v) => return (v, String::new()),
    };
    let Some(ps) = spec.probe.as_ref() else {
        return (
            Verdict::GoldenUntrusted {
                id: spec.id.clone(),
                reason: "the index entry has no `probe` block, so this is not a kernel cell".into(),
            },
            String::new(),
        );
    };
    // ── (1) STALENESS, before the probe runs: a changed QUESTION can never be a wrong ANSWER.
    let here = kernel_question_digest(
        &ps.probe,
        &ps.params,
        &cell.oracle.method,
        cell.oracle.dps,
        &cell.oracle.bound,
    );
    if here != cell.question.question_digest {
        return (
            Verdict::FixtureStale { id: spec.id.clone(), fields: kernel_stale_fields(&cell, ps) },
            String::new(),
        );
    }
    // ── (2) run the probe (IN PROCESS — this family spawns nothing).
    let Some(f) = probe_impl(&ps.probe) else {
        return (
            Verdict::GoldenUntrusted {
                id: spec.id.clone(),
                reason: format!("no probe implementation for {:?}", ps.probe),
            },
            String::new(),
        );
    };
    let got = match f(root, &ps.params) {
        Ok(v) => v,
        Err(e) => {
            return (
                Verdict::EngineChanged {
                    id: spec.id.clone(),
                    layer: "probe".into(),
                    detail: format!(
                        "  the probe no longer RUNS; the frozen question is unchanged, so this is a \
                         behaviour change, not a stale fixture.\n  {e}"
                    ),
                },
                String::new(),
            )
        }
    };
    // ── (2b) an oracle-supplied ‖S‖₂ must not be INFLATED: ‖S‖₂ ≤ ‖S‖_∞ for a symmetric S, and a
    // larger frozen norm would widen the bound, i.e. silently weaken the test.
    if let Some(&s) = cell.oracle.bound_inputs.get("s_norm") {
        if s > got.aux.s_inf_norm * (1.0 + 1e-12) {
            return (
                Verdict::GoldenUntrusted {
                    id: spec.id.clone(),
                    reason: format!(
                        "the frozen ‖S‖₂ = {s:.6e} exceeds the Rust-computed ‖S‖_∞ = {:.6e}.  For a \
                         symmetric S, ‖S‖₂ ≤ ‖S‖_∞ always, so this value is INFLATED — and an inflated \
                         norm widens the bound, which weakens the test rather than breaking it",
                        got.aux.s_inf_norm
                    ),
                },
                String::new(),
            );
        }
    }
    // ── (3) compare every entry.
    let c = match compare_to_oracle(&cell, &got) {
        Ok(c) => c,
        Err(e) => {
            return (
                Verdict::FixtureStale { id: spec.id.clone(), fields: vec![e] },
                String::new(),
            )
        }
    };
    let report = format!(
        "worst {:.3} of bound @ {} [{}]  (err {:.3e}, allowed {:.3e}, at_mint {:.3}, {} entries compared)",
        c.worst_fraction,
        c.worst_index,
        if c.worst_label.is_empty() { "-" } else { &c.worst_label },
        c.worst_abs_error,
        c.worst_allowed,
        cell.engine_at_mint.worst_fraction_of_bound.unwrap_or(f64::INFINITY),
        c.n_compared
    );
    // ★ A declared defect never excuses an UNDECLARED entry: if anything outside the declared scope
    // is over the bound, that is a hard ENGINE INACCURATE regardless of the declaration.
    if cell.known_defect.is_some() && c.worst_undeclared_fraction > 1.0 {
        return (
            Verdict::EngineInaccurate {
                id: spec.id.clone(),
                probe: ps.probe.clone(),
                index: c.worst_undeclared_index,
                label: c.worst_undeclared_label.clone(),
                fraction_of_bound: c.worst_undeclared_fraction,
                detail: format!(
                    "  This cell DECLARES a known defect, but entry {} [{}] is OUTSIDE the declared \
                     scope and over the bound.\n  engine {:.17e} vs truth {:.17e}\n  |Δ| = {:.6e}, \
                     allowed {:.6e}  ⇒  {:.3e}× the bound\n  declared scope: {}\n  every over-bound \
                     entry: {}",
                    c.worst_undeclared_index,
                    c.worst_undeclared_label,
                    c.worst_undeclared_engine,
                    c.worst_undeclared_truth,
                    c.worst_undeclared_abs_error,
                    c.worst_undeclared_allowed,
                    c.worst_undeclared_fraction,
                    cell
                        .known_defect
                        .as_ref()
                        .map(|k| if k.whole_value { "whole value".to_string() } else { k.labels.join(", ") })
                        .unwrap_or_default(),
                    c.over_bound.join(", ")
                ),
            },
            report,
        );
    }
    let inside = c.worst_fraction <= 1.0;
    match (&cell.known_defect, inside) {
        // Declared failing, and still failing: printed and COUNTED, never silently green.
        (Some(k), false) => (
            Verdict::KnownDefect {
                id: spec.id.clone(),
                tracked_as: k.tracked_as.clone(),
                fraction_of_bound: c.worst_fraction,
                detail: format!(
                    "  {}\n  worst entry {} [{}]: engine {:.17e} (0x{:016x}) vs truth {:.17e}\n  \
                     |Δ| = {:.6e}, allowed {:.6e}  ⇒  {:.3e}× the derived bound\n  {}",
                    k.id,
                    c.worst_index,
                    c.worst_label,
                    c.worst_engine,
                    c.worst_engine.to_bits(),
                    c.worst_truth,
                    c.worst_abs_error,
                    c.worst_allowed,
                    c.worst_fraction,
                    k.note
                ),
            },
            report,
        ),
        // ★ Declared failing but now PASSING: the defect was fixed, so the DECLARATION is now the
        // lie.  This is a hard failure, and it is the half that keeps "red by design" from rotting.
        (Some(k), true) => (
            Verdict::KnownDefectResolved {
                id: spec.id.clone(),
                tracked_as: k.tracked_as.clone(),
                fraction_of_bound: c.worst_fraction,
            },
            report,
        ),
        (None, true) => (Verdict::Ok, report),
        // ⛔ WRONG, measured against something that is not the engine.  NEVER regen this.
        (None, false) => (
            Verdict::EngineInaccurate {
                id: spec.id.clone(),
                probe: ps.probe.clone(),
                index: c.worst_index,
                label: c.worst_label.clone(),
                fraction_of_bound: c.worst_fraction,
                detail: format!(
                    "  engine  {:.17e}  (0x{:016x})\n  truth   {}  (0x{}, residual {:+.3} ULP)\n  \
                     |Δ| = {:.6e}   allowed = {:.6e}   ⇒  {:.3e}× the bound\n  bound: {}\n  oracle: {} @ dps {}\n  \
                     derivation: {}\n  ({} entries compared, none excluded)",
                    c.worst_engine,
                    c.worst_engine.to_bits(),
                    cell.oracle.values_dec.get(c.worst_index).cloned().unwrap_or_default(),
                    cell.oracle.values_hex.get(c.worst_index).cloned().unwrap_or_default(),
                    cell.oracle.round_residual_ulp.get(c.worst_index).copied().unwrap_or(0.0),
                    c.worst_abs_error,
                    c.worst_allowed,
                    c.worst_fraction,
                    match &cell.oracle.bound {
                        Bound::Exact { why } => format!("EXACT — {why}"),
                        Bound::Derived { formula } => format!("derived, formula {formula:?}"),
                    },
                    cell.oracle.method,
                    cell.oracle.dps,
                    cell.derivation.bound_argument,
                    c.n_compared
                ),
            },
            report,
        ),
    }
}

/// Name the fields that make a kernel cell's question different.
fn kernel_stale_fields(cell: &KernelCell, ps: &ProbeSpec) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if cell.question.probe != ps.probe {
        out.push(format!(
            "probe: golden asks {:?}, harness supplies {:?}",
            cell.question.probe, ps.probe
        ));
    }
    // Per-key naming, so a changed `t` is reported as `t` and not as two JSON blobs.
    if let (Some(a), Some(b)) = (cell.question.params.as_object(), ps.params.as_object()) {
        let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
        keys.sort();
        keys.dedup();
        for k in keys {
            let va = a.get(k).map(canonical_json).unwrap_or_else(|| "<absent>".into());
            let vb = b.get(k).map(canonical_json).unwrap_or_else(|| "<absent>".into());
            if va != vb {
                let brief = |s: String| if s.len() > 90 { format!("{}…", &s[..90]) } else { s };
                out.push(format!("{k}: golden asks {}, harness supplies {}", brief(va), brief(vb)));
            }
        }
    } else if canonical_json(&cell.question.params) != canonical_json(&ps.params) {
        out.push("params: the frozen and supplied parameter objects differ".into());
    }
    if out.is_empty() {
        out.push(
            "the canonical question digest differs but no field-level difference was found — the \
             oracle METHOD, the dps or the BOUND changed (all three are part of the question here, \
             because changing what was computed or what is being asserted changes what is being asked \
             just as much as changing an input does)"
                .into(),
        );
    }
    out
}

// ───────────────────────────────────────────────────────── the two refusals the `mcmc` driver owes a
// ───────────────────────────────────────────────────────── kernel cell, single-sourced

/// Why `golden regen` has nothing to do on a `kernel` cell — and the one thing that DOES re-baseline it.
///
/// ⛔ The capability was always closed in substance ([`write_kernel_cell`] takes no `WriteMode`, so no
/// regen path exists in the library), but the CLI used to hand a kernel cell to the `mcmc` loader, so
/// the user-facing refusal read *"the cell file does not parse: missing field `argv`"* — a FALSE
/// statement (the cell parses perfectly; it was given to the wrong parser) that also omitted the only
/// thing the reader needs: that there is no legitimate re-baseline of a mathematical truth.  This
/// repo's **Pattern 8** — a refusal whose message asserts an untrue fact — occurring inside the
/// mechanism built to stop a wrong answer being blessed (`§7.4` of
/// `doc/findings/absolute-reference-tier-2026-11-19.md`).  Single-sourced here because the driver
/// prints it and a test pins it; pinning the MESSAGE and not merely the exit code is the rule, since
/// an exit code cannot say WHICH guard fired.
pub fn regen_refused_for_kernel_cell(id: &str) -> String {
    format!(
        "golden regen: refused for {id} — a kernel cell has NO regen path, and that absence is the \
         family's whole point.  `regen` RE-BASELINES a cell to whatever the engine says today; a \
         kernel cell's frozen value is a HIGH-PRECISION reference computed independently of the \
         engine, and there is no legitimate re-baseline of a mathematical truth.\n  \
         If the engine disagrees with it, the ENGINE is what changed: verify already says so, as \
         ENGINE INACCURATE (exit 5), with the entry, both values, the allowance and the margin.\n  \
         If you believe the REFERENCE is wrong, what changes is the committed high-precision \
         generator named in this cell's `derivation.generator` (plus its independent cross-check \
         route) — and the cell is then RE-MINTED from it, never regenerated from the engine:\n    \
         evolmoves golden mint-kernel --cell {id} --oracle <bundle> --motivated-by <why> …\n  \
         which re-runs the probe, REFUSES a mint the engine is outside the bound of (unless the \
         failure is DECLARED), re-hashes the generator, asserts the declared structural invariants on \
         the frozen value, and loads back what it wrote."
    )
}

/// Why `golden mint` is the wrong verb for a `kernel` cell (its sibling [`regen_refused_for_kernel_cell`]).
///
/// The `mcmc` mint certifies against the TypeScript CLI's bytes; a kernel cell has no `argv` to run and
/// no TS counterpart — its authority is the generator.  Dispatched by the SAME predicate
/// (`spec.probe.is_some()`) as `verify`, so one notion of "which family is this" serves all three
/// verbs and a future fourth cannot quietly route a kernel cell into the `mcmc` path again.
pub fn mint_refused_for_kernel_cell(id: &str) -> String {
    format!(
        "golden mint: refused for {id} — that verb mints an `mcmc` cell, whose authority is a \
         byte-for-byte agreement with the reference CLI at a named argv.  A kernel cell has no argv \
         and no such counterpart: its authority is an independent high-precision computation.  Use:\n    \
         evolmoves golden mint-kernel --cell {id} --oracle <bundle> --motivated-by <why> …"
    )
}

// ───────────────────────────────────────────────────────── minting

/// Freeze a kernel cell from a generator bundle, after FOUR checks — the in-Rust analogue of the
/// `mcmc` family's "re-read the TS bytes and refuse unless they equal the native bytes".
///
/// 1. **Evaluate the comparison at mint and REFUSE if the engine is outside the bound** (unless the
///    bundle DECLARES a `known_defect`).  You may not freeze a reference the engine fails.
/// 2. **Recompute `generator_sha256` in Rust** — the driver cannot assert a provenance it does not
///    have, and an edited generator makes the cell untrusted at the next load.
/// 3. **Assert the declared structural invariants on the FROZEN value** — with neither the engine nor
///    the oracle, so a wrong reference is caught by a third instrument.
/// 4. **Re-assert the cross-check and dps-stability facts about the ARTIFACTS** (empty disagreement
///    lists, at least one run at the full digit count, `values_dec` → `values_hex` consistency).
///
/// ⛔ Checks 2-4 are performed by [`load_kernel_cell`], which this function calls on the cell it has
/// just written, so a cell that cannot be LOADED cannot be MINTED either.
pub fn write_kernel_cell(
    root: &Path,
    repo_root: &Path,
    spec: &CellSpec,
    bundle: &OracleBundle,
    git_sha: &str,
    date: &str,
    motivated_by: &str,
) -> Result<KernelCell, String> {
    let ps = spec.probe.as_ref().ok_or_else(|| {
        format!("mint refused for {}: the index entry has no `probe` block", spec.id)
    })?;
    if bundle.id != spec.id {
        return Err(format!(
            "mint refused: the bundle is for {:?} but the index entry is {:?}",
            bundle.id, spec.id
        ));
    }
    if bundle.probe != ps.probe || canonical_json(&bundle.params) != canonical_json(&ps.params) {
        return Err(format!(
            "mint refused for {}: the bundle answers a DIFFERENT question than the index asks\n  index:  \
             {} {}\n  bundle: {} {}",
            spec.id,
            ps.probe,
            canonical_json(&ps.params),
            bundle.probe,
            canonical_json(&bundle.params)
        ));
    }
    if motivated_by.trim().is_empty() {
        return Err("mint refused: --motivated-by is mandatory.  ⚠ Unlike an mcmc cell's \
                    `gate_at_mint` it is CONTEXT, NOT AUTHORITY — a high-precision cell CREATES \
                    evidence no gate had, which is its reason to exist — but a reference cell must \
                    still say which finding or gate motivated it."
            .into());
    }
    // ── CHECK 2 (eagerly, so the failure names the generator rather than a parse error later).
    let gen_path = repo_root.join(&bundle.derivation.generator);
    let gen_bytes = std::fs::read(&gen_path)
        .map_err(|e| format!("mint refused: derivation.generator {}: {e}", gen_path.display()))?;
    let gen_sha = sha256_hex(&gen_bytes);
    if gen_sha != bundle.derivation.generator_sha256 {
        return Err(format!(
            "mint refused for {}: the bundle claims generator sha256 {}… but {} hashes to {}… — the \
             driver cannot assert a provenance it does not have",
            spec.id,
            &bundle.derivation.generator_sha256[..12.min(bundle.derivation.generator_sha256.len())],
            bundle.derivation.generator,
            &gen_sha[..12]
        ));
    }
    // ── CHECK 3, on the FROZEN value, before anything is written.
    let truth: Vec<f64> = bundle
        .oracle
        .values_hex
        .iter()
        .map(|h| f64::from_bits(u64::from_str_radix(h, 16).unwrap_or(u64::MAX)))
        .collect();
    for tag in &bundle.oracle.invariants {
        check_invariant(tag, &truth, &bundle.oracle.shape).map_err(|e| {
            format!(
                "mint refused for {}: the reference violates its declared invariant {tag:?}: {e}",
                spec.id
            )
        })?;
    }
    // ── CHECK 1: run the probe and refuse an out-of-bound mint.
    let f = probe_impl(&ps.probe).ok_or_else(|| format!("mint refused: no probe {:?}", ps.probe))?;
    let got = f(root, &ps.params).map_err(|e| format!("mint refused for {}: probe failed: {e}", spec.id))?;
    let mut draft = KernelCell {
        schema: KERNEL_SCHEMA,
        id: spec.id.clone(),
        question: KernelQuestion {
            probe: ps.probe.clone(),
            params: ps.params.clone(),
            oracle_method: bundle.oracle.method.clone(),
            dps: bundle.oracle.dps,
            bound: bundle.oracle.bound.clone(),
            question_digest: kernel_question_digest(
                &ps.probe,
                &ps.params,
                &bundle.oracle.method,
                bundle.oracle.dps,
                &bundle.oracle.bound,
            ),
        },
        oracle: bundle.oracle.clone(),
        derivation: bundle.derivation.clone(),
        known_defect: bundle.known_defect.clone(),
        minted: KernelMinted {
            date: date.to_string(),
            oracle: "high-precision".into(),
            git_sha: git_sha.to_string(),
            motivated_by: motivated_by.to_string(),
            cross_checks: bundle
                .oracle
                .cross_checks
                .iter()
                .map(|r| format!("{} @dps={} (agrees to {} sig figs)", r.method, r.dps, r.sig_digits))
                .chain(std::iter::once(format!(
                    "dps-stability: dps={} agrees with dps={} to {} sig figs",
                    bundle.oracle.dps_hi,
                    bundle.oracle.dps,
                    REQUIRED_CROSS_CHECK_SIG_DIGITS
                )))
                .chain(
                    bundle
                        .oracle
                        .invariants
                        .iter()
                        .map(|t| format!("structural: {t} (asserted on the FROZEN value)")),
                )
                .collect(),
            covers: bundle.covers.clone(),
            note: bundle.note.clone(),
        },
        engine_at_mint: EngineAtMint {
            worst_fraction_of_bound: Some(0.0),
            worst_index: 0,
            worst_label: String::new(),
            worst_abs_error: 0.0,
            worst_allowed: 0.0,
            build: BuildInfo::current(),
        },
    };
    let c = compare_to_oracle(&draft, &got).map_err(|e| format!("mint refused for {}: {e}", spec.id))?;
    draft.engine_at_mint = EngineAtMint {
        worst_fraction_of_bound: if c.worst_fraction.is_finite() { Some(c.worst_fraction) } else { None },
        worst_index: c.worst_index,
        worst_label: c.worst_label.clone(),
        worst_abs_error: c.worst_abs_error,
        worst_allowed: c.worst_allowed,
        build: BuildInfo::current(),
    };
    if c.worst_fraction > 1.0 && bundle.known_defect.is_none() {
        return Err(format!(
            "mint refused for {}: the engine is OUTSIDE this cell's bound ({:.3e}× it) at entry {} \
             [{}] — engine {:.17e} vs truth {}.\n  You may not freeze a reference the engine fails: a \
             red-by-design fixture is how a reference gets regenerated away.  Either fix the engine, \
             or DECLARE the failure with a `known_defect` block naming where it is tracked (then the \
             cell is printed and counted every run, and goes RED the day the defect is fixed).",
            spec.id,
            c.worst_fraction,
            c.worst_index,
            c.worst_label,
            c.worst_engine,
            draft.oracle.values_dec.get(c.worst_index).cloned().unwrap_or_default()
        ) + &format!(
            "\n  over-bound entries ({}{}): {}",
            c.over_bound.len(),
            if c.over_bound.len() >= 24 { "+, capped" } else { "" },
            c.over_bound.join(", ")
        ));
    }
    if c.worst_fraction <= 1.0 && bundle.known_defect.is_some() {
        return Err(format!(
            "mint refused for {}: the bundle DECLARES a known defect but the engine is INSIDE the \
             bound ({:.3} of it).  Remove the `known_defect` block — declaring a defect that does not \
             exist would make the cell pass forever on a lie.",
            spec.id, c.worst_fraction
        ));
    }
    // ── write, then CHECK 4 by LOADING what was written (so a cell that cannot be loaded cannot be
    // minted — the load gates and the mint gates are the same gates, by construction).
    let cell_path = root.join(&spec.file);
    let dir = cell_path.parent().ok_or_else(|| format!("{} has no parent", cell_path.display()))?;
    std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let js = serde_json::to_string_pretty(&draft).map_err(|e| format!("serialize cell: {e}"))?;
    std::fs::write(&cell_path, format!("{js}\n")).map_err(|e| format!("write {}: {e}", cell_path.display()))?;
    load_kernel_cell(root, repo_root, spec).map_err(|v| {
        format!(
            "mint refused for {}: the cell this mint just wrote does not LOAD — {v}\n  (the mint gates \
             and the load gates are the same gates; a cell that cannot be believed cannot be frozen)",
            spec.id
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn aux(n: usize, q_inf: f64, s_inf: f64, scale: f64) -> ProbeAux {
        ProbeAux { n, q_inf_norm: q_inf, s_inf_norm: s_inf, scale }
    }

    fn inputs(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
        pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    /// Every registered formula must be implemented, return a POSITIVE allowance for a realistic
    /// input, and REFUSE a missing input rather than silently substituting a default — a defaulted
    /// bound input is a tolerance nobody declared.
    #[test]
    fn every_bound_formula_is_implemented_and_refuses_a_missing_input() {
        let a = aux(20, 6.0, 2.2, 1.0);
        let cases: &[(&str, &[(&str, f64)])] = &[
            ("expm-backward-stable", &[("n", 20.0), ("s_norm", 2.1162), ("t", 0.3)]),
            ("rate-matrix-construction", &[("n", 20.0)]),
            ("gamma-bisection", &[("k", 4.0), ("alpha", 1.0)]),
            ("tkf-log-assembly", &[("log_mag_max", 18.816)]),
        ];
        for f in BOUND_FORMULAS {
            let (_, ins) = cases.iter().find(|(name, _)| *name == f).expect("every formula needs a case");
            let v = bound_allowed(f, &inputs(ins), &a, 0.25).unwrap_or_else(|e| panic!("{f}: {e}"));
            assert!(v > 0.0 && v.is_finite(), "{f} gave {v}");
            // Dropping ANY declared input must be an error, not a default.
            for (k, _) in ins.iter() {
                let mut less = inputs(ins);
                less.remove(*k);
                let e = bound_allowed(f, &less, &a, 0.25).expect_err("a missing input must be refused");
                assert!(e.contains(k), "{f}: dropping {k:?} gave {e:?}");
            }
        }
        assert!(bound_allowed("not-a-formula", &inputs(&[]), &a, 0.0).is_err());
    }

    /// ★ The two bounds RE-DERIVED on 2026-11-21 (`#193`/`#194` retired the mechanisms their
    /// predecessors modelled), pinned EXACTLY — the same discipline as
    /// `the_expm_bound_tracks_its_derivation`, and for the same reason: §7.1 of
    /// `doc/findings/absolute-reference-tier-2026-11-19.md` is a written derivation that drifted from
    /// its implementation, and the only thing that stops that is an equality test recomputing the
    /// declared terms.  ⛔ These must also fail if a bound is widened by a round number: the
    /// coefficients are a flop count (`36 = m + (m−1)·m` at `m = 6`; `16` argument ULPs) and two
    /// tolerances the shipped kernels DECLARE (`1e-14` the relative bracket stop, `1e-15` the
    /// series/continued-fraction convergence test) — not numbers anyone picked.
    #[test]
    fn the_re_derived_bounds_are_exactly_their_declared_terms() {
        let a = aux(5, 0.0, 0.0, 0.0);
        // `tkf-log-assembly`: linear in `log_mag_max`, with the `16·u` argument floor at L = 0.
        let tkf = |l: f64| {
            bound_allowed("tkf-log-assembly", &inputs(&[("log_mag_max", l)]), &a, 0.0).unwrap()
        };
        assert_eq!(tkf(0.0), 16.0 * U, "the argument-rounding floor must survive at log_mag_max = 0");
        assert_eq!(tkf(18.816), 36.0 * U * 18.816 + 16.0 * U, "exactly the two declared terms");
        assert!(tkf(18.816) > tkf(16.712), "the allowance must grow with the largest |log| it covers");
        // ⛔ And it must NOT carry the retired condition number: at the production rates `κ_γ` is
        // 572.9 (t = 0.35), so the predecessor `8·u·(1 + κ_γ)` allowed 5.10e-13 where this allows
        // 7.70e-14 — the re-derivation TIGHTENED the bound 6.6×, and this threshold separates the two.
        assert!(tkf(18.816) < 2.0e-13, "the retired kappa_gamma term must be gone (it allowed 5.1e-13)");
        // `gamma-bisection`: purely RELATIVE in the truth, the signature of #194's relative stop — the
        // predecessor's `tol/α` term was ABSOLUTE and so did NOT vanish with `r_k`.
        let gb = |alpha: f64, k: f64, r: f64| {
            bound_allowed("gamma-bisection", &inputs(&[("k", k), ("alpha", alpha)]), &a, r).unwrap()
        };
        assert_eq!(gb(0.05, 4.0, 0.0), 0.0, "a relative bound must vanish at r_k = 0");
        assert_eq!(gb(0.05, 4.0, 4.0), (1e-14 + 1e-15 / 0.05 + 7.0 * U) * 4.0, "exactly three terms");
        assert_eq!(gb(0.05, 4.0, 8.0), 2.0 * gb(0.05, 4.0, 4.0), "exactly proportional to |r_k|");
        assert!(gb(0.05, 4.0, 1.0) > gb(2.0, 4.0, 1.0), "the 1/alpha amplification must be present");
        assert!(bound_allowed("gamma-bisection", &inputs(&[("k", 4.0), ("alpha", 0.0)]), &a, 1.0).is_err());
        // ★ And `rate-matrix-construction`, the one formula that had no exact pin at all — added here
        // so ALL FOUR are pinned to their declared terms, which is what makes a silent coefficient
        // change impossible.  ⚠ This is the protection that matters, because the cell's
        // `question_digest` covers the formula's TAG, not its arithmetic: re-deriving a bound under an
        // unchanged tag (as `gamma-bisection` just was) does NOT move the digest, and the re-mint was
        // forced by the generator's sha256 instead.  A Rust-only coefficient edit would move neither.
        let rm = aux(20, 0.0, 0.0, 1.5);
        assert_eq!(
            bound_allowed("rate-matrix-construction", &inputs(&[("n", 20.0)]), &rm, 0.25).unwrap(),
            22.0 * U * 0.25 + 20.0 * U * 1.5,
            "rate-matrix-construction must be EXACTLY (n+2)*u*|truth| + n*u*scale"
        );
    }

    /// The `expm-backward-stable` allowance must GROW with `t` and with the norms it is derived from —
    /// if it did not, the derivation would not be the thing being computed.
    #[test]
    fn the_expm_bound_tracks_its_derivation() {
        let a = aux(20, 6.0, 2.2, 1.0);
        let at = |t: f64, s: f64, n: f64| {
            bound_allowed("expm-backward-stable", &inputs(&[("n", n), ("s_norm", s), ("t", t)]), &a, 0.0).unwrap()
        };
        // `n·u·(1 + ‖S‖₂t) + (n+2)·u·‖Q‖_∞·t` ⇒ at t = 0 it collapses to the matmul floor `n·u`.
        assert_eq!(at(0.0, 2.2, 20.0), 20.0 * U);
        // ★ And the whole formula EXACTLY, at t > 0, recomputed here from the two declared terms.
        // The `t = 0` check above cannot see an extra `·t` term (the drifted-prose third term
        // `n·(asym/2)·t` vanishes there), so without this a term could be added to — or dropped
        // from — the implementation and the test would still pass.  §7.1 of
        // `doc/findings/absolute-reference-tier-2026-11-19.md`.
        assert_eq!(
            at(0.3, 2.1162, 20.0),
            20.0 * U * (1.0 + 2.1162 * 0.3) + 22.0 * U * 6.0 * 0.3,
            "the implemented allowance must be EXACTLY the two declared terms and nothing else"
        );
        assert!(at(1.0, 2.2, 20.0) > at(0.3, 2.2, 20.0));
        assert!(at(0.3, 9.9, 20.0) > at(0.3, 2.2, 20.0));
        assert!(at(0.3, 2.2, 61.0) > at(0.3, 2.2, 20.0));
        // ★ The LG08 t = 0.3 cell's own numbers, as a worked anchor: the allowance is single-digit
        // multiples of a ULP, i.e. the bound really is at round-off scale and not a loose fence.
        let lg = at(0.3, 2.1162, 20.0);
        assert!(lg > 3.0e-15 && lg < 1.0e-14, "LG08 t=0.3 allowance is {lg:e}");
    }

    /// The two refusals the `mcmc` driver owes a kernel cell must state the TRUE reason and must not
    /// re-acquire the false one.  (The end-to-end assertion — that the CLI actually DISPATCHES here,
    /// exits non-zero and writes nothing — is `golden_regen_and_mint_refuse_a_kernel_cell_by_name` in
    /// `rust/tests/golden_mcmc.rs`; this pins the WORDS at their single source.)
    #[test]
    fn the_kernel_cell_refusals_name_the_real_reason() {
        let r = regen_refused_for_kernel_cell("kernel/expm-lg08-t0.3");
        assert!(r.contains("kernel/expm-lg08-t0.3"));
        assert!(r.contains("NO regen path"), "{r}");
        assert!(r.contains("no legitimate re-baseline of a mathematical truth"), "{r}");
        assert!(r.contains("mint-kernel"), "a refusal must name what to do instead: {r}");
        let m = mint_refused_for_kernel_cell("kernel/expm-lg08-t0.3");
        assert!(m.contains("mint-kernel"), "{m}");
        // ⛔ The claim the old, wrongly-routed refusal made.  The cell parses; it reached the wrong
        // parser — and a refusal that asserts a false fact is this repo's Pattern 8.
        for msg in [&r, &m] {
            assert!(!msg.contains("does not parse"), "{msg}");
            assert!(!msg.contains("missing field"), "{msg}");
        }
    }

    /// ★ The invariant that would have caught #189 ON ITS OWN, with neither the engine nor the oracle:
    /// a transition "probability" of 8.4e13 is not in [0,1].
    #[test]
    fn the_stochastic_invariant_catches_the_189_shape() {
        let mut p = vec![0.0f64; 4];
        p[0] = 1.0;
        p[3] = 1.0;
        p[1] = 0.0;
        p[2] = 0.0;
        assert!(check_invariant("stochastic", &p, &[2, 2]).is_ok());
        p[1] = 8.4e13;
        let e = check_invariant("stochastic", &p, &[2, 2]).expect_err("an entry of 8.4e13 must be refused");
        assert!(e.contains("outside [0,1]"), "{e}");
        assert!(e.contains("8.4"), "the message must name the value: {e}");
        // ...and a NEGATIVE entry too (#187's symptom, 126 of them on LG08 at t = 1e-17).
        p[1] = -1e-20;
        assert!(check_invariant("stochastic", &p, &[2, 2]).is_err());
        // Unregistered tags are refused rather than silently passing.
        assert!(check_invariant("made-up", &p, &[2, 2]).is_err());
    }

    /// The EXACT invariants are bit assertions with no margin: `exp(0·t) = I`, `log` of it
    /// `{0, −∞}`, and `yang_gamma_rates(1, α) = [1.0]`.  One ULP off must FAIL.
    #[test]
    fn the_exact_invariants_have_no_margin() {
        let mut i2 = vec![1.0f64, 0.0, 0.0, 1.0];
        assert!(check_invariant("identity", &i2, &[2, 2]).is_ok());
        i2[0] = f64::from_bits(1.0f64.to_bits() - 1); // 1 − 2⁻⁵³, the lossy √π round-trip's value
        let e = check_invariant("identity", &i2, &[2, 2]).expect_err("1 ULP below 1.0 must FAIL");
        assert!(e.contains("expected exactly 1"), "{e}");

        let mut l2 = vec![0.0f64, f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0];
        assert!(check_invariant("log-identity", &l2, &[2, 2]).is_ok());
        l2[0] = -1.1102230246251565e-16; // the diagonal the `+I` finding reports
        assert!(check_invariant("log-identity", &l2, &[2, 2]).is_err());

        assert!(check_invariant("k1-exactly-one", &[1.0], &[1]).is_ok());
        assert!(check_invariant("k1-exactly-one", &[f64::from_bits(1.0f64.to_bits() + 1)], &[1]).is_err());
        assert!(check_invariant("log-probs-nonpositive", &[0.0, -1.0, f64::NEG_INFINITY], &[3]).is_ok());
        assert!(check_invariant("log-probs-nonpositive", &[1e-17], &[1]).is_err());
    }

    /// The question digest must move with EVERY field of the question — including the oracle method and
    /// the bound, because changing what was computed, or what is being asserted, changes what is being
    /// asked just as much as changing an input does.
    #[test]
    fn the_kernel_question_digest_moves_with_every_field() {
        let p = serde_json::json!({"generator": {"kind": "zero", "pi": [0.5, 0.5]}, "t": 0.3});
        let b = Bound::Derived { formula: "expm-backward-stable".into() };
        let base = kernel_question_digest("reversible-expm", &p, "m", 60, &b);
        assert_ne!(base, kernel_question_digest("reversible-log-expm", &p, "m", 60, &b));
        let p2 = serde_json::json!({"generator": {"kind": "zero", "pi": [0.5, 0.5]}, "t": 0.7});
        assert_ne!(base, kernel_question_digest("reversible-expm", &p2, "m", 60, &b));
        assert_ne!(base, kernel_question_digest("reversible-expm", &p, "other", 60, &b));
        assert_ne!(base, kernel_question_digest("reversible-expm", &p, "m", 80, &b));
        assert_ne!(
            base,
            kernel_question_digest("reversible-expm", &p, "m", 60, &Bound::Exact { why: "x".into() })
        );
        // A re-ORDERED params object is the SAME question (canonical JSON), a changed VALUE is not.
        let reordered = serde_json::json!({"t": 0.3, "generator": {"pi": [0.5, 0.5], "kind": "zero"}});
        assert_eq!(base, kernel_question_digest("reversible-expm", &reordered, "m", 60, &b));
    }

    /// `required_trust` must DERIVE the strongest level only when both earning checks are present, so
    /// `high-precision` is the level a cell can least easily claim.
    #[test]
    fn trust_is_derived_not_declared() {
        let d = Derivation {
            generator: "g".into(),
            generator_sha256: "0".repeat(64),
            tool: "mpmath".into(),
            bound_argument: "because".into(),
        };
        let strong = CrossCheckRun { method: "a second route".into(), dps: 60, sig_digits: 25, disagreements: vec![] };
        let blank = CrossCheckRun { method: "  ".into(), dps: 60, sig_digits: 25, disagreements: vec![] };
        assert_eq!(required_trust("high-precision", &[], Some(&d), 60, 120, &strong), "high-precision");
        // No second route named ⇒ not entitled to the strongest level.
        assert_eq!(required_trust("high-precision", &[], Some(&d), 60, 120, &blank), "independent");
        // No higher-precision recomputation ⇒ likewise.
        assert_eq!(required_trust("high-precision", &[], Some(&d), 60, 60, &strong), "independent");
        // No derivation at all ⇒ likewise.
        assert_eq!(required_trust("high-precision", &[], None, 60, 120, &strong), "independent");
        assert_eq!(required_trust("ts-cli", &["ts-only".to_string()], None, 0, 0, &strong), "single-oracle");
    }

    /// The probe registry must be complete and the generator resolution tagged-data-driven.
    #[test]
    fn the_probe_registry_is_complete_and_generators_are_tagged_data() {
        for k in PROBE_KINDS {
            assert!(probe_impl(k).is_some(), "{k}");
        }
        assert!(probe_impl("nope").is_none());
        let root = Path::new(".");
        // A 2-state reversible GTR, resolved from pure inline data.
        let g = serde_json::json!({"kind": "gtr", "pi": [0.3, 0.7], "exch": [2.0], "normalize": true});
        let (n, q, pi) = resolve_generator(root, &g).expect("gtr");
        assert_eq!((n, pi.len()), (2, 2));
        for i in 0..2 {
            let s: f64 = (0..2).map(|j| q[i * 2 + j]).sum();
            assert!(s.abs() < 1e-15, "row {i} of a rate matrix must sum to 0, got {s:e}");
        }
        // The ZERO generator — the `+I` invariant class as TS folded it.
        let z = serde_json::json!({"kind": "zero", "pi": [0.5, 0.5]});
        let (_, qz, _) = resolve_generator(root, &z).expect("zero");
        assert!(qz.iter().all(|&v| v == 0.0));
        assert!(resolve_generator(root, &serde_json::json!({"kind": "invented"})).is_err());
    }
}
