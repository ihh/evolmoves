//! The Mode-2 tree-prior scalar slide DRIVERS — five kernels that twenty-six `run_move` arms used to
//! spell out one at a time.
//!
//! ## Why this exists
//!
//! The 2026-10-29 owner-composition sweep declined a descriptor table for `run_move` on the ground
//! that nominally-similar slides differ in **the float association of the prior fold** — three
//! incompatible spellings, so a table would need "one enum variant per arm: no dedup".  Phase 4
//! (I8a) removed that constraint: every arm now folds ONE `full_prior_from_param` over the
//! `PriorTerms` registry.  ✔ RE-MEASURED after it: normalising each arm's body modulo (field name,
//! σ-field name, arm code) leaves **FIVE exact-duplicate families covering 26 of the 76 arms and
//! 517 of their lines**, every member textually identical to its siblings.  That is the dedup the
//! decline said did not exist, and it only became true once the fold was unified.
//!
//! | family | driver | arms |
//! |---|---|---|
//! | scalar, GUARDED σ, multiplicative log-space | [`mode2_log_slide`] | 31, 33, 36, 38, 39, 41, 42, 43, 44, 45, 46, 47 |
//! | scalar, GUARDED σ, LOGIT space (+ an out-of-support guard draw) | [`mode2_logit_slide`] | 32, 37, 40, 48 |
//! | vector element, DIRECT σ, `logHR = z` | [`mode2_vector_z_slide`] | 52, 57, 58, 99, 102, 103 |
//! | len-1 slot stored as a SCALAR, DIRECT σ, `logHR = z` | [`mode2_unit_z_slide`] | 100, 101 |
//! | vector element, GUARDED σ, `logHR = ln x′ − ln x` | [`mode2_vector_log_slide`] | 35, 49 |
//!
//! ⚠⚠ **IT TOOK FIVE READINGS AND FOUR FIXES TO THE NORMALIZER, and every intermediate one looked
//! converged.**  Each undercount was a defect in the MEASUREMENT, not in the code: (1) only
//! line-LEADING `//` was stripped, so an arm with a TRAILING comment read as a singleton — arm 32's
//! `// always false; ε unchanged`, arm 100's `// len-1 slot: draw the index (→0) for rng sync`;
//! (2) stripping them left the trailing WHITESPACE, so arm 32 still did; (3) local `old`/`new` names
//! were canonicalised from a HAND-WRITTEN prefix list that omitted `psi_`, so arm 33 did; (4) a BOUND
//! `let accept_draw = …;` and an INLINE `kernel_accept(rng.random()…)` are the same evaluation order
//! spelled two ways, so arms 35 and 49 did.  ⇒ **20 → 22 → 23 → 24 → 26.**  ★ The reusable rule: a
//! textual duplicate-detector reports a near-duplicate as unique for *whitespace*, and its own
//! "ignore this" lists drift exactly like the lists it is looking for.  Re-run it after each fix.
//!
//! ## ⛔ TWO Mode-2 slides are DELIBERATELY left inline, and the reason is the REFERENCE
//!
//! Arms **50** (`bdmm.deltaSlide`) and **51** (`bdmm.sSlide`) are otherwise [`mode2_vector_log_slide`]
//! and a vector-valued [`mode2_logit_slide`] — except that their index pick is
//! `if len == 1 { 0 } else { … }`, i.e. at length 1 they SPEND NO rng DRAW.  ✔ That is FAITHFUL, not a
//! port defect: `ts/timetree/bdmm.ts` writes `const i = this.len === 1 ? 0 : …;   // len 1 ⇒ no extra
//! rng` in both, while its sibling `ReSlideOperator` (arm 49) draws unconditionally, as does
//! `PositiveVectorSlide` (`ts/phylogeo/mascot.ts`, arms 52/57/58 — `Math.floor(rng() * 1)` still
//! consumes a draw).  So the reference carries THREE operators with TWO opposite len-1 conventions and
//! the port reproduces each.  ⚠ `--bdmm-intervals` DEFAULTS TO 1, so this is the common path, not a
//! corner.  ⇒ each of the two is a one-of-a-kind rng signature, and a driver used once is a rename
//! rather than a dedup; they stay inline, DECLARED in `the_mode2_slide_census_is_stated`, so the
//! divergence is greppable instead of discoverable only by diffing arm 49 against arm 50.
//!
//! ⛔ **Byte-neutrality is BY CONSTRUCTION, not by measurement.** Each driver is the normalised arm
//! body verbatim: the same float operations in the same order, the same rng draws in the same
//! order.  The A/B over a pre-change binary is a CHECK on the transcription, not the argument.
//!
//! ## The three constraints a shared driver has to express, and how each is expressed here
//!
//! 1. **The out-of-support guard draw CONSUMES rng.** [`mode2_logit_slide`] spends an
//!    `rng.random()` on an always-false accept when `s ∉ (0,1)`, and takes NO `sample_normal`.
//!    A driver that skipped either would re-phase the chain from that iteration on.
//! 2. **σ is GUARDED for three drivers and DIRECT for two.** The guarded ones route through
//!    [`guarded_slide_sigma`] (a `ln`→`exp` round-trip keyed on the move code, so an adapted σ
//!    survives); the `PositiveVectorSlide` family reads σ DIRECTLY — the round-trip is NOT applied
//!    and applying it would move the proposal by a ULP.  The same goes for the Jacobian: `ln x′ − ln x` and
//!    `z` are equal in exact arithmetic and DIFFERENT f64s.  ⇒ one driver per OCCURRING combination
//!    of (σ kind, index draw, Jacobian), so an unoccurring one is unrepresentable rather than tested.
//! 3. **A reject RESTORES the old value.** All five mutate in place and write the old value back,
//!    which is what the arms did; not one of the twenty-six clones the state.
//!
//! ## The accessors are `fn` POINTERS, which the no-closures HARD RULE sanctions
//!
//! A field selector is `fn(&mut Mode2State) -> &mut f64` — a plain function pointer that captures
//! NOTHING.  The rule forbids a stored closure over durable configuration; its REQUIRED pattern is
//! "a REGISTRY of PURE functions keyed by a tag", which is exactly this.  Every parameter of a
//! slide (which field, which σ, which code) stays a readable argument at the call site.
//!
//! ⚠ The selector is called FRESH at each use rather than held, because `full_prior_from_param`
//! needs `&Mode2State` while the slide needs `&mut f64` INTO it; a long-lived `&mut` would make the
//! fold unborrowable.  Each `*field(m2.as_mut().unwrap())` reborrow ends at its own semicolon.
//!
//! ## Localisation
//!
//! `kernel_accept` is `#[track_caller]` so a NaN acceptance ratio reports the CALL SITE's
//! `file:line`; with twenty-six arms sharing five call sites that would name the driver, not the move.
//! ⇒ each driver asserts the same invariant FIRST, naming the **move code** — which, unlike a
//! hand-written label, cannot drift from the arm, since the arm's `match` pattern IS the code.
//! That is also closer to the reference, whose throw names the operator
//! (`Term operator '…' produced NaN logAccept`).

#[allow(unused_imports)]
use crate::engine::*;

/// Selects the `f64` a scalar slide moves.
pub(crate) type M2ScalarField = fn(&mut Mode2State) -> &mut f64;
/// Selects the `Vec<f64>` a vector slide moves one element of.
pub(crate) type M2VectorField = fn(&mut Mode2State) -> &mut Vec<f64>;
/// Reads the slide's proposal width off the Mode-2 state.
pub(crate) type M2Sigma = fn(&Mode2State) -> f64;

/// Shared NaN guard: names the MOVE CODE, which `kernel_accept`'s `#[track_caller]` cannot once
/// twenty-six arms share five call sites.
#[inline]
fn assert_not_nan(code: u8, log_accept: f64) {
    assert!(
        !log_accept.is_nan(),
        "NaN logAccept from Mode-2 slide, move code {code} (kernel bug): a NaN acceptance ratio \
         does not reject reliably — `x < NaN` is false — so it would otherwise be absorbed as an \
         ordinary rejection and the chain would continue against a target that failed to evaluate."
    );
}

/// The multiplicative log-space random walk `x' = x·exp(σ·z)` on one Mode-2 scalar,
/// with the log-space Jacobian `ln x' − ln x` and a GUARDED σ.
///
/// Twelve arms: bd.diversification(31), fbd.serialRate(33), bdsky.δ(36), bdsir.R0(38)/δ(39)/N(41),
/// phydyn.R0(42)/γ(43)/origin(44)/N(45), epiinf.Re(46)/δ(47).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mode2_log_slide(
    code: u8,
    field: M2ScalarField,
    sigma_of: M2Sigma,
    mode2: &mut Option<Mode2State>,
    history: &History,
    rng: &mut MersenneTwister,
    guarded_log_sigma: &mut FxHashMap<usize, f64>,
    prior_terms: PriorTerms,
    bl_prior_rate: Option<f64>,
    caps: &CapCfg,
) -> (u8, f64, bool) {
    let cur_prior = full_prior_from_param(prior_terms, bl_prior_rate, history, mode2.as_ref());
    let sigma = guarded_slide_sigma(guarded_log_sigma, code as usize, sigma_of(mode2.as_ref().unwrap()));
    let x_old = *field(mode2.as_mut().unwrap());
    let z = sample_normal(rng);
    let x_new = x_old * (sigma * z).dexp();
    let op_log_hr = x_new.dln() - x_old.dln();
    *field(mode2.as_mut().unwrap()) = x_new;
    let new_prior = full_prior_from_param(prior_terms, bl_prior_rate, history, mode2.as_ref());
    let log_accept = op_log_hr + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    assert_not_nan(code, log_accept);
    let accepted = kernel_accept(accept_draw, log_accept, history, caps);
    if !accepted {
        *field(mode2.as_mut().unwrap()) = x_old;
    }
    (code, log_accept, accepted)
}

/// The LOGIT-space random walk on a Mode-2 scalar confined to `(0,1)`, with the
/// Jacobian `ln(s'(1−s')) − ln(s(1−s))` and a GUARDED σ.
///
/// ⛔ The out-of-support branch SPENDS an `rng.random()` on an always-false accept and takes NO
/// `sample_normal`: that is the rng signature of the arms, and skipping or adding a draw re-phases
/// the chain.  It is also why this cannot be family A with a transform argument.
///
/// Four arms: bd.turnover(32), bdsky.s(37), bdsir.s(40), epiinf.s(48).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mode2_logit_slide(
    code: u8,
    field: M2ScalarField,
    sigma_of: M2Sigma,
    mode2: &mut Option<Mode2State>,
    history: &History,
    rng: &mut MersenneTwister,
    guarded_log_sigma: &mut FxHashMap<usize, f64>,
    prior_terms: PriorTerms,
    bl_prior_rate: Option<f64>,
    caps: &CapCfg,
) -> (u8, f64, bool) {
    let cur_prior = full_prior_from_param(prior_terms, bl_prior_rate, history, mode2.as_ref());
    let s_old = *field(mode2.as_mut().unwrap());
    if !(s_old > 0.0) || !(s_old < 1.0) {
        let accept_draw = rng.random().dln();
        let accepted = accept_draw < f64::NEG_INFINITY;
        return (code, f64::NEG_INFINITY, accepted);
    }
    let sigma = guarded_slide_sigma(guarded_log_sigma, code as usize, sigma_of(mode2.as_ref().unwrap()));
    let z = sample_normal(rng);
    let y = (s_old / (1.0 - s_old)).dln();
    let y_new = y + sigma * z;
    let s_new = 1.0 / (1.0 + (-y_new).dexp());
    let op_log_hr = (s_new * (1.0 - s_new)).dln() - (s_old * (1.0 - s_old)).dln();
    *field(mode2.as_mut().unwrap()) = s_new;
    let new_prior = full_prior_from_param(prior_terms, bl_prior_rate, history, mode2.as_ref());
    let log_accept = op_log_hr + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    assert_not_nan(code, log_accept);
    let accepted = kernel_accept(accept_draw, log_accept, history, caps);
    if !accepted {
        *field(mode2.as_mut().unwrap()) = s_old;
    }
    (code, log_accept, accepted)
}

/// Pick one element of a Mode-2 vector uniformly, multiply it by
/// `exp(σ·z)`, with op log-HR `= σ·z` (the log-space Jacobian of a single coordinate).
///
/// ⛔ σ is read DIRECTLY, NOT through [`guarded_slide_sigma`]: this family's operators adapt ALWAYS
/// (not burn-in-gated), so their σ is stored in linear space and the guarded families' `ln`→`exp`
/// round-trip would move the proposal by a ULP.
///
/// ⚠ TWO rng draws, in this order: the element index, then `sample_normal`.
///
/// Six arms: bdmm.mig(52), mascot.Ne(57)/mig(58), seir.R0(99)/mig(102)/N(103).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mode2_vector_z_slide(
    code: u8,
    field: M2VectorField,
    sigma_of: M2Sigma,
    mode2: &mut Option<Mode2State>,
    history: &History,
    rng: &mut MersenneTwister,
    prior_terms: PriorTerms,
    bl_prior_rate: Option<f64>,
    caps: &CapCfg,
) -> (u8, f64, bool) {
    let cur_prior = full_prior_from_param(prior_terms, bl_prior_rate, history, mode2.as_ref());
    let sigma = sigma_of(mode2.as_ref().unwrap());
    let len = field(mode2.as_mut().unwrap()).len();
    let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
    let old = field(mode2.as_mut().unwrap())[i];
    let z = sigma * sample_normal(rng);
    let new = old * z.dexp();
    let op_log_hr = z;
    field(mode2.as_mut().unwrap())[i] = new;
    let new_prior = full_prior_from_param(prior_terms, bl_prior_rate, history, mode2.as_ref());
    let log_accept = op_log_hr + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    assert_not_nan(code, log_accept);
    let accepted = kernel_accept(accept_draw, log_accept, history, caps);
    if !accepted {
        field(mode2.as_mut().unwrap())[i] = old;
    }
    (code, log_accept, accepted)
}

/// A len-1 `PositiveVectorSlide` whose slot the port stores as a plain `f64` rather than a
/// one-element `Vec`.
///
/// ⛔ **IT STILL SPENDS THE INDEX DRAW.** The reference's `PositiveVectorSlide` is written over an
/// array and evaluates `Math.floor(rng() * 1)` even at length 1, so the draw is part of the chain's
/// rng signature; storing the slot as a scalar must not silently reclaim it.  Arm 101 used to carry
/// that line BARE — `let _ = (rng.random() * 1.0_f64).floor();` with no comment — which is exactly
/// the shape a later reader deletes as dead.  Here the rule lives once, with its reason.
///
/// Two arms: seir.γ(100), seir.origin(101).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mode2_unit_z_slide(
    code: u8,
    field: M2ScalarField,
    sigma_of: M2Sigma,
    mode2: &mut Option<Mode2State>,
    history: &History,
    rng: &mut MersenneTwister,
    prior_terms: PriorTerms,
    bl_prior_rate: Option<f64>,
    caps: &CapCfg,
) -> (u8, f64, bool) {
    let cur_prior = full_prior_from_param(prior_terms, bl_prior_rate, history, mode2.as_ref());
    let sigma = sigma_of(mode2.as_ref().unwrap());
    let _ = (rng.random() * 1.0_f64).floor(); // len-1 slot: draw the index (→0) for rng sync
    let old = *field(mode2.as_mut().unwrap());
    let z = sigma * sample_normal(rng);
    let new = old * z.dexp();
    *field(mode2.as_mut().unwrap()) = new;
    let new_prior = full_prior_from_param(prior_terms, bl_prior_rate, history, mode2.as_ref());
    let log_accept = z + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    assert_not_nan(code, log_accept);
    let accepted = kernel_accept(accept_draw, log_accept, history, caps);
    if !accepted {
        *field(mode2.as_mut().unwrap()) = old;
    }
    (code, log_accept, accepted)
}

/// Pick one element of a Mode-2 vector uniformly and slide it multiplicatively in log space with a
/// GUARDED σ and the log-RATIO Jacobian.
///
/// ⛔ **NOT [`mode2_vector_z_slide`] with a different σ source.** Two things differ and both move
/// floats: σ goes through [`guarded_slide_sigma`]'s `ln`→`exp` round-trip, and the Jacobian is
/// `ln(x·e^{σz}) − ln x` rather than the `σz` the other family reports.  Those are equal in exact
/// arithmetic and different f64s, which is why this is its own function and not a flag.
///
/// ⚠ The index draw is UNCONDITIONAL here, matching `ReSlideOperator`/`PositiveVectorSlide`; the two
/// reference operators that skip it at length 1 are the declared inline arms 50 and 51.
///
/// Two arms: bdsky.Re(35), bdmm.Re(49).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mode2_vector_log_slide(
    code: u8,
    field: M2VectorField,
    sigma_of: M2Sigma,
    mode2: &mut Option<Mode2State>,
    history: &History,
    rng: &mut MersenneTwister,
    guarded_log_sigma: &mut FxHashMap<usize, f64>,
    prior_terms: PriorTerms,
    bl_prior_rate: Option<f64>,
    caps: &CapCfg,
) -> (u8, f64, bool) {
    let cur_prior = full_prior_from_param(prior_terms, bl_prior_rate, history, mode2.as_ref());
    let sigma = guarded_slide_sigma(guarded_log_sigma, code as usize, sigma_of(mode2.as_ref().unwrap()));
    let len = field(mode2.as_mut().unwrap()).len();
    let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
    let old = field(mode2.as_mut().unwrap())[i];
    let z = sample_normal(rng);
    let new = old * (sigma * z).dexp();
    let op_log_hr = new.dln() - old.dln();
    field(mode2.as_mut().unwrap())[i] = new;
    let new_prior = full_prior_from_param(prior_terms, bl_prior_rate, history, mode2.as_ref());
    let log_accept = op_log_hr + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    assert_not_nan(code, log_accept);
    let accepted = kernel_accept(accept_draw, log_accept, history, caps);
    if !accepted {
        field(mode2.as_mut().unwrap())[i] = old;
    }
    (code, log_accept, accepted)
}

#[cfg(test)]
mod mode2_slide_census {
    use std::collections::{BTreeMap, BTreeSet};

    /// How many arms each driver is expected to serve.  ⛔ HAND-WRITTEN, and re-derived exactly by
    /// [`the_mode2_slide_census_is_stated`] — the `STATED_COUNTS` idiom.  Deliberately NOT computed
    /// from the source, because a derived constant always agrees with itself: an arm quietly moved
    /// from one driver to another would move the number with no diff and no failure.
    const STATED: [(&str, usize); 5] = [
        ("mode2_log_slide", 12),
        ("mode2_logit_slide", 4),
        ("mode2_vector_z_slide", 6),
        ("mode2_unit_z_slide", 2),
        ("mode2_vector_log_slide", 2),
    ];

    /// The Mode-2 scalar slides that are DELIBERATELY still spelled inline in `run_move`, with the
    /// reason.  ⛔ A driver used once is a rename, not a dedup — and both of these have an rng
    /// signature no other arm shares.
    const DECLARED_INLINE: [(u32, &str); 2] = [
        (50, "bdmm.deltaSlide — `ts/timetree/bdmm.ts` DeltaSlideOperator picks `this.len === 1 ? 0 : …` \
              with the comment `len 1 ⇒ no extra rng`, so at the DEFAULT --bdmm-intervals 1 it spends \
              no index draw, unlike its sibling ReSlideOperator (arm 49, mode2_vector_log_slide)."),
        (51, "bdmm.sSlide — the same `len === 1 ? 0` skip as arm 50, on a VECTOR-valued logit slide; \
              mode2_logit_slide is scalar-valued and always-draw, so neither existing driver fits."),
    ];

    /// `run_move`'s production source (the `#[cfg(test)]` tail cut, so a synthetic fixture in
    /// `state.rs` can never be read back as a production arm).
    fn run_move_src() -> String {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine/state.rs");
        let s = std::fs::read_to_string(p).expect("read state.rs");
        s[..s.find("#[cfg(test)]").unwrap_or(s.len())].to_string()
    }

    fn mode2_state_fields() -> BTreeSet<String> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine/timetree/state.rs");
        let s = std::fs::read_to_string(p).expect("read timetree/state.rs");
        s.lines()
            .filter_map(|l| l.trim().strip_prefix("pub "))
            .filter_map(|l| l.split_once(':'))
            .map(|(n, _)| n.trim().to_string())
            .filter(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'))
            .collect()
    }

    /// The source of ONE `run_move` arm, delimited by brace matching from its `N => {` line.
    fn arm_body(src: &str, code: u32) -> String {
        let open = format!("            {code} => {{");
        let at = src.find(&open).unwrap_or_else(|| panic!("arm {code} not found"));
        let mut depth = 0i32;
        let mut end = at;
        for (k, c) in src[at..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = at + k + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        assert!(end > at, "arm {code}: unbalanced braces");
        src[at..end].to_string()
    }

    struct Arm { code: u32, driver: String, first_arg: u32, field: String, sigma: String }

    fn scrape() -> Vec<Arm> {
        let src = run_move_src();
        let lines: Vec<&str> = src.lines().collect();
        let mut out = Vec::new();
        for (i, l) in lines.iter().enumerate() {
            let t = l.trim_end();
            let Some(rest) = t.strip_prefix("            ") else { continue };
            let Some((code_s, call)) = rest.split_once(" => ") else { continue };
            let Ok(code) = code_s.parse::<u32>() else { continue };
            let Some(driver) = call.strip_suffix('(') else { continue };
            if !driver.starts_with("mode2_") {
                continue;
            }
            // the four lines that follow are: code, field selector, sigma selector, the shared tail.
            let grab = |n: usize| lines.get(i + n).map(|s| s.trim().to_string()).unwrap_or_default();
            let first_arg = grab(1).trim_end_matches(',').parse::<u32>()
                .unwrap_or_else(|_| panic!("arm {code}: first argument is not a bare move code: {:?}", grab(1)));
            let fld = grab(2);
            let sig = grab(3);
            let pick = |s: &str, pat: &str| -> String {
                let k = s.find(pat).unwrap_or_else(|| panic!("arm {code}: cannot find `{pat}` in {s:?}"));
                s[k + pat.len()..].chars().take_while(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == '_').collect()
            };
            out.push(Arm { code, driver: driver.to_string(), first_arg, field: pick(&fld, "m."), sigma: pick(&sig, "m.") });
        }
        out
    }

    /// ⛔ **THE ONE FAILURE A 26-ARM MECHANICAL CONVERSION INVITES IS A COPY-PASTED SELECTOR.** A
    /// pre/post binary A/B catches it today; after that binary is gone, nothing does.  Two arms
    /// sliding the SAME Mode-2 scalar is not merely wrong — one tree-prior parameter would never be
    /// sampled at all, and the chain would still run, still accept, and still write a plausible file.
    #[test]
    fn no_two_mode2_slides_move_the_same_field() {
        let arms = scrape();
        let mut seen: BTreeMap<&str, u32> = BTreeMap::new();
        for a in &arms {
            if let Some(prev) = seen.insert(&a.field, a.code) {
                panic!("arms {prev} and {} both slide `{}` — one Mode-2 parameter is never sampled", a.code, a.field);
            }
        }
        assert!(arms.len() >= 20, "the arm scraper found only {} slide arm(s) — it is broken", arms.len());
    }

    /// The move code a driver RETURNS is the code the trace and `--move-stats` report; a mismatch
    /// would mis-attribute every proposal of that arm while every value stayed correct.
    #[test]
    fn every_mode2_slide_passes_its_own_match_code() {
        for a in scrape() {
            assert_eq!(a.code, a.first_arg, "arm {} calls {} with code {}", a.code, a.driver, a.first_arg);
        }
    }

    /// Both selectors must name a real `Mode2State` field, and the σ selector must name a σ.  ⚠ The
    /// σ field is NOT always the one matching the value's model prefix — arm 33 slides
    /// `fbd_serial_rate` with `bd_slide_sigma` — so the check is the suffix, not the prefix.
    #[test]
    fn every_mode2_slide_selector_names_a_real_field() {
        let fields = mode2_state_fields();
        assert!(fields.len() > 100, "the Mode2State field scraper found only {} field(s)", fields.len());
        for a in scrape() {
            assert!(fields.contains(&a.field), "arm {}: `{}` is not a Mode2State field", a.code, a.field);
            assert!(fields.contains(&a.sigma), "arm {}: `{}` is not a Mode2State field", a.code, a.sigma);
            assert!(a.sigma.ends_with("_sigma"), "arm {}: `{}` is not a σ field", a.code, a.sigma);
            assert!(!a.field.ends_with("_sigma"), "arm {}: slides the σ field `{}`", a.code, a.field);
        }
    }

    /// The population census: every driver's arm count is a stated literal, and every declared
    /// inline exception carries a substantive reason AND still has the property it is declared for.
    #[test]
    fn the_mode2_slide_census_is_stated() {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for a in scrape() {
            *counts.entry(a.driver).or_default() += 1;
        }
        let stated: BTreeMap<String, usize> = STATED.iter().map(|(d, n)| (d.to_string(), *n)).collect();
        assert_eq!(counts, stated, "the Mode-2 slide population moved; update STATED deliberately");

        let src = run_move_src();
        for (code, why) in DECLARED_INLINE {
            assert!(why.len() > 80, "the declaration for arm {code} is a placeholder, not a reason");
            assert!(!src.contains(&format!("            {code} => mode2_")),
                    "arm {code} is DECLARED inline but now calls a driver — delete its DECLARED_INLINE row");
            // the property it is declared for: the len-1 index-draw skip.
            // ⛔ THE WINDOW IS BRACE-MATCHED, NOT A FIXED CHARACTER COUNT.  The first version took
            // 1600 chars from the arm's opening line; arm 50's body is ~900, so the window spilled
            // into arm 51 — whose OWN `if len == 1 { 0 }` then satisfied arm 50's assertion, and
            // ✔ MEASURED, deleting arm 50's skip left this test GREEN.  A guard whose window reaches
            // a neighbour lets the neighbour vouch for the site under test.
            let body = arm_body(&src, code);
            assert!(body.contains("if len == 1 { 0 }"),
                    "arm {code} no longer skips the index draw at len 1 — its DECLARED_INLINE reason is STALE");
        }
    }
}
