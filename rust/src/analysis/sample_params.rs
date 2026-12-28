//! Issue #46 -- read the per-draw `#=GF param.<slot>` block out of a `mcmc --samples` record, so
//! `posterior-predictive` simulates each replicate from ITS OWN posterior draw.
//!
//! Ported from `ts/postproc/sample-params.ts` (`parseSampleParamGF`) and the slot->params fold in
//! `ts/tkf.ts` (`tkf92ParamsFromState`), 2026-12-28.
//!
//! ⛔ WHY.  The native `posterior-predictive` loaded ONE model from `-m` and simulated every
//! replicate from it.  A run that sampled indel rates or GTR parameters therefore produced a
//! plausible report and exit 0 **from the wrong predictive distribution** -- the starting model, not
//! the posterior.  The slots are written by the `--samples` v2 writer precisely so this can be done
//! (`engine/slots.rs` SAMPLED_PARAM_SLOTS says so in its own doc).

use std::collections::BTreeMap;

/// `#=GF param.unsimulable <flags>` -- the trace was produced with a model the forward simulator
/// cannot reproduce.
pub const PARAM_UNSIMULABLE_TAG: &str = "param.unsimulable";
/// `#=GF param.unrecorded` -- parameters were sampled but their values are not in the trace.
pub const PARAM_UNRECORDED_TAG: &str = "param.unrecorded";
const PARAM_GF_PREFIX: &str = "param.";

/// The `#=GF param.*` content of one Stockholm record.
#[derive(Clone, Debug, Default)]
pub struct ParsedSampleParams {
    /// slot name -> values, in FILE order (the wire order; see `SAMPLED_PARAM_SLOTS`).
    pub extra: Vec<(String, Vec<f64>)>,
    /// `param.unsimulable` payload, if present.
    pub unsimulable: Option<String>,
    /// True if the record carries `param.unrecorded`.
    pub unrecorded: bool,
}

impl ParsedSampleParams {
    pub fn get(&self, slot: &str) -> Option<&[f64]> {
        self.extra.iter().find(|(n, _)| n == slot).map(|(_, v)| v.as_slice())
    }
}

/// Parse the `#=GF param.*` lines out of one Stockholm record's text.
///
/// Mirrors the TS `parseSampleParamGF`, including its two hard errors: an UNKNOWN `param.*` field
/// and a NON-NUMERIC value are both refusals rather than skips -- a field this build does not
/// understand means the trace was written by something whose parameters we cannot honour, and
/// silently ignoring it is exactly the bug this module exists to close.
pub fn parse_sample_param_gf(record_text: &str) -> Result<ParsedSampleParams, String> {
    let mut out = ParsedSampleParams::default();
    for line in record_text.lines() {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let Some(rest) = line.strip_prefix("#=GF") else { continue };
        let rest = rest.trim_start();
        if rest.len() == rest.trim_start().len() && !line.starts_with("#=GF ") && !line.starts_with("#=GF\t") {
            continue; // `#=GFxxx` is not a GF line
        }
        let mut it = rest.splitn(2, char::is_whitespace);
        let tag = it.next().unwrap_or("");
        if !tag.starts_with(PARAM_GF_PREFIX) {
            continue;
        }
        let payload = it.next().unwrap_or("").trim();
        if tag == PARAM_UNSIMULABLE_TAG {
            out.unsimulable = Some(payload.to_string());
            continue;
        }
        if tag == PARAM_UNRECORDED_TAG {
            out.unrecorded = true;
            continue;
        }
        let slot = &tag[PARAM_GF_PREFIX.len()..];
        if !crate::engine::slots::SAMPLED_PARAM_SLOTS.contains(&slot) {
            return Err(format!("unknown sampled-parameter field '#=GF {tag}'"));
        }
        let mut vals: Vec<f64> = Vec::new();
        if !payload.is_empty() {
            for tok in payload.split_whitespace() {
                match tok.parse::<f64>() {
                    Ok(v) if v.is_finite() => vals.push(v),
                    _ => {
                        return Err(format!("non-numeric value in '#=GF {tag} {payload}'"));
                    }
                }
            }
        }
        out.extra.push((slot.to_string(), vals));
    }
    Ok(out)
}

/// The substitution/indel parameters one posterior replicate is simulated under.
///
/// ★ DATA, not a closure: every field is readable, so a `PpSample` can be inspected, logged and
/// compared (the project's standing no-buried-state rule).
#[derive(Clone, Debug)]
pub struct PpParams {
    pub lambda: f64,
    pub mu: f64,
    pub r: f64,
    pub q_row_major: Vec<f64>,
    pub pi: Vec<f64>,
}

/// ⛔ Slots whose fold REPLACES `params.sub` with a generator the forward simulator cannot
/// represent: `mix.*` builds a BLOCKY (C·A)² C-mixture matrix and `rates.*` builds a +Γ/+I RATE
/// MIXTURE of rate-scaled copies.  `simulate_history_capped` takes ONE dense `q_row_major`, so
/// neither can be honoured -- and assembling the blocky matrix densely is forbidden outright
/// (`[[blocky-matrix-stay-sparse]]`).
///
/// ★ A trace carrying one of these is REFUSED rather than simulated from `-m`, which is what the
/// native did before: a wrong answer with exit 0. Declared in the refusal register.
pub const UNREPRESENTABLE_SUB_SLOTS: &[&str] = &[
    "mix.weights",
    "mix.frequencies",
    "mix.exchangeabilities",
    "mix.normalize",
    "rates.gammaAlpha",
    "rates.gammaK",
    "rates.invariantFraction",
];

/// Fold one record's slots onto the base `-m` model (port of `tkf92ParamsFromState`, restricted to
/// the slots the forward simulator can represent -- see `UNREPRESENTABLE_SUB_SLOTS`).
///
/// Returns `Ok(None)` when the record carries no model-parameter slots at all, meaning "use the base
/// model" (an older trace, or a run with nothing sampled).
pub fn pp_params_from_slots(
    parsed: &ParsedSampleParams,
    base: &PpParams,
) -> Result<Option<PpParams>, String> {
    if let Some(bad) = parsed
        .extra
        .iter()
        .map(|(n, _)| n.as_str())
        .find(|n| UNREPRESENTABLE_SUB_SLOTS.contains(n))
    {
        return Err(format!(
            "the trace records a sampled substitution model the forward simulator cannot reproduce \
('{bad}'); posterior-predictive supports sampled indel rates and GTR only. Re-run \
posterior-predictive on a trace from a chain without a site-class or rate mixture."
        ));
    }
    if parsed.extra.is_empty() {
        return Ok(None);
    }
    let mut p = base.clone();
    // `indel.multiplier` SCALES the base rates; `indel.rates` REPLACES them outright with the
    // sampled natural [lambda, mu, r]. Applied in that order so `indel.rates` wins if both are
    // (unusually) present -- the reference's own ordering and its stated reason.
    if let Some(v) = parsed.get("indel.multiplier") {
        let m = *v.first().ok_or("empty 'indel.multiplier'")?;
        if m != 1.0 {
            p.lambda = base.lambda * m;
            p.mu = base.mu * m;
        }
    }
    if let Some(v) = parsed.get("indel.rates") {
        if v.len() < 3 {
            return Err(format!("'indel.rates' needs 3 values, got {}", v.len()));
        }
        p.lambda = v[0];
        p.mu = v[1];
        p.r = v[2];
    }
    let xch = parsed.get("gtr.exchangeabilities");
    let freq = parsed.get("gtr.frequencies");
    match (xch, freq) {
        (Some(x), Some(f)) => {
            // #163: unit-expected-rate normalization is the DEFAULT; the slot carries an explicit
            // choice (1 = normalize, 0 = not), and ABSENT means normalize -- Q is always interpreted
            // in the unit-rate convention.
            let normalize =
                parsed.get("gtr.normalize").map(|v| v.first().copied() == Some(1.0)).unwrap_or(true);
            p.q_row_major = crate::kernels::block_gibbs::build_gtr_q(x, f, normalize);
            p.pi = f.to_vec();
        }
        (None, None) => {}
        _ => {
            return Err(format!(
                "GTR canonical slot present without its mate: {}",
                if xch.is_some() {
                    "`gtr.exchangeabilities` present without `gtr.frequencies`"
                } else {
                    "`gtr.frequencies` present without `gtr.exchangeabilities`"
                }
            ));
        }
    }
    Ok(Some(p))
}

/// Count how many of `records` supplied model parameters, for the run's own report.
pub fn count_with_params(parsed: &[ParsedSampleParams]) -> usize {
    parsed.iter().filter(|p| !p.extra.is_empty()).count()
}

/// Unused today but kept so the module's public surface mirrors the reference's: slot name -> values.
pub fn slots_as_map(p: &ParsedSampleParams) -> BTreeMap<&str, &[f64]> {
    p.extra.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const REC: &str = "# STOCKHOLM 1.0\n#=GF logL -123.5\n#=GF param.indel.rates 0.03 0.04 0.5\nA ACGT\n//";

    #[test]
    fn a_param_block_is_decoded_in_file_order() {
        let p = parse_sample_param_gf(REC).expect("should parse");
        assert_eq!(p.extra.len(), 1);
        assert_eq!(p.extra[0].0, "indel.rates");
        assert_eq!(p.get("indel.rates").unwrap(), &[0.03, 0.04, 0.5]);
        assert!(p.unsimulable.is_none() && !p.unrecorded);
    }

    /// A record with NO param lines means "use the base model" -- not an error, and not a zeroed one.
    #[test]
    fn a_record_without_param_lines_folds_to_none() {
        let p = parse_sample_param_gf("# STOCKHOLM 1.0\n#=GF logL -1\nA ACGT\n//").unwrap();
        assert!(p.extra.is_empty());
        let base = base_params();
        assert!(pp_params_from_slots(&p, &base).unwrap().is_none());
    }

    fn base_params() -> PpParams {
        PpParams { lambda: 0.01, mu: 0.02, r: 0.9, q_row_major: vec![0.0; 16], pi: vec![0.25; 4] }
    }

    /// ★ `indel.rates` REPLACES the base rates -- the whole point of the fix.
    #[test]
    fn indel_rates_replace_the_base_rates() {
        let p = parse_sample_param_gf(REC).unwrap();
        let got = pp_params_from_slots(&p, &base_params()).unwrap().expect("slots present");
        assert_eq!((got.lambda, got.mu, got.r), (0.03, 0.04, 0.5));
    }

    /// `indel.multiplier` SCALES; `indel.rates` wins when both are present (the reference's order).
    #[test]
    fn the_multiplier_scales_and_explicit_rates_win_over_it() {
        let m = parse_sample_param_gf("#=GF param.indel.multiplier 3\n//").unwrap();
        let got = pp_params_from_slots(&m, &base_params()).unwrap().unwrap();
        assert!((got.lambda - 0.03).abs() < 1e-15, "lambda {}", got.lambda);
        assert!((got.mu - 0.06).abs() < 1e-15, "mu {}", got.mu);

        let both = parse_sample_param_gf(
            "#=GF param.indel.multiplier 3\n#=GF param.indel.rates 0.1 0.2 0.3\n//",
        )
        .unwrap();
        let g2 = pp_params_from_slots(&both, &base_params()).unwrap().unwrap();
        assert_eq!((g2.lambda, g2.mu, g2.r), (0.1, 0.2, 0.3), "indel.rates must win");
    }

    /// ⛔ A HALF-PRESENT GTR PAIR IS AN ERROR. Folding one without the other would build a Q from a
    /// sampled half and a base half -- a model neither tier ever scored.
    #[test]
    fn a_gtr_slot_without_its_mate_is_refused() {
        for (one, want) in [
            ("#=GF param.gtr.frequencies 0.25 0.25 0.25 0.25\n//", "`gtr.frequencies` present without"),
            ("#=GF param.gtr.exchangeabilities 1 1 1 1 1 1\n//", "`gtr.exchangeabilities` present without"),
        ] {
            let p = parse_sample_param_gf(one).unwrap();
            let e = pp_params_from_slots(&p, &base_params()).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
    }

    /// ⛔ An UNKNOWN `param.*` field is refused, never skipped: it means the trace was written by
    /// something whose parameters this build cannot honour, and ignoring it is the original bug.
    #[test]
    fn an_unknown_param_field_and_a_non_numeric_value_are_both_refused() {
        let e = parse_sample_param_gf("#=GF param.not.a.real.slot 1 2\n//").unwrap_err();
        assert!(e.contains("unknown sampled-parameter field"), "{e}");
        let e = parse_sample_param_gf("#=GF param.indel.rates 0.1 banana 0.3\n//").unwrap_err();
        assert!(e.contains("non-numeric value"), "{e}");
    }

    /// The two announce-tags are read rather than mistaken for value slots.
    #[test]
    fn the_unsimulable_and_unrecorded_tags_are_recognised() {
        let p = parse_sample_param_gf("#=GF param.unsimulable --summed-out-msa\n//").unwrap();
        assert_eq!(p.unsimulable.as_deref(), Some("--summed-out-msa"));
        assert!(p.extra.is_empty(), "an announce tag is not a value slot");
        let p = parse_sample_param_gf("#=GF param.unrecorded\n//").unwrap();
        assert!(p.unrecorded && p.extra.is_empty());
    }

    /// ⛔ THE DECLARED NARROWING: `mix.*` / `rates.*` fold into a BLOCKY or RATE-MIXTURE generator
    /// the forward simulator cannot represent, so such a trace is REFUSED. Before this, the native
    /// silently simulated it from the fixed `-m` model -- a wrong answer with exit 0, which is
    /// strictly worse than an error. Lifting this needs a non-dense simulator (see the refusal
    /// register).
    #[test]
    fn an_unrepresentable_substitution_mixture_is_refused_rather_than_simulated_from_m() {
        for slot in ["mix.weights", "rates.gammaAlpha", "rates.invariantFraction"] {
            let p = parse_sample_param_gf(&format!("#=GF param.{slot} 0.5\n//")).unwrap();
            let e = pp_params_from_slots(&p, &base_params())
                .unwrap_err();
            assert!(e.contains(slot), "the message must NAME the slot; got {e}");
            assert!(e.contains("cannot reproduce"), "{e}");
        }
    }
}
