//! Model / alphabet resolution: built-in + JSON models, alphabets, nucleotide Q, model-less params, tree-less BioNJ, C-mixture / codon loaders.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion).

#[allow(unused_imports)]
use crate::*;

/// Port of TS `defaultOmegaGrid(G)` (codon-site-omega.ts): G−1 evenly-spaced cells in (0,1] (0.1 +
/// 0.9·i/(G−1)) plus a positive-selection cell ω=2.  G≤1 ⇒ [1.0].  Pure f64 arithmetic ⇒ IEEE-identical.
pub(crate) fn default_omega_grid(g: usize) -> Vec<f64> {
    if g <= 1 {
        return vec![1.0];
    }
    let mut grid: Vec<f64> = (0..g - 1).map(|i| 0.1 + (0.9 * i as f64) / (g - 1) as f64).collect();
    grid.push(2.0);
    grid
}

/// Resolve a model name → (alphabet in the generator's index order, q_row_major, pi).  N9 slice:
/// JC69 DNA + the four empirical protein built-ins (PAML amino-acid order).  DNA HKY/GTR presets, codon,
/// and JSON model files are later increments (part of the full N7 model-config port).
pub(crate) fn model_spec(name: &str) -> Result<(Vec<String>, Vec<f64>, Vec<f64>), String> {
    match name.to_ascii_lowercase().as_str() {
        "jc69" | "jc" => {
            let (q, pi) = jc69_dna();
            Ok((["A", "C", "G", "T"].iter().map(|s| s.to_string()).collect(), q, pi))
        }
        "lg" | "wag" | "jtt" | "dayhoff" => {
            let (q, pi) = evolmoves::models::protein_matrices::built_in_matrix(name)?;
            let alphabet: Vec<String> =
                evolmoves::models::protein_matrices::PAML_ORDER.iter().map(|c| c.to_string()).collect();
            Ok((alphabet, q, pi))
        }
        // A model FILE: either a C-mixture profile model (has a `mixture` array, e.g. lg-c10.json — for
        // --sample-cmixture / --sample-tkfdp) or a codon model JSON (rootprob only, for GY94).
        //
        // ★ For a C-mixture this returns a PLACEHOLDER zero q + class-0 π, because the engine's
        // `(alphabet, q, pi)` triple is a SINGLE A×A generator and a profile mixture is C per-class
        // `(Q_c, π_c)` pairs — representable ONLY behind `PeelSpec::profile_mixture` / `PeelBlock::OwnQ`,
        // i.e. only via a `CMixtureResident`.  (`MixtureCfg` is strictly a RATE mixture: one shared π,
        // scaled rates.)  So the placeholder is only ever INERT when an owner that actually builds that
        // resident from this file is active — `--sample-cmixture` or `--sample-tkfdp`.  Every OTHER caller
        // must be refused BY NAME before it reaches a peel: [`require_profile_mixture_owner`] is that
        // guard, and all three callers of this fn invoke it.  (This is the sibling of the codon branch's
        // fix below, which replaced its own dummy zero Q with the real matrix; here the real generator is
        // not expressible in the return TYPE, so the resolution is a refusal rather than a value.)
        _ if std::path::Path::new(name).is_file() => {
            let text = fs::read_to_string(name).map_err(|e| format!("read model {name}: {e}"))?;
            let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("parse model {name}: {e}"))?;
            if v.get("mixture").is_some() {
                let m = load_cmixture_model_file(name)?;
                Ok((m.alphabet, vec![0.0; m.a * m.a], m.frequencies[0].clone()))
            } else {
                // codon model JSON for GY94: alphabet + equilibrium freqs (rootprob); the Q is NOT built here
                // (GY94 derives its own Q from ω/κ/freqs), so it is ONLY usable with a codon factor.
                load_codon_model_file(name)
            }
        }
        _ => Err(format!("unknown model '{name}' (jc69 | lg | wag | jtt | dayhoff | a codon .json | a C-mixture .json file)")),
    }
}

/// Resolve a model for a RUN: like `model_spec`, but a dense single-matrix model FILE (one carrying
/// `subrate`/`submat`, not a `mixture`) is loaded via `load_model_dense_json` — the port of TS
/// `build-run.ts loadModel` — so its OWN indel rates (`insrate`/`delrate`/`insextprob`) + the #163
/// unit-rate rescale are honoured.  Returns `Some((λ,μ,r))` for such a file (the chain's TKF92 indel
/// params), `None` for a built-in name / codon / C-mixture file (which carry no dense indel rates ⇒ the
/// caller's default λ/μ/r hold — unchanged for the built-in `-m jc69/lg` path).
pub(crate) fn resolve_model_with_rates(name: &str) -> Result<(Vec<String>, Vec<f64>, Vec<f64>, Option<(f64, f64, f64)>), String> {
    if std::path::Path::new(name).is_file() {
        if let Ok(text) = fs::read_to_string(name) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                // A DENSE single-matrix model with a SINGLE-CHAR alphabet (DNA/protein): `alphabet` is a JSON
                // STRING + has `subrate`/`submat` + no `mixture`.  A CODON model (array alphabet, e.g.
                // ecm-rest.json) or a C-mixture stays on the model_spec codon/cmixture path (its own loaders +
                // the handler's default rates — codon-file-rates-via-loadModel is a named deferral).
                let single_char_alphabet = v.get("alphabet").map(|a| a.is_string()).unwrap_or(false);
                if single_char_alphabet && v.get("mixture").is_none() && (v.get("subrate").is_some() || v.get("submat").is_some()) {
                    let (a, q, pi, l, m, r) = evolmoves::io::load_model_dense_json(&text)?;
                    return Ok((a, q, pi, Some((l, m, r))));
                }
                // A CODON model FILE (ARRAY alphabet, e.g. ecm-rest.json): `subrate` + `rootprob`, no
                // `mixture`.  TS `build-run.ts loadModel` treats it EXACTLY like the dense single-char path —
                // the FULL rate matrix (subrate off-diagonals + setNegativeDiagonal + the #163 unit-rate
                // rescale) AND the model's OWN TKF92 indel rates (insrate 0.01 / delrate→0.011 via the λ≥μ
                // guard / insextprob 0.66 for ecm-rest).  `load_codon_model_file` builds that full Q (reusing
                // load_model_dense_json) + validates the STANDARD_CODON_ORDER (load-bearing for the codon
                // factor-override codon_freqs order), and `read_model_indel_fields` parses the SAME indel rates
                // loadModel reads.  The old path returned a DUMMY zero Q + None indel, so the align-proposal
                // BASE generator (scorer_q) was exp(0)=I and the chain ran the modelless default λ/μ/r — BOTH
                // diverging from the TS CLI (the native-vs-TS codon reattachMtm/branch-length bit-identity bug).
                if v.get("mixture").is_none() && (v.get("subrate").is_some() || v.get("submat").is_some()) {
                    let (a, q, pi) = load_codon_model_file(name)?;
                    return Ok((a, q, pi, Some(read_model_indel_fields(&v)?)));
                }
                // A C-MIXTURE model file (has a `mixture` array) ALSO carries its own TKF92 indel rates
                // (`insrate`/`delrate`/`insextprob`/`delextprob`) — TS `build-run.ts loadModel` reads them for
                // EVERY model file, including profile mixtures.  Mirror that EXACTLY (λ=insrate??0.01,
                // μ=delrate??λ·1.1 with the λ≥μ→μ=λ·1.1 guard, r=insextprob??delextprob??0.5) so a
                // `--sample-tkfdp`/`--sample-cmixture`/plain `-m <C-mixture>` run uses the model's indel rates,
                // not the modelless default (the lg-c10 default-vs-model gap was a ~0.95-nat logIndel divergence).
                if v.get("mixture").map(|m| m.is_array()).unwrap_or(false) {
                    let (a, q, pi) = model_spec(name)?;
                    return Ok((a, q, pi, Some(read_model_indel_fields(&v)?)));
                }
            }
        }
    }
    let (a, q, pi) = model_spec(name)?;
    Ok((a, q, pi, None))
}

/// Port of TS `build-run.ts loadModel`'s indel-rate parse: `λ=insrate??0.01`,
/// `μ=delrate??λ·DEFAULT_MU_RATIO`, `r=insextprob??delextprob??0.5`.
///
/// ⛔ A SUPPLIED `λ ≥ μ` is REFUSED, never repaired (`\secref{paramprior}`): at `λ ≥ μ` the
/// TKF equilibrium length law `∝ (λ/μ)^n` is improper, so such a configuration specifies no
/// target distribution at all.  Rewriting it to `λ·1.1` would silently run a DIFFERENT model
/// than the file declares.  An ABSENT `delrate` still defaults to `λ·DEFAULT_MU_RATIO` — that is
/// a default for a field nobody supplied, not a rewrite of one that was.
pub(crate) fn read_model_indel_fields(v: &serde_json::Value) -> Result<(f64, f64, f64), String> {
    let lambda = v.get("insrate").and_then(|x| x.as_f64()).unwrap_or(0.01);
    let mu = v.get("delrate").and_then(|x| x.as_f64()).unwrap_or(lambda * evolmoves::io::DEFAULT_MU_RATIO);
    let r = v.get("insextprob").and_then(|x| x.as_f64())
        .or_else(|| v.get("delextprob").and_then(|x| x.as_f64()))
        .unwrap_or(0.5);
    if lambda >= mu {
        return Err(evolmoves::io::indel_domain_refusal(lambda, mu));
    }
    Ok((lambda, mu, r))
}



// ─── A3: the modelless `--alphabet` path (port of TS `buildModellessParams`, build-run.ts:225) ──────────
// Synthesize a proposal (alphabet, Q, π) + the modelless TKF92 indel defaults {0.01,0.011,0.5} from an
// alphabet spec, with UNIFORM observed freqs (v1 does not re-fit equilibrium from data).  Auto-picks the
// substitution matrix by alphabet kind, matching TS `autoPickProposalModel`: dna/rna → HKY85(κ=2,uniform π),
// protein → LG08.  Codon / custom-'other' / custom-non-PAML-protein are DEFERRED-BY-NAME (clean error).

#[derive(PartialEq)]
pub(crate) enum AlphKind { Dna, Rna, Protein, Codon, Other }

/// Port of TS `alphabetKind` (proposal-models.ts:30): classify by SHAPE.  Single-char & len 4 with {A,C,G,T}
/// (uppercased) → Dna; with {A,C,G,U} → Rna; single-char & len 20 → Protein (LENGTH ONLY — a custom 20-char
/// single-char set is classified Protein, the intentional TS quirk); any multi-char token → Codon; else Other.
pub(crate) fn alphabet_kind(alph: &[String]) -> AlphKind {
    let single = alph.iter().all(|t| t.chars().count() == 1);
    if single && alph.len() == 4 {
        let set: std::collections::HashSet<char> =
            alph.iter().map(|t| t.chars().next().unwrap().to_ascii_uppercase()).collect();
        if ['A', 'C', 'G', 'T'].iter().all(|c| set.contains(c)) { return AlphKind::Dna; }
        if ['A', 'C', 'G', 'U'].iter().all(|c| set.contains(c)) { return AlphKind::Rna; }
    }
    if single && alph.len() == 20 { return AlphKind::Protein; }
    if alph.iter().any(|t| t.chars().count() > 1) { return AlphKind::Codon; }
    AlphKind::Other
}

/// Port of TS `parseAlphabet` (sequence.ts:172): an UNESCAPED comma makes a comma-separated TOKEN list
/// (`\,` is a literal comma inside a token; tokens trimmed, empties dropped); else one Unicode code-point per
/// token (Rust `chars()` == `Array.from`).  Enforces a prefix code + rejects empty.
pub(crate) fn parse_alphabet(input: &str) -> Result<Vec<String>, String> {
    let chars: Vec<char> = input.chars().collect();
    let has_unescaped_comma = chars.iter().enumerate()
        .any(|(i, &c)| c == ',' && (i == 0 || chars[i - 1] != '\\'));
    let tokens: Vec<String> = if has_unescaped_comma {
        let mut toks: Vec<String> = Vec::new();
        let mut cur = String::new();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c == '\\' && i + 1 < chars.len() && chars[i + 1] == ',' { cur.push(','); i += 2; continue; }
            if c == ',' { toks.push(std::mem::take(&mut cur)); i += 1; continue; }
            cur.push(c); i += 1;
        }
        toks.push(cur);
        toks.into_iter().map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect()
    } else {
        chars.iter().map(|c| c.to_string()).collect()
    };
    if tokens.is_empty() { return Err("parseAlphabet: empty alphabet".into()); }
    // Prefix-code validation (no token may be a prefix of another).
    for (i, a) in tokens.iter().enumerate() {
        for (j, b) in tokens.iter().enumerate() {
            if i != j && b.starts_with(a.as_str()) {
                return Err(format!("parseAlphabet: token '{a}' is a prefix of token '{b}' (not a valid prefix code)"));
            }
        }
    }
    Ok(tokens)
}

/// Port of TS `resolveAlphabet` (build-run.ts:198, the modelless/CLI variant): trim+lowercase for preset
/// lookup; 'codon'/'codons' → `codonAlphabet()` (the 61 sense codons in `STANDARD_CODON_ORDER`);
/// dna/rna/protein → the preset string; else parse the ORIGINAL (untrimmed/original-case) spec as a
/// custom alphabet.
pub(crate) fn resolve_alphabet(spec: &str) -> Result<Vec<String>, String> {
    let s = spec.trim().to_ascii_lowercase();
    match s.as_str() {
        // TS `codonAlphabet()` = `[...STANDARD_CODON_ORDER]` (substmodels/codon.ts:138).
        "codon" | "codons" =>
            Ok(evolmoves::models::codon::STANDARD_CODON_ORDER.iter().map(|c| c.to_string()).collect()),
        "dna" => parse_alphabet("ACGT"),
        "rna" => parse_alphabet("ACGU"),
        "protein" => parse_alphabet("ARNDCQEGHILKMFPSTWYV"),
        _ => parse_alphabet(spec), // custom: the ORIGINAL spec (TS passes the untrimmed/original-case string)
    }
}

/// Port of TS `buildNucleotideRateMatrix` (nucleotide.ts:45) specialised to UNIFORM freqs: HKY85 with
/// `Q_ij = π_j·(transition?κ:1)`, unit-rate normalised, negative diagonal.  π = uniform 1/4.  ts/tv per TS
/// `isNucleotideTransition` (both-purine {A,G} or both-pyrimidine {C,T,U}).  Float op-order mirrors TS
/// (meanRate = Σ_i Σ_{j≠i} π_i·(π_j·sOf); off-diag = (π_j·sOf)·inv; diag = −Σ_{j≠i}).  Returns (q_row_major, π).
pub(crate) fn build_nucleotide_q(kappa: f64, alph: &[String]) -> (Vec<f64>, Vec<f64>) {
    let n = alph.len();
    let pi = vec![1.0 / (n as f64); n];
    let letters: Vec<char> = alph.iter().map(|t| t.chars().next().unwrap()).collect();
    let is_ts = |i: usize, j: usize| -> bool {
        let pur = |c: char| c == 'A' || c == 'G';
        let pyr = |c: char| c == 'C' || c == 'T' || c == 'U';
        (pur(letters[i]) && pur(letters[j])) || (pyr(letters[i]) && pyr(letters[j]))
    };
    let mut mean = 0.0f64;
    for i in 0..n { for j in 0..n { if i != j {
        let rate = pi[j] * if is_ts(i, j) { kappa } else { 1.0 };
        mean += pi[i] * rate;
    }}}
    let inv = if mean > 0.0 { 1.0 / mean } else { 1.0 };
    let mut q = vec![0.0f64; n * n];
    for i in 0..n {
        let mut rowsum = 0.0f64;
        for j in 0..n { if i != j {
            let r = pi[j] * (if is_ts(i, j) { kappa } else { 1.0 }) * inv;
            q[i * n + j] = r;
            rowsum += r;
        }}
        q[i * n + i] = -rowsum;
    }
    (q, pi)
}

/// A3 modelless builder: (alphabet, Q, π, modelless-indel λ/μ/r) — the port of TS `buildModellessParams`
/// (build-run.ts:296) over the FULL `autoPickProposalModel` classification (proposal-models.ts:226): the
/// auto-pick default per alphabet KIND is HKY85 (dna/rna), LG08 (protein), GY94 (codon), GTR-warm-init
/// (custom 'other').  The DEFAULT knobs are TS's module constants (`DEFAULT_KAPPA = 2`,
/// `DEFAULT_OMEGA = 0.4`) and the observed frequencies are uniform (`1/A` — TS v1 does not re-fit the
/// equilibrium from data).  `--subst-model` (the explicit model override) is PORTED — see the
/// by-name branch at the top of the body.
/// ★ The reference's `SUBST_FIXED_ALIASES` (`ts/model-selectors.ts`), which `applyModelSelectors`
/// applies BEFORE the name reaches the builder.  Unlisted names pass through unchanged.
pub(crate) fn canonical_fixed_subst_model(name: &str) -> &str {
    match name {
        "jc" => "jc69",
        "k2p" => "k80",
        "hky" => "hky85",
        "lg08" => "lg",
        "gy" => "gy94",
        other => other,
    }
}

pub(crate) fn build_modelless_params(alphabet_spec: &str, subst_model: Option<&str>) -> Result<(Vec<String>, Vec<f64>, Vec<f64>, (f64, f64, f64)), String> {
    let alphabet = resolve_alphabet(alphabet_spec)?;
    let a = alphabet.len();
    // ★★ S30 `--subst-model <fixed matrix>` — PORTED 2026-12-22.  The reference's
    // `buildModellessParams(alphabetSpec, substModel)` picks `proposalModelByName(substModel)` instead
    // of `autoPickProposalModel(kind)` and then calls the SAME `buildProposalQ` — so the only thing a
    // name changes is the generator, with the modelless indel defaults and the user's alphabet intact.
    //
    // ⛔ THE DECISIVE DETAIL, and the one the old refusal got wrong: `buildModellessParams` passes
    //    `observedFreqs: uniform` (build-run.ts:324-325), NOT the input composition.  The refusal said
    //    k80/hky85/f81 "need an EMPIRICAL pi from the input composition" — ✔ MEASURED FALSE, so those
    //    three are no harder than the rest and reduce to the auto-pick builders at uniform frequencies.
    //
    // ⚠ A NAME WHOSE MATRIX DOES NOT MATCH THE ALPHABET IS NOT REFUSED, because ✔ the reference RUNS
    //   it (`--alphabet dna --subst-model lg` exits 0): `buildProposalQ` IGNORES `ctx.alphabet` for an
    //   empirical matrix, so the user gets that matrix's Q/pi against their own token list — the same
    //   positional scoring the protein auto-pick arm below already documents.  Refusing would be a
    //   NARROWING of a configuration the reference accepts.
    if let Some(raw) = subst_model {
        let n = canonical_fixed_subst_model(raw);
        let uniform = vec![1.0 / a as f64; a];
        let (q, pi) = match n {
            // The six empirical protein matrices.  `built_in_matrix` carries four and REFUSES
            // mtrev/hivb by name — a PRE-EXISTING narrowing of the `-m` path, surfaced here unchanged.
            "lg" | "wag" | "jtt" | "dayhoff" | "mtrev" | "hivb" => evolmoves::models::protein_matrices::built_in_matrix(n)?,
            // HKY85 at TS's `DEFAULT_KAPPA = 2`.  k80 is the same builder at EQUAL frequencies, which
            // on this path is what `uniform` already is ⇒ the two coincide exactly, as they do in the
            // reference (`EQUAL_DNA_FREQS` vs `observedFreqs: uniform`).
            // ⛔ MIRRORED REFUSAL: ✔ MEASURED, the reference dies
            //   *"buildNucleotideRateMatrix: expected a 4-symbol nucleotide alphabet, got 20"* — and the
            //   native `build_nucleotide_q` does NOT guard, so without this it RAN where the reference
            //   refuses (caught by the cross-tier sweep, ts=1 rs=0).  Wording is the reference's own.
            "hky85" | "k80" => {
                if a != 4 {
                    return Err(format!("buildNucleotideRateMatrix: expected a 4-symbol nucleotide alphabet, got {a}."));
                }
                build_nucleotide_q(2.0, &alphabet)
            }
            // F81/JC69 are `buildF81PoissonQ(freqs, base)` = GTR with UNIFORM exchangeabilities; at
            // uniform frequencies JC69 and F81 coincide, again exactly as in the reference.
            "f81" | "jc69" | "gtr" => {
                let exch = vec![1.0f64; a * (a - 1) / 2];
                (evolmoves::kernels::block_gibbs::build_gtr_q(&exch, &uniform, true), uniform)
            }
            "gy94" => evolmoves::models::codon::build_gy94_rate_matrix(0.4, 2.0, &uniform, true)
                .map_err(|e| format!("--subst-model 'gy94' over --alphabet '{alphabet_spec}' ({a} tokens): {e}"))?,
            _ => return Err(format!("--subst-model '{raw}' is not a known fixed built-in matrix")),
        };
        // ⛔⛔ A NAMED REFUSAL, NOT A PANIC, where the matrix's state count differs from the alphabet's.
        //   ✔ MEASURED: `--alphabet dna --subst-model lg` RUNS on the reference (exit 0) and PANICKED
        //   natively at `engine/likelihood.rs`'s obs-table coherence assert.  The two tiers differ
        //   STRUCTURALLY: the reference's observation mapping comes from the MATRIX, so a 20-state Q
        //   over a 4-token alphabet simply scores nucleotides positionally against a protein matrix;
        //   the native DERIVES the table from the ALPHABET (B3), so the pair is unrepresentable.
        //   ⇒ a declared PORT gap (the table would have to follow the generator), reported by name so
        //   the user sees the cause instead of a backtrace.
        if q.len() != a * a {
            let states = pi.len();
            return Err(format!(
                "--subst-model '{raw}' builds a {states}-state matrix, but --alphabet '{alphabet_spec}' has \
                 {a} token(s) — not ported: the reference scores the alphabet POSITIONALLY against that \
                 matrix (it runs, exit 0), while the native derives its observation table from the \
                 alphabet, so the pair cannot be represented.  Use a matrix whose state count matches the \
                 alphabet, or pass `-m <model.json>`."));
        }
        return Ok((alphabet, q, pi, (0.01, 0.011, 0.5)));
    }
    let (q, pi) = match alphabet_kind(&alphabet) {
        AlphKind::Dna | AlphKind::Rna => build_nucleotide_q(2.0, &alphabet), // HKY85, κ=2 default, uniform π
        // LG08 (autoPick for kind 'protein').  TS's `empiricalProteinModel.buildProposalQ` IGNORES
        // `ctx.alphabet` entirely — it returns the LG matrix with LG's own PAML-ordered mapping while
        // `buildModellessParams` returns the USER's alphabet — so a CUSTOM 20-single-char set is scored
        // POSITIONALLY against LG (token i ≡ PAML residue i).  Reproduced exactly: the Q/π are LG's, the
        // returned alphabet is the user's, no PAML-order precondition.
        AlphKind::Protein => evolmoves::models::protein_matrices::built_in_matrix("lg")?,
        // GY94 M0 (autoPick for kind 'codon') at the TS defaults ω=DEFAULT_OMEGA=0.4, κ=DEFAULT_KAPPA=2,
        // uniform codon freqs 1/61 — `buildGY94RateMatrix(ω, κ, uniform)` with its `normalize = true`
        // default.  (A multi-char alphabet that is NOT the 61 sense codons has no built-in carrier.)
        AlphKind::Codon => {
            let uniform = vec![1.0 / a as f64; a];
            evolmoves::models::codon::build_gy94_rate_matrix(0.4, 2.0, &uniform, true)
                .map_err(|e| format!("--alphabet '{alphabet_spec}' ({a} multi-char tokens): {e} (the codon auto-pick is Goldman-Yang M0 over the 61 sense codons)"))?
        }
        // GTR warm-init (autoPick for kind 'other'): TS's `buildProposalQ` is
        // `buildF81PoissonQ(observedFreqs, baseSubForCustomAlphabet(alphabet))` = `buildGtrRateMatrix`
        // with UNIFORM exchangeabilities (all 1) + the supplied π, unit-rate normalised.  With uniform
        // observed freqs that is `build_gtr_q(ones, 1/A, normalize)` — the byte-identical Rust port.
        AlphKind::Other => {
            let uniform = vec![1.0 / a as f64; a];
            let exch = vec![1.0f64; a * (a - 1) / 2];
            (evolmoves::kernels::block_gibbs::build_gtr_q(&exch, &uniform, true), uniform)
        }
    };
    Ok((alphabet, q, pi, (0.01, 0.011, 0.5)))
}

/// B1 — the native `mcmc` TREE-LESS path (port of TS `historyFromTreelessInput` →
/// `bionjHistoryFromAlignedMSA`).  ALIGNED input rows (rectangular, incl. gaps) → encode → BioNJ warm-start
/// (distances τ0=1.0 / 5 Newton iters / subs-only → BioNJ → Fitch presence) seeded with THIS run's model,
/// wrapped as the initial [`ParsedTreeMsa`].  Reuses `initial_alignment_pipeline` with a presupplied aligned
/// MSA + NO presupplied tree — its aligned branch is exactly `mf_build_guide`/`calib_bionj_history_data` (=
/// TS `bionjHistoryFromAlignedMSA`) PLUS the BioNJ node_names (which `calib_bionj` drops).  UNALIGNED input ⇒
/// the TS `{needs:'tree'}` error.  The flat A×A `q` is the run's substitution generator (= TS
/// `params.sub.getRepresentativeDense()` for a single-class model); `model_indel` is the run's λ/μ/r (Some
/// for a dense FILE / modelless `--alphabet`), else the built-in TKF92 defaults.
pub(crate) fn build_treeless_bionj_parsed(
    rows: &[(String, String)],
    alphabet: &[String],
    q: &[f64],
    pi: &[f64],
    model_indel: Option<(f64, f64, f64)>,
    seed: u32,
) -> evolmoves::io::ParsedTreeMsa {
    use evolmoves::fsa::pair_selection::Strategy;
    use evolmoves::fsa::pipeline::{
        encode_with_gaps, initial_alignment_pipeline, Aligner, FsaModelParams, PipelineInput,
    };
    if rows.is_empty() {
        die("tree-less input: no sequence rows found".to_string());
    }
    // ALIGNED precondition (TS `alignedInputToMSA` returns null ⇒ `{needs:'tree'}` on ragged input): every
    // row must have the same (gap-inclusive) column count.
    let cols_each: Vec<usize> = rows.iter().map(|(_, s)| s.chars().count()).collect();
    let n_cols = cols_each[0];
    if cols_each.iter().any(|&c| c != n_cols) {
        die("tree-less input is NOT aligned (rows differ in length); run `evolmoves init` first to build an \
             initial alignment + tree, then pass the result (with its `#=GF NH` tree) to `mcmc`"
            .to_string());
    }
    // Encode each aligned row → residues + per-leaf column assignments (the presupplied MSA).
    let mut sequences: Vec<Vec<u32>> = Vec::with_capacity(rows.len());
    let mut col_assignments: Vec<Vec<u32>> = Vec::with_capacity(rows.len());
    let names: Vec<String> = rows.iter().map(|(n, _)| n.clone()).collect();
    for (name, s) in rows {
        let (residues, col_map) = encode_with_gaps(s, alphabet)
            .unwrap_or_else(|e| die(format!("tree-less input: encode row {name}: {e}")));
        sequences.push(residues);
        col_assignments.push(col_map);
    }
    // Reshape the flat A×A generator → row-major Vec<Vec<f64>> for the distance step.
    let a = pi.len();
    let qsub: Vec<Vec<f64>> = (0..a).map(|i| q[i * a..(i + 1) * a].to_vec()).collect();
    // Indel rates for the BioNJ distance (TS `warmModel` = `params.indel`): the resolved model's rates for a
    // dense FILE / modelless path, else the built-in TKF92 defaults (λ=0.05, μ=0.06, r=0.4).
    let (lambda, mu, r) = model_indel.unwrap_or((0.05, 0.06, 0.4));
    let input = PipelineInput {
        sequences: &sequences,
        names: &names,
        params: FsaModelParams { lambda, mu, r, qsub, pi: pi.to_vec() },
        presup_msa: Some((col_assignments, n_cols as u32)),
        presup_tree: None,
        // `mf_build_guide` / `bionjHistoryFromAlignedMSA` defaults (the aligned branch reads ONLY these two).
        tau_init: 1.0,
        n_newton_iters: 5,
        // Step A (the aligner) is SKIPPED for a presupplied MSA ⇒ these are inert; harmless defaults.
        posterior_threshold: 0.0,
        pair_strategy: Strategy::Auto,
        aligner: Aligner::ViterbiSl,
        gap_factor: 1.0,
        top_k_factor: None,
        match_prob_threshold: None,
        seed,
    };
    let out = initial_alignment_pipeline(&input);
    // The warm-start pipeline decodes residues itself, so no extended obs-table is needed here.
    //
    // ⛔ **CORRECTED 2026-11-25 — the previous version of this comment was a Pattern-8 claim.** It read
    // *"canonical indices only — a degenerate code is collapsed to a representative base for the BioNJ
    // guide"*, describing a collapse that did not exist on THIS path: `encode_with_gaps` above REFUSES
    // a degenerate residue outright (`Symbol 'X' not in alphabet …`).  ✔ And that refusal is FAITHFUL
    // rather than a gap — measured, the reference's own tree-less warm start (`alignedInputToMSA`)
    // takes no tolerance argument at all and refuses the same input, so this path must stay strict.
    //
    // ⚠ Which is why W6.A-5's tolerant decode is a NEW function (`encode_with_gaps_tolerant`) used only
    // by `init`, not a change to `encode_with_gaps`: its two callers genuinely need different
    // semantics, and making it tolerant in place would have silently widened THIS one.
    evolmoves::io::ParsedTreeMsa { history: out.history, node_names: out.names, uses_extended: false }
}

/// A C-mixture profile model file (LG+C-style, e.g. lg-c10.json) decoded into the fields the native
/// `--sample-cmixture` / `--sample-tkfdp` wires need — i.e. TS `blockyRateMatrixFromJSON`'s content, read
/// back off the loaded matrix.
///
/// ⛔ `weights` are the RAW per-class file weights, which is NOT what every consumer wants.  TS has TWO
/// conventions and they must not be confused (the 2026-10-30 canary):
///   - `--sample-cmixture` seeds the `mix.weights` SLOT via `mixtureParamsFromRateMatrix`, which pushes
///     `blocky.getClassWeight(c)` — the block's recomputed equilibrium MASS, not the file's declared weight.
///     Use [`CMixtureLoaded::seed_weights`].
///   - `--sample-tkfdp` seeds no slot at all: TS `columnCRPCap2Prior` reads `params.sub` (the matrix as
///     loaded) and applies `getClassWeight` itself, in `tkfdp_class_weight`.  Use `weights` RAW.
/// The two agree only when a class's `rootprob` sums to exactly 1.0 in f64; `lg-c10.json` sums to
/// 0.9999999999999997…1.0000000000000007, so 8 of its 10 classes differ by 1–3 ULP.
pub(crate) struct CMixtureLoaded {
    pub(crate) alphabet: Vec<String>,       // single-char tokens from the top-level `alphabet` string
    pub(crate) a: usize,                    // alphabet size
    pub(crate) weights: Vec<f64>,           // per-class mixture weights AS GIVEN in the file (sum ≈ 1)
    pub(crate) frequencies: Vec<Vec<f64>>,  // C × A per-class equilibria = each class's `rootprob` (= gtrParams freq)
    pub(crate) exchangeabilities: Vec<f64>, // SHARED ρ = class-0's extracted exchangeabilities (canonical, TS convention)
}

impl CMixtureLoaded {
    /// The `mix.weights` slot seed — the port of TS `mixtureParamsFromRateMatrix`, whose per-class push is
    /// `blocky.getClassWeight(c)` = `Σ_i eqmProbs[c·A+i]` = `Σ_i (w_c·π^(c)_i)` (mult-first, ascending `i`,
    /// from `0.0`).  Shares the single-source fold with the engine's three recompute sites so a fifth copy
    /// cannot drift.  See [`evolmoves::engine::class_weight`] for why the association is load-bearing.
    pub(crate) fn seed_weights(&self) -> Vec<f64> {
        (0..self.weights.len())
            .map(|c| evolmoves::engine::class_weight(self.weights[c], &self.frequencies[c]))
            .collect()
    }
}

/// LOADED raw per-class Q (row-major A·A each) for a C-mixture profile-mixture model FILE, bit-matching
/// TS's `blockyRateMatrixFromJSON` → `denseRateMatrixFromJSON(subrate)` `getClassDense(c)`.
///
/// ⛔⛔ **ONE SPELLING, TWO CONSUMERS — that is why this is a function and not twelve inline lines.**  Both
/// the cap-2 TKF-DP path and the plain FIXED profile-mixture chain need the LOADED raw Q rather than an
/// `extract → build_gtr_q` round-trip: that round-trip is ~1e-15 off for empirical mixtures (lg-c10) and
/// accumulates to a branch-length accept flip.  Hand-spelling the extraction at a second site is this
/// estate's highest-severity measured class (a likelihood factor re-spelled, inert until a flag makes the
/// two spellings differ), so the TKF-DP path and the fixed chain read the SAME function.
///
/// `what` names the caller in the “needs a `mixture` array” refusal only; the other three failure modes are
/// I/O- or parse-level and read the same for every caller.
pub(crate) fn load_cmixture_class_q_raw(model: &str, what: &str) -> Vec<Vec<f64>> {
    let model_text = fs::read_to_string(model).unwrap_or_else(|e| die(format!("read -m {model}: {e}")));
    let mv: serde_json::Value =
        serde_json::from_str(&model_text).unwrap_or_else(|e| die(format!("parse -m {model}: {e}")));
    let alphabet_field = mv.get("alphabet").cloned().unwrap_or(serde_json::Value::Null);
    let mixture = mv
        .get("mixture")
        .and_then(|x| x.as_array())
        .cloned()
        .unwrap_or_else(|| die(format!("-m {model}: {what} needs a profile-mixture model with a 'mixture' array")));
    mixture
        .iter()
        .map(|comp| {
            let per_class = serde_json::json!({
                "alphabet": alphabet_field,
                "subrate": comp.get("subrate").cloned(),
                "rootprob": comp.get("rootprob").cloned(),
            });
            let (_a, q, pi, _l, _mu, _r) = evolmoves::io::load_model_dense_json(&per_class.to_string())
                .unwrap_or_else(|e| die(format!("-m {model} per-class dense: {e}")));
            // ⛔⛔ THE ONE PLACE THE TWO TIERS' LOADERS CAN DISAGREE, AND IT IS REFUSED RATHER THAN RISKED.
            // The reference builds a blocky model's blocks with `denseRateMatrixFromJSON`, which does NOT
            // apply the #163 unit-rate rescale; this loader is the port of `loadModel`, which DOES
            // (`io/mod.rs:662`: rescale iff `|rate−1| > 1e-9`).  On every mixture fixture in the repo the
            // rescale is INERT — ✔ MEASURED 2026-12-29 through the reference's own blocks, lg-c10/c20/c30/c40
            // at 4.441e-16 and lg-c50/c60 at 5.551e-16, all ~7 orders inside the guard — so the two agree
            // and the shipped TKF-DP parity is unaffected.  ⚠ But that is a property of THESE FIXTURES, which
            // is exactly what the D13 census warned would 'port and pass BY ACCIDENT OF THE FIXTURE'.
            // ⇒ a non-unit-rate mixture file would make the tiers diverge SILENTLY, so it dies by name here
            // instead.  (`footgun-safety-throw-or-migrate`: never just note a stale assumption.)
            let rate: f64 = (0..pi.len()).fold(0.0f64, |acc, i| acc - pi[i] * q[i * pi.len() + i]);
            if rate.is_finite() && rate > 0.0 && (rate - 1.0).abs() > 1e-9 {
                die(format!(
                    "-m {model}: mixture class has expected substitution rate {rate} (not 1). This \
                     binary's per-class loader applies the #163 unit-rate rescale and the REFERENCE's \
                     blocky loader (denseRateMatrixFromJSON) does NOT, so the two tiers would score this \
                     class with generators differing by the factor {rate} — silently. Every mixture model \
                     shipped with this project is unit-rate per class to ~5e-16, so this is refused rather \
                     than risked. Deferred-by-name: normalise the class to unit expected rate, or pass a \
                     dense single-class model."
                ));
            }
            q
        })
        .collect()
}

/// Load a C-mixture model (`{alphabet, mixture: [{weight, rootprob, subrate}]}`) → the decoded fields.
/// Mirrors TS `blockyRateMatrixFromJSON`: per-class frequency = that class's `rootprob` (what the loaded
/// dense's eqm is, = gtrParamsFromRateMatrix(classDense).frequencies), per-class weight = the file's
/// declared `weight` (what `BlockyRateMatrix`'s ctor multiplies into `eqmProbs`; see
/// [`CMixtureLoaded::seed_weights`] for the `getClassWeight` read-back), and the SHARED exchangeabilities =
/// class-0's `gtr_params_from_rate_matrix(Q_0, π_0).0` (off-diagonal-only ⇒ the diagonal convention is
/// irrelevant).  Any-alphabet single-char model (the lg-c10..c60 fixtures use a 20-aa lowercase string).
pub(crate) fn load_cmixture_model_file(path: &str) -> Result<CMixtureLoaded, String> {
    #[derive(serde::Deserialize)]
    struct Comp {
        weight: f64,
        rootprob: std::collections::HashMap<String, f64>,
        subrate: std::collections::HashMap<String, std::collections::HashMap<String, f64>>,
    }
    #[derive(serde::Deserialize)]
    struct MixJson {
        alphabet: String,
        mixture: Vec<Comp>,
    }
    let text = fs::read_to_string(path).map_err(|e| format!("read model {path}: {e}"))?;
    let m: MixJson = serde_json::from_str(&text).map_err(|e| format!("parse C-mixture model {path}: {e}"))?;
    let alph: Vec<String> = m.alphabet.chars().map(|c| c.to_string()).collect();
    let a = alph.len();
    if m.mixture.is_empty() {
        return Err(format!("C-mixture model {path}: empty `mixture`"));
    }
    let get = |h: &std::collections::HashMap<String, f64>, k: &str, what: &str| -> Result<f64, String> {
        h.get(k).copied().ok_or_else(|| format!("C-mixture model {path}: {what} missing symbol '{k}'"))
    };
    let mut weights = Vec::with_capacity(m.mixture.len());
    let mut frequencies: Vec<Vec<f64>> = Vec::with_capacity(m.mixture.len());
    for comp in &m.mixture {
        weights.push(comp.weight);
        let pi_c: Vec<f64> = alph.iter().map(|s| get(&comp.rootprob, s, "rootprob")).collect::<Result<_, _>>()?;
        frequencies.push(pi_c);
    }
    // Shared exchangeabilities from class 0: build Q_0 off-diagonals from `subrate` (row-major A×A; the
    // diagonal is irrelevant to the exch extraction) and run the GTR parameteriser.
    let c0 = &m.mixture[0];
    let mut q0 = vec![0.0f64; a * a];
    for (i, ri) in alph.iter().enumerate() {
        if let Some(row) = c0.subrate.get(ri) {
            for (j, cj) in alph.iter().enumerate() {
                if i != j {
                    q0[i * a + j] = *row.get(cj).unwrap_or(&0.0);
                }
            }
        }
    }
    let (exchangeabilities, _freq0) = gtr_params_from_rate_matrix(&q0, &frequencies[0]);
    Ok(CMixtureLoaded { alphabet: alph, a, weights, frequencies, exchangeabilities })
}

/// The REPRESENTATIVE dense generator of a C-mixture profile-mixture model — the port of TS
/// `BlockyRateMatrix.getRepresentativeDense()` (`ts/submat.ts:664`).  Returns `(q_row_major, pi_avg)`,
/// the class-weighted average generator `Σ_c w_c·Q_c` with class-marginal equilibrium `Σ_c w_c·π_c`.
///
/// ★ **WHO NEEDS IT**: the consumers that take ONE dense `(Q, π)` rather than a `CMixtureResident` — the
/// warm-start aligner behind `init` (the reference's own comment at `ts/cli/evolmoves.ts:2563` says
/// reading `sub.getMatrix()` directly *"returned the full (C·A) block-diagonal matrix … a size mismatch
/// that crashed `init -m lg-c10.json`"*), and `calibrate-weights`'s BioNJ distance step.
///
/// ⛔⛔ **TWO DIFFERENT SPELLINGS OF THE CLASS WEIGHT LIVE IN THIS ONE FUNCTION, and both are required.**
/// The reference builds ONE array, `eqm[c·A+i] = weights[c]·π_c(i)` (mult-first), and then reads it two
/// ways:
///   * `w[c] = Σ_i eqm[c·A+i]` — the RECOMPUTED mass, which is [`class_weight`]'s fold and differs from
///     the file's declared weight by 1–3 ULP on 8 of lg-c10's 10 classes (the 2026-10-30 canary).  This
///     is what scales `Q_c`.
///   * `pi_avg[a] = Σ_c eqm[c·A+a]` — the PRODUCTS summed directly, i.e. the DECLARED weight times π.
/// ⇒ substituting either for the other is a silent 1-ULP divergence.  `class_weight` is reused rather
/// than re-spelled so the first one shares its single-source fold with the engine's recompute sites.
///
/// ⚠ **THE DIAGONAL IS `-(Σ_j q[i][j])` OVER THE WHOLE ROW, not `-Σ_{j≠i}`** — `setNegativeDiagonal`
/// reduces the full row, and the diagonal is still the constructor's `0` at that moment.  Adding an exact
/// `0.0` cannot move a partial sum, so the two agree here; transcribed in the reference's shape anyway,
/// because the equality is a property of the ZERO and not of the loop.
pub(crate) fn cmixture_representative_dense(
    m: &CMixtureLoaded,
    class_q: &[Vec<f64>],
) -> (Vec<f64>, Vec<f64>) {
    let a = m.a;
    let c = m.weights.len();
    // w_c = the block's recomputed equilibrium mass (TS `getClassWeight`).
    let w: Vec<f64> =
        (0..c).map(|k| evolmoves::engine::class_weight(m.weights[k], &m.frequencies[k])).collect();
    // pi_avg(a) = Σ_c eqm[c·A+a] = Σ_c (w_c^declared · π_c(a)), ascending c, from 0.0.
    let mut pi_avg = vec![0.0f64; a];
    for (sym, slot) in pi_avg.iter_mut().enumerate() {
        for k in 0..c {
            *slot += m.weights[k] * m.frequencies[k][sym];
        }
    }
    // Q_avg[i][j] = Σ_c w_c · Q_c[i][j] for i != j, ascending c, from 0.0.
    let mut q = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            if i == j {
                continue;
            }
            let mut qij = 0.0f64;
            for (k, &wk) in w.iter().enumerate() {
                qij += wk * class_q[k][i * a + j];
            }
            q[i * a + j] = qij;
        }
    }
    // The negative diagonal, from the averaged off-diagonals (ascending j, from 0.0).
    for i in 0..a {
        let mut row = 0.0f64;
        for j in 0..a {
            row += q[i * a + j];
        }
        q[i * a + i] = -row;
    }
    (q, pi_avg)
}

/// Is `name` a C-mixture PROFILE-MIXTURE model file (a JSON with a `mixture` array, e.g. `lg-c10.json`)?
/// A non-file / unparseable / non-mixture `-m` is `false` (the ordinary built-in / dense / codon paths).
pub(crate) fn is_profile_mixture_model(name: &str) -> bool {
    if !std::path::Path::new(name).is_file() {
        return false;
    }
    fs::read_to_string(name)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .map(|v| v.get("mixture").is_some())
        .unwrap_or(false)
}

/// Refuse a C-mixture profile-mixture `-m` model unless an owner that actually builds a real
/// `CMixtureResident` from it is active (`--sample-cmixture` or `--sample-tkfdp`).
///
/// ★ THE BUG THIS CLOSES.  `model_spec`'s C-mixture branch can only return a PLACEHOLDER zero `q` (see its
/// comment: a profile mixture is C per-class `(Q_c, π_c)` pairs and the triple holds one A×A generator).
/// With no mixture owner active nothing installs a `CMixtureResident`, so that zero `q` became BOTH the
/// target generator (`SubFactor::Folded`) AND the align-proposal base (`scorer_q`) — `exp(0·ℓ) = I`, an
/// identity emission — and `pi` was class-0-only rather than the mixture equilibrium.  Measured: a plain
/// `-m lg-c10.json` run exits 0 and produces a COMPLETELY different chain from the TS CLI (which loads the
/// file as a 200-state `BlockyRateMatrix`); `--gtr` additionally panicked in
/// `gtr_params_from_rate_matrix` ("non-positive exchangeability sum") after seeding from the zeros.
///
/// ★★ **THE BLANKET VERSION OF THIS REFUSAL WAS LIFTED ON 2026-12-29, and what it claimed is worth
/// recording because it was MEASURABLY FALSE.**  It said a fixed resident would "fix the TARGET and leave
/// `alignNode` / `alignSubtree` / `reattachMtm` wrong", because `MixtureCfg` — the only mixture the
/// align/topology PROPOSAL machinery can carry — is strictly a RATE mixture (one shared π, scaled rates)
/// while per-class π lives behind `PeelSpec::profile_mixture` / `PeelBlock::OwnQ`, which the proposal path
/// cannot reach.  ✔ The SEAM description is still true; the CONCLUSION was not.  All three moves fire and
/// ACCEPT with counts matching the reference exactly (6/6, 7/11, 7/22, with 7 topology changes), because
/// **the reference does not reach that seam on this path either** — its own proposal emission reads the
/// blocky `params.sub`'s folded equilibrium, not per-class π.  ⇒ parity needs the TARGET, which is exactly
/// what a fixed `CMixtureResident` supplies.  `--sample-cmixture` IS the configuration that reaches the
/// per-class proposal seam, and its divergence stays pinned on its own.
///
/// ⚠ **WHAT SURVIVES, and why these two consumers are different from the chain.**  Both resolve the model
/// through their OWN params path rather than through `mcmc`'s `cmixture_wire` chain: `--final-target`
/// builds a `PluggableFinalTarget` from one `(Q, π)` pair, and `marginal-likelihood` drives its rungs from
/// the dense `(Q, π, λ, μ, r)` triple.  Neither has a `CMixtureResident` slot to install the fixed factor
/// into, so for them the placeholder zero generator is still what would peel.  ✔ The reference RUNS both
/// (its `loadModel` branches a `mixture` file to `blockyRateMatrixFromJSON` whatever the consumer), so this
/// is a real NARROWING and is refused BY NAME — deferred, not dropped.
pub(crate) fn require_profile_mixture_owner(model: &str, what: &str) {
    if is_profile_mixture_model(model) {
        die(format!(
            "{what} '{model}' is a C-mixture profile-mixture model (a 'mixture' array). ★ The plain \
             `mcmc -m <mixture>.json` CHAIN *is* supported — the native installs a FIXED profile-mixture \
             substitution factor (mixture move weights zeroed), byte-identical to the reference — as are \
             --sample-cmixture and --sample-tkfdp. This CONSUMER is what is not ported: it resolves the \
             model through its own params path, which carries ONE A×A generator and has no \
             CMixtureResident slot for C per-class (Q_c, pi_c). Deferred-by-name."
        ));
    }
}

/// The SIBLING of [`require_profile_mixture_owner`] for the analytics subcommands that resolve a `-m`
/// model through `load_model_dense_json` rather than `model_spec`: `calibrate-weights`,
/// `posterior-predictive` and `simulate`.
///
/// ★★ **`init` WAS THE FOURTH AND IS NOW PORTED (2026-12-29).**  It is the one consumer whose need the
/// reference meets with a SUMMARY rather than with the real mixture — `getRepresentativeDense()`, the
/// class-weighted average `Σ_c w_c·Q_c` — because a warm start only has to pick an initial alignment,
/// which `mcmc` then re-scores against the real per-class law.  The others consume the dense
/// `(Q, π, λ, μ, r)` as a LIKELIHOOD (`calibrate-weights`'s pilot chains, `posterior-predictive`'s forward
/// simulator), where a lossy summary is a WRONG ANSWER rather than a rough start.
/// ⚠ **That distinction is the whole reason one lifted and the rest did not — do not read the lift as
/// evidence that they are close.**  ✔ MEASURED 2026-12-29: the reference RUNS
/// `calibrate-weights -m lg-c10.json` at exit 0 (it reports `C_topology = 2`), so that one is a real
/// surviving gap; and it now needs only the representative for its BioNJ distance step plus the
/// fixed-mixture CHAIN, which shipped the same day — so it is the nearest of the three.
/// ⛔ `simulate` is **NOT VALIDLY MEASURED** and is not claimed: the two tiers' `simulate` require
/// DIFFERENT options (TS `-i/--input`, native `--newick`), so every like-for-like probe exited on an argv
/// error rather than on this guard.  That comparison is its own increment.
///
/// ★ WHY THIS EXISTS even though all of them already exited 1.  A profile-mixture file carries its
/// `subrate`/`rootprob` PER CLASS inside `mixture[]`, with none at the top level, so
/// `load_model_dense_json` happened to bail with `loadModel: model JSON missing 'subrate'/'submat'`.
/// That is a MISDIAGNOSIS — the keys are not missing, they are per-class — and it reads as a malformed
/// file rather than an unported configuration.  The TS CLI SUCCEEDS on these (`loadModel` branches
/// to `blockyRateMatrixFromJSON` for a `mixture` file), so this is a native NARROWING, and per the
/// refuse-by-name rule it must say so in the same wording as its sibling.  (The alphabet-only consumers
/// — `consensus-tree`, `consensus-alignment` — need no refusal: they are FIXED to match TS instead, via
/// [`model_file_alphabet`].)
pub(crate) fn refuse_profile_mixture_dense_only(model: &str, what: &str, subcommand: &str) {
    if is_profile_mixture_model(model) {
        die(format!(
            "{what} '{model}' is a C-mixture profile-mixture model (a 'mixture' array), which requires a \
             profile-mixture substitution factor; `{subcommand}` consumes a SINGLE dense (Q, pi, lambda, \
             mu, r) and the native port has no block-diagonal path there — the per-class (Q_c, pi_c) \
             generator seam is not ported (the same gap as the --sample-cmixture known divergence). ★ \
             `init` IS supported (it takes the REPRESENTATIVE dense, as the reference does); this \
             subcommand needs the real per-class generator, not a summary of it. Pass a dense \
             single-class model .json instead. Deferred-by-name."
        ));
    }
}

/// A model FILE's ALPHABET, for the consumers that need ONLY the alphabet and never the generator:
/// `consensus-alignment` (tokenize + render the trace rows) and `consensus-tree` (TS loads the model for
/// its alphabet; MCC itself is tree-only).
///
/// A profile-mixture file keeps its `subrate`/`rootprob` per class, so `load_model_dense_json` rejects it
/// for a missing top-level `subrate` — but its `alphabet` field is right there, and TS's `loadModel`
/// accepts the file (→ `blockyRateMatrixFromJSON`), so both subcommands SUCCEED on TS.  Routing the two
/// alphabet-only consumers through here closes that narrowing without touching the generator seam.
pub(crate) fn model_file_alphabet(path: &str, text: &str) -> Result<Vec<String>, String> {
    if is_profile_mixture_model(path) {
        Ok(load_cmixture_model_file(path)?.alphabet)
    } else {
        evolmoves::io::load_model_dense_json(text).map(|(alphabet, ..)| alphabet)
    }
}

/// Load a codon model JSON (`{alphabet:[61], rootprob:{codon→f64}, ...}`, e.g. ECMrest) → (alphabet,
/// placeholder-Q, equilibrium freqs).  The alphabet must be the 61 sense codons in STANDARD_CODON_ORDER
/// (the native GY94 scope — a reordering codon model would need the freqs re-indexed).
///
/// ⚠ **The returned Q is the REAL ECM generator, not a zero placeholder** — this sentence used to say the
/// opposite, and was left stale by the 2026-10-26 loader fix that replaced the `vec![0.0; a*a]` dummy with
/// `load_model_dense_json`.  It matters: the align PROPOSAL scores under this base model, and the
/// `--rate4site` readout peels with it, so a reader who believed the old comment would mis-diagnose a flat
/// readout as a zero-Q artefact (✔ MEASURED 2026-12-24: `--sample-gy-omega` yields 17 distinct per-site
/// rates on an ECM model, which a zero Q cannot produce).
pub(crate) fn load_codon_model_file(path: &str) -> Result<(Vec<String>, Vec<f64>, Vec<f64>), String> {
    #[derive(serde::Deserialize)]
    struct CodonModelJson {
        alphabet: Vec<String>,
    }
    let text = fs::read_to_string(path).map_err(|e| format!("read model {path}: {e}"))?;
    let m: CodonModelJson = serde_json::from_str(&text).map_err(|e| format!("parse model {path}: {e}"))?;
    let std_order = evolmoves::models::codon::STANDARD_CODON_ORDER;
    if m.alphabet.len() != std_order.len() {
        return Err(format!("codon model {path}: expected {} codons, got {}", std_order.len(), m.alphabet.len()));
    }
    for (i, c) in m.alphabet.iter().enumerate() {
        if c != std_order[i] {
            return Err(format!(
                "codon model {path}: alphabet[{i}]={c:?} ≠ STANDARD_CODON_ORDER[{i}]={:?} (native GY94 requires the KGH07/ECMrest codon order)",
                std_order[i]
            ));
        }
    }
    // Build the FULL codon rate matrix Q from the model's `subrate` (+ setNegativeDiagonal + the #163
    // unit-rate rescale), BYTE-IDENTICAL to the TS CLI's `loadModel` → `denseRateMatrixFromJSON` + #163
    // (ts/evolbrew/build-run.ts:217-241).  `load_model_dense_json` IS that exact port (subrate off-diagonals,
    // negative diagonal, mean-rate rescale) and already handles the array (codon) alphabet, so reuse it.
    // The Q is the ALIGN-PROPOSAL BASE generator (`scorer_q` = `params.sub`) for a codon factor-override
    // (GY94/MutSel/site-ω/…): the WEIGHT rebuilds its own Q from ω/κ/freqs, but the realign proposal emission
    // scores under this base model ([[align-proposal-base-vs-current-sub]]).  The old `vec![0.0; a*a]` dummy
    // made that proposal score under exp(0)=I (identity emission) ⇒ native's realign moves diverged from TS
    // (the native-vs-TS reattachMtm bit-identity bug).  pi (= rootprob in alphabet order) is unchanged, so the
    // resident GY94/MutSel build + weight are byte-identical; only the proposal base is corrected.  This fn
    // returns ONLY (alphabet, q, pi) — the indel rates `load_model_dense_json` also parses are DISCARDED here;
    // the caller owns indel: `resolve_model_with_rates`'s codon branch pairs this with `read_model_indel_fields`
    // (⇒ the model's λ/μ/r), while the plain `model_spec` fallback leaves indel to its own default.
    let (alphabet, q, pi, _l, _mu, _r) = evolmoves::io::load_model_dense_json(&text)?;
    Ok((alphabet, q, pi))
}

/// Port of `mutsel.ts nucFreqsFromCodonEqm`: marginalize the 61 codon eqm freqs (STANDARD_CODON_ORDER) to
/// the 4 nucleotide freqs (ACGT = NUC_INDEX {A:0,C:1,G:2,T:3}) by position-counting.  Pure `+,/` ⇒
/// IEEE-identical to TS.  The MutSel default `nuc_freqs` when `--mutsel-nuc-freqs` is absent.
pub(crate) fn nuc_freqs_from_codon_eqm(codon_eqm: &[f64]) -> Vec<f64> {
    let order = evolmoves::models::codon::STANDARD_CODON_ORDER;
    let nuc_idx = |c: u8| -> usize {
        match c {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            _ => 3, // 'T'
        }
    };
    let mut counts = [0.0f64; 4];
    let mut tot = 0.0f64;
    for (i, codon) in order.iter().enumerate() {
        let bytes = codon.as_bytes();
        for &b in bytes.iter().take(3) {
            counts[nuc_idx(b)] += codon_eqm[i];
            tot += codon_eqm[i];
        }
    }
    counts.iter().map(|&c| c / tot).collect()
}

/// Unit-rate-normalised JC69 (DNA): off-diagonal 1/3, diagonal −1 (rows sum to 0; mean rate 1 under
/// uniform π); π = uniform 0.25.
pub(crate) fn jc69_dna() -> (Vec<f64>, Vec<f64>) {
    let a = 4usize;
    let mut q = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    (q, vec![0.25f64; a])
}

/// ★★ W12 port of `codon-site-omega.test.ts`'s "defaultOmegaGrid spans (0,1] plus a positive-selection
/// cell at 2.0" block.  ✔ Measured: `default_omega_grid` had no test caller.
///
/// ⛔ The 2.0 cell is the one that carries the model's purpose: without an ω > 1 cell the mixture cannot
/// express positive selection at ANY site, so a grid quietly truncated to (0,1] would run, score, and
/// report "no positive selection" on every alignment ever given to it.
#[cfg(test)]
mod default_omega_grid_tests {
    use super::default_omega_grid;

    #[test]
    fn the_default_grid_spans_purifying_rates_plus_one_positive_selection_cell() {
        for g in 2..=8usize {
            let grid = default_omega_grid(g);
            assert_eq!(grid.len(), g, "G={g} produced {} cells", grid.len());
            assert_eq!(*grid.last().unwrap(), 2.0, "G={g}: the positive-selection cell is not 2.0");
            for &w in &grid[..g - 1] {
                assert!(w > 0.0 && w <= 1.0, "G={g}: purifying cell {w} is outside (0, 1]");
            }
            // Strictly increasing ⇒ no duplicate cells (a duplicate is a wasted mixture component, and
            // makes the per-site posterior unidentifiable between the two copies).
            assert!(grid.windows(2).all(|w| w[0] < w[1]), "G={g}: grid is not strictly increasing");
        }
        // ⚠ **A MEASURED CORRECTION TO THE TS TEST'S OWN WORDING.** Its title says the grid "spans
        //    (0,1]", and I first wrote `grid[G-2] == 1.0` from that description — ✔ FALSE: the cells are
        //    `0.1 + 0.9·i/(G−1)` for `i ≤ G−2`, so the top purifying cell is
        //    `0.1 + 0.9·(G−2)/(G−1)`, which approaches 1.0 only as G → ∞ and is **0.82** at G = 6.
        //    (0,1] is the range the cells are CONFINED to, not the range they ATTAIN. Pinned by the
        //    formula, so a reader does not re-derive the wrong endpoint from the prose as I did.
        for g in [2usize, 3, 6, 10] {
            let grid = default_omega_grid(g);
            let top = 0.1 + 0.9 * (g - 2) as f64 / (g - 1) as f64;
            assert!((grid[0] - 0.1).abs() < 1e-15, "G={g}: first cell {} != 0.1", grid[0]);
            assert!((grid[g - 2] - top).abs() < 1e-15, "G={g}: top purifying cell {} != {top}", grid[g - 2]);
            assert!(grid[g - 2] < 1.0, "G={g}: a purifying cell reached 1.0 (neutral), not < 1");
        }
        // ⚠ G <= 1 is the neutral degenerate case — ONE cell at ω = 1, not an empty grid (an empty grid
        //    makes `site_omega_log_sub_h` return 0.0, i.e. a silently likelihood-free run).
        assert_eq!(default_omega_grid(1), vec![1.0]);
        assert_eq!(default_omega_grid(0), vec![1.0]);
    }
}

#[cfg(test)]
mod representative_dense_tests {
    //! ★ THE ARITHMETIC, pinned against the REFERENCE'S OWN OUTPUT — never re-derived from the Rust,
    //! which would be circular.  Every expected value below was printed by running TS
    //! `blockyRateMatrixFromJSON(lg-c10.json).getRepresentativeDense()` and dumping
    //! `getEqmProbs()` / `getMatrix()` at full precision.
    //!
    //! ⛔ **WHY A FUNCTION GATE AND NOT ONLY THE CROSS-TIER `init` CELLS.**  ✔ MEASURED 2026-12-29: on a
    //! SIMPLE 20-column fixture, `init -m lg-c10.json` and `init -m lg.json` produce the **IDENTICAL**
    //! alignment — so an end-to-end cell built there is satisfied by a port that silently fell back to
    //! single-class LG.  The jest suite therefore uses a DIVERGENT fixture and asserts the mixture output
    //! differs from LG's; this test closes the other half by pinning the numbers themselves.
    use super::*;

    fn lg_c10() -> String {
        format!("{}/ts/__tests__/__data__/lg-c10.json", env!("CARGO_MANIFEST_DIR").trim_end_matches("/rust"))
    }

    #[test]
    fn the_representative_dense_matches_the_reference_blocky_average() {
        let path = lg_c10();
        let m = load_cmixture_model_file(&path).expect("load lg-c10");
        let class_q = load_cmixture_class_q_raw(&path, "test");
        let (q, pi) = cmixture_representative_dense(&m, &class_q);
        assert_eq!(m.a, 20);
        assert_eq!(m.weights.len(), 10);
        assert_eq!(pi.len(), 20);
        assert_eq!(q.len(), 400);

        // π_avg — the reference's `getRepresentativeDense().getEqmProbs()`, bit for bit.
        const PI_AVG: [f64; 20] = [
            0.10537575401659871, 0.04685816819948505, 0.04663810796228027, 0.05479858585501168,
            0.010789855318668972, 0.04321633615838619, 0.06376387813852408, 0.041330612605088024,
            0.02500890155361162, 0.07085989194406356, 0.08861298692232801, 0.055524168051337267,
            0.025636387724268628, 0.04163071218276525, 0.01919107261772821, 0.0773802990187898,
            0.057353644791802244, 0.006795197132934055, 0.03699670841383736, 0.08223873139249113,
        ];
        for (i, want) in PI_AVG.iter().enumerate() {
            assert_eq!(pi[i].to_bits(), want.to_bits(), "pi_avg[{i}]: {} vs reference {want}", pi[i]);
        }

        // Row 0 of Σ_c w_c·Q_c, including the negative diagonal.
        const Q_ROW0: [f64; 20] = [
            -0.646157224642448, 0.012825007262438445, 0.008142237377164626, 0.01410792865446833,
            0.015477547738521377, 0.02753976200702113, 0.04438385762880822, 0.05277466691253244,
            0.005896725729072485, 0.004228525918846193, 0.01642099302851294, 0.019175405603811386,
            0.014415123817122028, 0.004626635061739792, 0.014096489744912155, 0.2227627715790526,
            0.07398937087624265, 0.000607739096426887, 0.003824669298812404, 0.09086176730694182,
        ];
        for (j, want) in Q_ROW0.iter().enumerate() {
            assert_eq!(q[j].to_bits(), want.to_bits(), "q[0][{j}]: {} vs reference {want}", q[j]);
        }
        // Two more diagonals, so the negative-diagonal fold is pinned at more than one row.
        assert_eq!(q[1 * 20 + 1].to_bits(), (-0.5298510807158323f64).to_bits());
        assert_eq!(q[19 * 20 + 19].to_bits(), (-0.709048175855402f64).to_bits());
    }

    /// ⛔⛔ THE REPRESENTATIVE IS **NOT** UNIT-RATE, AND A "HELPFUL" NORMALISATION WOULD BE A BUG.
    ///
    /// ✔ MEASURED from the reference: its expected substitution rate is **0.617391043884981**, because
    /// each `Q_c` is scaled by `w_c` while the average is taken against `π_avg` rather than per-class `π`.
    /// The reference does NOT rescale it, so neither may this port — and the #163 unit-rate rescale that
    /// `load_model_dense_json` applies to a *single-class* file must not be reached here.
    /// ⚠ Without this test the natural "tidy-up" (run the representative through the same rescale every
    /// other model file gets) is a 1.6× generator error that no byte gate on a UNIT-rate fixture could
    /// distinguish from a missing rescale.
    #[test]
    fn the_representative_is_not_renormalised_to_unit_rate() {
        let path = lg_c10();
        let m = load_cmixture_model_file(&path).expect("load lg-c10");
        let class_q = load_cmixture_class_q_raw(&path, "test");
        let (q, pi) = cmixture_representative_dense(&m, &class_q);
        let rate: f64 = (0..20).fold(0.0f64, |acc, i| acc - pi[i] * q[i * 20 + i]);
        assert_eq!(
            rate.to_bits(),
            0.617391043884981f64.to_bits(),
            "the representative's expected rate moved: {rate} (reference: 0.617391043884981). \
             If a unit-rate rescale was added, REMOVE it — the reference does not apply one here."
        );
        assert!((rate - 1.0).abs() > 0.3, "the fixture must NOT be unit-rate, or this test is vacuous");
    }

    /// ★ Every row of `Σ_c w_c·Q_c` sums to zero — a structural invariant, DERIVED rather than frozen,
    /// so it holds for any mixture rather than only for lg-c10.
    #[test]
    fn every_representative_row_sums_to_zero_for_every_shipped_mixture() {
        let mut checked = 0usize;
        for c in [10usize, 20, 30, 40, 50, 60] {
            let path = format!(
                "{}/ts/__tests__/__data__/lg-c{c}.json",
                env!("CARGO_MANIFEST_DIR").trim_end_matches("/rust")
            );
            if !std::path::Path::new(&path).is_file() {
                continue;
            }
            let m = load_cmixture_model_file(&path).expect("load");
            let class_q = load_cmixture_class_q_raw(&path, "test");
            let (q, pi) = cmixture_representative_dense(&m, &class_q);
            let a = m.a;
            for i in 0..a {
                let row: f64 = (0..a).map(|j| q[i * a + j]).sum();
                assert!(row.abs() < 1e-12, "lg-c{c} row {i} sums to {row}, not 0");
            }
            let mass: f64 = pi.iter().sum();
            assert!((mass - 1.0).abs() < 1e-9, "lg-c{c} pi_avg sums to {mass}");
            assert_eq!(m.weights.len(), c, "lg-c{c} must have {c} classes");
            checked += 1;
        }
        // ⛔ NON-VACUITY: the loop must have found the fixtures at all.
        assert_eq!(checked, 6, "all six lg-cN fixtures must be present and checked");
    }
}
