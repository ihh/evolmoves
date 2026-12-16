//! BEAST import (`ts/io/beast-import.ts`): the sidecar producer (import-A) + the
//! `beastToEvolMoves`/`beastToBuilderConfig` flag/tree-prior/model mapping + BuilderConfig projection
//! (import-B3).  The native `import` subcommand (main.rs) feeds the projected BuilderConfig through
//! `manifest_builder::build_run_manifest` to write a `manifest.json` byte-identical (modulo the
//! normalized version/gitSha/timestamp provenance) to the TS `evolmoves import`.
//!
//! Insertion order is reproduced exactly (the parser's ordered Vecs + the registry/options-spec
//! ordering), so the emitted sidecars + manifest match the TS CLI byte-for-byte on the example corpus.

use crate::io::beast_xml::{spec_leaf, ParsedBeastXml, XmlNode};
use crate::cli::manifest_builder::BuilderConfig;
use crate::io::newick::js_number_to_string;
use crate::cli::plugin_descriptors::{all_plugins, PluginDescriptor};
use serde_json::{Map, Value};

/// Port of `ensureSemicolon`.
fn ensure_semicolon(nwk: &str) -> String {
    let t = nwk.trim();
    if t.ends_with(';') {
        t.to_string()
    } else {
        format!("{t};")
    }
}

/// Port of `toStockholm`.
fn to_stockholm(rows: &[(String, String)], newick: Option<&str>) -> String {
    let mut lines: Vec<String> = vec!["# STOCKHOLM 1.0".to_string()];
    if let Some(nwk) = newick {
        lines.push(format!("#=GF NH {}", ensure_semicolon(nwk)));
    }
    for (name, seq) in rows {
        lines.push(format!("{name}\t{seq}"));
    }
    lines.push("//".to_string());
    lines.join("\n") + "\n"
}

/// The tip-date + discrete-trait extraction shared by the sidecar writer AND the BuilderConfig
/// projection (port of `extractTipData`): dates + the chosen discrete trait (preferred name, else
/// first-seen), both ordered over `parsed.taxa` document order.
struct TipData {
    dates_tsv: Option<String>,
    trait_tsv: Option<String>,
    trait_name: Option<String>,
}

fn extract_tip_data(parsed: &ParsedBeastXml) -> TipData {
    let mut date_rows: Vec<String> = Vec::new();
    // traits: name → ordered [(taxon, value)] (insertion order over parsed.taxa).
    let mut traits: Vec<(String, Vec<(String, String)>)> = Vec::new();
    for t in &parsed.taxa {
        if let Some(d) = t.date {
            date_rows.push(format!("{}\t{}", t.id, js_number_to_string(d)));
        }
        for (name, value) in &t.attrs {
            if let Some(entry) = traits.iter_mut().find(|(n, _)| n == name) {
                if let Some(tv) = entry.1.iter_mut().find(|(k, _)| k == &t.id) {
                    tv.1 = value.clone();
                } else {
                    entry.1.push((t.id.clone(), value.clone()));
                }
            } else {
                traits.push((name.clone(), vec![(t.id.clone(), value.clone())]));
            }
        }
    }
    let dates_tsv = if date_rows.is_empty() {
        None
    } else {
        Some(date_rows.join("\n") + "\n")
    };
    // Chosen trait: a preferred name if present, else the first-seen trait.
    let preferred = ["location", "deme", "host", "type", "region", "country"];
    let chosen = preferred
        .iter()
        .find(|p| traits.iter().any(|(n, _)| n == *p))
        .map(|s| s.to_string())
        .or_else(|| traits.first().map(|(n, _)| n.clone()));
    let (trait_tsv, trait_name) = match chosen {
        None => (None, None),
        Some(c) => {
            let rows = &traits.iter().find(|(n, _)| *n == c).unwrap().1;
            let s: Vec<String> = rows.iter().map(|(k, v)| format!("{k}\t{v}")).collect();
            (Some(s.join("\n") + "\n"), Some(c))
        }
    };
    TipData { dates_tsv, trait_tsv, trait_name }
}

// ============================================================================
// import-B3: beastToEvolMoves flag mapping + BuilderConfig projection
// ============================================================================

/// A converted CLI flag (port of `CliFlag`; `from` provenance kept for the stderr warnings).
#[derive(Clone, Debug)]
struct CliFlag {
    flag: String,
    value: Option<String>,
}

/// One BEAST construct with no EvolMoves equivalent (never silently dropped).
#[derive(Clone, Debug)]
pub struct Unsupported {
    pub construct: String,
    pub reason: String,
}

/// Recursively collect every node satisfying a NODE predicate (port of `findAllNodes`; the crate's
/// `find_all` only takes a tag predicate).
fn find_all_nodes<'a>(node: &'a XmlNode, pred: &dyn Fn(&XmlNode) -> bool, acc: &mut Vec<&'a XmlNode>) {
    if pred(node) {
        acc.push(node);
    }
    for c in &node.children {
        find_all_nodes(c, pred, acc);
    }
}
fn collect_nodes<'a>(root: &'a XmlNode, pred: impl Fn(&XmlNode) -> bool) -> Vec<&'a XmlNode> {
    let mut acc = Vec::new();
    find_all_nodes(root, &pred, &mut acc);
    acc
}

/// Port of `longFlagToken`: the first `--[A-Za-z0-9][A-Za-z0-9-]*` token in a cliFlag string.
fn long_flag_token(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'-' && bytes[i + 1] == b'-' {
            let start = i;
            let first = if i + 2 < bytes.len() { bytes[i + 2] as char } else { '\0' };
            if first.is_ascii_alphanumeric() {
                let mut j = i + 2;
                while j < bytes.len() {
                    let c = bytes[j] as char;
                    if c.is_ascii_alphanumeric() || c == '-' {
                        j += 1;
                    } else {
                        break;
                    }
                }
                return Some(s[start..j].to_string());
            }
        }
        i += 1;
    }
    None
}

/// JS `parseFloat` (leading numeric prefix); None on NaN.
fn js_parse_float_opt(s: &str) -> Option<f64> {
    let t = s.trim_start();
    let b = t.as_bytes();
    let mut end = 0usize;
    let (mut dot, mut e, mut digit) = (false, false, false);
    while end < b.len() {
        let c = b[end] as char;
        if c.is_ascii_digit() {
            digit = true;
            end += 1;
        } else if (c == '+' || c == '-') && (end == 0 || matches!(b[end - 1] as char, 'e' | 'E')) {
            end += 1;
        } else if c == '.' && !dot && !e {
            dot = true;
            end += 1;
        } else if (c == 'e' || c == 'E') && !e && digit {
            e = true;
            end += 1;
        } else {
            break;
        }
    }
    if !digit {
        return None;
    }
    t[..end].parse::<f64>().ok()
}

/// JS `parseInt(_, 10)` (leading integer prefix); None on NaN.
fn js_parse_int_opt(s: &str) -> Option<i64> {
    let t = s.trim_start();
    let b = t.as_bytes();
    let mut end = 0usize;
    if end < b.len() && (b[end] == b'+' || b[end] == b'-') {
        end += 1;
    }
    let start_digits = end;
    while end < b.len() && (b[end] as char).is_ascii_digit() {
        end += 1;
    }
    if end == start_digits {
        return None;
    }
    t[..end].parse::<i64>().ok()
}

/// Port of `num`: a numeric attr or a nested `<parameter name=…>` value.
fn num(node: &XmlNode, name: &str) -> Option<f64> {
    if let Some(a) = node.attrs.get(name) {
        if let Some(n) = js_parse_float_opt(a) {
            return Some(n);
        }
    }
    if let Some(p) = find_param(node, name) {
        if let Some(n) = js_parse_float_opt(&p) {
            return Some(n);
        }
    }
    None
}

/// Port of `findParam`.
fn find_param(node: &XmlNode, name: &str) -> Option<String> {
    for c in collect_nodes(node, |n| n.attrs.get("name") == Some(name) || n.tag == name) {
        let v = c.attrs.get("value").map(|x| x.to_string()).unwrap_or_else(|| c.text.trim().to_string());
        if !v.is_empty() {
            return Some(v);
        }
    }
    None
}

/// Port of `collectTaxonRefs`.
fn collect_taxon_refs(node: &XmlNode) -> Vec<String> {
    let mut taxa = Vec::new();
    for t in collect_nodes(node, |n| n.tag == "taxon") {
        if let Some(id) = t.attrs.get("idref").or_else(|| t.attrs.get("id")) {
            taxa.push(id.to_string());
        }
    }
    taxa
}

/// Port of `hasSiteClassStructure`.
fn has_site_class_structure(node: &XmlNode) -> bool {
    for p in collect_nodes(node, |n| {
        let s = format!("{}{}", n.attrs.get("name").unwrap_or(""), n.attrs.get("id").unwrap_or(""));
        s.to_lowercase().contains("omega")
    }) {
        if let Some(dim) = p.attrs.get("dimension").and_then(js_parse_int_opt) {
            if dim > 2 {
                return true;
            }
        }
        let vals_src = p.attrs.get("value").map(|x| x.to_string()).unwrap_or_else(|| p.text.trim().to_string());
        let n_vals = vals_src.split_whitespace().filter(|x| !x.is_empty()).count();
        if n_vals > 2 {
            return true;
        }
    }
    !collect_nodes(node, |n| {
        let s = format!("{}{}", n.attrs.get("name").unwrap_or(""), n.attrs.get("spec").unwrap_or(""))
            .to_lowercase();
        s.contains("siteclass") || s.contains("category") || s.contains("proportion") || s.contains("mixture")
    })
    .is_empty()
}

/// Port of `resolveForegroundTaxa`.
fn resolve_foreground_taxa(node: &XmlNode, root: &XmlNode) -> (Vec<String>, &'static str) {
    let mut taxa = collect_taxon_refs(node);
    if taxa.is_empty() {
        for attr in ["taxonset", "clade", "foreground", "rates", "set", "group"] {
            let Some(reff) = node.attrs.get(attr) else { continue };
            let id = reff.trim_start_matches('@').trim();
            if id.is_empty() {
                continue;
            }
            for target in collect_nodes(root, |n| n.attrs.get("id") == Some(id)) {
                let t = collect_taxon_refs(target);
                if !t.is_empty() {
                    taxa = t;
                    break;
                }
            }
            if !taxa.is_empty() {
                break;
            }
        }
    }
    let sid = format!("{} {}", node.attrs.get("spec").unwrap_or(""), node.attrs.get("id").unwrap_or(""))
        .to_lowercase();
    let mut mode = "stem";
    if sid.contains("clademodel") && !sid.contains("tworatio") {
        mode = "clade";
    }
    if node.attrs.get("mode").map(|m| m.to_lowercase()) == Some("clade".to_string()) {
        mode = "clade";
    }
    if let Some(incl) = node.attrs.get("includeStem").or_else(|| node.attrs.get("includestem")) {
        let i = incl.to_lowercase();
        if i == "false" || i == "0" || i == "no" {
            mode = "clade";
        }
    }
    (taxa, mode)
}

/// Port of `isSubstSpec`.
fn is_subst_spec(leaf: &str) -> bool {
    const SPECS: [&str; 24] = [
        "gtr", "hky", "jc", "jc69", "jukescantor", "tn93", "tn", "trn", "k80", "k2p", "wag", "lg",
        "jtt", "dayhoff", "blosum62", "cprev", "mtrev", "mtart", "gy94", "mg94", "yangcodonmodel",
        "yang", "musegaut", "codon",
    ];
    SPECS.contains(&leaf) || leaf.contains("codon")
}

/// Port of `normaliseDataType`.
fn normalise_data_type(data_type: &str, root: Option<&XmlNode>) -> String {
    let dt = data_type.to_lowercase();
    if dt.contains("codon") {
        return "codon".to_string();
    }
    if dt.contains("nucleotide") || dt == "dna" || dt == "rna" {
        return "nucleotide".to_string();
    }
    if dt.contains("amino") || dt.contains("protein") {
        return "aminoacid".to_string();
    }
    if let Some(r) = root {
        for n in collect_nodes(r, |n| n.tag == "userDataType" || n.tag == "data") {
            if spec_leaf(n.attrs.get("spec")).contains("codon") {
                return "codon".to_string();
            }
        }
    }
    dt
}

/// Port of `mapBdskyDetails`.
fn map_bdsky_details(node: &XmlNode, flags: &mut Vec<CliFlag>, warnings: &mut Vec<String>) {
    let rn = collect_nodes(node, |n| {
        n.attrs.get("name") == Some("reproductiveNumber")
            || n.attrs.get("id").map(|i| i.to_lowercase().contains("reproductivenumber")).unwrap_or(false)
    });
    let mut dim: Option<i64> = None;
    for p in &rn {
        if let Some(d) = p.attrs.get("dimension") {
            if let Some(n) = js_parse_int_opt(d) {
                if n > 0 {
                    dim = Some(n);
                    break;
                }
            }
        }
        let v = p.attrs.get("value").map(|x| x.to_string()).unwrap_or_else(|| p.text.trim().to_string());
        if !v.is_empty() {
            let n = v.split_whitespace().filter(|x| !x.is_empty()).count() as i64;
            if n > 0 {
                dim = Some(n);
                break;
            }
        }
    }
    if let Some(d) = dim {
        flags.push(CliFlag { flag: "--bdsky-intervals".into(), value: Some(js_number_to_string(d as f64)) });
    }
    let rho = collect_nodes(node, |n| {
        n.attrs.get("name") == Some("rho")
            || n.attrs.get("id").map(|i| {
                let l = i.to_lowercase();
                l == "rho" || l.starts_with("rho.") || l.ends_with(".rho") || l.contains(".rho.")
            }).unwrap_or(false)
    });
    if let Some(r0) = rho.first() {
        let v = r0.attrs.get("value").map(|x| x.to_string()).unwrap_or_else(|| r0.text.trim().to_string());
        if !v.is_empty() {
            let first = v.split_whitespace().next().unwrap_or("").to_string();
            flags.push(CliFlag { flag: "--bdsky-rho".into(), value: Some(first) });
        }
    }
    warnings.push("BDSKY: EvolMoves reparameterises as R_e (per interval), δ=becomeUninfectious, s=samplingProportion. BEAST becomeUninfectiousRate → --bdsky-delta-prior scale; samplingProportion → s. Map explicit priors/change-times manually if the BEAST run used them.".into());
}

/// Port of `mapCoalescent`.  Returns `impliesTimeTree`.
fn map_coalescent(
    coal_node: &XmlNode,
    root: &XmlNode,
    has_dates: bool,
    flags: &mut Vec<CliFlag>,
    warnings: &mut Vec<String>,
    unsupported: &mut Vec<Unsupported>,
) -> bool {
    let pop_models = collect_nodes(coal_node, |n| {
        n.tag == "populationModel" || spec_leaf(n.attrs.get("spec")).contains("population")
    });
    let mut pop_leaf = String::new();
    for p in &pop_models {
        let l = spec_leaf(p.attrs.get("spec"));
        if !l.is_empty() {
            pop_leaf = l;
            break;
        }
    }
    if pop_leaf.is_empty() {
        for p in collect_nodes(root, |n| spec_leaf(n.attrs.get("spec")).contains("population")) {
            pop_leaf = spec_leaf(p.attrs.get("spec"));
            if !pop_leaf.is_empty() {
                break;
            }
        }
    }
    if pop_leaf.contains("exponential") {
        flags.push(CliFlag { flag: "--growth-coalescent-exp".into(), value: None });
        return true;
    }
    if pop_leaf.contains("logistic") {
        flags.push(CliFlag { flag: "--growth-coalescent-logistic".into(), value: None });
        return true;
    }
    if pop_leaf.contains("bayesianskyline")
        || pop_leaf.contains("skyline")
        || pop_leaf.contains("skygrid")
        || pop_leaf.contains("extendedbayesianskyline")
    {
        unsupported.push(Unsupported {
            construct: format!("Non-parametric skyline population ({pop_leaf})"),
            reason: "EvolMoves has no non-parametric coalescent skyline (Bayesian Skyline / SkyGrid / EBSP). Closest: --growth-coalescent-exp / --growth-coalescent-logistic (parametric growth), or --bdsky for a piecewise-constant birth-death R_e(t).".into(),
        });
        warnings.push(format!("{pop_leaf} → falling back to the constant-Ne coalescent (parametric skyline unsupported)."));
        flags.push(CliFlag { flag: "--time-tree".into(), value: None });
        return true;
    }
    flags.push(CliFlag { flag: "--time-tree".into(), value: None });
    if !has_dates {
        warnings.push("Constant-coalescent (contemporaneous): --time-tree gives EvolMoves's constant-Ne coalescent (the panmictic default, no extra flag).".into());
    }
    true
}

/// Port of `mapTreePrior`.  Returns `impliesTimeTree`.
#[allow(clippy::too_many_arguments)]
fn map_tree_prior(
    root: Option<&XmlNode>,
    has_dates: bool,
    trait_name: Option<&str>,
    flags: &mut Vec<CliFlag>,
    warnings: &mut Vec<String>,
    unsupported: &mut Vec<Unsupported>,
) -> bool {
    let Some(root) = root else { return false };
    let spec_nodes = collect_nodes(root, |n| n.attrs.get("spec").is_some());
    let specs: Vec<(&XmlNode, String)> =
        spec_nodes.iter().map(|n| (*n, spec_leaf(n.attrs.get("spec")))).collect();
    let has = |pred: &dyn Fn(&str) -> bool| specs.iter().find(|(_, l)| pred(l));

    // BDSKY
    if let Some((node, _)) = has(&|l: &str| {
        l == "birthdeathskylinemodel" || l == "birthdeathskylineserial" || l == "bdskyserial" || l.starts_with("birthdeathskyline")
    }) {
        flags.push(CliFlag { flag: "--bdsky".into(), value: None });
        map_bdsky_details(node, flags, warnings);
        return true;
    }
    // ⛔ BDSIR / PhyDyn — RECORD that the epidemic model was DROPPED.
    //
    // ✔ MEASURED: both tiers exit 0 and write a runnable manifest, but only the reference says the
    // epidemic model did not survive — native UNSUPPORTED lines 0, reference 1, on both a BDSIR and
    // a PhyDyn XML.  The port has no counterpart to the reference's prelude at all, so a converted
    // BDSIR analysis silently became whatever the fallback tree prior is.  ⚠ CLAUDE.md's #54 entry
    // claims the converter "reports unsupported BDSIR/PhyDyn conversion": true of the reference,
    // false of the port until now.
    //
    // ⚠ PhyDyn cannot be detected the way the other arms match: `has` sees only the spec's LEAF
    // segment, while the reference tests the FULL lowercased spec for a `phydyn.` prefix — so this
    // scans the specs directly rather than going through `has`.
    {
        let bdsir = has(&|l: &str| l.starts_with("bdsir"));
        let phydyn = specs.iter().find(|s| {
            s.0.attrs.get("spec").map(|v| v.to_lowercase().starts_with("phydyn.")).unwrap_or(false)
        });
        if let Some((node, _)) = bdsir {
            unsupported.push(Unsupported {
                construct: node.attrs.get("spec").unwrap_or("").to_string(),
                reason: "Automatic epidemic-model conversion is unsupported; the fallback tree prior does not reproduce this model. Configure --bdsir manually.".into(),
            });
        }
        if let Some(sp) = phydyn {
            unsupported.push(Unsupported {
                construct: sp.0.attrs.get("spec").unwrap_or("").to_string(),
                reason: "Automatic epidemic-model conversion is unsupported; the fallback tree prior does not reproduce this model. Configure --phydyn or --seir-phydyn manually after reviewing the ODE model.".into(),
            });
        }
    }

    // ⛔ BDMM — a HARD CAPABILITY LOSS until now, and its neighbour showed the shape.
    //
    // ✔ MEASURED: on a BDMM XML the native exited 1 with "[missing-required-option] plugin
    // 'bdmm-tree-prior' requires '--bdmm-deme-data <file>'" while the reference exited 0 with a
    // runnable manifest carrying `bdmmDemeData`.  This arm pushed `--bdmm` and a warning and
    // returned, never emitting the sidecar and never recording an `unsupported` entry — although
    // `trait_name` is a parameter right here and the MASCO arm fifty lines below does BOTH.  The
    // descriptor's `requiredOptionKeys` then turns the omission into a refusal, so EVERY BDMM
    // analysis was unconvertible rather than degraded.
    //
    // ⚠ The two outcomes are not interchangeable: with a type trait the conversion SUCCEEDS, and
    // without one it must be NAMED as unsupported — silently dropping it is how a converted run
    // comes to mean something different from the analysis it came from.  Mirrors
    // `ts/io/beast-import.ts`.
    if let Some((node, _)) = has(&|l: &str| l.starts_with("bdmm") || l.starts_with("birthdeathmigration")) {
        flags.push(CliFlag { flag: "--bdmm".into(), value: None });
        if trait_name.is_some() {
            flags.push(CliFlag { flag: "--bdmm-deme-data".into(), value: Some("trait.tsv".into()) });
        } else {
            unsupported.push(Unsupported {
                construct: format!("BDMM ({}) without a type trait", node.attrs.get("spec").unwrap_or("")),
                reason: "EvolMoves --bdmm requires per-leaf types via --bdmm-deme-data; no discrete trait TSV could be built from the XML.".into(),
            });
        }
        warnings.push("BDMM → --bdmm (multi-type birth-death): per-leaf types must be supplied via --bdmm-deme-data (a leaf→type TSV — use the emitted trait TSV if the BEAST XML carries a type trait). v1 EvolMoves BDMM is density-only (ancestral-type reconstruction + sampled origin-frequency deferred).".into());
        return true;
    }
    // FBD
    if let Some((node, leaf)) = has(&|l: &str| {
        l.starts_with("fossilizedbirthdeath") || l == "sabirthdeathmodel" || l.contains("fossilbirthdeath")
    }) {
        flags.push(CliFlag { flag: "--fbd".into(), value: None });
        if leaf.starts_with("sa") {
            let _ = node;
            warnings.push("SABirthDeathModel allows SAMPLED ANCESTORS; EvolMoves --fbd has no sampled-ancestor moves (each sample is a terminal tip). Partial.".into());
        }
        return true;
    }
    // Yule
    if has(&|l: &str| l == "yulemodel" || l == "yule").is_some() {
        flags.push(CliFlag { flag: "--yule".into(), value: None });
        return true;
    }
    // crBD / calibrated
    if let Some((_, leaf)) = has(&|l: &str| {
        l == "birthdeathgernhard08model" || l == "birthdeathmodel" || l == "calibratedyulemodel" || l == "birthdeath"
    }) {
        if leaf == "calibratedyulemodel" {
            flags.push(CliFlag { flag: "--yule".into(), value: None });
            warnings.push("CalibratedYuleModel → --yule (+ node calibrations map via --calibrate; see calibrations).".into());
        } else {
            flags.push(CliFlag { flag: "--birth-death".into(), value: None });
        }
        return true;
    }
    // Structured coalescent (Mascot)
    if let Some((node, _)) = has(&|l: &str| {
        l == "mascot" || l == "structuredcoalescent" || l.contains("structuredcoalescent") || l == "mascotstructuredcoalescent"
    }) {
        if trait_name.is_some() {
            flags.push(CliFlag { flag: "--masco".into(), value: None });
            flags.push(CliFlag { flag: "--masco-deme-data".into(), value: Some("trait.tsv".into()) });
            return true;
        }
        unsupported.push(Unsupported {
            construct: format!("Structured coalescent ({}) without a deme trait", node.attrs.get("spec").unwrap_or("")),
            reason: "EvolMoves --masco needs a per-leaf deme via --masco-deme-data; no discrete trait TSV could be built from the XML.".into(),
        });
        return true;
    }
    // Coalescent (constant / exp / logistic)
    if let Some((node, _)) = has(&|l: &str| l == "coalescent" || l.contains("coalescent")) {
        return map_coalescent(node, root, has_dates, flags, warnings, unsupported);
    }
    // Non-parametric skyline
    if let Some((node, _)) = has(&|l: &str| {
        l == "bayesianskyline" || l == "skygrid" || l == "skygridpopulation" || l == "extendedbayesianskyline"
            || l == "ebsp" || (l.contains("skyline") && !l.contains("birthdeath"))
    }) {
        unsupported.push(Unsupported {
            construct: format!("Non-parametric coalescent skyline ({})", node.attrs.get("spec").unwrap_or("")),
            reason: "EvolMoves has no non-parametric coalescent skyline (Bayesian Skyline / SkyGrid / EBSP). Closest: --growth-coalescent-exp / --growth-coalescent-logistic (parametric growth), or --bdsky (piecewise-constant birth-death R_e(t)).".into(),
        });
        warnings.push(format!("{} → falling back to the constant-Ne coalescent (parametric skyline unsupported).", node.attrs.get("spec").unwrap_or("")));
        flags.push(CliFlag { flag: "--time-tree".into(), value: None });
        return true;
    }
    // Default
    if has_dates {
        warnings.push("No recognised tree-prior spec; defaulting to the constant-Ne coalescent (--time-tree, serial/heterochronous via --dates).".into());
        flags.push(CliFlag { flag: "--time-tree".into(), value: None });
        return true;
    }
    warnings.push("No recognised tree-prior spec; EvolMoves uses its default (Mode-1 uniform tree prior, or add --time-tree for the constant-Ne coalescent).".into());
    false
}

/// Port of `mapBranchOrBranchSiteSelection`.  Returns `true` if it emitted a flag.
fn map_branch_or_branch_site_selection(root: &XmlNode, flags: &mut Vec<CliFlag>, warnings: &mut Vec<String>) -> bool {
    let spec_id = |n: &XmlNode| {
        format!("{} {}", n.attrs.get("spec").unwrap_or(""), n.attrs.get("id").unwrap_or("")).to_lowercase()
    };
    let branch_site: Vec<&XmlNode> = collect_nodes(root, |n| {
        let s = spec_id(n);
        s.contains("branchsite") || s.contains("tworatio") || s.contains("clademodel")
    });
    let Some(node) = branch_site.first() else { return false };
    let sid = spec_id(node);
    let has_site_classes = has_site_class_structure(node);
    let (use_branch_site, kind): (bool, &str) = if sid.contains("branchsite") {
        (true, "BranchSiteModel (per-branch × per-site classes)")
    } else if sid.contains("tworatio") && !has_site_classes {
        (false, "two-ratio branch model (one ω per branch class, no per-site variation)")
    } else if has_site_classes {
        (true, "branch model with per-site ω classes → branch-SITE")
    } else {
        (true, "ambiguous branch(-site) spec — preferring the branch-SITE model")
    };
    let flag = if use_branch_site { "--branch-site-omega" } else { "--branch-omega" };
    let mode_flag = if use_branch_site { "--branch-site-omega-mode" } else { "--branch-omega-mode" };
    // This model OWNS the substitution factor — drop any per-M0 / per-site ω flag already emitted.
    for owned in ["--sample-gy-omega", "--sample-site-omega"] {
        if let Some(idx) = flags.iter().position(|f| f.flag == owned) {
            flags.remove(idx);
        }
    }
    let (fg_taxa, fg_mode) = resolve_foreground_taxa(node, root);
    if !fg_taxa.is_empty() {
        flags.push(CliFlag { flag: flag.into(), value: Some(fg_taxa.join(",")) });
        if fg_mode == "clade" {
            flags.push(CliFlag { flag: mode_flag.into(), value: Some("clade".into()) });
        }
        warnings.push(format!(
            "Branch(-site) selection: {kind} → {flag} {}{}. Resolved the foreground clade from the XML taxonset. Requires a 61-codon model (e.g. -m ecm-rest.json); FIXED ALIGNMENT + FIXED TOPOLOGY (branch-length scaling stays).",
            fg_taxa.join(","),
            if fg_mode == "clade" { format!(" {mode_flag} clade") } else { String::new() },
        ));
    } else {
        warnings.push(format!("Branch(-site) selection ({kind}) detected → {flag} <taxa>, but the foreground clade could not be resolved to leaf names from the XML (no <taxonset>/<taxa> reference found). Supply the foreground taxa manually."));
    }
    true
}

/// Port of `mapSubstitutionModel`.
fn map_substitution_model(
    root: Option<&XmlNode>,
    parsed: &ParsedBeastXml,
    data_type: &str,
    flags: &mut Vec<CliFlag>,
    warnings: &mut Vec<String>,
    unsupported: &mut Vec<Unsupported>,
) {
    let mut subst_leaf = String::new();
    let mut subst_spec = String::new();
    if let Some(r) = root {
        for n in collect_nodes(r, |x| {
            x.tag == "substModel"
                || (!spec_leaf(x.attrs.get("spec")).is_empty() && is_subst_spec(&spec_leaf(x.attrs.get("spec"))))
        }) {
            let l = spec_leaf(n.attrs.get("spec"));
            if !l.is_empty() && is_subst_spec(&l) {
                subst_leaf = l.clone();
                subst_spec = n.attrs.get("spec").map(|s| s.to_string()).unwrap_or(l);
                break;
            }
        }
    }
    if subst_leaf.is_empty() && !parsed.models.is_empty() {
        subst_leaf = parsed.models[0].kind.clone();
        subst_spec = parsed.models[0].kind.clone();
    }

    let is_codon = data_type == "codon";
    let is_protein = data_type == "aminoacid";

    if is_codon
        || subst_leaf.contains("codon")
        || subst_leaf == "mg94"
        || subst_leaf == "gy94"
        || subst_leaf == "yangcodonmodel"
        || subst_leaf == "yang"
    {
        if let Some(r) = root {
            if map_branch_or_branch_site_selection(r, flags, warnings) {
                return;
            }
        }
        flags.push(CliFlag { flag: "--sample-gy-omega".into(), value: None });
        warnings.push(format!("Codon GY94/MG94 dN/dS → --sample-gy-omega (Goldman-Yang M0). Requires a 61-codon model, e.g. -m ecm-rest.json. κ fixed at 2 unless you add --sample-gy-kappa. ({subst_spec})"));
        return;
    }

    if subst_leaf == "gtr" {
        flags.push(CliFlag { flag: "--gtr".into(), value: None });
    } else if ["hky", "tn93", "tn", "k80", "k2p", "trn"].contains(&subst_leaf.as_str()) {
        flags.push(CliFlag { flag: "--gtr".into(), value: None });
        warnings.push(format!("{subst_spec}: EvolMoves has no HKY/TN93/K80-CONSTRAINED substitution sampler; using the full --gtr (a superset). If you need the exact HKY constraint (single κ), fix the model matrix instead."));
    } else if ["jc", "jc69", "jukescantor"].contains(&subst_leaf.as_str()) {
        warnings.push("JC69: the equal-rate default. EvolMoves runs the fixed -m model matrix (a JC/uniform DNA matrix); no substitution-parameter sampling needed.".into());
    } else if is_protein
        || ["wag", "lg", "jtt", "dayhoff", "blosum62", "cprev", "mtrev"].contains(&subst_leaf.as_str())
    {
        warnings.push(format!("Empirical protein model ({}): supply the exchangeability matrix via -m (e.g. the bundled LG/WAG model JSON). No substitution-sampling flag emitted (fixed empirical model).", if subst_leaf.is_empty() { "protein" } else { &subst_leaf }));
    } else if !subst_leaf.is_empty() {
        unsupported.push(Unsupported {
            construct: format!("Substitution model spec {subst_spec}"),
            reason: "Not a recognised BEAST substitution model. Supply an explicit rate matrix via -m; EvolMoves has no matching sampler.".into(),
        });
    } else {
        warnings.push("No substitution model spec found; EvolMoves uses the -m model matrix as-is.".into());
    }

    // Site model: +Γ / +I / FUBAR
    if let Some(r) = root {
        for sm in collect_nodes(r, |n| {
            n.tag == "siteModel"
                || spec_leaf(n.attrs.get("spec")) == "sitemodel"
                || spec_leaf(n.attrs.get("spec")) == "gammasitemodel"
                || spec_leaf(n.attrs.get("spec")) == "gammasitebeastmodel"
        }) {
            if let Some(gcc) = sm.attrs.get("gammaCategoryCount") {
                if let Some(k) = js_parse_int_opt(gcc) {
                    if k > 1 {
                        flags.push(CliFlag { flag: "--gamma".into(), value: Some(js_number_to_string(k as f64)) });
                    }
                }
            }
            let has_pinv = sm.attrs.get("proportionInvariant").is_some()
                || !collect_nodes(sm, |n| n.attrs.get("name") == Some("proportionInvariant")).is_empty();
            if has_pinv {
                flags.push(CliFlag { flag: "--invariable".into(), value: None });
            }
        }
        let fubar = collect_nodes(r, |n| {
            let spec = n.attrs.get("spec").unwrap_or("").to_lowercase();
            let id = n.attrs.get("id").unwrap_or("").to_lowercase();
            spec.contains("fubar") || spec.contains("mgsitemodel") || spec.contains("omegamixture")
                || spec.contains("m8") || spec.contains("renaissance") || spec.contains("dnds") || id.contains("fubar")
        });
        if !fubar.is_empty() && is_codon {
            if let Some(idx) = flags.iter().position(|f| f.flag == "--sample-gy-omega") {
                flags.remove(idx);
            }
            flags.push(CliFlag { flag: "--sample-site-omega".into(), value: None });
            warnings.push("Per-site dN/dS selection (FUBAR/M8-style) → --sample-site-omega. FIXED ALIGNMENT (alignment + topology moves disabled).".into());
        }
    }
}

/// Port of `mapClockModel`.
fn map_clock_model(
    root: Option<&XmlNode>,
    implies_time_tree: bool,
    flags: &mut Vec<CliFlag>,
    warnings: &mut Vec<String>,
    unsupported: &mut Vec<Unsupported>,
) {
    let Some(root) = root else { return };
    let clocks = collect_nodes(root, |n| {
        n.tag == "branchRateModel"
            || spec_leaf(n.attrs.get("spec")).contains("clock")
    });
    if clocks.is_empty() {
        return;
    }
    let mut leaf = String::new();
    for c in &clocks {
        let l = spec_leaf(c.attrs.get("spec"));
        if !l.is_empty() {
            leaf = l;
            break;
        }
    }
    macro_rules! need_time_tree {
        ($flags:expr) => {
            if !implies_time_tree && !$flags.iter().any(|f: &CliFlag| f.flag == "--time-tree") {
                $flags.push(CliFlag { flag: "--time-tree".into(), value: None });
            }
        };
    }

    if leaf.contains("strict") {
        need_time_tree!(flags);
        if !flags.iter().any(|f| f.flag == "--strict-clock") {
            flags.push(CliFlag { flag: "--strict-clock".into(), value: None });
        }
        warnings.push("StrictClockModel → --strict-clock (a strict molecular clock: one substitution rate shared across all branches — an exact match; implies --time-tree, tuned via --clock-mean/--clock-sd). Note: --time-tree ALONE would give the default UCLN *relaxed* clock, not a strict clock.".into());
    } else if leaf.contains("exp") && (leaf.contains("relax") || leaf.contains("uc")) {
        need_time_tree!(flags);
        unsupported.push(Unsupported {
            construct: "Uncorrelated EXPONENTIAL relaxed clock (UCED)".into(),
            reason: "EvolMoves ships the uncorrelated LOGNORMAL relaxed clock (UCLN) only. Using --time-tree UCLN as the closest relaxed clock.".into(),
        });
        warnings.push("UCED (exponential relaxed clock) → --time-tree UCLN (EvolMoves's only relaxed clock). Partial.".into());
    } else if leaf.contains("ucrelaxed") || leaf.contains("ucln") || leaf.contains("ucld")
        || leaf.contains("relaxedclock") || leaf.contains("logn")
    {
        need_time_tree!(flags);
        warnings.push("UCRelaxedClock (uncorrelated lognormal) → EvolMoves --time-tree UCLN relaxed clock (the default Mode-2 clock; tune with --clock-mean/--clock-sd).".into());
    } else if leaf.contains("randomlocal") || leaf.contains("rlc") {
        need_time_tree!(flags);
        unsupported.push(Unsupported {
            construct: "Random Local Clock (RLC)".into(),
            reason: "No random-local-clock model in EvolMoves. Using the UCLN relaxed clock (--time-tree) as the closest.".into(),
        });
    } else if !leaf.is_empty() {
        need_time_tree!(flags);
        unsupported.push(Unsupported {
            construct: format!("Clock model {leaf}"),
            reason: "Unrecognised clock model; using the Mode-2 UCLN default.".into(),
        });
    }
}

/// Port of `readCalibrationDensity`.
fn read_calibration_density(prior: &XmlNode) -> Option<String> {
    for c in &prior.children {
        let leaf = {
            let sl = spec_leaf(c.attrs.get("spec"));
            if sl.is_empty() { c.tag.to_lowercase() } else { sl }
        };
        let offset_val = c
            .attrs
            .get("offset")
            .map(|s| s.to_string())
            .or_else(|| prior.attrs.get("offset").map(|s| s.to_string()))
            .or_else(|| find_param(prior, "offset"))
            .and_then(|s| js_parse_float_opt(&s))
            .unwrap_or(0.0);
        let off = if offset_val > 0.0 { format!(":{}", js_number_to_string(offset_val)) } else { String::new() };
        if leaf.contains("lognormal") {
            let m = num(c, "M").or_else(|| num(c, "meanlog")).unwrap_or(1.0);
            let s = num(c, "S").or_else(|| num(c, "sdlog")).unwrap_or(0.5);
            return Some(format!("lognormal:{},{}{off}", js_number_to_string(m), js_number_to_string(s)));
        }
        if leaf.contains("exponential") {
            let mean = num(c, "mean").unwrap_or(1.0);
            return Some(format!("exponential:{}{off}", js_number_to_string(mean)));
        }
        if leaf.contains("gamma") {
            let a = num(c, "alpha").or_else(|| num(c, "shape")).unwrap_or(2.0);
            let b = num(c, "beta").or_else(|| num(c, "rate")).unwrap_or(1.0);
            return Some(format!("gamma:{},{}{off}", js_number_to_string(a), js_number_to_string(b)));
        }
        if leaf.contains("normal") {
            let mean = num(c, "mean").unwrap_or(0.0);
            let sd = num(c, "sigma").or_else(|| num(c, "sd")).unwrap_or(1.0);
            return Some(format!("normal:{},{}", js_number_to_string(mean), js_number_to_string(sd)));
        }
        if leaf.contains("uniform") {
            let lower = num(c, "lower").unwrap_or(0.0);
            let upper = num(c, "upper").unwrap_or(1.0);
            return Some(format!("uniform:{}:{}", js_number_to_string(upper - lower), js_number_to_string(lower)));
        }
    }
    None
}

/// Port of `mapCalibrations`.
fn map_calibrations(root: Option<&XmlNode>, flags: &mut Vec<CliFlag>, warnings: &mut Vec<String>) {
    let Some(root) = root else { return };
    let priors = collect_nodes(root, |n| spec_leaf(n.attrs.get("spec")) == "mrcaprior" || n.tag == "mrcaprior");
    for p in priors {
        let taxon_sets = collect_nodes(p, |n| n.tag == "taxonset" || n.tag == "taxa");
        let mut taxa: Vec<String> = Vec::new();
        if let Some(ts0) = taxon_sets.first() {
            for t in collect_nodes(ts0, |n| n.tag == "taxon") {
                if let Some(id) = t.attrs.get("idref").or_else(|| t.attrs.get("id")) {
                    taxa.push(id.to_string());
                }
            }
        }
        if taxa.is_empty() {
            continue;
        }
        let mono = p.attrs.get("monophyletic").map(|m| m.to_lowercase()).unwrap_or_else(|| "false".into()) == "true";
        let cal = read_calibration_density(p);
        if let Some(cal) = cal {
            flags.push(CliFlag { flag: "--calibrate".into(), value: Some(format!("{}:{}", taxa.join(","), cal)) });
        } else if mono {
            flags.push(CliFlag { flag: "--constraint".into(), value: Some(taxa.join(",")) });
        } else {
            warnings.push(format!("MRCAPrior on {{{}}}: no monophyly + unrecognised density → not mapped (EvolMoves calibrations are monophyletic node-age priors).", taxa.join(",")));
        }
    }
}

/// The BEAST → BuilderConfig projection (port of `beastToEvolMoves` + `beastToBuilderConfig`).
pub struct BeastBuilderConversion {
    pub config: BuilderConfig,
    pub warnings: Vec<String>,
    pub unsupported: Vec<Unsupported>,
    pub dates_tsv: Option<String>,
    pub trait_tsv: Option<String>,
    pub trait_name: Option<String>,
}

pub fn beast_to_builder_config(parsed: &ParsedBeastXml) -> BeastBuilderConversion {
    let mut warnings: Vec<String> = Vec::new();
    let mut unsupported: Vec<Unsupported> = Vec::new();
    let mut flags: Vec<CliFlag> = Vec::new();
    let root = parsed.root.as_ref();

    // ---- Alignment (pickAlignment) + data type ----
    let with_rows: Vec<&crate::io::beast_xml::BeastAlignment> =
        parsed.alignments.iter().filter(|a| !a.rows.is_empty()).collect();
    let aln = with_rows.first().copied();
    if with_rows.len() > 1 {
        warnings.push(format!("Multiple alignments/partitions found ({}); using the first ('{}'). EvolMoves runs one partition per invocation — run the converter per partition, or use --families for a joint fit.", with_rows.len(), with_rows[0].id));
    }
    let data_type = normalise_data_type(aln.map(|a| a.data_type.as_str()).unwrap_or(""), root);
    if aln.is_none() {
        warnings.push("No <alignment>/<data> with sequences found — the alignment FASTA is empty.".into());
    }

    // ---- Tip dates + discrete trait ----
    let tip = extract_tip_data(parsed);
    let has_dates = tip.dates_tsv.is_some();

    // ---- Starting tree ----
    let starting_newick = parsed.newick_trees.first().map(|t| ensure_semicolon(t));
    if parsed.newick_trees.len() > 1 {
        warnings.push(format!("Multiple starting trees in the XML; using the first ({} found).", parsed.newick_trees.len()));
    }

    // ---- Tree prior → clock → calibrations ----
    let implies_time_tree = map_tree_prior(root, has_dates, tip.trait_name.as_deref(), &mut flags, &mut warnings, &mut unsupported);
    map_substitution_model(root, parsed, &data_type, &mut flags, &mut warnings, &mut unsupported);
    map_clock_model(root, implies_time_tree, &mut flags, &mut warnings, &mut unsupported);
    map_calibrations(root, &mut flags, &mut warnings);

    // ---- Tip dates flag ----
    if has_dates {
        flags.push(CliFlag { flag: "--dates".into(), value: Some("dates.tsv".into()) });
    }

    // ---- Fixed-alignment reminder ----
    warnings.push("EvolMoves CO-SAMPLES the alignment (BEAST does not): the converted run treats the BEAST alignment as a warm-start and jointly samples it. To reproduce BEAST's FIXED-alignment semantics add: --electric-monk. This holds the alignment fixed, treats gaps as missing data, and switches off the indel likelihood while retaining non-realigning tree and parameter moves.".into());

    // ---- Projection: flags → (activePlugins | optionValues) via the registry + options-spec ----
    let plugins = all_plugins();
    // pluginByFlag (first-wins; tree priors precede clocks for the shared --time-tree).
    let mut plugin_by_flag: Vec<(String, &PluginDescriptor)> = Vec::new();
    for p in &plugins {
        if let Some(key) = p.cli_flag.as_deref().and_then(long_flag_token) {
            if !plugin_by_flag.iter().any(|(k, _)| *k == key) {
                plugin_by_flag.push((key, p));
            }
        }
    }
    // optionByFlag (first-wins) over the mcmc specs, in spec order.
    let specs = crate::cli::options_spec::specs_for("mcmc");
    let mut option_by_flag: Vec<(String, &crate::cli::options_spec::OptionSpec)> = Vec::new();
    for s in &specs {
        if let Some(key) = long_flag_token(&s.cli_flag) {
            if !option_by_flag.iter().any(|(k, _)| *k == key) {
                option_by_flag.push((key, s));
            }
        }
    }

    let mut active_plugins: Vec<String> = Vec::new();
    let mut option_values: Map<String, Value> = Map::new();
    for f in &flags {
        let lf = long_flag_token(&f.flag).unwrap_or_else(|| f.flag.clone());
        let plugin = plugin_by_flag.iter().find(|(k, _)| *k == lf).map(|(_, p)| *p);
        let opt = option_by_flag.iter().find(|(k, _)| *k == lf).map(|(_, s)| *s);
        if let Some(p) = plugin {
            if !active_plugins.contains(&p.name) {
                active_plugins.push(p.name.clone());
            }
        }
        if let Some(s) = opt {
            // boolean flag → true; value flag → its raw string (TS `f.value ?? true`).
            let v = if s.kind == "boolean" {
                Value::Bool(true)
            } else {
                match &f.value {
                    Some(val) => Value::String(val.clone()),
                    None => Value::Bool(true),
                }
            };
            option_values.insert(s.key.clone(), v);
        }
        if plugin.is_none() && opt.is_none() {
            unsupported.push(Unsupported {
                construct: format!("CLI flag {}{}", f.flag, f.value.as_deref().map(|v| format!(" {v}")).unwrap_or_default()),
                reason: "Emitted by the BEAST importer but maps to no known plugin activation flag or option key — cannot be projected into a BuilderConfig.".into(),
            });
        }
    }

    // Embed the alignment (+ starting tree) INLINE as Stockholm so the config is self-contained.
    let input_data = aln.map(|a| to_stockholm(&a.rows, starting_newick.as_deref()));

    let config = BuilderConfig {
        active_plugins,
        option_values,
        input_data,
        ..Default::default()
    };

    BeastBuilderConversion {
        config,
        warnings,
        unsupported,
        dates_tsv: tip.dates_tsv,
        trait_tsv: tip.trait_tsv,
        trait_name: tip.trait_name,
    }
}
