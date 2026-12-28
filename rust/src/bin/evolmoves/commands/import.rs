//! `evolmoves import`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::Import { xml, out, quiet, no_provenance } = cmd else { unreachable!() };
    // import-A + B3: BEAST XML → sidecars (input.sto + dates.tsv + trait.tsv) AND manifest.json, via
    // beast_to_builder_config → validate_composition → build_run_manifest.  Mirrors the TS
    // `evolmoves import` CLI (ts/cli/evolmoves.ts) step for step; under `--no-provenance` the two
    // tiers' manifest.json is byte-identical outright (that is what `cli/import-manifest` freezes),
    // and without it they differ only in the three stamped provenance fields.
    //
    // ⚠ NOT "the RUNNABLE manifest.json", which this comment said for a day: the manifest carries no
    // output sink and native `launch` refuses one that has none, because `mcmc --output` is required
    // here while the reference's is optional (a port gap in that flag's arity — see `cli/launch.rs`
    // and the plan's W6.B register).  The clap doc comment in `args.rs` was corrected for exactly this
    // reason, and a completeness critic found that this copy ten lines away had survived.
    if !std::path::Path::new(&xml).exists() {
        die(format!("BEAST XML not found: {xml}"));
    }
    let text = fs::read_to_string(&xml).unwrap_or_else(|e| die(format!("read {xml}: {e}")));
    let parsed = evolmoves::io::beast_xml::parse_beast_xml(&text);
    if parsed.root.is_none() {
        die("failed to parse the BEAST XML: no root element".to_string());
    }
    // ★ A tip date the importer could not read is FATAL, never truncated.  The TS reference
    // throws from `parseBeastDate` ("THROWS (never truncates)"); the native collects the failures so
    // `parse_beast_xml` can stay infallible, and turns them into the same observable contract here:
    // non-zero exit, NO files written, every offending value named.  Reporting ALL of them rather
    // than only the first is a deliberate improvement on a throw -- one run names every bad date
    // instead of making the user re-run once per taxon.
    if !parsed.date_errors.is_empty() {
        for e in &parsed.date_errors {
            eprintln!("Error: {e}");
        }
        die(format!(
            "{} tip date(s) could not be read; no files written.",
            parsed.date_errors.len()
        ));
    }
    for n in &parsed.date_notes {
        eprintln!("WARN: {n}");
    }
    let conv = evolmoves::cli::beast_import::beast_to_builder_config(&parsed);
    let plugins = evolmoves::cli::plugin_descriptors::all_plugins();

    // Refuse cleanly (no files written) if the imported config does not compose legally.
    match evolmoves::cli::manifest_builder::validate_composition(&conv.config, &plugins) {
        Err(e) => die(e), // unknown plugin name etc.
        Ok(violations) if !violations.is_empty() => {
            eprintln!("Error: the imported BEAST analysis does not compose into a legal EvolMoves run:");
            for (code, msg) in &violations {
                eprintln!("  - [{code}] {msg}");
            }
            for u in &conv.unsupported {
                eprintln!("  unsupported: {} — {}", u.construct, u.reason);
            }
            exit(1);
        }
        Ok(_) => {}
    }

    // Out dir (default <xml-basename>.evolmoves; TS path.basename + /\.xml$/i strip),
    // resolved ABSOLUTE against the cwd (TS `path.resolve(process.cwd(), …)`).
    let base = std::path::Path::new(&xml).file_name().and_then(|s| s.to_str()).unwrap_or("out");
    let base = if base.to_ascii_lowercase().ends_with(".xml") { &base[..base.len() - 4] } else { base };
    let out_arg = out.unwrap_or_else(|| format!("{base}.evolmoves"));
    let cwd = std::env::current_dir().unwrap_or_else(|e| die(format!("cwd: {e}")));
    let dir = cwd.join(&out_arg); // PathBuf::join treats an absolute out_arg as a replacement.
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| die(format!("mkdir {}: {e}", dir.display())));

    let mut config = conv.config;
    let mut written: Vec<String> = Vec::new();
    let abs = |p: &std::path::Path| p.to_string_lossy().to_string();

    // (1) Alignment sidecar (config.inputData already IS Stockholm); reference it by PATH.
    if let Some(input_data) = config.input_data.take() {
        let p = dir.join("input.sto");
        std::fs::write(&p, &input_data).unwrap_or_else(|e| die(format!("write input.sto: {e}")));
        written.push(abs(&p));
        config.input_path = Some(abs(&p));
    } else {
        eprintln!("Warning: the XML had no alignment rows — the manifest carries no input sequences.");
    }

    // (2) Tip-date + discrete-trait sidecars, with the manifest option values repointed at them.
    if let Some(d) = &conv.dates_tsv {
        let p = dir.join("dates.tsv");
        std::fs::write(&p, d).unwrap_or_else(|e| die(format!("write dates.tsv: {e}")));
        written.push(abs(&p));
        if config.option_values.contains_key("dates") {
            config.option_values.insert("dates".into(), serde_json::Value::String(abs(&p)));
        }
    }
    if let Some(t) = &conv.trait_tsv {
        let p = dir.join("trait.tsv");
        std::fs::write(&p, t).unwrap_or_else(|e| die(format!("write trait.tsv: {e}")));
        written.push(abs(&p));
        for k in ["mascoDemeData", "traitData", "bdmmDemeData"] {
            if config.option_values.contains_key(k) {
                config.option_values.insert(k.into(), serde_json::Value::String(abs(&p)));
            }
        }
    }

    // (3) Stamp provenance + build + write the manifest (pretty, trailing newline — like TS).
    //
    // ★ W1-5: `--no-provenance` SKIPS the three stamps so each falls through to the builder's own
    // default (`"0.0.0"` / `null` / `""`), making the manifest a pure function of its INPUTS.  That is
    // the `__build-manifest` shape — a hidden subcommand whose three volatile fields arrive in its
    // input config and never from a clock — applied to the one path that reads the clock itself.
    //
    // ⛔ NOT a redaction list.  The plan's §4.5 refuses *"a hand-written `volatile_fields` list
    // redacting the output of the thing under test"* BY NAME, which is what `native-cli-import-manifest`
    // currently does with four regexes; here the GENERATOR simply does not fabricate provenance it was
    // not given, and `manifest_builder` needed no change at all (it was already parameterised).
    //
    // ⚠ MEASURED, and it is why this flag exists rather than a native-only switch: a golden cell is
    // minted by byte-equality against the TS CLI, and BOTH tiers stamp a wall clock — the same
    // behaviour, never the same value — so determinism had to be reachable from the CELL'S OWN ARGV, on
    // both legs.  The TS CLI grew the identical flag in the same change.
    if !no_provenance {
        config.evolmoves_version = Some(read_evolmoves_version());
        config.git_sha = Some(read_git_sha().map(serde_json::Value::String).unwrap_or(serde_json::Value::Null));
        config.timestamp = Some(iso_timestamp());
    }
    let manifest = evolmoves::cli::manifest_builder::build_run_manifest(&config, &plugins)
        .unwrap_or_else(|e| die(format!("failed to build the run manifest: {e}")));
    let manifest_path = dir.join("manifest.json");
    let body = serde_json::to_string_pretty(&manifest).unwrap() + "\n";
    std::fs::write(&manifest_path, &body).unwrap_or_else(|e| die(format!("write manifest.json: {e}")));
    written.push(abs(&manifest_path));

    // (4) Report: warnings + unsupported (never silently dropped), then what was written.
    if !quiet {
        for w in &conv.warnings {
            eprintln!("WARN: {w}");
        }
        for u in &conv.unsupported {
            eprintln!("UNSUPPORTED: {} — {}", u.construct, u.reason);
        }
        eprintln!("\nWrote {} file(s) to {}:", written.len(), dir.display());
        for p in &written {
            eprintln!("  {p}");
        }
        eprintln!("\nRun it with:\n  evolmoves launch {}", manifest_path.display());
    }
    // stdout carries the manifest path only — machine-consumable.
    println!("{}", manifest_path.display());
}
