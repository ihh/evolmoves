//! ★ **I9 — the source-census guards read the FILESYSTEM, not a hand-written file list.**
//!
//! Several of this crate's strongest guards are SOURCE-TEXT censuses: they scan the engine for a
//! pattern a new call site must not be written in (a positional pick off a hash collection, a
//! hand-spelled prior fold, a re-spelled likelihood factor).  ⛔ Every one of them is a guard
//! about **code that does not exist yet** — *"a NEW arm written the old way is in a NEW function
//! and therefore still fails"* — and each took its population from a hand-written list of four to
//! seven `include_str!`s.
//!
//! ⇒ **A list of seven cannot see a forty-fifth file.**  ✔ MEASURED: `src/engine/` holds **46**
//! `.rs` files, two of them test-only modules, so the production population is **44** — and the
//! three censuses read **7, 6 and 4** of it.  The slice-D audit named this as the
//! gap (*"15 of 18 Rust guard modules `include_str!` a HAND-WRITTEN file list"*), and
//! `residents.rs` — whose own list had ALREADY drifted once, blinding its census to two residents a
//! previous increment had just split — is the precedent for the repair.
//!
//! ## ⚠ What this does NOT claim, because it was measured
//! ✔ Every conversion here is **non-narrowing and currently inert**: walking all 44 files finds
//! exactly what the hand lists already found (the one positional pick is the declared
//! `common_clock_rate`; the one branch-length-prior fold outside `target.rs` is the declared
//! `dispatch.rs` one).  ⇒ this fixes nothing today.  It removes the next instance of a class that
//! has already produced one measured blind spot in this very estate, and that is the honest claim.
//!
//! ★ One population hole IS closed structurally: `engine/target.rs` carries a production
//! `engine_likelihood(` call site and was **absent from the factor-source guard's four-file list**,
//! so a factor re-spelled there would have been invisible.  ✔ The site complies today — the hole
//! was in the POPULATION, not in the code.
//!
//! ## ⛔ The truncation rule, and the one case it got wrong
//! *"Production code is everything above the first `#[cfg(test)]`"* was adopted after a scraper
//! matched its own synthetic fixture and reported a NEGATIVE CONTROL as a production defect — three
//! times in one increment.  ✔ MEASURED correct for every file the walk reads: the engine's test
//! modules are INTERLEAVED but every one is followed by another test module, never by production
//! code, and the only top-level items it hides are the census helpers (which are CALLED, not
//! scanned) and the synthetic `Ok1`/`Bad1`/`Quiet`/`Noisy` fixtures it exists to hide.
//!
//! ⛔ It is wrong for exactly one shape, and that shape cost an increment: **`#[cfg(test)] mod
//! <ident>;` is a module DECLARATION, not a test module's body.**  It names ANOTHER file, and every
//! line below it is still production.  ✔ In the bin crate that cut `main.rs` above its own three
//! global-flag refusals — and every census stayed GREEN, because the register had been built from
//! the same truncated read (port-debt I-5).  In the engine it is measured INERT (`engine/mod.rs` is
//! the only such file, cut at line 119 of 125 with nothing below but a test-only re-export) — but
//! this module's own declaration in `engine/mod.rs` is a second instance, so the corrected
//! predicate is a precondition for the walk rather than a tidy-up of it.
//!
//! ⚠ The bin crate keeps its own copy (`bin/evolmoves/refusals.rs`): it is a SEPARATE CRATE and
//! cannot reach a `pub(crate)` item here.  Two crates, two spellings, stated rather than implied.
//!
//! ⛔⛔ **THE COROLLARY THAT KEEPS BITING: DO NOT APPEND PRODUCTION CODE AT END OF FILE.**  Every
//! consumer here truncates a file at its first column-0 `#[cfg(test)]`, so anything appended
//! AFTER an existing test module is invisible to all of them — while compiling and running
//! perfectly, since a `#[cfg(test)]` governs only its own item.  ✔ THREE recorded instances:
//! I7a's five `SampledSlots` impls, R-0's own probe, and (2026-12-25) `--nn-log-trajectories`'s
//! recorder in `engine/topology/attach.rs`.  ★ In each case a census caught it in the direction
//! that reads as impossible — a row added in the SAME change reported as STALE — and in each the
//! repair was correct PLACEMENT, never a smarter predicate.

#[cfg(test)]
pub(crate) mod census {
    use std::path::Path;
    use std::sync::OnceLock;

    /// Everything that is not inside a `#[cfg(test)]` item.
    ///
    /// ⛔ Implemented as *"truncate at the first `#[cfg(test)]` that INTRODUCES A BODY"* — a
    /// `#[cfg(test)] mod <ident>;` declaration is skipped, because it names another file and the
    /// production code below it is still production.  See the module docs for the measurement.
    pub(crate) fn production_src(src: &str) -> &str {
        let mut from = 0usize;
        while let Some(rel) = src[from..].find("#[cfg(test)]") {
            let at = from + rel;
            let rest = src[at + "#[cfg(test)]".len()..].trim_start();
            let is_decl = rest
                .strip_prefix("pub(crate) ")
                .or_else(|| rest.strip_prefix("pub "))
                .unwrap_or(rest)
                .strip_prefix("mod ")
                .is_some_and(|r| {
                    let end = r.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(r.len());
                    r[end..].trim_start().starts_with(';')
                });
            // ⛔⛔ ONLY A TOP-LEVEL (column-0) `#[cfg(test)]` CUTS THE FILE — added 2026-12-22 after a
            //    MEASURED blind spot.  An INDENTED one is an attribute on a STATEMENT INSIDE A
            //    FUNCTION BODY (a test-only probe line), and treating that as the cut hid **1297
            //    lines of `bin/evolmoves/families.rs`, 341 of them production**, from every consumer
            //    of this walk.
            //    ★ INERT when found, which is why it surfaced the way it did: ✔ that hidden region
            //    holds ZERO `die(`/`eprintln!`/`exit(1)`, ZERO `DEFERRED-BY-NAME` and ZERO
            //    `static`/`thread_local!`, so the refusal, deferral and global-state censuses were
            //    all unbiased — and exactly 2 reform markers, so the FIRST consumer it would bias
            //    reported it immediately.  Third instance in this estate of a census catching the
            //    hole on its own first run.
            //    ⚠ It is NOT a narrowing: a `#[cfg(test)] mod census { … }` block sits at column 0 and
            //    still cuts, and the `#[cfg(test)] mod <ident>;` DECLARATION exemption is unchanged.
            let at_line_start = at == 0 || src.as_bytes()[at - 1] == b'\n';
            if !is_decl && at_line_start {
                return &src[..at];
            }
            from = at + 1;
        }
        src
    }

    /// The modules whose FILE is test-only, derived from their declarations.
    ///
    /// ⛔⛔ **`main.rs` IS A CRATE ROOT, and leaving it out was a measured blind spot (2026-12-21,
    /// found by the D-9 deferral census).**  This scan reads the files that can CARRY a `mod`
    /// declaration, and it listed only `mod.rs` and `lib.rs` — so the whole `[[bin]]` crate, whose
    /// root is `main.rs`, had no declarations read at all.  ✔ MEASURED: `src/bin/evolmoves/main.rs`
    /// declares `#[cfg(test)] mod refusals;`, so `refusals.rs` — **301 rows of refusal TEXT** — was
    /// being handed to every [`crate_sources`] consumer as PRODUCTION source.  That is the exact
    /// shape the I-10 increment recorded (*"the old extractor scrapes 21 phantoms out of
    /// `refusals.rs` itself"*), one directory up.
    ///
    /// ⚠ It was INERT when found, and that is stated rather than glossed: the only pre-existing
    /// `crate_sources` consumer is the global-state census, and ✔ `refusals.rs` contains ZERO
    /// `static`/`thread_local!` items, so no shipped guard changed.  The deferral census is the first
    /// consumer it would have biased, and it reported the phantom on its first run.
    ///
    /// ⛔⛔ A file declared `#[cfg(test)] mod X;` is wholly test code, but its own TEXT carries no
    /// `#[cfg(test)]` near the top — the attribute is on the DECLARATION, one file away.  ✔ MEASURED:
    /// `engine/tests.rs` holds **2 `engine_likelihood(` calls and 3 `log_bl_prior(` calls**, and its
    /// first `#[cfg(test)]` is at line 2535, so a walk that merely production-truncated it would feed
    /// those to the censuses as PRODUCTION sites and fail them.  The hand lists excluded such files
    /// implicitly, by never listing them; a walk has to say so.
    ///
    /// ★ The predicate is the one [`production_src`] already needs — *"is this `#[cfg(test)]` a module
    /// DECLARATION?"* — read the other way round.  One rule, two uses: it must not truncate at a
    /// declaration, and a declaration is exactly what marks a file test-only.
    fn test_only_modules() -> Vec<String> {
        // ⚠ Rooted at `src/`, not `src/engine/`: `lib.rs` declares test-only modules too
        // (`stat_harness`, `test_tiers`), and the crate-wide walk must exclude those as well.
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut out = Vec::new();
        let mut stack = vec![root.clone()];
        while let Some(dir) = stack.pop() {
            for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.file_name().is_some_and(|n| n == "mod.rs" || n == "lib.rs" || n == "main.rs") {
                    let src = std::fs::read_to_string(&p).unwrap_or_default();
                    let mut from = 0usize;
                    while let Some(rel) = src[from..].find("#[cfg(test)]") {
                        let at = from + rel;
                        let rest = src[at + "#[cfg(test)]".len()..].trim_start();
                        if let Some(r) = rest
                            .strip_prefix("pub(crate) ")
                            .or_else(|| rest.strip_prefix("pub "))
                            .unwrap_or(rest)
                            .strip_prefix("mod ")
                        {
                            let end = r.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(r.len());
                            if r[end..].trim_start().starts_with(';') {
                                out.push(r[..end].to_string());
                            }
                        }
                        from = at + 1;
                    }
                }
            }
        }
        out.sort();
        out.dedup();
        assert!(
            !out.is_empty(),
            "no engine module is declared #[cfg(test)] — the exclusion predicate has stopped matching, \
             so every test-only FILE is about to be read as production"
        );
        out
    }

    /// Every PRODUCTION `.rs` under `src/engine/`, production-truncated, keyed by its ENGINE-RELATIVE
    /// path (`state.rs`, `timetree/dispatch.rs`), sorted.  Files whose module is declared
    /// `#[cfg(test)]` are excluded whole — see [`test_only_modules`].
    ///
    /// ⛔ MEMOIZED, and that is not style.  `include_str!` was FREE (compile-time); a walk is disk
    /// I/O, and several consumers call their scraper inside a loop over `EngineState`'s fields — an
    /// un-memoized walk would re-read 44 files per field.  The `&'static` is also what lets the
    /// scrapers keep returning `&str` slices INTO the source instead of allocating a copy per probe.
    pub(crate) fn engine_sources() -> &'static [(String, String)] {
        static SRC: OnceLock<Vec<(String, String)>> = OnceLock::new();
        SRC.get_or_init(|| {
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("engine");
            let skip = test_only_modules();
            let mut out = Vec::new();
            walk(&root, &root, &skip, &mut out);
            out.sort();
            assert!(
                out.len() >= 40,
                "the engine walk found only {} file(s) — the scraper is broken, and every census \
                 built on it would pass while reading almost nothing",
                out.len()
            );
            out
        })
        .as_slice()
    }

    /// Every PRODUCTION `.rs` under `src/` — the whole crate — production-truncated, keyed by its
    /// path relative to `src/`, sorted.  The crate-wide sibling of [`engine_sources`], for a census
    /// whose subject is not confined to the engine.
    ///
    /// ★ I11's global-state census needs this: the 16 module-level mutable globals live in `engine/`,
    /// `kernels/`, `numerics/`, `models/`, `wgpu/` and `wgpu_host.rs`, so an engine-only walk would
    /// see 6 of them and report the other 10 as not existing — the blind-population failure I9 exists
    /// to remove, reintroduced one directory up.
    pub(crate) fn crate_sources() -> &'static [(String, String)] {
        static SRC: OnceLock<Vec<(String, String)>> = OnceLock::new();
        SRC.get_or_init(|| {
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
            let skip = test_only_modules();
            let mut out = Vec::new();
            walk(&root, &root, &skip, &mut out);
            out.sort();
            assert!(
                out.len() >= 90,
                "the crate walk found only {} file(s) — the scraper is broken",
                out.len()
            );
            out
        })
        .as_slice()
    }

    /// One source file OUTSIDE `src/engine/`, production-truncated, named relative to `src/`.
    /// (`tree.rs`'s positional-pick guard scans itself as well as the engine.)
    pub(crate) fn sibling_source(rel: &'static str) -> &'static str {
        static SIB: OnceLock<std::sync::Mutex<Vec<(&'static str, &'static str)>>> = OnceLock::new();
        let cell = SIB.get_or_init(|| std::sync::Mutex::new(Vec::new()));
        let mut v = cell.lock().expect("sibling_source lock");
        if let Some((_, s)) = v.iter().find(|(k, _)| *k == rel) {
            return s;
        }
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(rel);
        let src = std::fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("source census: read {}: {e}", p.display()));
        // Leaked deliberately: a census holds `&str` slices INTO this text for the whole run, and
        // there are a handful of these for the life of one test binary.
        let leaked: &'static str = Box::leak(production_src(&src).to_string().into_boxed_str());
        v.push((rel, leaked));
        leaked
    }

    fn walk(dir: &Path, root: &Path, skip: &[String], out: &mut Vec<(String, String)>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("source census: read_dir {}: {e}", dir.display()))
            .filter_map(|e| e.ok())
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let p = e.path();
            if p.is_dir() {
                walk(&p, root, skip, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                let stem = p.file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default();
                if skip.iter().any(|m| *m == stem) {
                    continue;
                }
                let src = std::fs::read_to_string(&p)
                    .unwrap_or_else(|err| panic!("source census: read {}: {err}", p.display()));
                let rel = p.strip_prefix(root).unwrap_or(&p).display().to_string();
                out.push((rel, production_src(&src).to_string()));
            }
        }
    }

    // ───────────────────────────── the census's own guards ─────────────────────────────

    /// ⛔ A `#[cfg(test)] mod <ident>;` DECLARATION must not truncate the file.
    ///
    /// ✔ This is the defect that, in the bin crate, cut `main.rs` above its own three global-flag
    /// refusals while every census stayed green — port-debt I-5.  `engine/mod.rs` and this module's
    /// own declaration in it are the engine's instances.
    #[test]
    fn a_cfg_test_module_declaration_does_not_truncate_the_file() {
        let decl = "mod a;\n#[cfg(test)]\nmod reg;\nfn f() { let _ = 1; }\n\
                    #[cfg(test)]\nmod t { fn g() {} }\n";
        let kept = production_src(decl);
        assert!(
            kept.contains("fn f()"),
            "a cfg(test) MODULE DECLARATION truncated the file, hiding the production code below \
             it — the I-5 defect:\n{kept}"
        );
        assert!(!kept.contains("fn g()"), "the cfg(test) module BODY was not cut:\n{kept}");

        // The ordinary body case still cuts, and `pub(crate) mod x;` is a declaration too.
        assert_eq!(production_src("fn a() {}\n#[cfg(test)]\nmod t { }\n"), "fn a() {}\n");
        assert!(production_src("#[cfg(test)]\npub(crate) mod r;\nfn keep() {}\n").contains("fn keep()"));

        // ★ And it is LOAD-BEARING on the real tree: `engine/mod.rs` declares THIS module that way.
        let modrs = engine_sources()
            .iter()
            .find(|(f, _)| f == "mod.rs")
            .expect("the walk must reach engine/mod.rs");
        assert!(
            modrs.1.contains("mod run;"),
            "engine/mod.rs was truncated at a cfg(test) module DECLARATION — the production `mod` \
             declarations below it are invisible to every census"
        );
    }

    /// The walk reaches every file each hand-written list it replaces named, and strictly more.
    ///
    /// ⛔ The only safe way to replace a hand list: a walk that silently covered LESS would make
    /// every census built on it quietly weaker while staying green.
    #[test]
    fn the_walk_is_a_superset_of_every_hand_written_list_it_replaces() {
        let found: std::collections::BTreeSet<&str> =
            engine_sources().iter().map(|(f, _)| f.as_str()).collect();
        // (the list, the census it belonged to)
        const REPLACED: &[(&str, &[&str])] = &[
            (
                "tree.rs::positional_selection_guards",
                &["timetree/densities.rs", "timetree/dispatch.rs", "state.rs", "indel.rs",
                  "likelihood.rs", "surgery.rs"],
            ),
            (
                "target.rs::the_prior_fold_is_written_in_exactly_two_declared_places",
                &["target.rs", "state.rs", "align/moves.rs", "topology/moves.rs",
                  "timetree/dispatch.rs", "timetree/densities.rs"],
            ),
            (
                "state.rs::factor_source_guards",
                &["state.rs", "align/moves.rs", "topology/moves.rs", "timetree/densities.rs"],
            ),
        ];
        for (census, list) in REPLACED {
            for f in *list {
                assert!(found.contains(f), "the walk lost `{f}`, which `{census}` named");
            }
            assert!(
                found.len() > list.len(),
                "the walk reaches {} file(s) against `{census}`'s {} — it is not a widening",
                found.len(),
                list.len()
            );
        }
        assert!(found.len() >= 40, "the engine walk reaches only {} file(s)", found.len());
    }

    /// ★★ A file whose MODULE is declared `#[cfg(test)]` is excluded WHOLE, and that is
    /// load-bearing rather than tidy.
    ///
    /// ⛔ `engine/tests.rs` carries **2 `engine_likelihood(` calls and 3 `log_bl_prior(` calls**, and
    /// its own first `#[cfg(test)]` is at line 2535 — so production-truncating it would hand those
    /// to the factor-source and prior-fold censuses as PRODUCTION sites and fail both.  The hand
    /// lists excluded it by never naming it; the walk has to derive the exclusion.
    ///
    /// ★ This module is excluded by the same rule, so it contributes nothing to the population it
    /// serves — its own prose names every needle the censuses hunt for.  (Its first item is also a
    /// `#[cfg(test)]` BODY, so the truncation would cover it too; the exclusion is the mechanism and
    /// that is belt-and-braces.)
    #[test]
    fn a_test_only_module_is_excluded_whole() {
        let files: std::collections::BTreeSet<&str> =
            engine_sources().iter().map(|(f, _)| f.as_str()).collect();
        for f in ["tests.rs", "source_census.rs"] {
            assert!(
                !files.contains(f),
                "`{f}` is declared #[cfg(test)] in engine/mod.rs but the walk still reads it — its \
                 test fixtures would be scanned as production code"
            );
        }
        // ⛔ NON-VACUITY, both halves: the exclusion list must be non-empty AND the excluded files
        //    must really carry the needles, or this test is pinning nothing.
        let skip = test_only_modules();
        assert!(skip.iter().any(|m| m == "tests"), "test_only_modules lost `tests`: {skip:?}");
        let raw = std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine/tests.rs"),
        )
        .expect("read engine/tests.rs");
        assert!(
            raw.contains("engine_likelihood(") && raw.contains("log_bl_prior("),
            "engine/tests.rs no longer carries the needles — this exclusion pin is vacuous"
        );
        let me = std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine/source_census.rs"),
        )
        .expect("read self");
        assert!(me.contains("fn production_src"), "the self-exclusion check is vacuous");
    }
}
#[cfg(test)]
mod column_zero_rule {
    use super::census::crate_sources;

    /// ⛔⛔ THE COLUMN-0 CUT IS SAFE BY CONVENTION, NOT BY CONSTRUCTION — so the convention is
    ///    ASSERTED.  `production_src` cuts only at a `#[cfg(test)]` that starts a LINE, because an
    ///    indented one is an attribute on a statement inside a function body (a test-only probe) and
    ///    cutting there hid 230 268 characters across 22 files.  ✔ MEASURED: this tree has ZERO
    ///    indented `#[cfg(test)] mod X { … }` blocks, so nothing test-only is read as production.
    ///    ⚠ An indented test MODULE would break that, silently and in the dangerous direction — every
    ///    census would start counting test code — so it fails here instead.
    #[test]
    fn no_test_module_is_declared_indented() {
        let mut bad: Vec<String> = Vec::new();
        for (rel, src) in crate_sources() {
            let lines: Vec<&str> = src.split('\n').collect();
            for (i, l) in lines.iter().enumerate() {
                let t = l.trim_start();
                if !t.starts_with("#[cfg(test)]") || l.len() == t.len() {
                    continue; // absent, or at column 0 (which cuts correctly)
                }
                let next = lines.get(i + 1).map(|x| x.trim_start()).unwrap_or("");
                let m = next
                    .strip_prefix("pub(crate) ")
                    .or_else(|| next.strip_prefix("pub "))
                    .unwrap_or(next);
                if let Some(r) = m.strip_prefix("mod ") {
                    let end = r.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(r.len());
                    if r[end..].trim_start().starts_with('{') {
                        bad.push(format!("{rel}:{}", i + 1));
                    }
                }
            }
        }
        assert!(bad.is_empty(),
            "{} INDENTED `#[cfg(test)] mod X {{ … }}` block(s): {bad:?}.  `production_src` cuts only at \
             COLUMN 0, so these would be read as PRODUCTION by every source census.  Move the module \
             to the top level, or teach `production_src` to track brace depth.",
            bad.len());
    }
}
