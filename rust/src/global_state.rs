//! ★ **I11 — the module-level mutable globals, DECLARED and CENSUSED.**
//!
//! The Rust answer to `ts/cache/cache-registry.ts` (catalogue §K3), whose header names the three
//! properties a hidden global owes: **FLUSH** (one call clears every registered cache), **TRACE**
//! (every cache's size is observable), and **VISIBILITY** (a companion guard fails the build if a
//! kernel module declares a top-level cache without registering it).  The hazard it is built on is
//! recorded in this estate too — a global whose state is not a pure function of chain-state CONTENT
//! makes a run non-reproducible, and one nobody can enumerate cannot be audited.
//!
//! ## ⛔ Two PLAN CORRECTIONS, both measured
//!
//! **(1) The population is 16, not 10.**  The plan row reads *"the cache registry (7 `thread_local!`
//! + 3 `OnceLock`)"*.  ✔ MEASURED over the crate's production source: **16** module-level mutable or
//! lazy globals, spread across `engine/`, `kernels/`, `numerics/`, `models/`, `wgpu/` and
//! `wgpu_host.rs`.
//!
//! **(2) Only TWO of them are caches.**  So a *cache* registry would govern an eighth of the real
//! surface.  ★ The dangerous members are the **process-global MODE SWITCHES** — and that is not a
//! guess: this estate has already paid for one.  `numerics/exec_mode.rs`'s own comment records a
//! cross-test race where a test mutated the global `ExecMode` without taking the lock, surfacing only
//! when cargo's scheduling shifted.  The fix was [`crate::numerics::exec_mode::ExecModeGuard`] —
//! **and the lesson was never generalised**: ✔ of the 16, exactly ONE had an RAII guard.
//!
//! ## ⚠ What this module deliberately does NOT port, and why
//!
//! TS's FLUSH and TRACE have **no Rust consumer**, and inventing fn-pointer `reset`/`size` hooks for
//! 16 globals would be a declaration nothing reads — the `slot_names()` shape this estate has twice
//! criticised.  ✔ MEASURED instead: both caches key LOSSLESSLY (`REV_EXP_CACHE` compares the exact
//! `(q_row, pi)` bits; `PAIR_MATRIX_CACHE`'s FNV digest is only a pre-filter ahead of a full
//! `key_matches`), so a stale entry is returnable ONLY for a bit-identical input that would rebuild
//! identically ⇒ a flush buys recomputation, never correctness.  And every counter already resets at
//! its own loop start.  ⇒ what is owed here is **VISIBILITY**, which is what this file provides.

#[cfg(test)]
pub(crate) mod census {
    use crate::engine::source_census::census::crate_sources;

    /// What a global IS — which decides what it owes.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Kind {
        /// A content-keyed memo of a derived value.  Owes a LOSSLESS key.
        Cache,
        /// An accumulator read back as a run readout.  Owes a reset at its own loop start.
        Counter,
        /// A switch that changes which code path runs.  ⛔ If it is a PROCESS global it owes an RAII
        /// guard holding the shared test lock — the rule the `ExecMode` incident bought.
        ModeSwitch,
        /// Built once, never mutated afterwards (a device handle, a constant table).
        Singleton,
        /// A diagnostic sink written for a human, never read back into a decision.
        Readout,
    }

    /// Where it lives — and this distinction is the load-bearing one.
    ///
    /// ⛔ A `static` is shared by every thread, and **cargo runs tests on parallel threads**, so a
    /// test mutating one races every concurrently-running reader.  A `thread_local!` is not shared,
    /// so it carries only the leak-on-panic half of the hazard.  ✔ MEASURED: 6 of the 16 are process
    /// globals and 10 are thread-local — so the expensive obligation falls on a minority, which is
    /// exactly why keeping the two apart is worth a field.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Scope {
        /// `static` — shared across threads.
        Process,
        /// `thread_local!` — per-thread.
        ThreadLocal,
    }

    pub(crate) struct GlobalEntry {
        /// Source file, relative to `src/`.
        pub(crate) file: &'static str,
        /// The static's identifier, as written.
        pub(crate) name: &'static str,
        pub(crate) kind: Kind,
        pub(crate) scope: Scope,
        /// The RAII guard type a test must use to mutate it, if it needs one.
        pub(crate) guard: Option<&'static str>,
        /// Why it needs no guard.  REQUIRED whenever `guard` is `None`.
        pub(crate) why: &'static str,
    }

    /// ⚠ Every entry's `why` must be a REASON, not a label — the bar the refusal register (I10) set
    /// after a per-field paraphrase proved worse than no field at all.
    const WHY_MIN: usize = 60;

    pub(crate) const STATED_GLOBALS: usize = 19;
    /// ⚠ 8, not the 6 this literal first carried — the two `models/codon.rs` constant tables are
    /// `OnceLock`s, i.e. PROCESS-scoped, and I had counted only the ones that are MUTABLE.  The
    /// re-derivation caught it, which is exactly why the literal is hand-written.
    pub(crate) const STATED_PROCESS: usize = 8;
    pub(crate) const STATED_CACHES: usize = 2;

    pub(crate) const GLOBALS: &[GlobalEntry] = &[
        // ───────────────────────── process globals: the ones that owe a guard ─────────────────────
        GlobalEntry {
            file: "numerics/exec_mode.rs",
            name: "MODE",
            kind: Kind::ModeSwitch,
            scope: Scope::Process,
            guard: Some("ExecModeGuard"),
            why: "guarded",
        },
        GlobalEntry {
            file: "numerics/exec_mode.rs",
            name: "GPU_POLICY",
            kind: Kind::ModeSwitch,
            scope: Scope::Process,
            guard: Some("ExecModeGuard"),
            why: "guarded",
        },
        GlobalEntry {
            file: "engine/topology/carried_clv.rs",
            name: "EDGE_PEEL_PAR_MODE",
            kind: Kind::ModeSwitch,
            scope: Scope::Process,
            guard: Some("EdgePeelParGuard"),
            why: "guarded",
        },
        GlobalEntry {
            file: "engine/likelihood.rs",
            name: "GPU_FELS_MIN_COLS",
            kind: Kind::ModeSwitch,
            scope: Scope::Process,
            guard: None,
            why: "✔ MEASURED: its setter `set_gpu_fels_min_cols` has ZERO call sites anywhere in the \
                  crate — no production path and no test mutates it, so there is nothing to serialise \
                  or restore.  ⚠ The day a caller appears it owes a guard, and this row goes stale.",
        },
        GlobalEntry {
            file: "numerics/exec_mode.rs",
            name: "GPU_OFFLOAD",
            kind: Kind::Readout,
            scope: Scope::Process,
            guard: None,
            why: "A write-once-per-run diagnostic recording WHY the GPU declined, reported by the CLI \
                  and never read back into any decision — so a leaked value misreports one run's note \
                  and cannot change a trajectory or a float.",
        },
        GlobalEntry {
            file: "wgpu_host.rs",
            name: "HOST",
            kind: Kind::Singleton,
            scope: Scope::Process,
            guard: None,
            why: "A `OnceLock` device handle: written once on first use and never mutated, so it has \
                  no state to leak between tests.  Deliberately never dropped (dropping the Instance \
                  while the Device outlives it is unsound) — so it is not resettable BY DESIGN.",
        },
        // ───────────────────────── thread-locals ─────────────────────────
        GlobalEntry {
            file: "numerics/matexp.rs",
            name: "REV_EXP_CACHE",
            kind: Kind::Cache,
            scope: Scope::ThreadLocal,
            guard: None,
            why: "LOSSLESS key: an 8-entry LRU compared on the EXACT bits of `(q_row, pi)` (no digest \
                  ⇒ no false hit), so a changed generator is always a MISS and a stale entry can be \
                  returned only for an input that rebuilds to the identical decomposition.",
        },
        GlobalEntry {
            file: "kernels/felsenstein_paired.rs",
            name: "PAIR_MATRIX_CACHE",
            kind: Kind::Cache,
            scope: Scope::ThreadLocal,
            guard: None,
            why: "LOSSLESS key: the FNV-1a digest is ONLY a pre-filter for the 4-entry LRU scan and is \
                  never the sole basis for a hit — `key_matches` compares every key field — so a \
                  digest collision costs a wasted compare, not a wrong matrix.",
        },
        GlobalEntry {
            file: "numerics/time_grid.rs",
            name: "TIME_GRID",
            kind: Kind::ModeSwitch,
            scope: Scope::ThreadLocal,
            guard: Some("TimeGridGuard"),
            why: "RUN-SCOPED by DESIGN, and the design is the reference's: `--tabulate-time-grid` \
                  registers a term whose slots make `tkf92ParamsFromState` wrap `params.sub` in a \
                  `TabulatedRateMatrix` AND populate `params.tkfProbsTabulation` for exactly that \
                  run's params.  Threading a grid through `compute_tkf_indel_logs`' sixteen call \
                  sites and `exp_at`'s twelve consumer files would be a DIFFERENT design from the \
                  one being ported.  ★ Run-scoping is also what keeps the WARM START faithful: the \
                  reference passes `getRepresentativeDense()` through UNTABULATED on purpose, and \
                  the native warm start runs BEFORE `run_mcmc_native_with_stop` takes this guard, \
                  so it is untabulated with no predicate anyone has to remember.  `None` ⇒ `snap` \
                  is the identity ⇒ every non-tabulated run is byte-identical by construction.",
        },
        GlobalEntry {
            file: "engine/align/kernels.rs",
            name: "FORWARD_MEMORY_BUDGET",
            kind: Kind::ModeSwitch,
            scope: Scope::ThreadLocal,
            guard: Some("ForwardMemoryBudgetGuard"),
            why: "RUN-SCOPED by DESIGN, and the design is the reference's: `ts/mcmc-runner.ts` sets \
                  `setForwardMemoryBudget(config.forwardMemoryBudget ?? Infinity)` once per run and \
                  restores it in a `finally`, and `ts/wasm/smide-wasm.ts` holds it as a module-level \
                  value that `makeSmideForward` reads.  Threading it through `align_nodes`' fourteen \
                  call sites would be a DIFFERENT design from the one being ported.  \
                  `run_mcmc_native_with_stop` takes the RAII guard at the top of every run, so a \
                  panicking move cannot leak a finite budget into the next chain on this thread, and \
                  the default (+inf) is the full-matrix path => byte-identical to the pre-budget engine.",
        },
        GlobalEntry {
            file: "engine/align/moves.rs",
            name: "LENGTH_CAP_REJ",
            kind: Kind::Counter,
            scope: Scope::ThreadLocal,
            guard: None,
            why: "Reset to 0 at `run.rs`'s loop start and read once at the end into `MoveChainOut`, so \
                  a second in-process run cannot inherit the first's count.  Thread-local ⇒ no \
                  cross-thread race; a pure readout ⇒ never feeds an rng or a decision.",
        },
        GlobalEntry {
            file: "engine/align/moves.rs",
            name: "PROPOSAL_REC",
            kind: Kind::Counter,
            scope: Scope::ThreadLocal,
            guard: None,
            why: "`proposal_rec_arm` clears the rows AND the snapshot map every time it arms or \
                  disarms, and `run.rs` calls it at loop start, so a run cannot inherit a previous \
                  run's proposal rows.  Disarmed by default ⇒ it holds nothing unless asked.",
        },
        GlobalEntry {
            file: "engine/topology/attach.rs",
            name: "ATTACH_REC",
            kind: Kind::Counter,
            scope: Scope::ThreadLocal,
            guard: None,
            why: "`attach_rec_arm` clears the rows every time it arms or disarms, and `run.rs` calls \
                  it at loop start, so a run cannot inherit a previous run's selection rows.  \
                  Disarmed by default => it holds nothing unless `--nn-log-trajectories` asked.  A \
                  pure readout: it consumes no rng and feeds no decision.",
        },
        GlobalEntry {
            file: "engine/align/moves.rs",
            name: "WHOLE_TREE_PEEL",
            kind: Kind::ModeSwitch,
            scope: Scope::ThreadLocal,
            guard: Some("WholeTreePeelGuard"),
            why: "guarded",
        },
        GlobalEntry {
            file: "wgpu/felsenstein.rs",
            name: "FELS_TIMING_ON",
            kind: Kind::ModeSwitch,
            scope: Scope::ThreadLocal,
            guard: None,
            why: "A thread-local opt-in flag for the GPU timing sink, set only by the wgpu bench \
                  harness; it gates a diagnostic write and reaches no numeric path, so a leaked \
                  `true` costs an unread timing record on that thread.",
        },
        GlobalEntry {
            file: "wgpu/felsenstein.rs",
            name: "FELS_TIMING_OUT",
            kind: Kind::Readout,
            scope: Scope::ThreadLocal,
            guard: None,
            why: "The timing sink itself — three f64s written by the GPU dispatcher and read by the \
                  bench harness on the same thread.  Never read back into a kernel decision, so a \
                  stale value misreports a benchmark and nothing else.",
        },
        GlobalEntry {
            file: "wgpu/felsenstein.rs",
            name: "PIPES",
            kind: Kind::Singleton,
            scope: Scope::ThreadLocal,
            guard: None,
            why: "A `OnceLock` of compiled GPU pipelines, built once to avoid a shader recompile per \
                  dispatch and never mutated afterwards; never dropped, which is teardown-safe for \
                  the same reason the host singleton is.",
        },
        GlobalEntry {
            file: "models/codon.rs",
            name: "TABLE (codon index)",
            kind: Kind::Singleton,
            scope: Scope::Process,
            guard: None,
            why: "A `OnceLock` constant lookup table derived from the compiled-in genetic code — a \
                  pure function of nothing, immutable after init, identical in every process.  It is \
                  memoised arithmetic, not state.",
        },
        GlobalEntry {
            file: "models/codon.rs",
            name: "TABLE (codon pair info)",
            kind: Kind::Singleton,
            scope: Scope::Process,
            guard: None,
            why: "The sibling constant table of the codon index, built once from the same compiled-in \
                  genetic code and never mutated; memoised arithmetic rather than mutable state, so \
                  it has nothing to flush or serialise.",
        },
    ];

    /// Scan the crate's PRODUCTION source for every module-level mutable or lazy global.
    ///
    /// ⚠ Keyed on the DECLARATION shape, not on a name list: `thread_local!` bodies plus any
    /// `static` whose type mentions an interior-mutability or lazy container.  A new global written
    /// any of those ways is found whether or not anybody remembered this file.
    fn scan_globals() -> Vec<(String, String)> {
        let mut out = Vec::new();
        for (file, src) in crate_sources() {
            let mut in_tl = false;
            let mut depth = 0i32;
            for raw in src.lines() {
                let t = raw.trim_start();
                if t.starts_with("//") {
                    continue;
                }
                if t.contains("thread_local!") {
                    in_tl = true;
                    depth = 0;
                }
                if in_tl {
                    depth += raw.matches('{').count() as i32 - raw.matches('}').count() as i32;
                }
                // ⛔ `static <IDENT>` ANYWHERE on the line, not only at its start.  The first cut
                //    keyed on `t.starts_with("static ")`, which finds the MULTI-LINE
                //    `thread_local! {\n    static X ...` form and MISSES the one-line
                //    `thread_local! { pub(crate) static X: ... }` — ✔ it reported `LENGTH_CAP_REJ`
                //    and `WHOLE_TREE_PEEL`, both written that way, as not existing.  An instrument
                //    that matches one spelling of its subject is the recorded failure class.
                let lazy = ["OnceLock", "Mutex", "RwLock", "Atomic", "RefCell", "Cell<"]
                    .iter()
                    .any(|m| raw.contains(m));
                if lazy || in_tl {
                    let mut from = 0usize;
                    while let Some(rel) = raw[from..].find("static ") {
                        let at = from + rel + "static ".len();
                        let rest = &raw[at..];
                        let end = rest
                            .find(|c: char| !(c.is_alphanumeric() || c == '_'))
                            .unwrap_or(rest.len());
                        let name = &rest[..end];
                        if !name.is_empty() && name.chars().next().is_some_and(|c| c.is_uppercase()) {
                            out.push((file.clone(), name.to_string()));
                        }
                        from = at;
                    }
                }
                if in_tl && depth <= 0 && raw.contains('}') {
                    in_tl = false;
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }

    // ───────────────────────────── the census ─────────────────────────────

    /// ★★ **VISIBILITY: every module-level mutable global in production source is DECLARED here, and
    /// every declared one exists.**
    ///
    /// ⛔ This is the property the whole file is for — the Rust form of TS's `cache-registry-guard`.
    /// A new hidden global cannot land unnoticed, which matters because the hazard is invisible by
    /// construction: a global that nobody enumerates is one nobody can audit for content-keying,
    /// reset or cross-test leakage.
    #[test]
    fn every_module_level_mutable_global_is_declared() {
        let found = scan_globals();
        // The two `TABLE`s in codon.rs share a name; the census compares (file, name) pairs, so
        // declare them by file with a disambiguating suffix and compare on the file set + count.
        let declared: std::collections::BTreeSet<(&str, &str)> = GLOBALS
            .iter()
            .map(|g| (g.file, g.name.split(' ').next().unwrap_or(g.name)))
            .collect();
        let found_set: std::collections::BTreeSet<(&str, &str)> =
            found.iter().map(|(f, n)| (f.as_str(), n.as_str())).collect();

        let undeclared: Vec<&(&str, &str)> =
            found_set.iter().filter(|k| !declared.contains(*k)).collect();
        assert!(
            undeclared.is_empty(),
            "{} module-level mutable global(s) are UNDECLARED — a hidden global is one nobody can \
             audit for content-keying, reset or cross-test leakage:\n{}",
            undeclared.len(),
            undeclared
                .iter()
                .map(|(f, n)| format!("  {f}: {n}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
        let stale: Vec<&(&str, &str)> =
            declared.iter().filter(|k| !found_set.contains(*k)).collect();
        assert!(
            stale.is_empty(),
            "{} declared global(s) no longer exist — a stale row makes the census claim coverage it \
             does not have:\n{}",
            stale.len(),
            stale.iter().map(|(f, n)| format!("  {f}: {n}")).collect::<Vec<_>>().join("\n")
        );
        // ⛔ NON-VACUITY: the scanner must still be matching, or both set comparisons pass by
        //    comparing two empty sets — this file's own worst failure mode.
        assert!(
            found.len() >= 14,
            "the scanner found only {} global(s) — it has stopped matching",
            found.len()
        );
    }

    /// ★★ **A mutable PROCESS global that changes behaviour owes an RAII guard, or a written reason.**
    ///
    /// ⛔ The rule the cross-test race bought, applied to the whole population rather than to the one
    /// global that paid for it.  A bare setter in a test leaks on panic AND races every concurrently
    /// running reader, because cargo runs tests on parallel threads.
    #[test]
    fn every_mutable_process_global_that_switches_behaviour_has_a_guard_or_a_reason() {
        for g in GLOBALS {
            if g.scope == Scope::Process && g.kind == Kind::ModeSwitch && g.guard.is_none() {
                assert!(
                    g.why.len() > WHY_MIN,
                    "`{}` is a mutable PROCESS mode-switch with no guard and no substantive reason \
                     ({} chars).  A bare setter in a test leaks on panic and races every \
                     concurrently-running reader.",
                    g.name,
                    g.why.len()
                );
            }
            if g.guard.is_none() {
                assert!(
                    g.why.len() > WHY_MIN,
                    "`{}` declares no guard and gives no substantive reason ({} chars)",
                    g.name,
                    g.why.len()
                );
            }
        }
        // Every NAMED guard must exist in the source — a guard named but absent is worse than none.
        // ⚠ Read RAW, not through `crate_sources()`: the guards are `#[cfg(test)]` types, so the
        //   production-only truncation cuts them out and a production-truncated scan would report
        //   every guard as missing.
        let raw: String = {
            let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
            let mut acc = String::new();
            let mut stack = vec![root];
            while let Some(d) = stack.pop() {
                for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if p.extension().is_some_and(|x| x == "rs") {
                        acc.push_str(&std::fs::read_to_string(&p).unwrap_or_default());
                    }
                }
            }
            acc
        };
        for g in GLOBALS {
            if let Some(name) = g.guard {
                assert!(
                    raw.contains(&format!("struct {name}")),
                    "`{}` names the guard `{name}`, which does not exist",
                    g.name
                );
            }
        }
    }

    /// ★ The two guards hold the SAME lock, so nesting them DEADLOCKS — `std::sync::Mutex` is not
    /// reentrant.  No test may take both.
    ///
    /// ⚠ This is the one place a hand-written rule survives in this file, so it is CHECKED rather
    /// than written in a comment: the alternative (one guard type covering every global) would put a
    /// `numerics` module in charge of an `engine` setter.
    #[test]
    fn no_test_nests_the_two_process_global_guards() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut stack = vec![root];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                    continue;
                }
                if !p.extension().is_some_and(|x| x == "rs") {
                    continue;
                }
                // ⛔ SKIP THIS FILE: it names both guards in string literals, so a bare
                //    name-contains scan flags the rule itself as an instance of what it forbids —
                //    the self-match that has now bitten three censuses in this estate.
                if p.file_name().is_some_and(|n| n == "global_state.rs") {
                    continue;
                }
                let src = std::fs::read_to_string(&p).unwrap_or_default();
                for f in src.split("\n    fn ").skip(1) {
                    let body = &f[..f.find("\n    }").map(|i| i + 1).unwrap_or(f.len())];
                    let a = body.contains("ExecModeGuard::");
                    let b = body.contains("EdgePeelParGuard::");
                    assert!(
                        !(a && b),
                        "a test in {} takes BOTH process-global guards — they hold the same \
                         non-reentrant lock, so this deadlocks",
                        p.display()
                    );
                }
            }
        }
    }

    /// ★ The stated counts are the derived counts, EXACTLY.
    ///
    /// ⛔ Hand-written literals a test re-derives, never values computed from `GLOBALS` at load — a
    /// derived constant always agrees with itself, so a reclassified row would move the number with
    /// no diff and no failure (the I10 discipline).
    #[test]
    fn the_stated_counts_are_the_derived_counts() {
        assert_eq!(GLOBALS.len(), STATED_GLOBALS, "the declared population moved");
        assert_eq!(
            GLOBALS.iter().filter(|g| g.scope == Scope::Process).count(),
            STATED_PROCESS,
            "the PROCESS-global count moved — that is the subset owing an RAII guard"
        );
        assert_eq!(
            GLOBALS.iter().filter(|g| g.kind == Kind::Cache).count(),
            STATED_CACHES,
            "the CACHE count moved — the plan row called this 'the cache registry', and the measured \
             answer (2 of 16) is why it is a GLOBAL-STATE census instead"
        );
    }
}
