//! ★★ **O5 / W11-1 — THE AUDIT TIER'S CANONICAL FOLD ORDER, stated normatively and gated without
//! TypeScript.**
//!
//! # Why this file exists
//!
//! `ExecMode::Audit` has two justifications (`exec_mode.rs`):
//!   **(a)** *"every numeric path reproduces the TS expression tree bit-for-bit"*, and
//!   **(b)** *"native⇔wasm bit-identical, ledger-safe"*.
//!
//! ⛔ **(a) DIES when TypeScript is retired.** Not because any bit moves — it does not — but because the
//! DEFINITION evaporates. Today the audit fold order is specified by reference: **82 order comments**
//! across `engine/`, `kernels/` and `numerics/` say *"Match `ts/mathutil.ts:41-45`"* or *"`ts/run-analysis.ts`
//! pushes `exponentialBranchLength` at :1220"*. Those sentences name a file that will not exist. And what
//! ENFORCES the order is the `engine-logsub-parity` jest tier — 1019 cases over 263 blocks against an
//! independent implementation — which is deleted with its subject.
//!
//! **(b) survives and is load-bearing**: the web UI stays JavaScript by directive, so wasm remains a
//! production engine, and the ledger's audit tier is EvolBrew's reproducibility firewall.
//!
//! ⇒ this file is the successor to (a): the order written down as a SELF-STANDING normative statement,
//! plus gates that hold it without reference to TypeScript.
//!
//! # ⚠ A correction to the plan's own wording, worth stating because it inverts the obvious reading
//!
//! The plan describes the target as *"libm-only, **no FMA/reassociation**, left-to-right `log_sum_exp`,
//! fixed thread-reduction order"*. **Audit is NOT "no reassociation".** `matexp.rs` selects
//! `detgemm::matmul_abt_rowmajor` precisely WHEN `is_reproducible()` — i.e. **in Audit** — and that is a
//! `wide::f64x4` lane kernel whose horizontal combine is a deliberately non-sequential fixed tree
//! `((a0+a1)+(a2+a3)) + tail`. The polarity is inverted from every other gate in this crate:
//! **Audit = SIMD (fixed order), Throughput = nalgebra BLAS (whatever the library does)**.
//!
//! The property is therefore **A FIXED, EXPLICITLY-WRITTEN ORDER** — not the absence of reassociation.
//! Stating it as "no reassociation" would make `detgemm` look like a violation of the tier it defines.
//!
//! # THE NORMATIVE ORDER
//!
//! **N1 — `log_sum_exp` folds LEFT-TO-RIGHT over the slice, from a `+0.0` seed, after a left-to-right max
//! scan.** The max is found with strict `>` (first maximum wins; immaterial to the result, since only the
//! VALUE is used). The accumulation is `acc += exp(xᵢ − max)` in slice order. ⛔ The slice order is part of
//! the contract: callers may not sort, dedupe or reorder their inputs on the way in without changing the
//! answer in the last bits.
//!
//! **N2 — `log_add_exp` is `max + ln1p(exp(min − max))`**, with `−∞` short-circuited on either side.
//! Symmetric by construction: `log_add_exp(a,b)` and `log_add_exp(b,a)` are bit-identical (pinned below).
//!
//! **N3 — every float accumulation over a COLLECTION iterates in a CANONICAL order, never in hash order.**
//! A `FxHashMap`/`FxHashSet` iterates in an order that is a function of the set's construction history,
//! not of its content, so a sum over one is reproducible only by accident. The crate's idiom is to
//! materialise to a `Vec` and `sort_unstable()` before summing; ~15 sites do this with an explicit
//! comment. This is the [[canonical-enumeration-ledger-reproducibility]] class that has bitten
//! checkpoint/resume, replica rungs and the ledger. **Gated below for the `neighbours_of` family.**
//!
//! **N4 — no parallel REDUCTION.** `rayon` appears once in the crate, as an order-preserving
//! `par_iter().map().collect()`; there are no `par_iter().sum()/reduce()/fold()` calls, no
//! `std::thread::spawn`, and wasm has no threads at all. Pinned independently by
//! `engine::tests::edge_peel_parallel_bit_identical_to_sequential`, which compares trajectory digests
//! between a forced-parallel and a forced-sequential run.
//!
//! **N5 — no FMA on the Audit path.** `a*b + c` must not contract to a fused multiply-add, because FMA
//! keeps the product at infinite precision and changes the result. The crate's only `mul_add` is
//! `dot_fast_reassoc`, which is `if throughput`-gated and unreachable in Audit. Gated below.
//!
//! **N6 — transcendentals go through the `detm` seam** (`libm`, i.e. fdlibm on both targets), never bare
//! `f64::exp`/`ln`/… . Enforced by `clippy.toml`'s `disallowed_methods`, denied in CI at three feature
//! sets. That gate is pure cargo and already TS-independent.
//!
//! # Provenance of the frozen values below
//!
//! The expected bits were **transcribed from the TypeScript reference while it still existed**
//! (`ts/mathutil.ts` `logSumExp`/`logAddExp`, dumped 2026-11-27 as IEEE-754 big-endian hex). That is the
//! one part of O5 that is genuinely blocked on TS being present: you can only copy an answer from an
//! oracle you still have. ⛔ After retirement these are the definition, not a comparison — which is
//! exactly why they are frozen as BITS rather than asserted within a tolerance. The pre-existing tests in
//! `math.rs` assert `< 1e-15`, which is ~45 bits of slack and cannot see a fold-order change at all.

#[cfg(test)]
mod tests {
    use crate::numerics::math::{log_add_exp, log_sum_exp};

    fn bits(x: f64) -> u64 {
        x.to_bits()
    }

    /// **N1.** `log_sum_exp` bit pins, transcribed from `ts/mathutil.ts logSumExp` on 2026-11-27.
    ///
    /// ⚠ The inputs are chosen to EXERCISE the fold order, not to be readable: round numbers very often
    /// agree under any summation order, so a pin built from them would pass against a reordered fold.
    /// `ordered_spread` and `irrational` have varied magnitudes whose reassociation moves the last bits.
    #[test]
    fn log_sum_exp_bits_match_the_frozen_reference() {
        let cases: &[(&str, Vec<f64>, u64)] = &[
            ("two_zeros", vec![0.0, 0.0], 0x3fe62e42fefa39ef),
            (
                "ordered_spread",
                vec![-1.0, -2.5, -0.25, -7.125, -3.0, -0.5, -11.75, -0.125, -4.5, -0.0625],
                0x3ff503d1194f98cc,
            ),
            ("max_last", vec![-30.0, -20.0, -10.0, -5.0, -1.0, 0.0], 0x3fd45d870197acea),
            ("max_first", vec![0.0, -1.0, -5.0, -10.0, -20.0, -30.0], 0x3fd45d870197acea),
            ("tiny_tail", vec![0.0, -700.0, -720.0, -745.0, -750.0], 0x0000000000000000),
            ("with_neg_inf", vec![f64::NEG_INFINITY, -1.5, f64::NEG_INFINITY, -0.25, -3.0], 0x3fa9d14f312612c0),
            ("many_equal", vec![-0.3; 17], 0x400444055b941914),
            (
                "irrational",
                (0..23).map(|i| -((i + 1) as f64).sqrt() * 1.7).collect(),
                0xbfea057438d35915,
            ),
        ];
        for (name, arr, want) in cases {
            let got = bits(log_sum_exp(arr));
            assert_eq!(
                got, *want,
                "log_sum_exp({name}) = {:#018x}, frozen reference {:#018x} ({} vs {})",
                got, want, f64::from_bits(got), f64::from_bits(*want)
            );
        }
    }

    /// **N1, the ORDER half.** The pins above fix the ANSWER; this fixes the fact that the answer depends
    /// on slice order at all — i.e. that `log_sum_exp` really is a left-to-right fold and not something
    /// order-insensitive that the pins would also accept.
    ///
    /// ⛔ Without this a future "tidy" could sort the input for numerical niceness, keep every pin green
    /// on the symmetric cases, and silently re-baseline every chain. ✔ Proven to bite: the reversed
    /// `irrational` vector differs from the forward one in the last bits.
    #[test]
    fn log_sum_exp_is_order_sensitive_so_callers_may_not_reorder() {
        let fwd: Vec<f64> = (0..23).map(|i| -((i + 1) as f64).sqrt() * 1.7).collect();
        let mut rev = fwd.clone();
        rev.reverse();
        assert_ne!(
            bits(log_sum_exp(&fwd)),
            bits(log_sum_exp(&rev)),
            "log_sum_exp must be ORDER-SENSITIVE — if reversing the input does not move a bit, this \
             fixture has lost its power and N1 is no longer gated by the pins above"
        );
    }

    /// **N2.** `log_add_exp` bit pins + the symmetry the normative statement claims.
    #[test]
    fn log_add_exp_bits_match_the_frozen_reference_and_are_symmetric() {
        let cases: &[(f64, f64, u64)] = &[
            (0.0, 0.0, 0x3fe62e42fefa39ef),
            (-1.5, -2.25, 0xbff1cf60590f7448),
            (-2.25, -1.5, 0xbff1cf60590f7448),
            (0.0, -745.0, 0x0000000000000001),
            (-745.0, 0.0, 0x0000000000000001),
            (-1e-9, -1e-9, 0x3fe62e42fe70c990),
        ];
        for (a, b, want) in cases {
            let got = bits(log_add_exp(*a, *b));
            assert_eq!(got, *want, "log_add_exp({a}, {b}) = {got:#018x}, frozen {want:#018x}");
            assert_eq!(
                bits(log_add_exp(*a, *b)),
                bits(log_add_exp(*b, *a)),
                "N2 claims log_add_exp is symmetric; it is not at ({a}, {b})"
            );
        }
    }

    /// ⚠ **A MEASURED DIVERGENCE FROM THE REFERENCE, pinned and DECLARED rather than quietly fixed.**
    ///
    /// TS `logSumExp` takes its max with `Math.max(...arr)`, which **propagates NaN**. The Rust port scans
    /// with `if x > max` from a `−∞` seed, and `NaN > −∞` is FALSE — so NaN is SKIPPED. For an input that
    /// is ALL NaN the two tiers therefore disagree: the reference returns NaN, the port returns `−∞`.
    ///
    /// ✔ MEASURED 2026-11-27 against the live reference: `logSumExp([NaN, NaN])` = `0x7ff8000000000000`
    /// (NaN); `logSumExp([NaN, 0.0])` = NaN on BOTH tiers (the port's max is then 0.0 and the NaN flows
    /// through the accumulator), so only the all-NaN case differs.
    ///
    /// ⛔ Not fixed here, deliberately, and the reason is scope rather than merit: this is a FAITHFULNESS
    /// question, not an ORDER one, and O5 is about the fold order. It is recorded because `−∞` is a
    /// silently-plausible log-probability where NaN is loud — i.e. the port's behaviour is the WORSE of
    /// the two, which is the direction that usually argues for fixing. An all-NaN log-probability array
    /// means an upstream defect either way, so nothing reachable depends on it today.
    #[test]
    fn the_all_nan_max_scan_diverges_from_the_reference_and_this_is_declared() {
        assert!(
            log_sum_exp(&[f64::NAN, f64::NAN]).is_infinite(),
            "the port's max scan skips NaN, so an all-NaN input yields -inf; if this now returns NaN the \
             divergence has been FIXED and this declaration must be retired, not re-baselined"
        );
        assert!(log_sum_exp(&[f64::NAN, f64::NAN]) < 0.0);
        // The mixed case agrees with the reference (both NaN) — so the divergence is exactly the
        // all-NaN corner, not NaN handling in general.
        assert!(log_sum_exp(&[f64::NAN, 0.0]).is_nan());
    }

    /// **N5 — FMA-absence is a CHECKED PRECONDITION of the Audit tier, not a provenance field.**
    ///
    /// ⛔ Before this, `fma_enabled` was read at exactly ONE place — inside `BuildInfo::differing_fields`
    /// — and `golden_mcmc.rs` explicitly pins that a provenance mismatch must NOT change a verdict. So
    /// FMA-absence was RECORDED and deliberately excluded from pass/fail: a build with
    /// `RUSTFLAGS=-Ctarget-feature=+fma` would be reported as a candidate cause and nothing more.
    ///
    /// An FMA keeps `a*b` at infinite precision before the add, so contracting one changes the result —
    /// which is the whole property the Audit tier sells. `detgemm` writes `acc += av * bv` as separate
    /// mul/add for this reason.
    ///
    /// ⚠ What this can and cannot see: it checks the TARGET FEATURE, which is what a RUSTFLAGS change or a
    /// different target triple would flip. It cannot see an LLVM contraction policy change — Rust does not
    /// contract without an explicit `.mul_add()` today, and the one `mul_add` in the crate is
    /// `throughput`-gated, but that is an argument about the compiler rather than a gate on it.
    #[test]
    fn the_audit_tier_is_built_without_fma() {
        assert!(
            !cfg!(target_feature = "fma"),
            "this build enables the `fma` target feature. The Audit tier's contract is a FIXED expression \
             tree, and an FMA evaluates a*b+c with a single rounding instead of two — so Audit bits are \
             not comparable with a non-FMA build, and the ledger's native-wasm bit-identity premise fails \
             (wasm has no FMA). Build without `-Ctarget-feature=+fma`."
        );
    }

    /// **N3 — every `neighbours_of` consumer either SORTS or is DECLARED order-free, with a reason.**
    ///
    /// `neighbours_of` iterates `tree.iter()` — an `FxHashSet` — so its output order is a function of the
    /// set's construction history, not of its content. Fourteen call sites consume it; eight sort
    /// immediately. The other six are order-free for a REASON, and the reason differs between them, which
    /// is exactly why a blanket "it's fine" comment would not do.
    ///
    /// ⛔ This gate exists because one site was NEITHER sorted nor declared
    /// (`CarriedClvScorer::new`, fixed 2026-11-27) and sat on the carried-CLV attach-selection path that
    /// produces `log_hr`. It was very probably benign — and "very probably" is the problem.
    #[test]
    fn every_neighbours_of_consumer_is_canonical_or_declared_order_free() {
        /// Sites that do NOT sort, each with the reason order cannot affect the result.
        /// ⛔ Adding a row here is a claim that must be true of the CODE, not a way to silence the gate.
        ///
        /// ⚠ **Keyed on (file, CALL-LINE NEEDLE) — not on the file alone, and that is load-bearing.**
        /// My first version keyed on the file, which meant declaring ONE site silently exempted every
        /// other `neighbours_of` call in the same file. ✔ Proven by perturbation: deleting the
        /// `sort_unstable()` from `CarriedClvScorer::new` left this gate GREEN, because the OTHER
        /// `carried_clv.rs` site was declared — while the row's own prose claimed the opposite. The
        /// needle is the call-line text, so a new unsorted site in a declared file still fails.
        /// ⛔ Needles, not line numbers: a line number in a guard about a file anyone may edit is stale
        /// on arrival (the increment-9 rule).
        const DECLARED_ORDER_FREE: &[(&str, &str, &str)] = &[
            ("engine/timetree/state.rs", "for nb in neighbours_of(v, tree)",
             "pruned_leaf_set: the traversal fills an FxHashSet and RETURNS a set — neighbour order \
              changes the stack order, not the member set"),
            ("engine/timetree/densities.rs", "let neigh = neighbours_of(p, &history.tree);",
             "FBD-SA: guards `others.len() != 1` then takes `others[0]`, so the vector is a SINGLETON \
              wherever its value is used"),
            ("engine/timetree/densities.rs", "let neigh = neighbours_of(f, &history.tree);",
             "FBD-SA sibling of the above, same singleton guard"),
            ("engine/topology/regraft.rs", "neighbours_of(j, &history.tree).iter().find(",
             "two sites with identical call text: `find(|c| c != i && c != x)` on a node \
              `propose_attachment_point` guarantees is degree-3, so exactly one candidate survives the \
              filter; the `None` arm is the malformed-input reject path"),
            ("engine/topology/carried_clv.rs", "let k = neighbours_of(j, &history.tree).into_iter().find(",
             "`find` under the same degree-3 precondition. ⚠ This row covers ONLY this call line — \
              `CarriedClvScorer::new` in the same file is NOT exempted by it and must sort"),
        ];

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut unsorted_undeclared: Vec<String> = Vec::new();
        let mut sorted = 0usize;
        let mut declared = 0usize;

        let mut stack = vec![root.clone()];
        while let Some(dir) = stack.pop() {
            for e in std::fs::read_dir(&dir).expect("read_dir") {
                let p = e.expect("entry").path();
                if p.is_dir() {
                    stack.push(p);
                    continue;
                }
                if p.extension().and_then(|s| s.to_str()) != Some("rs") {
                    continue;
                }
                let rel = p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
                // ⛔ Skip THIS file: the allow-list needles necessarily quote `neighbours_of(`, so a scan
                //    that read its own source would report five "call sites" inside the gate. (The
                //    register-includes-itself shape — here the honest answer is an exclusion, because
                //    these are string literals, not calls.)
                if rel == "numerics/audit_order.rs" {
                    continue;
                }
                let src = std::fs::read_to_string(&p).expect("read");
                let lines: Vec<&str> = src.lines().collect();
                for (i, l) in lines.iter().enumerate() {
                    // ⛔ CALL SITES ONLY. A comment mentioning `neighbours_of` is not a consumer, and
                    //    counting one would let prose satisfy (or trip) a gate about code.
                    let t = l.trim_start();
                    if t.starts_with("//") || t.starts_with("///") || t.starts_with("*") {
                        continue;
                    }
                    if !l.contains("neighbours_of(") || l.contains("fn neighbours_of") {
                        continue;
                    }
                    if DECLARED_ORDER_FREE.iter().any(|(f, needle, _)| *f == rel && l.contains(needle)) {
                        declared += 1;
                        continue;
                    }
                    // ⛔ The sort must be OF THIS RESULT. My first version accepted any `sort_unstable`
                    //    within 22 lines, which let an UNRELATED sort downstream (`tp_nodes.sort_unstable()`)
                    //    vouch for an unsorted binding — ✔ proven by perturbation: deleting the real sort
                    //    left the gate green. So: recover the binding name (the call may be on the line
                    //    after the `let`), then require `<name>.sort...` specifically.
                    let bind = (i.saturating_sub(1)..=i).rev().find_map(|k| {
                        let s = lines[k];
                        let idx = s.find("let ")?;
                        let rest = s[idx + 4..].trim_start().trim_start_matches("mut ").trim_start();
                        let name: String =
                            rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                        if name.is_empty() { None } else { Some(name) }
                    });
                    let win = lines[i..(i + 22).min(lines.len())].join("\n");
                    let sorts = match &bind {
                        Some(n) => win.contains(&format!("{n}.sort_unstable")) || win.contains(&format!("{n}.sort()")),
                        // No binding (e.g. `for nb in neighbours_of(..)`) ⇒ cannot be sorted in place;
                        // such a site must be DECLARED, which is why it falls through to the report.
                        None => false,
                    };
                    if sorts {
                        sorted += 1;
                    } else {
                        unsorted_undeclared.push(format!("{rel}:{}", i + 1));
                    }
                }
            }
        }

        assert!(
            unsorted_undeclared.is_empty(),
            "{} `neighbours_of` call site(s) neither sort nor are declared order-free: {:?}\n\
             A float that depends on FxHashSet iteration order is reproducible only by accident \
             (N3). Either `sort_unstable()` the result — it costs nothing for a 2-3 element vector — \
             or add a row to DECLARED_ORDER_FREE stating WHY order cannot reach the answer.",
            unsorted_undeclared.len(),
            unsorted_undeclared
        );
        // ⛔ NON-VACUITY: a scan that finds no call sites would pass with an empty list. These counts
        //    were MEASURED 2026-11-27 (8 sorting + 6 declared = 14 consumers); they are a floor, not an
        //    equality, so adding a correctly-sorted site does not fail the gate.
        assert!(sorted >= 8, "expected >=8 sorting neighbours_of consumers, found {sorted} — the scan is \
                              not reaching the source tree");
        assert!(declared >= 6, "expected >=6 declared order-free consumers, found {declared}");
    }
}
