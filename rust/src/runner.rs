//! Native MCMC runner — the orchestration/recording SHELL on top of the already-ported engine
//! (rust-port §P3 / task #82). The engine (engine/run.rs engine_move_chain) already runs the entire
//! RNG-consuming inner loop bit-identically to TS runMCMC; this module assembles the TS
//! `MCMCResult`/`MCMCTrace` shape from the engine's per-move output (recording, thinning, aggregation,
//! …). Increment 1: acceptance-count aggregation.
//!
//! ## Increment 1 — acceptance aggregation
//! Reduce the engine's per-move trace into TS `result.acceptanceCounts` (per builtin MoveType) + the
//! lumped `result.acceptanceCounts.termOperator` (TS mcmc-runner.ts: every selected move does
//! `proposed++` BEFORE executing, `accepted++` on accept; a term-op is counted under the single
//! `termOperator` key, per-op breakdown deferred to termOpAcceptanceCounts). The per-move `log_hr` is
//! already §A0-proven bit-identical, so this validates the move-code→name MAPPING, not numerics.
//!
//! The authoritative builtin move-code→name table (from engine/state.rs run_move / the MT_ constants). Every
//! other code the engine emits is a TERM-OP (indel 2/3/4, +I/+Γ 12/13, GTR 14/15, Mode-2 tree-prior/clock
//! 18-34, dated-SA toggle 56, mascot 57/58, codon/subst plugins 59-94) → the lumped `termOperator` bucket.
//! The dated TOPOLOGY moves timeValidSlideMtm(54)/timeValidSlide(55) ARE builtins (moveWeights, not a
//! priorTerm), unlike the SA toggle(56) which the engine pushes to `term_axes`.

use crate::engine::MoveTraceRecord;
use std::collections::BTreeMap;

/// The builtin MoveType name for an engine move-code, or `None` if the code is a term-op (→ lumped
/// `termOperator`). Only the ENGINE-IMPLEMENTED builtins appear; the remaining TS acceptanceCounts keys
/// (alignBranchFull/alignNodeFull/tkfdpTopology) are unported ⇒ never fire ⇒ stay 0 (the gate
/// 0-initialises the full key set).
///
/// ⚠ **CORRECTED 2026-11-29: `batchReattach` used to be listed as unported in the sentence above, four
/// lines from the `116 => "batchReattach"` arm that contradicts it.** ✔ MEASURED by
/// `rust/tests/batch_reattach.rs`: with `w_batch_reattach > 0` the move is proposed and accepted. It is
/// off by DEFAULT (weight 0), which is a different statement from "never fires" — and the difference
/// matters, because the stale wording is why the census believed BMTR needed no Rust test.  §X5 adds pruneGraftAlign(95)/slideNode(96)/slideNodeAlign(97)/
/// sliceBranch(98) — free codes ≥95 (2/3/4 are indel slides); the gate's `mtName` maps them to the TS
/// move names.
pub fn builtin_move_name(code: u8) -> Option<&'static str> {
    Some(match code {
        0 => "treeScale",
        1 => "branchSlide",
        5 => "alignBranch",
        6 => "alignNode",
        7 => "alignSubtree",
        8 => "pruneGraft",
        9 => "reattachMtm",
        10 => "nni",
        11 => "nniAlign",
        54 => "timeValidSlideMtm",
        55 => "timeValidSlide",
        116 => "batchReattach", // BMTR (branch-axis MTM)
        118 => "tkfdpTopology", // `\secref{cat-topology}` symmetric NNI + decoupled realign + born-only repair
        95 => "pruneGraftAlign", // §X5a SPRA
        96 => "slideNode",       // §X5a
        97 => "slideNodeAlign",  // §X5a
        98 => "sliceBranch",     // §X5b
        _ => return None,
    })
}

/// The order `--diagnostics-json`'s `moves[]` array is emitted in, as `(code, name)`.
///
/// ⛔⛔ IT IS THE REFERENCE'S HAND-WRITTEN `moveNames` ORDER (`ts/cli/evolmoves.ts:1970`), NOT the
/// move-code order and not alphabetical.  The reference iterates that list and skips any move with
/// `proposed === 0`, so the list IS the emission order and sorting it would change every file.
///
/// ⛔ TWO ABSENCES ARE FAITHFUL, not oversights: `termOperator` is not a builtin and never appears,
/// and `tkfdpTopology` (118) is missing from the reference's own list — the REFERENCE DEFECT recorded
/// as port-debt **I-7**, where a move taking 39 % of a run's iterations is reported nowhere.  Adding
/// either here would make the native emit a row the reference cannot.
pub fn diagnostics_move_order() -> &'static [u8] {
    &[7, 5, 6, 95, 8, 96, 97, 9, 116, 54, 55, 11, 10, 0, 1, 98]
}

/// The move codes the reference counts as TOPOLOGY moves for its `--diagnostics-json` profile
/// (`ts/cli/evolmoves.ts` `_topoKeys`): the ones whose accepted proposals contribute an RF jump.
///
/// ⛔ `tkfdpTopology` (118) is DELIBERATELY ABSENT, and that is faithfulness rather than an
/// oversight: the reference drives this report from its hand-written `moveNames` list, which omits
/// `tkfdpTopology` entirely — the REFERENCE DEFECT recorded as port-debt **I-7**, where a move
/// spending 39 % of a run's iterations prints nothing at all.  Adding it here would make the native
/// report a row the reference cannot produce.
pub fn topology_move_codes() -> &'static [u8] {
    // pruneGraft, reattachMtm, nni, nniAlign, timeValidSlideMtm, timeValidSlide,
    // pruneGraftAlign, slideNode, slideNodeAlign, batchReattach
    &[8, 9, 10, 11, 54, 55, 95, 96, 97, 116]
}

/// Acceptance aggregation over an engine chain — the TS `result.{iterations, acceptanceCounts,
/// acceptanceCounts.termOperator}` shape. `builtin` holds `name → [accepted, proposed]` for each
/// builtin that fired; `term_operator` is the lumped `[accepted, proposed]` across all term-ops.
#[derive(serde::Serialize, Default)]
pub struct AcceptanceSummary {
    pub iterations: u32,
    pub builtin: BTreeMap<String, [u32; 2]>,
    pub term_operator: [u32; 2],
}

/// Render an [`AcceptanceSummary`] as a deterministic TSV: a `move\taccepted\tproposed` header, one row
/// per builtin that fired (BTreeMap order ⇒ alphabetical ⇒ no ordering nondeterminism), then the lumped
/// `termOperator` row and an `iterations` total.
///
/// This is the `evolmoves mcmc --move-stats` artifact.  It exists because the native binary prints
/// NOTHING on a successful run, so "did this configuration actually exercise the move it claims to?" has
/// no machine-readable NATIVE answer — every gate reads it off the TypeScript CLI's acceptance table, a
/// reference that disappears when TS is retired.  Consumed by the golden-fixture harness
/// (`crate::cli::golden`), which RE-MEASURES it on every verify rather than trusting a frozen copy.
pub fn render_acceptance_tsv(s: &AcceptanceSummary) -> String {
    let mut out = String::from("move\taccepted\tproposed\n");
    for (name, [acc, prop]) in &s.builtin {
        out.push_str(&format!("{name}\t{acc}\t{prop}\n"));
    }
    out.push_str(&format!("termOperator\t{}\t{}\n", s.term_operator[0], s.term_operator[1]));
    out.push_str(&format!("iterations\t0\t{}\n", s.iterations));
    out
}

/// Reduce the per-move trace → acceptance counts (increment 1). `proposed` counts every record with
/// that move-code (TS `proposed++` fires for every selected move, incl. structural/length-cap rejects);
/// `accepted` counts those with `accepted == true`.
pub fn summarize_acceptance(trace: &[MoveTraceRecord]) -> AcceptanceSummary {
    let mut s = AcceptanceSummary { iterations: trace.len() as u32, ..Default::default() };
    for rec in trace {
        match builtin_move_name(rec.move_type) {
            Some(name) => {
                let e = s.builtin.entry(name.to_string()).or_insert([0, 0]);
                e[1] += 1;
                if rec.accepted {
                    e[0] += 1;
                }
            }
            None => {
                s.term_operator[1] += 1;
                if rec.accepted {
                    s.term_operator[0] += 1;
                }
            }
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(mt: u8, acc: bool) -> MoveTraceRecord {
        MoveTraceRecord { move_type: mt, log_hr: 0.0, accepted: acc }
    }

    #[test]
    fn builtin_and_termop_split() {
        let trace = vec![
            rec(0, true),   // treeScale accept
            rec(0, false),  // treeScale reject
            rec(1, true),   // branchSlide accept
            rec(5, true),   // alignBranch accept
            rec(9, false),  // reattachMtm reject
            rec(90, true),  // mixdom exch (term-op) accept
            rec(2, false),  // indel kappa (term-op) reject
            rec(56, true),  // SA toggle (term-op) accept
        ];
        let s = summarize_acceptance(&trace);
        assert_eq!(s.iterations, 8);
        assert_eq!(s.builtin["treeScale"], [1, 2]);
        assert_eq!(s.builtin["branchSlide"], [1, 1]);
        assert_eq!(s.builtin["alignBranch"], [1, 1]);
        assert_eq!(s.builtin["reattachMtm"], [0, 1]);
        // three term-ops (codes 90, 2, 56): 2 accepted, 3 proposed
        assert_eq!(s.term_operator, [2, 3]);
        // unfired builtins absent from the map (gate 0-inits them)
        assert!(!s.builtin.contains_key("nni"));
    }
}
