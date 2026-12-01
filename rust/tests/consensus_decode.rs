//! ★★ **W12 port of `ts/__tests__/consensus-stress.test.ts`.**
//!
//! ✔ MEASURED 2026-12-01: `decode_mea` has **ZERO test callers** anywhere — its only caller in the
//! whole tree is the production CLI (`bin/evolmoves/commands/consensus_alignment.rs:121`) — and
//! `analysis/consensus_alignment.rs` has **no `#[cfg(test)]` module at all**. It is the MEA
//! column-DAG decoder behind `evolmoves consensus-alignment`, i.e. the thing that turns a posterior
//! sample of alignments into the one alignment a user reads.
//!
//! # Why the TS suite is a STRESS suite, and what that means for the port
//!
//! The decoder's search space is the lattice of column sets, which explodes on a diffuse posterior.
//! The module carries five tuning constants for exactly that — `DEFAULT_MAX_CANDIDATE_COLUMNS` 4000,
//! `DEFAULT_BEAM_WIDTH` 1000, `MIN_BEAM_WIDTH` 4, `DEFAULT_WORK_BUDGET` 3e7, `DEFAULT_FRONTIER_CAP`
//! 5e7 — and the TS blocks assert a wall-clock HANG GUARD rather than a performance figure. The guard
//! ports as written: a decoder that fell back to exhaustive search would not return a wrong answer,
//! it would not return.
//!
//! ⚠ **Wall-clock is a deliberately WEAK assertion and is stated as such.** It is a hang guard, not a
//! benchmark; the bound is loose enough that it cannot fail from machine load, and the properties that
//! carry the real content are validity, determinism and the peaked-case exactness below.
//!
//! # ⛔ A MEASURED SCOPE LIMIT: these fixtures do NOT exercise the beam
//!
//! ✔ MEASURED by perturbation: setting `DEFAULT_BEAM_WIDTH` from 1000 to **1** leaves EVERY test in
//! this file green. At 6×30 and 12×30 — the TypeScript suite's own sizes, matched here — the candidate
//! sets never approach the beam, so the bounding machinery is inert and its SELECTION QUALITY is
//! unasserted. ⇒ read this suite as guarding TERMINATION, VALIDITY and DETERMINISM, not as evidence
//! that the beam keeps the right columns. A test that did bite would need a fixture large enough to
//! make the beam bind, which is a different (and much slower) instrument than the hang guard the
//! TypeScript wrote. Stated rather than left for a reader to infer coverage that is not here.

use evolmoves::analysis::consensus_alignment::{column_key, decode_mea, Column, ConsensusResult};
use std::time::Instant;

/// Deterministic LCG, so the "diffuse" fixtures are reproducible without pulling in the engine RNG.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// `n_seqs` rows of `n_cols` residues, each column holding every sequence at the same position —
/// i.e. a perfectly aligned MSA.
fn aligned(n_seqs: usize, n_cols: usize) -> Vec<Column> {
    (0..n_cols).map(|c| (0..n_seqs).map(|s| (s as u32, c)).collect()).collect()
}

/// Every residue in its OWN column — the all-singleton worst case: `n_seqs · n_cols` distinct
/// columns, none shared, so the DAG has no agreement to exploit.
fn all_singletons(n_seqs: usize, n_cols: usize) -> Vec<Column> {
    let mut cols: Vec<Column> = Vec::new();
    for c in 0..n_cols {
        for s in 0..n_seqs {
            cols.push(vec![(s as u32, c)]);
        }
    }
    cols
}

/// A diffuse sample: the SAME residues as the aligned MSA, but randomly regrouped — some columns are
/// split into two adjacent columns, so consecutive samples agree on little and the candidate set
/// grows fast.
///
/// ⛔ **Every residue must appear exactly once, and my first version of this generator got that
/// wrong.** It built each column from a random SUBSET of the sequences, which simply DROPS residues —
/// and `decode_mea` refused it by name: *"decodeConsensus: goal frontier unreachable (input samples
/// are not valid MSAs over one residue set)"*. That refusal is correct and the fixture was the bug; a
/// diffuse alignment posterior varies the GROUPING of a fixed residue set, it does not lose residues.
/// ⇒ splitting preserves the per-sequence position order too, since both halves carry position `c`
/// and sit adjacent.
fn diffuse(n_seqs: usize, n_cols: usize, rng: &mut Lcg) -> Vec<Column> {
    let mut cols: Vec<Column> = Vec::new();
    for c in 0..n_cols {
        let full: Vec<(u32, usize)> = (0..n_seqs).map(|s| (s as u32, c)).collect();
        if rng.below(3) == 0 {
            cols.push(full); // keep the column intact
        } else {
            let (mut a, mut b): (Vec<(u32, usize)>, Vec<(u32, usize)>) = (Vec::new(), Vec::new());
            for m in full {
                if rng.below(2) == 0 { a.push(m) } else { b.push(m) }
            }
            if a.is_empty() || b.is_empty() {
                cols.push(a.into_iter().chain(b).collect());
            } else {
                cols.push(a);
                cols.push(b);
            }
        }
    }
    cols
}

/// Every property a consensus must satisfy to be an ALIGNMENT at all.
///
/// ⛔ Without this, "it terminated quickly" is satisfied by a decoder that returns an empty answer —
/// which is exactly what a too-aggressive beam would do.
fn assert_valid(res: &ConsensusResult, samples: &[Vec<Column>], n_seqs: usize, n_cols: usize) {
    assert!(!res.consensus.is_empty(), "the decoder returned an EMPTY consensus");
    assert_eq!(
        res.column_reliabilities.len(),
        res.consensus.len(),
        "one reliability per column: {} vs {}",
        res.column_reliabilities.len(),
        res.consensus.len()
    );
    assert!(res.mea_score.is_finite(), "mea_score is {}", res.mea_score);

    // Each (sequence, position) may appear AT MOST once across the consensus — a residue cannot be in
    // two columns.
    let mut seen: Vec<bool> = vec![false; n_seqs * n_cols];
    for col in &res.consensus {
        assert!(!col.is_empty(), "the consensus contains an empty column");
        for &(node, pos) in col {
            assert!((node as usize) < n_seqs, "node {node} outside 0..{n_seqs}");
            assert!(pos < n_cols, "position {pos} outside 0..{n_cols}");
            let k = node as usize * n_cols + pos;
            assert!(!seen[k], "residue (seq {node}, pos {pos}) appears in two consensus columns");
            seen[k] = true;
        }
    }

    // COLUMN ORDERING: within each sequence, the consensus must visit positions in increasing order,
    // or the "alignment" is not a linearisation of the column DAG.
    let mut last: Vec<Option<usize>> = vec![None; n_seqs];
    for col in &res.consensus {
        for &(node, pos) in col {
            if let Some(prev) = last[node as usize] {
                assert!(pos > prev, "sequence {node} goes backwards: {prev} then {pos}");
            }
            last[node as usize] = Some(pos);
        }
    }

    // Every consensus column must be one that actually OCCURRED in the trace — the decoder selects
    // columns, it does not invent them.
    let mut occurring: std::collections::HashSet<String> = std::collections::HashSet::new();
    for s in samples {
        for c in s {
            occurring.insert(column_key(c));
        }
    }
    for col in &res.consensus {
        assert!(
            occurring.contains(&column_key(col)),
            "the consensus contains a column that is in NO sample: {:?}",
            col
        );
    }

    // ⚠ **`column_reliabilities` is a PROBABILITY only under `tcs`** — ✔ measured, and it cost me a
    //    red test. `decode_mea` reweights every column by `r(r−1)/2` for `sps`, and reports the
    //    REWEIGHTED value, so on a unanimous 5-sequence trace the "reliability" is **10**, not 1.
    //    (It is also exactly **0** for a singleton column under `sps`, since a 1-member column has no
    //    pairs.) ⇒ only finiteness and non-negativity are universal; the upper bound is per-objective
    //    and is asserted at the call sites that know which objective ran.
    for (i, r) in res.column_reliabilities.iter().enumerate() {
        assert!(r.is_finite() && *r >= 0.0, "reliability {r} at column {i} is not finite and >= 0");
    }
}

/// **TS block: "brutal all-singleton trace (6×30) terminates fast and stays valid — both
/// objectives".**
#[test]
fn an_all_singleton_trace_terminates_and_decodes_to_a_valid_alignment() {
    let (n_seqs, n_cols) = (6usize, 30usize);
    let samples: Vec<Vec<Column>> = (0..3).map(|_| all_singletons(n_seqs, n_cols)).collect();

    for objective in ["tcs", "sps"] {
        let t0 = Instant::now();
        let res = decode_mea(&samples, objective);
        let elapsed = t0.elapsed();
        // ⚠ A HANG GUARD, not a benchmark: loose enough never to fail from machine load, tight enough
        //    that an exhaustive fallback (which would not return at all) is caught.
        assert!(
            elapsed.as_secs() < 60,
            "{objective}: decode took {elapsed:?} on a 6×30 all-singleton trace — the beam is not \
             bounding the lattice"
        );
        assert_valid(&res, &samples, n_seqs, n_cols);
    }

    // ⛔ NON-VACUITY: the fixture must really be all-singleton, or "the brutal case" is a name for an
    //    easy one. 6 × 30 = 180 distinct single-member columns.
    assert_eq!(samples[0].len(), n_seqs * n_cols);
    assert!(samples[0].iter().all(|c| c.len() == 1), "a fixture column is not a singleton");
}

/// **TS block: "higher-sequence-count diffuse trace (12×30) stays bounded via the size-adapted
/// beam".**
#[test]
fn a_diffuse_higher_sequence_count_trace_stays_bounded() {
    let (n_seqs, n_cols) = (12usize, 30usize);
    let mut rng = Lcg(20261201);
    let samples: Vec<Vec<Column>> = (0..4).map(|_| diffuse(n_seqs, n_cols, &mut rng)).collect();

    let t0 = Instant::now();
    let res = decode_mea(&samples, "tcs");
    let elapsed = t0.elapsed();
    assert!(elapsed.as_secs() < 60, "decode took {elapsed:?} on a 12×30 diffuse trace");
    assert_valid(&res, &samples, n_seqs, n_cols);

    // ⛔ NON-VACUITY: the samples must genuinely DISAGREE, or this is the peaked case under another
    //    name and the beam is never exercised.
    let k0: std::collections::HashSet<String> = samples[0].iter().map(column_key).collect();
    let k1: std::collections::HashSet<String> = samples[1].iter().map(column_key).collect();
    let shared = k0.intersection(&k1).count();
    assert!(
        shared < k0.len(),
        "the two samples share all {shared} of their columns — the trace is not diffuse"
    );
}

/// **TS block: "decode is deterministic on a diffuse trace (same input → identical consensus)".**
///
/// ⛔ Load-bearing beyond this suite: the consensus is a published ARTIFACT, and a decoder whose
/// output depended on hash-map iteration order would produce a different alignment on each run from
/// the same trace — the reproducibility class this project treats as a defect
/// ([[canonical-enumeration-ledger-reproducibility]]). The decoder builds a `ColumnDag` keyed by
/// string column-keys, so that hazard is live rather than hypothetical.
#[test]
fn the_decode_is_deterministic_on_a_diffuse_trace() {
    let (n_seqs, n_cols) = (8usize, 24usize);
    let mut rng = Lcg(7777);
    let samples: Vec<Vec<Column>> = (0..5).map(|_| diffuse(n_seqs, n_cols, &mut rng)).collect();

    let a = decode_mea(&samples, "tcs");
    let b = decode_mea(&samples, "tcs");
    assert_eq!(a.consensus.len(), b.consensus.len(), "two decodes gave different column counts");
    for (i, (x, y)) in a.consensus.iter().zip(b.consensus.iter()).enumerate() {
        assert_eq!(column_key(x), column_key(y), "column {i} differs between two identical decodes");
    }
    assert_eq!(
        a.mea_score.to_bits(),
        b.mea_score.to_bits(),
        "the MEA score differs between two identical decodes: {} vs {}",
        a.mea_score,
        b.mea_score
    );
    for (i, (x, y)) in a.column_reliabilities.iter().zip(b.column_reliabilities.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "reliability {i} differs: {x} vs {y}");
    }
    // ⛔ NON-VACUITY: a decoder returning a single column would be trivially deterministic.
    assert!(a.consensus.len() > 5, "only {} consensus columns — too few to discriminate", a.consensus.len());
}

/// **TS block: "a peaked posterior (all samples agree) is decoded exactly — beam does not perturb
/// easy cases".**
///
/// ★ The correctness anchor. The stress blocks above show the decoder TERMINATES; this one shows the
/// bounding machinery does not change the answer where the answer is obvious. A beam that silently
/// dropped the right column would pass every other test in this file.
#[test]
fn a_peaked_posterior_is_decoded_exactly_and_at_full_reliability() {
    let (n_seqs, n_cols) = (5usize, 12usize);
    let truth = aligned(n_seqs, n_cols);
    let samples: Vec<Vec<Column>> = vec![truth.clone(), truth.clone(), truth.clone()];

    for objective in ["tcs", "sps"] {
        let res = decode_mea(&samples, objective);
        assert_eq!(
            res.consensus.len(),
            n_cols,
            "{objective}: decoded {} columns from a trace that is {n_cols} columns, three times over",
            res.consensus.len()
        );
        for (i, col) in res.consensus.iter().enumerate() {
            assert_eq!(
                column_key(col),
                column_key(&truth[i]),
                "{objective}: column {i} is not the agreed column"
            );
        }
        // Every column occurs in every sample ⇒ a raw reliability of 1 — scaled by the objective.
        // ⛔ The `sps` factor is PINNED at its measured value rather than tolerated: it is what makes
        //    an `sps` "reliability" not a probability, and a reader comparing the two columns of a
        //    report needs to know the two numbers are on different scales.
        let scale = if objective == "sps" { (n_seqs as f64) * (n_seqs as f64 - 1.0) / 2.0 } else { 1.0 };
        for (i, r) in res.column_reliabilities.iter().enumerate() {
            assert!(
                (r - scale).abs() < 1e-12,
                "{objective}: column {i} has reliability {r} on a unanimous trace, want {scale}"
            );
        }
        assert_valid(&res, &samples, n_seqs, n_cols);
    }

    // ⛔ NON-VACUITY: the two objectives must be DIFFERENT functions, or running the loop twice
    //    asserts one thing. `sps` reweights each column by r(r−1)/2, so the SCORES must differ even
    //    though the decoded alignment agrees.
    let tcs = decode_mea(&samples, "tcs").mea_score;
    let sps = decode_mea(&samples, "sps").mea_score;
    assert!(
        (tcs - sps).abs() > 1e-9,
        "tcs and sps scored identically ({tcs}) — the objective argument is being ignored"
    );
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/fsa-consensus.test.ts`.
//
// ✔ MEASURED 2026-12-01: `fsa_consensus_from_trace` has **ZERO test callers** — its only caller in the
// whole tree is the production CLI (`commands/consensus_alignment.rs:114`). It is the `--method fsa`
// half of `evolmoves consensus-alignment`: instead of the MEA column-DAG decode above, it runs FSA
// SEQUENCE ANNEALING on the pairwise residue co-alignment marginals the trace implies.
//
// ⚠ **A MEASURED NON-BITE, recorded rather than left for a reader to assume coverage.** Replacing the
// marginal normalisation `count / n_samples` with the raw COUNT leaves all three tests green: scaling
// every marginal by the same constant does not reorder the greedy merge queue, and the counts stay
// above `match_prob_threshold = 0.01` either way. ⇒ these tests pin the marginals' SHAPE — the
// 1-indexed key, which DOES bite, failing all three — but not their SCALE.
//
// ⚠ The TS defaults are passed explicitly here (`gap_factor = 1.0`, `match_prob_threshold = 0.01`) —
// the Rust signature takes them positionally where TypeScript has an options object with those
// defaults, so a port that invented different values would be testing a configuration no user runs.
// ✔ Confirmed against both sides: `ts/fsa-consensus.ts:68-69` and the CLI's `unwrap_or`.
// ============================================================================

/// The TS helper: the positions of `leaf` across the consensus, in column order.
fn pos_per_leaf(res: &ConsensusResult, leaf: u32) -> Vec<usize> {
    res.consensus
        .iter()
        .filter_map(|c| c.iter().find(|&&(n, _)| n == leaf).map(|&(_, p)| p))
        .collect()
}

fn fsa(samples: &[Vec<Column>], seq_lengths: &[usize]) -> ConsensusResult {
    evolmoves::analysis::consensus_alignment::fsa_consensus_from_trace(samples, seq_lengths, 1.0, 0.01)
}

/// **TS block: "peaked 2-seq trace (all samples agree) anneals to the aligned consensus".**
///
/// ⛔ With every marginal at P = 1 the annealer has no ambiguity to resolve, so residue `k` of leaf 0
/// must share a column with residue `k` of leaf 1. A mis-indexed marginal (the 1-indexed/0-indexed
/// boundary the Rust doc warns about) would still produce a VALID MSA — just the wrong one — so the
/// pairing check is what separates the two.
#[test]
fn a_peaked_trace_anneals_to_the_agreed_alignment() {
    let aligned: Vec<Column> = (0..3).map(|j| vec![(0u32, j), (1u32, j)]).collect();
    let samples = vec![aligned.clone(), aligned.clone(), aligned];
    let res = fsa(&samples, &[3, 3]);

    assert_eq!(pos_per_leaf(&res, 0), vec![0, 1, 2], "leaf 0 is not placed once, ascending");
    assert_eq!(pos_per_leaf(&res, 1), vec![0, 1, 2], "leaf 1 is not placed once, ascending");
    for k in 0..3usize {
        let c = res
            .consensus
            .iter()
            .find(|c| c.iter().any(|&(n, p)| n == 0 && p == k))
            .unwrap_or_else(|| panic!("leaf 0 residue {k} is in no column"));
        assert_eq!(
            c.iter().find(|&&(n, _)| n == 1).map(|&(_, p)| p),
            Some(k),
            "residue {k} of leaf 0 did not anneal onto residue {k} of leaf 1 under P=1 marginals"
        );
    }
    assert_eq!(res.column_reliabilities.len(), res.consensus.len());
    // ⛔ NON-VACUITY: a 3-column answer is the only right one here, and an annealer that merged
    //    nothing would give 6 singleton columns.
    assert_eq!(res.consensus.len(), 3, "the peaked trace did not anneal to 3 columns");
}

/// **TS block: "output is a valid MSA on a mixed (disagreeing) trace".**
///
/// Three mutually inconsistent alignments of the same four sequences: fully aligned, fully
/// unaligned, and aligned in two disjoint pairs. ⛔ The annealer must still place every residue
/// exactly once in ascending order — the property that makes its output an ALIGNMENT at all, and the
/// one a greedy merge can break when the marginals conflict.
#[test]
fn a_disagreeing_trace_still_yields_a_valid_alignment() {
    let (n, l) = (4usize, 5usize);
    let s1: Vec<Column> = (0..l).map(|j| (0..n).map(|i| (i as u32, j)).collect()).collect();
    let s2: Vec<Column> = (0..n).flat_map(|i| (0..l).map(move |j| vec![(i as u32, j)])).collect();
    let s3: Vec<Column> = (0..l)
        .map(|j| vec![(0u32, j), (1u32, j)])
        .chain((0..l).map(|j| vec![(2u32, j), (3u32, j)]))
        .collect();
    let res = fsa(&[s1, s2, s3], &vec![l; n]);

    for i in 0..n {
        assert_eq!(
            pos_per_leaf(&res, i as u32),
            (0..l).collect::<Vec<_>>(),
            "leaf {i} is not placed once each, ascending"
        );
    }
    // ⛔ NON-VACUITY on the FIXTURE: the three samples must genuinely disagree, or this is the peaked
    //    case again. The fully-unaligned sample alone has 20 columns against the aligned one's 5.
    assert_eq!(res.column_reliabilities.len(), res.consensus.len());
    assert!(
        res.consensus.len() >= l,
        "only {} columns for {l} positions — residues were lost",
        res.consensus.len()
    );
}

/// **TS block: "deterministic (same trace → identical consensus)".**
///
/// ⛔ The annealer is a greedy merge over a candidate-pair queue, so a tie broken by hash order would
/// make the published consensus differ run to run on the same trace
/// ([[canonical-enumeration-ledger-reproducibility]]). The Rust doc claims the lookup is
/// "iteration-order-robust"; this is the check of that claim.
#[test]
fn the_fsa_consensus_is_deterministic() {
    let m: Vec<Column> = vec![vec![(0u32, 0), (1u32, 0)], vec![(0u32, 1)], vec![(1u32, 1)]];
    let key = |r: &ConsensusResult| -> String {
        r.consensus
            .iter()
            .map(|c| {
                let mut e: Vec<(u32, usize)> = c.clone();
                e.sort_unstable();
                e.iter().map(|(n, p)| format!("{n}:{p}")).collect::<Vec<_>>().join("|")
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    let a = fsa(&[m.clone(), m.clone()], &[2, 2]);
    let b = fsa(&[m.clone(), m.clone()], &[2, 2]);
    assert_eq!(key(&a), key(&b), "two identical traces gave different consensus alignments");
    for (i, (x, y)) in a.column_reliabilities.iter().zip(b.column_reliabilities.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "reliability {i} differs: {x} vs {y}");
    }
    // ⛔ NON-VACUITY: a decoder returning nothing is trivially deterministic.
    assert!(!a.consensus.is_empty(), "the consensus is empty");
    assert_eq!(pos_per_leaf(&a, 0), vec![0, 1]);
    assert_eq!(pos_per_leaf(&a, 1), vec![0, 1]);
}
